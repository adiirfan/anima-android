#!/usr/bin/env python3
"""Export FLUX.2 Klein 4B DiT to ANE-native 4D channels-first Core ML Multi-Function .mlpackage bundles.

Layout contract (matching export_anima_ane.py, vk_klein.h, and MetalDrawer.swift):
  - All tensors are 4D channels-first [1, C, 1, S] (Apple ANE native BC1S layout).
  - Every Linear(in_c -> out_c) is nn.Conv2d(in_c, out_c, kernel_size=1, bias=False) with out_c <= 9216.
  - Token order: [img (NI) | txt (128)], NT = NI + 128.
  - RoPE inputs P, Q are [1, 128, 1, NT] with P = [cos, cos], Q = [-sin, +sin] (half-split permuted q/k).
  - Key bias input kb is [1, 1, NT, 1] (0.0 for valid 0..<(NI+Lt), -10000.0 for padded rows).
  - FP16 overflow/subnormal safety with UNSCALED Conv2d weights (SD = 32.0):
      * img = img_in(img) / 32.0
      * txt = txt_in(ctx)   (caller pre-divides ctx by 32.0)
      * ln4d_safe(x, s=32.0) and rms4d_safe(x, w)
      * residual updates split as (g * inv_sqrt_sd) * (proj(...) * inv_sqrt_sd)
      * 1/sqrt(128) folded into q_norm.weight at load time.
  - Split-head attention keeps scores tensor small (t2i: head_chunk=4, edit: head_chunk=2).

Four balanced chunks (~930-985 MB each in W8):
  p0: time_in, mod_*, img_in, txt_in, double_blocks[0..2]
  p1: double_blocks[3..4], concat [img, txt], single_blocks[0..3]
  p2: single_blocks[4..11]
  p3: single_blocks[12..19], slice [:2304], final_linear

Multi-function entries per chunk:
  t2i:  NI = 2304, NT = 2432, head_chunk = 4  (768x768 text-to-image)
  edit: NI = 4608, NT = 4736, head_chunk = 2  (768x768 image editing)
"""
import argparse
import gc
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

D, HEADS, HD, MLP, CTXD, IMG_C = 3072, 24, 128, 9216, 7680, 128
LT = 128
SD = 32.0
OUT_NI = 2304  # generated image tokens (768x768 -> 48x48 = 2304)
DEFAULT_WEIGHTS = "./models/klein/flux-2-klein-4b.safetensors"
DEFAULT_OUT_DIR = "./build/klein"

MODES = {
    "t2i": {"ni": 2304, "nt": 2304 + LT, "hc": 4},
    "edit": {"ni": 4608, "nt": 4608 + LT, "hc": 2},
}

# Interleaved -> half-split channel permutation within each head of size HD=128.
PERM = torch.cat([torch.arange(0, HD, 2), torch.arange(1, HD, 2)])


def conv1x1(in_c: int, out_c: int) -> nn.Conv2d:
    return nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)


def _perm_qk_rows(w: torch.Tensor) -> torch.Tensor:
    q, k, v = w.chunk(3, dim=0)
    f = lambda t: t.view(HEADS, HD, -1)[:, PERM].reshape(D, -1)
    return torch.cat([f(q), f(k), v], dim=0).contiguous()


def ln4d_safe(x: torch.Tensor, s: float = SD) -> torch.Tensor:
    """Scale-invariant LayerNorm over channel dim=1 for [1, C, 1, S]."""
    m = x.mean(dim=1, keepdim=True)
    d = x - m
    sc = d.abs().amax(dim=1, keepdim=True).clamp(min=1e-4, max=65000.0)
    inv_sc = 1.0 / sc
    ds = d * inv_sc
    eps_sqrt = (1e-3 / s) * inv_sc
    return ds * torch.rsqrt((ds * ds).mean(dim=1, keepdim=True) + eps_sqrt * eps_sqrt)


def rms4d_safe(x: torch.Tensor, w: torch.Tensor, dim: int = 2, eps_sqrt_base: float = 1e-3) -> torch.Tensor:
    """Scale-invariant RMSNorm over `dim` for 4D tensors."""
    sc = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-4, max=65000.0)
    inv_sc = 1.0 / sc
    xs = x * inv_sc
    eps_sqrt = eps_sqrt_base * inv_sc
    return xs * torch.rsqrt((xs * xs).mean(dim=dim, keepdim=True) + eps_sqrt * eps_sqrt) * w


def klein_rope_tables(ni: int, lt_total: int, is_edit: bool):
    """Exact match to MetalDrawer.swift:kleinRope for 768x768 (48x48 patches).
    Returns P, Q of shape [nt, 128] with P = [cos, cos], Q = [-sin, +sin].
    """
    hp, wp = 48, 48
    li = hp * wp
    nt = ni + lt_total
    P = torch.ones(nt, HD, dtype=torch.float32)
    Q = torch.zeros(nt, HD, dtype=torch.float32)

    def fill_row(row: int, axes):
        for a, val in enumerate(axes):
            for i in range(16):
                ang = float(val) * (2000.0 ** (-(2.0 * i) / 32.0))
                k = a * 16 + i
                c = math.cos(ang)
                s = math.sin(ang)
                P[row, k] = c
                P[row, k + 64] = c
                Q[row, k] = -s
                Q[row, k + 64] = s

    n_img_groups = 2 if is_edit else 1
    for r in range(n_img_groups):
        for y in range(hp):
            for x in range(wp):
                fill_row(r * li + y * wp + x, (10.0 if r == 1 else 0.0, float(y), float(x), 0.0))
    for t in range(lt_total):
        fill_row(ni + t, (0.0, 0.0, 0.0, float(t)))
    return P, Q


class RMSNormHead4D(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 1, HD, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms4d_safe(x, self.weight, dim=2, eps_sqrt_base=1e-3)


def attn4d_split(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_norm: RMSNormHead4D,
    k_norm: RMSNormHead4D,
    P: torch.Tensor,
    Q: torch.Tensor,
    kb: torch.Tensor,
    head_chunk: int,
) -> torch.Tensor:
    nt = q_raw.shape[3]
    q = q_norm(q_raw.reshape(1, HEADS, HD, nt))
    k = k_norm(k_raw.reshape(1, HEADS, HD, nt))
    v = v_raw.reshape(1, HEADS, HD, nt)

    p4 = P.reshape(1, 1, HD, nt)
    q4 = Q.reshape(1, 1, HD, nt)
    q_sw = torch.cat((q[:, :, HD // 2:, :], q[:, :, :HD // 2, :]), dim=2)
    k_sw = torch.cat((k[:, :, HD // 2:, :], k[:, :, :HD // 2, :]), dim=2)
    q = q * p4 + q_sw * q4
    k = k * p4 + k_sw * q4

    outs = []
    for h0 in range(0, HEADS, head_chunk):
        h1 = h0 + head_chunk
        sc = torch.matmul(k[:, h0:h1].transpose(2, 3), q[:, h0:h1]) + kb
        at = torch.softmax(sc, dim=2)
        outs.append(torch.matmul(v[:, h0:h1], at))
    return torch.cat(outs, dim=1).reshape(1, D, 1, nt)


class DoubleStream4D(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = conv1x1(D, 3 * D)
        self.proj = conv1x1(D, D)
        self.mlp_gate = conv1x1(D, MLP)
        self.mlp_up = conv1x1(D, MLP)
        self.mlp_out = conv1x1(MLP, D)
        self.qn = RMSNormHead4D()
        self.kn = RMSNormHead4D()

    def qkv_of(self, x: torch.Tensor, ma: torch.Tensor):
        sh, sc, g = ma.chunk(3, dim=1)
        h = ln4d_safe(x, SD) * (1.0 + sc) + sh
        q, k, v = self.qkv(h).chunk(3, dim=1)
        return q, k, v, g

    def finish(self, x: torch.Tensor, a: torch.Tensor, ga: torch.Tensor, mm: torch.Tensor):
        inv_sqrt_sd = SD ** -0.5
        x = x + (ga * inv_sqrt_sd) * (self.proj(a) * inv_sqrt_sd)
        sh, sc, gm = mm.chunk(3, dim=1)
        h = ln4d_safe(x, SD) * (1.0 + sc) + sh
        act = F.silu(self.mlp_gate(h)) * self.mlp_up(h)
        return x + (gm * inv_sqrt_sd) * (self.mlp_out(act) * inv_sqrt_sd)


class DoubleBlock4D(nn.Module):
    def __init__(self, ni: int, head_chunk: int):
        super().__init__()
        self.ni = ni
        self.head_chunk = head_chunk
        self.img = DoubleStream4D()
        self.txt = DoubleStream4D()

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        mia: torch.Tensor,
        mim: torch.Tensor,
        mta: torch.Tensor,
        mtm: torch.Tensor,
        P: torch.Tensor,
        Q: torch.Tensor,
        kb: torch.Tensor,
    ):
        qi, ki, vi, gia = self.img.qkv_of(img, mia)
        qt, kt, vt, gta = self.txt.qkv_of(txt, mta)
        q_raw = torch.cat((qi, qt), dim=3)
        k_raw = torch.cat((ki, kt), dim=3)
        v_raw = torch.cat((vi, vt), dim=3)
        # Apply separate per-stream Q/K norms before concatenating for joint attention.
        nt = q_raw.shape[3]
        qi_n = self.img.qn(qi.reshape(1, HEADS, HD, self.ni))
        qt_n = self.txt.qn(qt.reshape(1, HEADS, HD, LT))
        ki_n = self.img.kn(ki.reshape(1, HEADS, HD, self.ni))
        kt_n = self.txt.kn(kt.reshape(1, HEADS, HD, LT))
        q = torch.cat((qi_n, qt_n), dim=3)
        k = torch.cat((ki_n, kt_n), dim=3)
        v = v_raw.reshape(1, HEADS, HD, nt)

        p4 = P.reshape(1, 1, HD, nt)
        q4 = Q.reshape(1, 1, HD, nt)
        q_sw = torch.cat((q[:, :, HD // 2:, :], q[:, :, :HD // 2, :]), dim=2)
        k_sw = torch.cat((k[:, :, HD // 2:, :], k[:, :, :HD // 2, :]), dim=2)
        q = q * p4 + q_sw * q4
        k = k * p4 + k_sw * q4

        outs = []
        for h0 in range(0, HEADS, self.head_chunk):
            h1 = h0 + self.head_chunk
            sc = torch.matmul(k[:, h0:h1].transpose(2, 3), q[:, h0:h1]) + kb
            at = torch.softmax(sc, dim=2)
            outs.append(torch.matmul(v[:, h0:h1], at))
        a = torch.cat(outs, dim=1).reshape(1, D, 1, nt)
        a_img = a[:, :, :, :self.ni]
        a_txt = a[:, :, :, self.ni:]
        return self.img.finish(img, a_img, gia, mim), self.txt.finish(txt, a_txt, gta, mtm)


class SingleBlock4D(nn.Module):
    def __init__(self, head_chunk: int):
        super().__init__()
        self.head_chunk = head_chunk
        self.qkv = conv1x1(D, 3 * D)
        self.mlp_gate = conv1x1(D, MLP)
        self.mlp_up = conv1x1(D, MLP)
        self.out_a = conv1x1(D, D)
        self.out_m = conv1x1(MLP, D)
        self.qn = RMSNormHead4D()
        self.kn = RMSNormHead4D()

    def forward(self, x: torch.Tensor, ms: torch.Tensor, P: torch.Tensor, Q: torch.Tensor, kb: torch.Tensor):
        inv_sqrt_sd = SD ** -0.5
        sh, sc, g = ms.chunk(3, dim=1)
        h = ln4d_safe(x, SD) * (1.0 + sc) + sh
        q, k, v = self.qkv(h).chunk(3, dim=1)
        gm = self.mlp_gate(h)
        um = self.mlp_up(h)
        a = attn4d_split(q, k, v, self.qn, self.kn, P, Q, kb, self.head_chunk)
        o_s = self.out_a(a) * inv_sqrt_sd + self.out_m(F.silu(gm) * um) * inv_sqrt_sd
        return x + (g * inv_sqrt_sd) * o_s


class KleinPrep(nn.Module):
    """Time embedding, stream modulations, and 7680->3072 txt_in (runs once before loading p0..p3)."""

    def __init__(self):
        super().__init__()
        self.t1 = conv1x1(256, D)
        self.t2 = conv1x1(D, D)
        self.mod_img_a = conv1x1(D, 3 * D)
        self.mod_img_m = conv1x1(D, 3 * D)
        self.mod_txt_a = conv1x1(D, 3 * D)
        self.mod_txt_m = conv1x1(D, 3 * D)
        self.mod_s = conv1x1(D, 3 * D)
        self.mod_f = conv1x1(D, 2 * D)
        self.txt_in = conv1x1(CTXD, D)

    def forward(self, ctx, temb):
        vec = F.silu(self.t2(F.silu(self.t1(temb))))
        mia = self.mod_img_a(vec)
        mim = self.mod_img_m(vec)
        mta = self.mod_txt_a(vec)
        mtm = self.mod_txt_m(vec)
        ms = self.mod_s(vec)
        mf = self.mod_f(vec)
        txt = self.txt_in(ctx)  # caller pre-divides ctx by SD=32.0
        return txt, mia, mim, mta, mtm, ms, mf


class KleinP0(nn.Module):
    """Slim p0: img_in + double_blocks[0..2] (2 outputs only, avoiding ANE RegAlloc L2 spill)."""

    def __init__(self, ni: int, head_chunk: int):
        super().__init__()
        self.img_in = conv1x1(IMG_C, D)
        self.dblocks = nn.ModuleList([DoubleBlock4D(ni, head_chunk) for _ in range(3)])

    def forward(self, img, txt, mia, mim, mta, mtm, P, Q, kb):
        img = self.img_in(img) * (1.0 / SD)
        for b in self.dblocks:
            img, txt = b(img, txt, mia, mim, mta, mtm, P, Q, kb)
        return img, txt


class KleinP1(nn.Module):
    def __init__(self, ni: int, head_chunk: int):
        super().__init__()
        self.dblocks = nn.ModuleList([DoubleBlock4D(ni, head_chunk) for _ in range(2)])
        self.sblocks = nn.ModuleList([SingleBlock4D(head_chunk) for _ in range(4)])

    def forward(self, img, txt, mia, mim, mta, mtm, ms, P, Q, kb):
        for b in self.dblocks:
            img, txt = b(img, txt, mia, mim, mta, mtm, P, Q, kb)
        x = torch.cat((img, txt), dim=3)
        for b in self.sblocks:
            x = b(x, ms, P, Q, kb)
        return x


class KleinP2(nn.Module):
    def __init__(self, head_chunk: int):
        super().__init__()
        self.sblocks = nn.ModuleList([SingleBlock4D(head_chunk) for _ in range(8)])

    def forward(self, x, ms, P, Q, kb):
        for b in self.sblocks:
            x = b(x, ms, P, Q, kb)
        return x


class KleinP3(nn.Module):
    def __init__(self, head_chunk: int):
        super().__init__()
        self.sblocks = nn.ModuleList([SingleBlock4D(head_chunk) for _ in range(8)])
        self.final_linear = conv1x1(D, IMG_C)

    def forward(self, x, ms, mf, P, Q, kb):
        for b in self.sblocks:
            x = b(x, ms, P, Q, kb)
        x_img = x[:, :, :, :OUT_NI]
        sh, sc = mf.chunk(2, dim=1)
        return self.final_linear(ln4d_safe(x_img, SD) * (1.0 + sc) + sh)


def _set_conv(layer: nn.Conv2d, w: torch.Tensor):
    layer.weight.data.copy_(w.float().unsqueeze(-1).unsqueeze(-1))


def _load_double(blk: DoubleBlock4D, f, idx: int):
    p = f"double_blocks.{idx}."
    for s_mod, s_name in ((blk.img, "img"), (blk.txt, "txt")):
        _set_conv(s_mod.qkv, _perm_qk_rows(f.get_tensor(f"{p}{s_name}_attn.qkv.weight").float()))
        _set_conv(s_mod.proj, f.get_tensor(f"{p}{s_name}_attn.proj.weight"))
        w0 = f.get_tensor(f"{p}{s_name}_mlp.0.weight").float()
        _set_conv(s_mod.mlp_gate, w0[:MLP])
        _set_conv(s_mod.mlp_up, w0[MLP:])
        _set_conv(s_mod.mlp_out, f.get_tensor(f"{p}{s_name}_mlp.2.weight"))
        qn = f.get_tensor(f"{p}{s_name}_attn.norm.query_norm.scale").float()[PERM] * (HD ** -0.5)
        kn = f.get_tensor(f"{p}{s_name}_attn.norm.key_norm.scale").float()[PERM]
        s_mod.qn.weight.data.copy_(qn.view(1, 1, HD, 1))
        s_mod.kn.weight.data.copy_(kn.view(1, 1, HD, 1))


def _load_single(blk: SingleBlock4D, f, idx: int):
    p = f"single_blocks.{idx}."
    w1 = f.get_tensor(f"{p}linear1.weight").float()
    _set_conv(blk.qkv, _perm_qk_rows(w1[:3 * D]))
    _set_conv(blk.mlp_gate, w1[3 * D:3 * D + MLP])
    _set_conv(blk.mlp_up, w1[3 * D + MLP:])
    w2 = f.get_tensor(f"{p}linear2.weight").float()
    _set_conv(blk.out_a, w2[:, :D])
    _set_conv(blk.out_m, w2[:, D:])
    qn = f.get_tensor(f"{p}norm.query_norm.scale").float()[PERM] * (HD ** -0.5)
    kn = f.get_tensor(f"{p}norm.key_norm.scale").float()[PERM]
    blk.qn.weight.data.copy_(qn.view(1, 1, HD, 1))
    blk.kn.weight.data.copy_(kn.view(1, 1, HD, 1))


def build_part(part: str, mode: str, weights_path: str) -> nn.Module:
    cfg = MODES[mode]
    ni, hc = cfg["ni"], cfg["hc"]
    with safe_open(weights_path, framework="pt") as f:
        if part == "prep":
            m = KleinPrep().eval()
            _set_conv(m.t1, f.get_tensor("time_in.in_layer.weight"))
            _set_conv(m.t2, f.get_tensor("time_in.out_layer.weight"))
            mi = f.get_tensor("double_stream_modulation_img.lin.weight").float()
            _set_conv(m.mod_img_a, mi[:3 * D])
            _set_conv(m.mod_img_m, mi[3 * D:])
            mt = f.get_tensor("double_stream_modulation_txt.lin.weight").float()
            _set_conv(m.mod_txt_a, mt[:3 * D])
            _set_conv(m.mod_txt_m, mt[3 * D:])
            _set_conv(m.mod_s, f.get_tensor("single_stream_modulation.lin.weight"))
            _set_conv(m.mod_f, f.get_tensor("final_layer.adaLN_modulation.1.weight"))
            _set_conv(m.txt_in, f.get_tensor("txt_in.weight"))
        elif part == "p0":
            m = KleinP0(ni, hc).eval()
            _set_conv(m.img_in, f.get_tensor("img_in.weight"))
            for i in range(3):
                _load_double(m.dblocks[i], f, i)
        elif part == "p1":
            m = KleinP1(ni, hc).eval()
            for j in range(2):
                _load_double(m.dblocks[j], f, 3 + j)
            for j in range(4):
                _load_single(m.sblocks[j], f, j)
        elif part == "p2":
            m = KleinP2(hc).eval()
            for j in range(8):
                _load_single(m.sblocks[j], f, 4 + j)
        elif part == "p3":
            m = KleinP3(hc).eval()
            for j in range(8):
                _load_single(m.sblocks[j], f, 12 + j)
            _set_conv(m.final_linear, f.get_tensor("final_layer.linear.weight"))
        else:
            raise ValueError(f"Unknown part: {part}")
    return m


# ---------------- Reference unscaled FP32 forward pass (exact vk_klein.h math) ----------------

def _ref_ln(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    m = x.mean(-1, keepdim=True)
    v = (x - m).pow(2).mean(-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + eps)


def _ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _ref_attn(q, k, v, P, Q):
    L = q.shape[0]
    q = q.view(L, HEADS, HD).transpose(0, 1)
    k = k.view(L, HEADS, HD).transpose(0, 1)
    v = v.view(L, HEADS, HD).transpose(0, 1)
    q_sw = torch.cat((q[:, :, 64:], q[:, :, :64]), dim=-1)
    k_sw = torch.cat((k[:, :, 64:], k[:, :, :64]), dim=-1)
    q = q * P + q_sw * Q
    k = k * P + k_sw * Q
    a = torch.softmax((q @ k.transpose(-1, -2)) * (HD ** -0.5), dim=-1) @ v
    return a.transpose(0, 1).reshape(L, D)


def run_ref_fp32(weights_path: str, img_2d: torch.Tensor, ctx_valid: torch.Tensor, temb_1d: torch.Tensor,
                 P_valid: torch.Tensor, Q_valid: torch.Tensor) -> torch.Tensor:
    ni = img_2d.shape[0]
    lt_v = ctx_valid.shape[0]
    with safe_open(weights_path, framework="pt") as f, torch.no_grad():
        g = lambda k: f.get_tensor(k).float()
        vec = F.silu(g("time_in.out_layer.weight") @ F.silu(g("time_in.in_layer.weight") @ temb_1d))
        mi = (g("double_stream_modulation_img.lin.weight") @ vec).view(6, D)
        mt = (g("double_stream_modulation_txt.lin.weight") @ vec).view(6, D)
        ms = (g("single_stream_modulation.lin.weight") @ vec).view(3, D)
        mf = (g("final_layer.adaLN_modulation.1.weight") @ vec).view(2, D)
        img = img_2d @ g("img_in.weight").T
        txt = ctx_valid @ g("txt_in.weight").T
        for i in range(5):
            p = f"double_blocks.{i}."
            hi = _ref_ln(img) * (1.0 + mi[1]) + mi[0]
            ht = _ref_ln(txt) * (1.0 + mt[1]) + mt[0]
            qi, ki, vi = (hi @ _perm_qk_rows(g(f"{p}img_attn.qkv.weight")).T).chunk(3, dim=-1)
            qt, kt, vt = (ht @ _perm_qk_rows(g(f"{p}txt_attn.qkv.weight")).T).chunk(3, dim=-1)
            qi = _ref_rms(qi.view(ni, HEADS, HD), g(f"{p}img_attn.norm.query_norm.scale")[PERM]).reshape(ni, D)
            ki = _ref_rms(ki.view(ni, HEADS, HD), g(f"{p}img_attn.norm.key_norm.scale")[PERM]).reshape(ni, D)
            qt = _ref_rms(qt.view(lt_v, HEADS, HD), g(f"{p}txt_attn.norm.query_norm.scale")[PERM]).reshape(lt_v, D)
            kt = _ref_rms(kt.view(lt_v, HEADS, HD), g(f"{p}txt_attn.norm.key_norm.scale")[PERM]).reshape(lt_v, D)
            a = _ref_attn(torch.cat([qi, qt], 0), torch.cat([ki, kt], 0), torch.cat([vi, vt], 0), P_valid, Q_valid)
            img = img + (a[:ni] @ g(f"{p}img_attn.proj.weight").T) * mi[2]
            txt = txt + (a[ni:] @ g(f"{p}txt_attn.proj.weight").T) * mt[2]
            gi, ui = ((_ref_ln(img) * (1.0 + mi[4]) + mi[3]) @ g(f"{p}img_mlp.0.weight").T).chunk(2, dim=-1)
            gt, ut = ((_ref_ln(txt) * (1.0 + mt[4]) + mt[3]) @ g(f"{p}txt_mlp.0.weight").T).chunk(2, dim=-1)
            img = img + ((F.silu(gi) * ui) @ g(f"{p}img_mlp.2.weight").T) * mi[5]
            txt = txt + ((F.silu(gt) * ut) @ g(f"{p}txt_mlp.2.weight").T) * mt[5]
        x = torch.cat([img, txt], dim=0)
        for j in range(20):
            p = f"single_blocks.{j}."
            h = _ref_ln(x) * (1.0 + ms[1]) + ms[0]
            w1 = g(f"{p}linear1.weight")
            w1 = torch.cat([_perm_qk_rows(w1[:3 * D]), w1[3 * D:]], dim=0)
            q, k, v, gm, um = (h @ w1.T).split([D, D, D, MLP, MLP], dim=-1)
            q = _ref_rms(q.view(ni + lt_v, HEADS, HD), g(f"{p}norm.query_norm.scale")[PERM]).reshape(ni + lt_v, D)
            k = _ref_rms(k.view(ni + lt_v, HEADS, HD), g(f"{p}norm.key_norm.scale")[PERM]).reshape(ni + lt_v, D)
            a = _ref_attn(q, k, v, P_valid, Q_valid)
            x = x + (torch.cat([a, F.silu(gm) * um], dim=-1) @ g(f"{p}linear2.weight").T) * ms[2]
        out = (_ref_ln(x[:OUT_NI]) * (1.0 + mf[1]) + mf[0]) @ g("final_layer.linear.weight").T
    return out


def verify_pytorch(weights_path: str, save_ref: str = None):
    print("=== Verifying Klein 4D 4-chunk FP16 parity vs unscaled FP32 reference ===")
    gen = torch.Generator().manual_seed(42)
    lt_v = 26
    for mode in ("t2i", "edit"):
        cfg = MODES[mode]
        ni, nt = cfg["ni"], cfg["nt"]
        is_edit = (mode == "edit")
        img_2d = torch.randn(ni, IMG_C, generator=gen)
        # Stress-test FP16 range with large realistic Qwen3-4B hidden-state magnitudes (~1000 peak).
        ctx_valid = torch.randn(lt_v, CTXD, generator=gen) * 150.0
        ctx_valid[0, 0] = 950.0
        ctx_valid[1, 1] = -950.0
        sigma = 0.85
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        ang = sigma * 1000.0 * freqs
        temb_1d = torch.cat([torch.cos(ang), torch.sin(ang)], dim=0)
        P_all, Q_all = klein_rope_tables(ni, LT, is_edit)
        P_valid, Q_valid = P_all[:ni + lt_v], Q_all[:ni + lt_v]

        t0 = time.time()
        ref = run_ref_fp32(weights_path, img_2d, ctx_valid, temb_1d, P_valid, Q_valid)
        t_ref = time.time() - t0

        # Prepare 4D FP16 inputs for p0..p3
        ctx_pad = torch.zeros(LT, CTXD, dtype=torch.float32)
        ctx_pad[:lt_v] = ctx_valid / SD
        kb = torch.zeros(1, 1, nt, 1, dtype=torch.float32)
        kb[0, 0, ni + lt_v:, 0] = -10000.0

        img4 = img_2d.T.view(1, IMG_C, 1, ni).contiguous().half()
        ctx4 = ctx_pad.T.view(1, CTXD, 1, LT).contiguous().half()
        temb4 = temb_1d.view(1, 256, 1, 1).contiguous().half()
        P4 = P_all.T.view(1, HD, 1, nt).contiguous().half()
        Q4 = Q_all.T.view(1, HD, 1, nt).contiguous().half()
        kb4 = kb.half()

        # Run 4 chunks in FP16 on CPU (with FP16-cast weights/activations — strict check on real FP16 math!)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t1 = time.time()
        with torch.no_grad():
            prep = build_part("prep", mode, weights_path).to(device=device, dtype=torch.float16)
            txt_p, mia, mim, mta, mtm, ms, mf = prep(ctx4.to(device), temb4.to(device))
            del prep; gc.collect()

            p0 = build_part("p0", mode, weights_path).to(device=device, dtype=torch.float16)
            img_o, txt_o = p0(
                img4.to(device), txt_p, mia, mim, mta, mtm,
                P4.to(device), Q4.to(device), kb4.to(device),
            )
            max_p0 = float(max(img_o.abs().max(), txt_o.abs().max()))
            del p0, txt_p; gc.collect()

            p1 = build_part("p1", mode, weights_path).to(device=device, dtype=torch.float16)
            x1 = p1(img_o, txt_o, mia, mim, mta, mtm, ms, P4.to(device), Q4.to(device), kb4.to(device))
            max_p1 = float(x1.abs().max())
            del p1, img_o, txt_o; gc.collect()

            p2 = build_part("p2", mode, weights_path).to(device=device, dtype=torch.float16)
            x2 = p2(x1, ms, P4.to(device), Q4.to(device), kb4.to(device))
            max_p2 = float(x2.abs().max())
            del p2, x1; gc.collect()

            p3 = build_part("p3", mode, weights_path).to(device=device, dtype=torch.float16)
            out4 = p3(x2, ms, mf, P4.to(device), Q4.to(device), kb4.to(device))
            max_p3 = float(out4.abs().max())
            del p3, x2; gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        t_fp16 = time.time() - t1

        out_2d = out4.float().cpu().squeeze(2).squeeze(0).T.contiguous()
        n_bad = int((~torch.isfinite(out_2d)).sum().item())
        corr = float(F.cosine_similarity(ref.flatten(), out_2d.flatten(), dim=0).item())
        rel = float((ref - out_2d).norm() / ref.norm().clamp_min(1e-8))
        print(f"  [{mode}] device={device} ref={t_ref:.1f}s fp16={t_fp16:.1f}s | nonfinite={n_bad} corr={corr:.6f} rel_l2={rel:.6f} | maxabs p0={max_p0:.1f} p1={max_p1:.1f} p2={max_p2:.1f} out={max_p3:.2f}")
        if n_bad > 0 or corr < 0.999 or rel >= 0.02:
            raise RuntimeError(f"Parity check failed for {mode}: nonfinite={n_bad} corr={corr:.6f} rel_l2={rel:.6f}")

        if mode == "t2i" and save_ref:
            os.makedirs(os.path.dirname(save_ref), exist_ok=True)
            np.savez(
                save_ref,
                img=img4.float().numpy(),
                ctx=ctx4.float().numpy(),
                temb=temb4.float().numpy(),
                P=P4.float().numpy(),
                Q=Q4.float().numpy(),
                kb=kb4.float().numpy(),
                ref_out=ref.T.view(1, IMG_C, 1, OUT_NI).contiguous().numpy(),
                lt=np.array([lt_v], dtype=np.int32),
            )
            print(f"  saved reference fixture -> {save_ref}")


def dir_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def export_single_fp16(part: str, mode: str, dst: str, weights_path: str):
    import coremltools as ct

    cfg = MODES[mode]
    ni, nt = cfg["ni"], cfg["nt"]
    model = build_part(part, mode, weights_path)

    if part == "prep":
        example = (
            torch.randn(1, CTXD, 1, LT),
            torch.randn(1, 256, 1, 1),
        )
        names = ["ctx", "temb"]
        out_names = ["txt_out", "mia", "mim", "mta", "mtm", "ms", "mf"]
    elif part == "p0":
        example = (
            torch.randn(1, IMG_C, 1, ni),
            torch.randn(1, D, 1, LT),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, HD, 1, nt),
            torch.randn(1, HD, 1, nt),
            torch.zeros(1, 1, nt, 1),
        )
        names = ["img", "txt", "mia", "mim", "mta", "mtm", "P", "Q", "kb"]
        out_names = ["img_out", "txt_out"]
    elif part == "p1":
        example = (
            torch.randn(1, D, 1, ni),
            torch.randn(1, D, 1, LT),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, HD, 1, nt),
            torch.randn(1, HD, 1, nt),
            torch.zeros(1, 1, nt, 1),
        )
        names = ["img", "txt", "mia", "mim", "mta", "mtm", "ms", "P", "Q", "kb"]
        out_names = ["x_out"]
    elif part == "p2":
        example = (
            torch.randn(1, D, 1, nt),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, HD, 1, nt),
            torch.randn(1, HD, 1, nt),
            torch.zeros(1, 1, nt, 1),
        )
        names = ["x", "ms", "P", "Q", "kb"]
        out_names = ["x_out"]
    elif part == "p3":
        example = (
            torch.randn(1, D, 1, nt),
            torch.randn(1, 3 * D, 1, 1),
            torch.randn(1, 2 * D, 1, 1),
            torch.randn(1, HD, 1, nt),
            torch.randn(1, HD, 1, nt),
            torch.zeros(1, 1, nt, 1),
        )
        names = ["x", "ms", "mf", "P", "Q", "kb"]
        out_names = ["out"]
    else:
        raise ValueError(part)

    inputs = [ct.TensorType(name=n, shape=t.shape, dtype=np.float16) for n, t in zip(names, example)]
    outputs = [ct.TensorType(name=n, dtype=np.float16) for n in out_names]

    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
    del model
    gc.collect()

    ml = ct.convert(
        traced,
        inputs=inputs,
        outputs=outputs,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    max_rank = 0
    bad_ops = []
    for fn in ml._mil_program.functions.values():
        for op in fn.operations:
            for out_var in op.outputs:
                if hasattr(out_var, "shape") and out_var.shape is not None:
                    r = len(out_var.shape)
                    if r > max_rank:
                        max_rank = r
                    if r > 4:
                        bad_ops.append((op.op_type, tuple(out_var.shape)))
    if os.path.exists(dst):
        shutil.rmtree(dst)
    ml.save(dst)
    print(f"  saved {dst} ({dir_size(dst)/1e6:.1f} MB) in {time.time()-t0:.1f}s (max_rank={max_rank}, >4D_ops={len(bad_ops)})")
    if bad_ops:
        raise RuntimeError(f"Found >4D ops in {dst}: {bad_ops[:10]}")


def quantize_one(src_pkg: str, dst_pkg: str, variant: str):
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    if variant != "w8":
        raise ValueError(f"Only w8 supported in Stage 2A, got {variant}")
    t0 = time.time()
    ml = ct.models.MLModel(src_pkg, skip_model_load=True)
    # Keep img_in (393K), final_linear (393K), t1 (786K), and norms in FP16 (~3 MB total);
    # quantize every DiT matrix (>= 9.4M) to INT8 per-channel.
    cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=1048576,
        )
    )
    qm = cto.linear_quantize_weights(ml, cfg)
    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    qm.save(dst_pkg)
    print(f"  quantized {variant} -> {dst_pkg} ({dir_size(dst_pkg)/1e6:.1f} MB) in {time.time()-t0:.1f}s")


def build_multifunction(pkg_map: dict, dst_pkg: str, default_fn: str = "t2i"):
    import coremltools as ct

    t0 = time.time()
    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name, src_pkg in pkg_map.items():
        desc.add_function(src_pkg, src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = default_fn
    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    ct.utils.save_multifunction(desc, dst_pkg)
    print(f"  multifunction -> {dst_pkg} ({dir_size(dst_pkg)/1e6:.1f} MB) in {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--variant", default="w8")
    ap.add_argument("--parts", default="p0,p1,p2,p3")
    ap.add_argument("--modes", default="t2i,edit")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--save-ref", default=None)
    ap.add_argument("--keep-singles", action="store_true")
    ap.add_argument("--export-one", nargs=4, metavar=("PART", "MODE", "DST", "WEIGHTS"))
    ap.add_argument("--quantize-one", nargs=3, metavar=("SRC", "DST", "VARIANT"))
    args = ap.parse_args()

    if args.export_one:
        export_single_fp16(*args.export_one)
        return
    if args.quantize_one:
        quantize_one(*args.quantize_one)
        return

    save_ref = args.save_ref or os.path.join(args.out_dir, "ref_t2i.npz")
    if args.verify_only or not args.skip_verify:
        verify_pytorch(args.weights, save_ref=save_ref)
        if args.verify_only:
            return

    os.makedirs(args.out_dir, exist_ok=True)
    singles_dir = os.path.join(args.out_dir, "singles")
    os.makedirs(singles_dir, exist_ok=True)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    for part in parts:
        if part == "prep":
            fp16_path = os.path.join(singles_dir, "klein_ane_fp16_prep.mlpackage")
            if not os.path.exists(fp16_path):
                print("=== Exporting prep FP16 ===")
                subprocess.check_call([
                    sys.executable, __file__,
                    "--export-one", "prep", "t2i", fp16_path, args.weights,
                ])
            out_path = os.path.join(args.out_dir, f"klein_ane_{args.variant}_prep.mlpackage")
            print(f"=== Quantizing prep -> {args.variant} ({out_path}) ===")
            subprocess.check_call([
                sys.executable, __file__,
                "--quantize-one", fp16_path, out_path, args.variant,
            ])
            if not args.keep_singles:
                shutil.rmtree(fp16_path, ignore_errors=True)
            continue

        q_pkgs = {}
        fp16_pkgs = {}
        for mode in modes:
            fp16_path = os.path.join(singles_dir, f"klein_ane_fp16_{part}_{mode}.mlpackage")
            if not os.path.exists(fp16_path):
                print(f"=== Exporting {part} {mode} FP16 ===")
                subprocess.check_call([
                    sys.executable, __file__,
                    "--export-one", part, mode, fp16_path, args.weights,
                ])
            fp16_pkgs[mode] = fp16_path

            q_path = os.path.join(singles_dir, f"klein_ane_{args.variant}_{part}_{mode}.mlpackage")
            if not os.path.exists(q_path):
                print(f"=== Quantizing {part} {mode} -> {args.variant} ===")
                subprocess.check_call([
                    sys.executable, __file__,
                    "--quantize-one", fp16_path, q_path, args.variant,
                ])
            q_pkgs[mode] = q_path

        mm_path = os.path.join(args.out_dir, f"klein_ane_{args.variant}_{part}.mlpackage")
        print(f"=== Combining Multi-Function {mm_path} ===")
        build_multifunction(q_pkgs, mm_path, default_fn=modes[0])
        first_sz = dir_size(q_pkgs[modes[0]])
        mm_sz = dir_size(mm_path)
        ratio = mm_sz / first_sz
        print(f"  weight sharing ratio: {ratio:.4f} (single={first_sz/1e6:.1f} MB, multi={mm_sz/1e6:.1f} MB)")
        if ratio > 1.05:
            raise RuntimeError(f"Weight deduplication failed for {mm_path}: ratio={ratio:.4f}")

        if not args.keep_singles:
            for p in q_pkgs.values():
                shutil.rmtree(p, ignore_errors=True)
            for p in fp16_pkgs.values():
                shutil.rmtree(p, ignore_errors=True)

    shutil.rmtree(singles_dir, ignore_errors=True)
    total = sum(dir_size(os.path.join(args.out_dir, f"klein_ane_{args.variant}_{p}.mlpackage")) for p in parts)
    print(f"=== ALL DONE: total={total/1e6:.1f} MB ({total/(1024**3):.2f} GiB) ===")


if __name__ == "__main__":
    main()
