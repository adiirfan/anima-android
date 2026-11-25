"""Test files for LoraTest.kt: two tiny Anima LoRAs (kohya and PEFT names, mixed number types) and what the app must
make from them, worked out by the desktop reference code (~/anima-lora-test: lora_slots.py, gpu/write_ulora.py).
Run from ComfyUI's folder with ~/anima-build81/py.sh; writes app/src/test/resources/lora/."""
import json, os, struct, sys
sys.path[:0] = [os.path.expanduser("~/anima-lora-test")]
import torch
from safetensors.torch import save_file
import lora_slots as LS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../app/src/test/resources/lora")
os.makedirs(OUT, exist_ok=True)
D = 2048
MAP = {"self_attn_q_proj": ("sa_qkv", 0), "self_attn_k_proj": ("sa_qkv", D), "self_attn_v_proj": ("sa_qkv", 2 * D),
       "self_attn_output_proj": ("sa_o", 0), "cross_attn_q_proj": ("ca_q", 0), "cross_attn_k_proj": ("ca_kv", 0),
       "cross_attn_v_proj": ("ca_kv", D), "cross_attn_output_proj": ("ca_o", 0), "mlp_layer1": ("l1", 0), "mlp_layer2": ("l2", 0)}
DIMS = {t[1]: (t[2], t[3]) for t in LS.TARGETS}
g = torch.Generator().manual_seed(7)
r = 2
# (block, layer, alpha or None, storage type of down / up)
PLAN = [(0, "self_attn_q_proj", torch.tensor(1, dtype=torch.int64), torch.float16),
        (0, "mlp_layer2", torch.tensor(4.0), torch.bfloat16),
        (1, "cross_attn_k_proj", None, torch.float32),
        (1, "self_attn_output_proj", torch.tensor(3.0, dtype=torch.float16), torch.float32)]
kohya, peft = {}, {}
for b, name, alpha, dt in PLAN:
    i, o = DIMS[name]
    down = (torch.randn(r, i, generator=g) * 0.05).to(dt)
    up = (torch.randn(o, r, generator=g) * 0.05).to(dt)
    k = f"lora_unet_blocks_{b}_{name}"
    kohya[k + ".lora_down.weight"], kohya[k + ".lora_up.weight"] = down, up
    if alpha is not None: kohya[k + ".alpha"] = alpha
    path = name.replace("self_attn_", "self_attn.").replace("cross_attn_", "cross_attn.").replace("mlp_", "mlp.")
    p = f"diffusion_model.blocks.{b}.{path}"
    peft[p + ".lora_A.weight"], peft[p + ".lora_B.weight"] = down.float(), up.float()
# layers the engines cannot take: skipped, not an error
kohya["lora_unet_blocks_0_adaln_modulation_self_attn_1.lora_down.weight"] = torch.zeros(r, D)
kohya["lora_unet_blocks_0_adaln_modulation_self_attn_1.lora_up.weight"] = torch.zeros(256, r)
kohya["lora_unet_llm_adapter_blocks_0_self_attn_q_proj.lora_down.weight"] = torch.zeros(r, 1024)
kohya["lora_unet_llm_adapter_blocks_0_self_attn_q_proj.lora_up.weight"] = torch.zeros(1024, r)
peft["llm_adapter.blocks.0.self_attn.q_proj.lora_A.weight"] = torch.zeros(r, 1024)
peft["llm_adapter.blocks.0.self_attn.q_proj.lora_B.weight"] = torch.zeros(1024, r)
save_file(kohya, f"{OUT}/tiny_kohya.safetensors", metadata={"ss_network_module": "networks.lora_anima"})
# a second LoRA for sets (Lora.writeGpu with several): the same block 0 query at rank 3, and block 2's layer1 only it has
gb = torch.Generator().manual_seed(11)
kb = {}
for b, name, rb in ((0, "self_attn_q_proj", 3), (2, "mlp_layer1", 3)):
    i, o = DIMS[name]
    k = f"lora_unet_blocks_{b}_{name}"
    kb[k + ".lora_down.weight"] = torch.randn(rb, i, generator=gb) * 0.05
    kb[k + ".lora_up.weight"] = torch.randn(o, rb, generator=gb) * 0.05
    kb[k + ".alpha"] = torch.tensor(1.5)
save_file(kb, f"{OUT}/tiny_kohya_b.safetensors")
save_file(peft, f"{OUT}/tiny_peft.safetensors")


def ulora(lsd, strength, path):
    out = []
    for i in range(28):
        for k, (eng, row) in MAP.items():
            key = f"lora_unet_blocks_{i}_{k}"
            if key + ".lora_down.weight" not in lsd: continue
            d, u = lsd[key + ".lora_down.weight"].float(), lsd[key + ".lora_up.weight"].float()
            rk = d.shape[0]; a = float(lsd[key + ".alpha"]) if key + ".alpha" in lsd else rk
            out.append((f"{i}.{eng}", row, d, u * (a / rk * strength)))
    with open(path, "wb") as f:
        f.write(b"ULORA01\n"); f.write(struct.pack("<i", len(out)))
        for name, row, d, u in out:
            n = name.encode(); f.write(struct.pack("<i", len(n))); f.write(n)
            f.write(struct.pack("<4i", row, d.shape[0], u.shape[0], d.shape[1]))
            f.write(d.contiguous().numpy().tobytes()); f.write(u.contiguous().numpy().tobytes())


as_kohya = {k.replace("diffusion_model.blocks.", "lora_unet_blocks_").replace(".self_attn.", "_self_attn_")
            .replace(".cross_attn.", "_cross_attn_").replace(".mlp.", "_mlp_").replace(".lora_A.", ".lora_down.")
            .replace(".lora_B.", ".lora_up."): v for k, v in peft.items() if k.startswith("diffusion_model.")}
ulora(kohya, 0.7, f"{OUT}/tiny_kohya_0.7.ulora")
ulora(as_kohya, 1.0, f"{OUT}/tiny_peft_1.0.ulora")


def summary(t):
    v = t.flatten().double()
    nz = torch.nonzero(v).flatten()
    return {"shape": list(t.shape), "sum": float(v.sum()), "sumsq": float((v * v).sum()), "nnz": int(nz.numel()),
            "first": [[int(i), float(v[i])] for i in nz[:20]], "last": [[int(i), float(v[i])] for i in nz[-20:]]}


la, lb = LS.pack(kohya, 0, 2, 4, strength=0.7, S=256.0)
json.dump({"lo": 0, "hi": 2, "rank": 4, "strength": 0.7, "S": 256.0, "la": summary(la), "lb": summary(lb)},
          open(f"{OUT}/tiny_kohya_slots.json", "w"), indent=1)
print("wrote", sorted(os.listdir(OUT)))
