"""Checks sampling.h against ComfyUI's own k-diffusion samplers on a made-up flow model (shift 3).
Run with ComfyUI's Python: python compare.py <ComfyUI folder>"""
import subprocess, sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import comfy.model_sampling as MS
from comfy.k_diffusion import sampling as K

class Flow(MS.ModelSamplingDiscreteFlow, MS.CONST): pass
ms = Flow(); ms.set_parameters(shift=3.0, multiplier=1000)
n = 64
rng = np.random.default_rng(1)
noise = rng.standard_normal(n * 200).astype(np.float32)
noise.tofile("noise.f32")

class Model:   # what the samplers call: the clean picture x - sigma v
    def __init__(self):
        class P:
            def get_model_object(self, _): return ms
        class I: pass
        self.inner_model = I(); self.inner_model.model_patcher = P(); self.inner_model.inner_model = I()
        self.inner_model.inner_model.model_sampling = ms
    def __call__(self, x, s):
        s = float(s[0]); k = torch.arange(n, dtype=torch.float64)
        v = (0.5 * x.double() - 0.3 * torch.sin(3.0 * s + k) + 0.1 * x.double() * s).float()
        return x - s * v

def noises():
    at = [n]
    def f(*_):
        r = torch.from_numpy(noise[at[0]:at[0] + n].copy()); at[0] += n; return r
    return f

subprocess.run(["g++", "-O1", "-std=c++17", "-o", "toy", "toy.cpp"], check=True)
fns = {0: K.sample_euler, 1: K.sample_euler_ancestral, 2: K.sample_dpmpp_2m, 3: K.sample_heun, 4: K.sample_lcm, 5: K.sample_er_sde}
names = ["euler", "euler_ancestral", "dpmpp_2m", "heun", "lcm", "er_sde"]
sched = [1.0, 0.95, 0.8, 0.55, 0.3, 0.1, 0.0]
bad = 0
for kind, fn in fns.items():
    x = torch.from_numpy(noise[:n].copy()) * sched[0]
    kw = {"disable": True}
    if kind in (1, 4, 5): kw["noise_sampler"] = noises()
    ref = fn(Model(), x, torch.tensor(sched, dtype=torch.float32), **kw).numpy()
    out = np.frombuffer(subprocess.run(["./toy", str(kind)] + [str(s) for s in sched], check=True, capture_output=True).stdout, np.float32)
    err = np.abs(out - ref).max() / np.abs(ref).max()
    ok = err < 1e-4
    bad += not ok
    print(f"{names[kind]:16s} largest difference {err:.2e}  {'ok' if ok else 'WRONG'}")
sys.exit(1 if bad else 0)
