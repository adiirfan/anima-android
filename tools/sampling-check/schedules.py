"""Prints ComfyUI's schedules as Kotlin test data for SamplingTest.kt. Run with ComfyUI's Python:
python schedules.py <ComfyUI folder>"""
import sys
sys.path.insert(0, sys.argv[1])
import comfy.model_sampling as MS, comfy.samplers as S
class Flow(MS.ModelSamplingDiscreteFlow, MS.CONST): pass
class Flux(MS.ModelSamplingFlux, MS.CONST): pass
curves = []
for sh in (3.0, 5.0):
    m = Flow(); m.set_parameters(shift=sh, multiplier=1000); curves.append((f"Sampling.Curve.Shift({sh})", m))
m = Flux(); m.set_parameters(shift=1.15); curves.append(("Sampling.Curve.Mu(1.15)", m))
for name, m in curves:
    for sch in ("simple", "normal", "beta", "karras"):
        for steps in (1, 4, 9, 20):
            sig = S.calculate_sigmas(m, sch, steps).tolist()[:-1]
            print(f'        Case({name}, "{sch}", {steps}, doubleArrayOf({", ".join((lambda t: t if any(c in t for c in ".e") else t + ".0")(f"{v:.7g}") for v in sig)})),')
