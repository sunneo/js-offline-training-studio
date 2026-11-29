"""產生擴散核心的 PyTorch 期望值（tests/core/fixtures/diffusion_expected.json），供 tests/core/diffusion_core_test.js 逐值對拍。
用法：python diffusion_make_expected.py --out <json>。只用 torch 在本機計算，不下載任何東西。"""
import argparse, json, math
import torch
import diffusion_cpu as D

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
T = 100
lin = D.betas_linear(T); cos = D.betas_cosine(T); ab_lin = D.alpha_bars(lin); ab_cos = D.alpha_bars(cos)
x0 = [0.1 * i - 0.4 for i in range(8)]
eps = [0.05 * (i % 5) - 0.1 for i in range(8)]
abar_t = float(ab_lin[40]); abar_p = float(ab_lin[20])
xt = [D.q_sample(x0[i], eps[i], abar_t) for i in range(8)]
eh = [0.9 * e + 0.01 for e in eps]
ddim = [D.ddim_step(xt[i], eh[i], abar_t, abar_p) for i in range(8)]
out = {
  "T": T,
  "betasLinearHead": [float(v) for v in lin[:3]], "betasLinearTail": [float(v) for v in lin[-3:]], "betasLinearSum": float(lin.sum()),
  "betasCosineHead": [float(v) for v in cos[:3]], "betasCosineSum": float(cos.sum()),
  "abarLinear40": abar_t, "abarLinear20": abar_p, "abarCosine40": float(ab_cos[40]),
  "x0": x0, "eps": eps, "abarT": abar_t, "xt": xt, "epsHat": eh, "ddimPrev": ddim,
  "mse": float(sum((eh[i] - eps[i]) ** 2 for i in range(8)) / 8),
  "sinusoid_t5_d8": [float(v) for v in D.sinusoidal(5, 8)],
  "ddimSchedule_T100_k5": [int((T - 1) * (1 - i / 5) + 0.5) for i in range(5)],
}
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("wrote", a.out)
