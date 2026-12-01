# 舊實作，非移植，不作為對外主張，預設不用：本檔是自設計的小 DiT，不是 diffusers 的移植。產品與頁面不引用本檔；
# 產品路徑是 python/diffusion_port_job.py（呼叫 python/vendor/diffusers_port，diffusers 0.35.2 原樣）。保留原因：讀舊檢查點（版本 1）、歷史數字的出處。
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
# 文字條件（2026-11-30）：位元組嵌入平均、無分類器引導混合、文字轉位元組、彩色 patch 還原。嵌入表用公式（JS 端同式），不存大表。
d_c = 8
emb = [((i * 37) % 101) / 100 - 0.5 for i in range(256 * d_c)]
toks = [3, 17, 17, 200]
Pc = {"Emb": torch.tensor(emb, dtype=torch.float64).reshape(256, d_c), "Wc": torch.zeros(d_c, d_c, dtype=torch.float64)}
eu = [0.1 * i - 0.3 for i in range(8)]
ec = [0.05 * (i % 3) + 0.2 for i in range(8)]
cfg_c = {"H": 4, "W": 4, "patch": 2, "C": 3}
xs = [((i * 7) % 13) / 13 - 0.5 for i in range(4 * 12)]
out["condVec"] = [float(v) for v in D.cond_vec(Pc, toks, d_c)]
out["condVecEmpty"] = [float(v) for v in D.cond_vec(Pc, [], d_c)]
out["cfgMix_w3"] = [float(torch.tensor(eu[i], dtype=torch.float64) + 3.0 * (torch.tensor(ec[i], dtype=torch.float64) - torch.tensor(eu[i], dtype=torch.float64))) for i in range(8)]
out["epsU"] = eu; out["epsC"] = ec
out["encodeText_紅色藍"] = list("紅色藍".encode("utf-8"))
out["unpatchifyC_4x4x3"] = D.unpatchify(torch.tensor(xs, dtype=torch.float64).reshape(4, 12), cfg_c)
out["unpatchifyC_in"] = xs
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("wrote", a.out)
