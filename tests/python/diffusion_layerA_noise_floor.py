"""A 層 T3 的雜訊下限：測試的「真實分布」自己抽兩份獨立樣本，算 KS D，重複 20 次取分布。

兩種抽法（真實分布的邊際都是 ±0.3 的兩點混合加 σ＝0.05 的高斯，逐像素）：
  (i)  iid：每個像素獨立（與 legacy test_mixture_ks 的參考樣本相同）。
  (ii) 分組：與測試的取樣方式相同的結構，n＝2000 由 125 張「圖」組成，每張圖 16 個像素；同一張圖內的像素共用一個符號（＋1 或 −1），
       所以彼此不獨立，但每個像素的邊際仍是同一個混合分布。這是對「同一批圖的 patch 像素」的近似。
每種抽法：兩份獨立樣本（各 n＝2000）算 KS D，重複 20 次。回報 D 的平均、最小、最大，與 D＞0.043 的比例。
用法：python tests/python/diffusion_layerA_noise_floor.py --out <json>
"""
import argparse
import json
import sys

import torch

MU, SD = 0.3, 0.05
N = 2000
GROUP = 16


def ks_stat(a, b):
    a, b = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        x = min(a[i], b[j])
        while i < na and a[i] <= x:
            i += 1
        while j < nb and b[j] <= x:
            j += 1
        d = max(d, abs(i / na - j / nb))
    return d


def draw_iid(g):
    sgn = (torch.rand(N, generator=g) < 0.5).float() * 2 - 1
    return (sgn * MU + SD * torch.randn(N, generator=g)).tolist()


def draw_grouped(g):
    n_img = N // GROUP
    sgn_img = (torch.rand(n_img, generator=g) < 0.5).float() * 2 - 1      # 每張圖一個共用符號
    sgn = sgn_img.repeat_interleave(GROUP)
    return (sgn * MU + SD * torch.randn(N, generator=g)).tolist()


def run(draw1, draw2, reps=20):
    ds = []
    for r in range(reps):
        g1 = torch.Generator().manual_seed(1000 + 2 * r)
        g2 = torch.Generator().manual_seed(1001 + 2 * r)
        ds.append(ks_stat(draw1(g1), draw2(g2)))
    return {"reps": reps, "mean": sum(ds) / len(ds), "min": min(ds), "max": max(ds),
            "frac_above_0.043": sum(d > 0.043 for d in ds) / len(ds), "all": ds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"n_per_side": N, "threshold": 0.043,
           "iid_vs_iid": run(draw_iid, draw_iid),
           "grouped_vs_grouped": run(draw_grouped, draw_grouped),
           "grouped_vs_iid": run(draw_grouped, draw_iid)}   # 與測試的實際配置相同：取樣為分組，參考為 iid
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k in ["iid_vs_iid", "grouped_vs_grouped", "grouped_vs_iid"]:
        r = res[k]
        print(f"{k}: D 平均 {r['mean']:.4f}（最小 {r['min']:.4f}，最大 {r['max']:.4f}）；D＞0.043 的比例 {r['frac_above_0.043']:.2f}")


if __name__ == "__main__":
    main()


# ---------------- T2 的雜訊下限（與 T3 不同：T2 量的是預測器與解析最佳 ε* 的相對誤差，不是樣本分布）----------------
def t2_floor(reps=200, sig=0.5, N=4, PD=4, T=100):
    """完美預測器（直接回傳解析最佳 ε*）的 T2 統計量，於 200 組不同的評估抽樣上。
    T2 的統計量＝Σ(ε̂−ε*)² ／ Σ(ε*)²（10 個時間步的平均），ε* 由 x_t 與 t 解析給出。"""
    ab = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), dim=0).float()
    grid = [1, 5, 10, 25, 40, 50, 60, 75, 90, 99]
    vals = []
    for r in range(reps):
        g = torch.Generator().manual_seed(6 + r)
        rels = []
        for t in grid:
            a, s = ab[t].sqrt(), (1 - ab[t]).sqrt()
            eps = torch.randn(N, PD, generator=g)
            x0 = sig * torch.randn(N, PD, generator=g)
            xt = a * x0 + s * eps
            V = a * a * sig * sig + s * s
            eps_star = (s / V) * xt
            eh = eps_star                      # 完美預測器
            rels.append(((eh - eps_star) ** 2).sum().item() / (eps_star ** 2).sum().item())
        vals.append(sum(rels) / len(rels))
    vals.sort()
    p50 = vals[len(vals) // 2]
    p95 = vals[int(0.95 * (len(vals) - 1))]
    return {"reps": reps, "p50": p50, "p95": p95, "max": vals[-1], "threshold": 0.05}


if __name__ == "__main__" and "--t2" in sys.argv:
    r = t2_floor()
    print(f"T2 floor p50/p95 = {r['p50']:.6f} / {r['p95']:.6f}（完美預測器，200 組抽樣；門檻 0.05）")
