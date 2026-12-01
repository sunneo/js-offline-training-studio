"""A 層 T2／T3 未通過的單項對照（只改一項；門檻不動）。

重用 tests/legacy/diffusion_layerA.legacy.py 的門檻、資料、評量與 ks_stat；本檔只提供可變的旋鈕：
  steps（T2、T3 各自的訓練步數）、lr、ema（指數移動平均，0 表示不用）、ddim（T3 的取樣步數，可多個）、
  T（排程步數，預設 100；1000 為 diffusers 預設）、net（"L2d32"＝測試原設定；"L4d64"＝較大網路）、
  adapter（"port"＝移植版 PixArt 介面卡；預設）。
每個設定寫一個 JSON 到 --out-dir，欄位含 T2 的 mean_rel、T3 的 KS D（每個 DDIM 步數各一個）、與是否通過（門檻不變）。

用法（ai-temp\\diffusers-env 的 Python，工作目錄為 js-offline-training-studio）：
  python tests/python/diffusion_layerA_ablation.py --name base --out-dir <目錄>
  python tests/python/diffusion_layerA_ablation.py --name steps10k --steps-t2 10000 --steps-t3 10000 --out-dir <目錄>
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
LEGACY = os.path.join(JS, "tests", "legacy", "diffusion_layerA.legacy.py")
ADAPTER = os.path.join(HERE, "diffusers_layerA_adapter_port.py")


def load_legacy(adapter=ADAPTER):
    spec = importlib.util.spec_from_file_location("layerA_legacy", LEGACY)
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    L.D = L.load_impl(adapter)   # 與 main() 相同的載入方式
    return L


def train_knobs(L, cfg, sample_x0, steps, seed, lr, ema):
    """與 L.train 相同的迴圈，加上可選的 EMA；EMA 開啟時，回傳前把 EMA 值寫回 P（評量用）。"""
    torch.manual_seed(seed)
    init = L.make_init(cfg, seed=seed + 1)
    P = L.D.to_params(init, cfg, torch.float32)
    params = []
    for v in P.values():
        if isinstance(v, dict):
            params += list(v.values())
        else:
            params.append(v)
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    abar = L.D.alpha_bars(L.D.betas_linear(L.T)).float()
    shadow = [p.detach().clone() for p in params] if ema > 0 else None
    for _ in range(steps):
        x0 = sample_x0(L.BATCH)
        ts = torch.randint(1, L.T, (L.BATCH,))
        eps = torch.randn_like(x0)
        xt = torch.stack([abar[int(t)].sqrt() * x0[i] + (1 - abar[int(t)]).sqrt() * eps[i] for i, t in enumerate(ts)])
        loss = 0.0
        for i, t in enumerate(ts):
            loss = loss + L.D.dit_loss(P, xt[i], eps[i], int(t), cfg) / L.BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
        if shadow is not None:
            with torch.no_grad():
                for s, p in zip(shadow, params):
                    s.mul_(ema).add_(p.detach(), alpha=1 - ema)
    if shadow is not None:
        with torch.no_grad():
            for s, p in zip(shadow, params):
                p.copy_(s)
    return P


def t2(L, cfg, P, grid):
    """與 L.test_gaussian 相同的評量（同樣的公式與資料），只把 GRID 與 T 換成本次設定。"""
    N, pd = L.D.dims(cfg)
    sig = 0.5
    abar = L.D.alpha_bars(L.D.betas_linear(L.T)).float()
    rels = []
    torch.manual_seed(6)
    for t in grid:
        a, s = abar[t].sqrt(), (1 - abar[t]).sqrt()
        eps = torch.randn(N, pd)
        x0 = sig * torch.randn(N, pd)
        xt = a * x0 + s * eps
        V = a * a * sig * sig + s * s
        eps_star = (s / V) * xt
        eh = L.eps_pred(P, xt, t, cfg)
        rels.append(((eh - eps_star) ** 2).sum().item() / (eps_star ** 2).sum().item())
    return sum(rels) / len(rels)


def t3(L, cfg, P, ddim_steps_list, mode="dep"):
    """與 L.test_mixture_ks 相同的取樣與 KS，只把 DDIM 步數換成本次設定；同樣的參考樣本（iid，n＝2000）。
    mode="dep"：測試的實際取樣（N_SEEDS_T3 張圖，每張 16 個像素，同張圖的像素相依）。
    mode="indep"：獨立版本（2000 張圖，每張只取 1 個隨機像素；樣本彼此獨立，邊際分布相同）。"""
    mu, sd = 0.3, 0.05
    betas = L.D.betas_linear(L.T)
    out = {}
    rng_after_train = torch.get_rng_state()
    for k in ddim_steps_list:
        torch.set_rng_state(rng_after_train)   # 每個步數使用同一組參考樣本
        samples = []
        if mode == "dep":
            for s in range(L.N_SEEDS_T3):
                x = L.D.ddim_sample(P, cfg, betas, k, seed=100 + s)
                samples += x.reshape(-1).tolist()
        else:
            gp = torch.Generator().manual_seed(77)            # 每張圖取哪個像素（與取樣雜訊的種子分開）
            n_img = L.N_SEEDS_T3 * 16                          # 2000 張圖 → 2000 個獨立樣本
            for s in range(n_img):
                x = L.D.ddim_sample(P, cfg, betas, k, seed=100 + s).reshape(-1)
                samples.append(float(x[int(torch.randint(0, x.numel(), (1,), generator=gp))]))
        # 參考樣本沿用訓練後的全域亂數狀態（與 legacy test_mixture_ks 相同；不另外重設種子）
        true = (torch.where(torch.rand(len(samples)) < 0.5, -mu, mu) + sd * torch.randn(len(samples))).tolist()
        out[k] = L.ks_stat(samples, true)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps-t2", type=int, default=2000)
    ap.add_argument("--steps-t3", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--ddim", default="20", help="T3 取樣步數，逗號分隔（例 20,50,100）")
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--net", default="L2d32", choices=["L2d32", "L4d64"])
    ap.add_argument("--only", default="t2,t3", help="t2,t3 或其一")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--adapter", default=ADAPTER, help="介面卡檔（預設移植版；pip 對照用 diffusers_layerA_adapter_pip.py）")
    ap.add_argument("--eta", type=float, default=0.0, help="DDIM η（0＝確定性，1＝隨機）")
    ap.add_argument("--t3-mode", default="dep", choices=["dep", "indep"], help="dep＝測試的相依取樣；indep＝每張圖一個像素的獨立樣本")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    L = load_legacy(a.adapter)
    L.D.ETA = a.eta
    L.T = a.T
    L.LR = a.lr
    L.STEPS_T2, L.STEPS_T3 = a.steps_t2, a.steps_t3
    L.CFG["T"] = a.T
    if a.net == "L4d64":
        L.CFG.update({"L": 4, "d": 64, "heads": 4})
    grid = L.GRID if a.T == 100 else [10, 50, 100, 250, 400, 500, 600, 750, 900, 990]   # T=1000 時等比例取點（門檻不變）
    ddim = [int(x) for x in a.ddim.split(",")]
    res = {"name": a.name, "knobs": {"steps_t2": a.steps_t2, "steps_t3": a.steps_t3, "lr": a.lr, "ema": a.ema,
                                     "ddim": ddim, "T": a.T, "net": a.net, "threads": a.threads,
                                     "adapter": os.path.basename(a.adapter), "eta": a.eta},
           "threshold_t2": L.THR_GAUSS_REL, "threshold_t3": L.THR_KS_D, "t2_grid": grid}
    t_start = time.time()
    if "t2" in a.only:
        cfg2 = dict(L.CFG, pred="eps")
        N, pd = L.D.dims(cfg2)
        sig = 0.5
        torch.manual_seed(2)
        P2 = train_knobs(L, cfg2, lambda B: sig * torch.randn(B, N, pd), a.steps_t2, seed=31, lr=a.lr, ema=a.ema)
        m = t2(L, cfg2, P2, grid)
        res["t2"] = {"mean_rel": m, "pass": m <= L.THR_GAUSS_REL, "seconds": round(time.time() - t_start, 1)}
        print("T2", a.name, res["t2"], flush=True)
    if "t3" in a.only:
        t3_start = time.time()
        cfg3 = dict(L.CFG, pred="eps")
        N, pd = L.D.dims(cfg3)
        mu, sd = 0.3, 0.05

        def draw(B):
            sgn = (torch.rand(B, N, pd) < 0.5).float() * 2 - 1
            return sgn * mu + sd * torch.randn(B, N, pd)

        torch.manual_seed(3)
        P3 = train_knobs(L, cfg3, draw, a.steps_t3, seed=41, lr=a.lr, ema=a.ema)
        ks = t3(L, cfg3, P3, ddim, mode=a.t3_mode)
        d_by = {str(k): v for k, v in ks.items()}
        res["t3"] = {"mode": a.t3_mode, "n_per_side": L.N_SEEDS_T3 * 16, "ks_D_by_ddim": d_by,
                     "pass_by_ddim": {str(k): v <= L.THR_KS_D for k, v in ks.items()},
                     "seconds": round(time.time() - t3_start, 1)}
        print("T3", a.name, res["t3"], flush=True)
    with open(os.path.join(a.out_dir, a.name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
