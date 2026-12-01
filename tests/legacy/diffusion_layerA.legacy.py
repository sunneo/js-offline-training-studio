"""A 層：解析解與數學性質測試（不依賴任何參照實作）。

門檻在寫這個檔案時就固定（見下方常數），不得看結果後調整。
用法：python tests/python/diffusion_layerA_test.py [--impl old|實作檔路徑] [--only test_schedule,test_fd,...]
輸出：每項一行 JSON（含 pass、數值、門檻）；最後一行 JSON 摘要（impl 與 all_pass）。
預設被測實作 "old"＝python/diffusion_cpu.py。新實作以 --impl 指定檔案，介面見 load_impl。

對象（舊實作）：dit_forward、dit_loss、alpha_bars、betas_linear、to_params、ddim_sample。
訓練迴圈是本測試自己寫的（torch Adam），只用來讓網路逼近解析最佳解；不使用舊實作的 run()。
模型尺寸：為了跑得快，本層用小網路（H＝W＝4、patch 2、d＝32、F＝64、heads 4、L＝2、T＝100、無文字條件）。
這不是實驗用的大小；B 層才用實驗尺寸。
"""
import json
import math
import os
import random
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

# 實作參數化：D 是「被測實作」模組，由 load_impl 決定。預設 "old"＝python/diffusion_cpu.py（與先前結果相同）。
# 任何新實作要能被測，必須提供以下名稱（簽名與舊實作相同）：
#   betas_linear(T)、alpha_bars(betas)、dims(cfg)、to_params(init, cfg, dtype)、
#   dit_forward(P, xt, t, cfg)（回傳該 cfg.pred 目標：ε 或 x0）、dit_loss(P, xt, eps, t, cfg)、
#   ddim_sample(P, cfg, betas, k, seed)（回傳 N×pd 的最後 x0 估計）。
# 可選：set_schedule(T)（若沒有，測試會設舊實作的 _ABAR_LIN）。
# init 的格式見 make_init；P 必須是 dict，值為張量或 dict（一層），以便梯度檢查逐一取出。
def load_impl(spec):
    import importlib
    import importlib.util
    if spec == "old":
        return importlib.import_module("diffusion_cpu")
    spec_path = os.path.abspath(spec)
    s = importlib.util.spec_from_file_location("layerA_impl_under_test", spec_path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    need = ["betas_linear", "alpha_bars", "dims", "to_params", "dit_forward", "dit_loss", "ddim_sample"]
    missing = [n for n in need if not hasattr(mod, n)]
    if missing:
        raise SystemExit("被測實作缺少必要函式：" + ", ".join(missing))
    return mod


D = None  # 由 main 依 --impl 設定；不在匯入時載入（預設 "old" 的 diffusion_cpu 已移到 legacy/，匯入時載入會失敗）

# ---- 預先寫死的門檻（不得依結果調整）----
THR_SCHED_REL = 1e-9        # T4：ᾱ 與公式的相對誤差上限
THR_FD_REL = 1e-4           # T5：梯度與有限差分的相對誤差上限（float64，h＝1e-6）
THR_FD_ABS = 1e-7           # T5：絕對誤差下限（避免梯度接近 0 時誤判）
THR_POINT_REL = 0.05        # T1：單一資料點，平均相對誤差上限（ε 與 x0 兩種目標）
THR_GAUSS_REL = 0.05        # T2：高斯資料，平均相對誤差上限（ε 目標）
THR_KS_D = 0.043            # T3：KS 統計量上限（兩樣本，n＝m＝2000 時 α≈0.05 的臨界值 1.36·√(2/2000)）
N_SEEDS_T3 = 125            # T3 取樣種子數：每個種子 4×4 的圖有 16 個像素，125×16＝2000，使每側 n＝2000（與門檻的前提一致）。
                            # 舊版 8 種子（n＝128）的結果保留於 PLAN P7「三層證明表」作對照，不再用來判定。
STEPS_T1 = 2000
STEPS_T2 = 2000
STEPS_T3 = 3000
BATCH = 16
LR = 3e-3
T = 100
GRID = [1, 5, 10, 25, 40, 50, 60, 75, 90, 99]   # 評估的時間步（0..T−1）

CFG = {"H": 4, "W": 4, "C": 1, "patch": 2, "d": 32, "F": 64, "heads": 4, "L": 2, "T": T,
       "textCond": False, "pred": "eps"}


def make_init(cfg, seed):
    """隨機初始化（本測試自己的，不呼叫 JS 的 ditInit）。"""
    g = torch.Generator().manual_seed(seed)
    N = (cfg["H"] // cfg["patch"]) * (cfg["W"] // cfg["patch"])
    pd = cfg["patch"] * cfg["patch"] * cfg["C"]
    d, F_ = cfg["d"], cfg["F"]

    def w(*shape, fan):
        return (torch.randn(*shape, generator=g, dtype=torch.float64) / math.sqrt(fan)).flatten().tolist()

    init = {"Wpe": w(pd, d, fan=pd), "pos": (0.02 * torch.randn(N, d, generator=g, dtype=torch.float64)).flatten().tolist(),
            "Wt": w(d, d, fan=d), "gf": [1.0] * d, "Wout": w(d, pd, fan=d), "blocks": []}
    for _ in range(cfg["L"]):
        init["blocks"].append({"g1": [1.0] * d, "g2": [1.0] * d,
                               "Wq": w(d, d, fan=d), "Wk": w(d, d, fan=d), "Wv": w(d, d, fan=d), "Wo": w(d, d, fan=d),
                               "Wg": w(d, F_, fan=d), "Wu": w(d, F_, fan=d), "Wd": w(F_, d, fan=F_)})
    return init


def set_schedule(T_):
    """把 ᾱ 設成 T_ 步的線性排程。有 set_schedule 的實作就呼叫它；舊實作則設 _ABAR_LIN（它的 x0 模式會讀這個）。"""
    if hasattr(D, "set_schedule"):
        D.set_schedule(T_)
    else:
        D._ABAR_LIN = D.alpha_bars(D.betas_linear(T_))


# ---------------- T4：排程 ----------------
def test_schedule():
    # 公式來源：Ho 等人（DDPM，arXiv 2006.11239）的線性排程，β_t＝β1＋(βT−β1)(t−1)/(T−1)，t＝1..T，β1＝1e-4，βT＝0.02；
    # ᾱ_t＝∏_{i≤t}(1−β_i)。注意：本測試使用的公式與論文索引相同，但論文原文本次未重讀，來源標註為既有知識。
    T_ = 1000
    b = [1e-4 + (0.02 - 1e-4) * (t - 1) / (T_ - 1) for t in range(1, T_ + 1)]
    ab, acc = [], 1.0
    for x in b:
        acc *= (1 - x)
        ab.append(acc)
    impl = D.alpha_bars(D.betas_linear(T_)).tolist()
    worst = max(abs(impl[i] - ab[i]) / ab[i] for i in range(T_))
    ok = worst <= THR_SCHED_REL and abs(D.betas_linear(T_)[0].item() - 1e-4) < 1e-15 and abs(D.betas_linear(T_)[-1].item() - 0.02) < 1e-15
    return {"id": "T4_schedule", "pass": ok, "max_rel_err": worst, "threshold": THR_SCHED_REL}


# ---------------- T5：有限差分檢查梯度 ----------------
def test_fd():
    torch.manual_seed(0)
    random.seed(0)
    cfg = dict(CFG, pred="eps")
    init = make_init(cfg, seed=11)
    P = D.to_params(init, cfg, torch.float64)
    N, pd = D.dims(cfg)
    xt = torch.randn(N, pd, dtype=torch.float64)
    eps = torch.randn(N, pd, dtype=torch.float64)
    t = 37
    set_schedule(T)
    leaves = []  # (名稱, 張量)
    for k, v in P.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                leaves.append(("%s.%s" % (k, k2), v2))
        else:
            leaves.append((k, v))
    for _, v in leaves:
        v.requires_grad_(True)
    loss = D.dit_loss(P, xt, eps, t, cfg)
    grads = torch.autograd.grad(loss, [v for _, v in leaves])
    worst_rel, worst_name, fails = 0.0, None, []
    h = 1e-6
    for (name, v), gA in zip(leaves, grads):
        flat = v.detach().reshape(-1)
        idx = random.sample(range(flat.numel()), min(5, flat.numel()))
        for i in idx:
            with torch.no_grad():
                orig = flat[i].item()
                flat[i] = orig + h
                lp = D.dit_loss(P, xt, eps, t, cfg).item()
                flat[i] = orig - h
                lm = D.dit_loss(P, xt, eps, t, cfg).item()
                flat[i] = orig
            fd = (lp - lm) / (2 * h)
            ga = gA.reshape(-1)[i].item()
            err = abs(fd - ga)
            if err > THR_FD_ABS + THR_FD_REL * abs(ga):
                fails.append({"param": name, "idx": i, "autograd": ga, "fd": fd})
            rel = err / max(abs(ga), 1e-12)
            if rel > worst_rel:
                worst_rel, worst_name = rel, name
    return {"id": "T5_finite_difference_eps", "pass": len(fails) == 0, "worst_rel": worst_rel, "worst_param": worst_name,
            "n_fail": len(fails), "fails_head": fails[:3], "threshold_rel": THR_FD_REL, "threshold_abs": THR_FD_ABS}


# ---------------- 訓練（本測試自己的迴圈）----------------
def train(cfg, sample_x0, steps, seed):
    """sample_x0(B) 回傳 B×N×pd 的乾淨資料；每步隨機抽 t，用舊實作的 dit_loss 算損失，torch Adam 更新。"""
    torch.manual_seed(seed)
    init = make_init(cfg, seed=seed + 1)
    P = D.to_params(init, cfg, torch.float32)
    params = []
    for v in P.values():
        if isinstance(v, dict):
            params += list(v.values())
        else:
            params.append(v)
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=LR)
    abar = D.alpha_bars(D.betas_linear(T)).float()
    for s in range(steps):
        x0 = sample_x0(BATCH)
        ts = torch.randint(1, T, (BATCH,))
        eps = torch.randn_like(x0)
        xt = torch.stack([abar[int(t)].sqrt() * x0[i] + (1 - abar[int(t)]).sqrt() * eps[i] for i, t in enumerate(ts)])
        loss = 0.0
        for i, t in enumerate(ts):
            loss = loss + D.dit_loss(P, xt[i], eps[i], int(t), cfg) / BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
    return P


@torch.no_grad()
def eps_pred(P, xt, t, cfg):
    return D.dit_forward(P, xt, t, cfg)


# ---------------- T1：單一資料點 ----------------
def test_single_point():
    torch.manual_seed(1)
    cfg = dict(CFG)
    N, pd = D.dims(cfg)
    c = torch.randn(N, pd) * 0.5
    P = train(dict(cfg, pred="eps"), lambda B: c.unsqueeze(0).repeat(B, 1, 1), STEPS_T1, seed=21)
    abar = D.alpha_bars(D.betas_linear(T)).float()
    rels = {}
    eps_true_rel, x0_rel = [], []
    torch.manual_seed(5)
    for t in GRID:
        eps = torch.randn(N, pd)
        xt = abar[t].sqrt() * c + (1 - abar[t]).sqrt() * eps
        eps_star = (xt - abar[t].sqrt() * c) / (1 - abar[t]).sqrt()   # 單一點的最佳 ε
        eh = eps_pred(P, xt, t, cfg)
        eps_true_rel.append(((eh - eps_star) ** 2).sum().item() / (eps_star ** 2).sum().item())
        x0h = (xt - (1 - abar[t]).sqrt() * eh) / abar[t].sqrt()        # 由 ε 換算的 x0
        x0_rel.append(((x0h - c) ** 2).sum().item() / (c ** 2).sum().item())
    rels["eps_target_mean_rel"] = sum(eps_true_rel) / len(eps_true_rel)
    rels["x0_from_eps_mean_rel"] = sum(x0_rel) / len(x0_rel)
    ok = rels["eps_target_mean_rel"] <= THR_POINT_REL and rels["x0_from_eps_mean_rel"] <= THR_POINT_REL
    # x0 目標：同一網路改成直接預測 x0，最佳解是 c（與 ε 目標的換算應一致）。舊實作的 x0 模式由 cfg.pred＝x0 控制。
    set_schedule(T)
    cfg_x0 = dict(cfg, pred="x0")
    P2 = train(cfg_x0, lambda B: c.unsqueeze(0).repeat(B, 1, 1), STEPS_T1, seed=22)
    x0_direct = []
    for t in GRID:
        eps = torch.randn(N, pd)
        xt = abar[t].sqrt() * c + (1 - abar[t]).sqrt() * eps
        x0h = eps_pred(P2, xt, t, cfg_x0)
        x0_direct.append(((x0h - c) ** 2).sum().item() / (c ** 2).sum().item())
    rels["x0_target_mean_rel"] = sum(x0_direct) / len(x0_direct)
    ok = ok and rels["x0_target_mean_rel"] <= THR_POINT_REL
    return {"id": "T1_single_point", "pass": ok, **rels, "threshold": THR_POINT_REL, "steps": STEPS_T1}


# ---------------- T2：高斯資料 ----------------
def test_gaussian():
    torch.manual_seed(2)
    cfg = dict(CFG, pred="eps")
    N, pd = D.dims(cfg)
    sig = 0.5
    P = train(cfg, lambda B: sig * torch.randn(B, N, pd), STEPS_T2, seed=31)
    abar = D.alpha_bars(D.betas_linear(T)).float()
    rels = []
    torch.manual_seed(6)
    for t in GRID:
        a, s = abar[t].sqrt(), (1 - abar[t]).sqrt()
        eps = torch.randn(N, pd)
        x0 = sig * torch.randn(N, pd)
        xt = a * x0 + s * eps
        V = a * a * sig * sig + s * s          # x_t 的方差
        eps_star = (s / V) * xt                # E[ε|x_t]，高斯情形為線性
        eh = eps_pred(P, xt, t, cfg)
        rels.append(((eh - eps_star) ** 2).sum().item() / (eps_star ** 2).sum().item())
    mean_rel = sum(rels) / len(rels)
    return {"id": "T2_gaussian_linear_eps", "pass": mean_rel <= THR_GAUSS_REL, "mean_rel": mean_rel,
            "threshold": THR_GAUSS_REL, "steps": STEPS_T2}


# ---------------- T3：混合分布取樣（KS）----------------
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


def test_mixture_ks():
    torch.manual_seed(3)
    cfg = dict(CFG, pred="eps")
    N, pd = D.dims(cfg)
    mu = 0.3
    sd = 0.05

    def draw(B):
        sgn = (torch.rand(B, N, pd) < 0.5).float() * 2 - 1
        return sgn * mu + sd * torch.randn(B, N, pd)

    P = train(cfg, draw, STEPS_T3, seed=41)
    # 取樣：DDIM η＝0、20 步，從標準常態開始；舊實作 ddim_sample 回傳最後的 x0 估計（N×pd）。
    betas = D.betas_linear(T)
    samples = []
    for s in range(N_SEEDS_T3):
        x = D.ddim_sample(P, cfg, betas, 20, seed=100 + s)
        samples += x.reshape(-1).tolist()
    true = (torch.where(torch.rand(len(samples)) < 0.5, -mu, mu) + sd * torch.randn(len(samples))).tolist()
    d = ks_stat(samples, true)
    return {"id": "T3_mixture_ks", "pass": d <= THR_KS_D, "ks_D": d, "threshold": THR_KS_D, "n_per_side": len(samples),
            "steps": STEPS_T3, "note": "樣本來自 N_SEEDS_T3 張取樣圖的各像素，同一張圖內的像素彼此不獨立；每側 n＝N_SEEDS_T3×16＝2000，與門檻的前提一致。"}


def main(argv=None):
    global D
    import argparse
    ap = argparse.ArgumentParser(description="A 層解析解測試；--impl old 或實作檔路徑")
    ap.add_argument("--impl", default="old", help="old＝python/diffusion_cpu.py；或另一個實作 .py 的路徑（需提供 load_impl 要求的函式）")
    ap.add_argument("--only", default="", help="逗號分隔的測試名稱（省略＝全部）")
    args = ap.parse_args(argv)
    D = load_impl(args.impl)
    set_schedule(T)
    fns = [test_schedule, test_fd, test_single_point, test_gaussian, test_mixture_ks]
    if args.only:
        want = set(args.only.split(","))
        fns = [f for f in fns if f.__name__ in want]
    results = []
    for fn in fns:
        try:
            r = fn()
        except Exception as e:  # 失敗也要照實記錄
            r = {"id": fn.__name__, "pass": False, "error": repr(e)}
        results.append(r)
        print(json.dumps(r, ensure_ascii=False, default=str), flush=True)
    allok = all(r["pass"] for r in results)
    print(json.dumps({"impl": args.impl, "all_pass": allok, "n": len(results)}, ensure_ascii=False), flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
