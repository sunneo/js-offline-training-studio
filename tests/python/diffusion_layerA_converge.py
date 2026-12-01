"""A 層收斂掃描（批次版）：T2（高斯）或 T3（混合分布）同一組設定，在多個步數點評量，原始權重與 EMA 各一次。

與 tests/legacy/diffusion_layerA.legacy.py 的差異（數學相同，實作改為批次以便長跑）：
  · 訓練：每步一次批次前向（B＝16），不是逐個樣本算損失。損失＝批次 MSE，與 legacy 的「各樣本損失的平均」相同。
  · 取樣：2000 張圖一起做 DDIM（η＝0，50 步）。獨立版本＝每張圖取 1 個隨機像素；分組版本＝前 125 張圖的全部 16 個像素。
  · 門檻不動：T2 ≤ 0.05（平均相對誤差）、T3 ≤ 0.043（兩樣本 n＝2000 的 KS D）。
  · 參考樣本（T3）：固定種子 3 抽 2000 個 iid 混合分布值。（legacy 的參考來自訓練後的全域亂數狀態；本檔改為固定種子，以便每個步數點用同一組參考。）
  · 學習率排程：constant 或 cosine（含 warmup），cosine 來自 pip 版 diffusers 的 get_scheduler（測試用；optimization.py 未列入 vendor 清單）。
  · EMA：衰減 0.999（固定，與 ablation 相同），每步更新；評量時兩種權重各一次。

每個點存檢查點（模型、EMA、優化器、步數）到 --out\\<run>\\step<k>.pt，可用於續訓（續訓迴圈本檔未實作，僅存狀態）。

用法（ai-temp\\diffusers-env 的 Python，工作目錄 js-offline-training-studio）：
  python tests/python/diffusion_layerA_converge.py --target T3 --sched cosine --warmup 1000 --total 100000 \
      --snapshots 5000,10000,25000,50000,100000 --d 32 --heads 4 --L 2 --lr 3e-3 --out <目錄> --name <名稱>
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python", "vendor"))

# --impl port（預設）：vendor 移植版；--impl pip：pip 安裝的 diffusers 0.35.2（對照用，數學與介面相同）。
IMPL = sys.argv[sys.argv.index("--impl") + 1] if "--impl" in sys.argv else "port"
if IMPL == "pip":
    from diffusers.models import PixArtTransformer2DModel  # noqa: E402  (pip diffusers 0.35.2)
    from diffusers import DDIMScheduler  # noqa: E402  (pip diffusers 0.35.2)
else:
    from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel  # noqa: E402
    from diffusers_port.scheduling_ddim import DDIMScheduler  # noqa: E402
from diffusers.optimization import get_scheduler  # noqa: E402  (pip 0.35.2；測試用)

EMB = 64
T = 100
B = 16
C, H, W, P = 1, 4, 4, 2
N = (H // P) * (W // P)          # 4 個 token
PD = P * P * C                   # 4 個值每個 token
GRID = [1, 5, 10, 25, 40, 50, 60, 75, 90, 99]
SIG = 0.5
MU, SD = 0.3, 0.05
N_IMG = 2000
DDIM_STEPS = 50
THR = {"T2": 0.05, "T3": 0.043}
EMA_DECAY = 0.999


def betas():
    return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)


def abar():
    return torch.cumprod(1 - betas(), dim=0)


def build(d, heads, L, seed):
    torch.manual_seed(seed)   # 初始化由種子決定（不可在這裡重設成固定值，否則所有種子共用同一個亂數流）
    return PixArtTransformer2DModel(
        num_attention_heads=heads, attention_head_dim=d // heads, in_channels=C, out_channels=C,
        num_layers=L, dropout=0.0, cross_attention_dim=d, caption_channels=EMB, attention_bias=True,
        sample_size=H, patch_size=P, activation_fn="gelu-approximate", norm_type="ada_norm_single",
        norm_elementwise_affine=False, norm_eps=1e-6, use_additional_conditions=False,
    )


def tok2img(x):
    b = x.shape[0]
    gh, gw = H // P, W // P
    return x.reshape(b, gh, gw, P, P, C).permute(0, 5, 1, 3, 2, 4).reshape(b, C, H, W)


def img2tok(im):
    b = im.shape[0]
    gh, gw = H // P, W // P
    return im.reshape(b, C, gh, P, gw, P).permute(0, 2, 4, 3, 5, 1).reshape(b, N, PD)


def eps_fn(m, x_tok, t):
    """x_tok：(B,N,PD)；t：(B,) 的 long。回傳 (B,N,PD) 的 ε。"""
    img = tok2img(x_tok)
    enc = torch.zeros(img.shape[0], 1, EMB)
    out = m(hidden_states=img, encoder_hidden_states=enc, timestep=t).sample
    return img2tok(out)


def draw_gauss(b):
    return SIG * torch.randn(b, N, PD)


def draw_mix(b):
    sgn = (torch.rand(b, N, PD) < 0.5).float() * 2 - 1
    return sgn * MU + SD * torch.randn(b, N, PD)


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


@torch.no_grad()
def eval_T2(m):
    ab = abar().float()
    rels = []
    g = torch.Generator().manual_seed(6)   # 評量用獨立的亂數產生器（不動全域亂數，訓練的亂數流不被打斷）
    for t in GRID:
        a, s = ab[t].sqrt(), (1 - ab[t]).sqrt()
        eps = torch.randn(N, PD, generator=g)
        x0 = SIG * torch.randn(N, PD, generator=g)
        xt = a * x0 + s * eps
        V = a * a * SIG * SIG + s * s
        eps_star = (s / V) * xt
        eh = eps_fn(m, xt.unsqueeze(0), torch.tensor([t], dtype=torch.long))[0]
        rels.append(((eh - eps_star) ** 2).sum().item() / (eps_star ** 2).sum().item())
    return sum(rels) / len(rels)


@torch.no_grad()
def eval_T3(m):
    """取樣 2000 張圖（DDIM 50，η＝0），分組與獨立兩種抽樣，對同一組參考（固定種子 3）算 KS D。"""
    bt = betas().numpy()
    sched = DDIMScheduler(num_train_timesteps=T, trained_betas=bt, prediction_type="epsilon", clip_sample=False)
    sched.set_timesteps(DDIM_STEPS)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(N_IMG, N, PD, generator=g)
    for t in sched.timesteps:
        tb = torch.full((N_IMG,), int(t), dtype=torch.long)
        eh = eps_fn(m, x, tb)
        x = sched.step(eh, t, x, eta=0.0).prev_sample
    flat = x.reshape(N_IMG, N * PD)
    grouped = flat[: N_IMG // (N * PD)].reshape(-1)             # 前 125 張圖的全部 16 個值＝2000
    gp = torch.Generator().manual_seed(77)
    idx = torch.randint(0, N * PD, (N_IMG,), generator=gp)
    indep = flat[torch.arange(N_IMG), idx]                       # 2000 張圖各取 1 個隨機像素
    rg = torch.Generator().manual_seed(3)
    sgn = (torch.rand(N_IMG, generator=rg) < 0.5).float() * 2 - 1
    ref = (sgn * MU + SD * torch.randn(N_IMG, generator=rg)).tolist()
    return {"grouped": ks_stat(grouped.tolist(), ref), "indep": ks_stat(indep.tolist(), ref)}


def with_weights(m, params, values, fn):
    """暫時把參數換成 values，執行 fn，再還原。"""
    backup = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, v in zip(params, values):
            p.copy_(v)
    try:
        return fn(m)
    finally:
        with torch.no_grad():
            for p, b in zip(params, backup):
                p.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["T2", "T3"])
    ap.add_argument("--sched", default="const", choices=["const", "cosine", "constwarm"])
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=None, help="訓練種子（預設：T2＝31，T3＝41，與 legacy 相同）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--impl", default="port", choices=["port", "pip"], help="port＝vendor 移植版（預設）；pip＝pip 版 diffusers 對照")
    ap.add_argument("--stop-at-last", action="store_true", help="到最後一個快照就停止（排程仍以 --total 計算，與長跑相同）")
    ap.add_argument("--batch", type=int, default=B, help="訓練批次大小（預設 16）")
    ap.add_argument("--clip", type=float, default=0.0, help="梯度裁剪的最大範數（0＝不裁剪）")
    ap.add_argument("--ema2", type=float, default=0.9999, help="第二組 EMA 的衰減（另外記錄，與 0.999 並列）")
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW 權重衰減（0＝與原本的 Adam 完全相同）")
    ap.add_argument("--eps", type=float, default=1e-8, help="Adam／AdamW 的 eps（預設 1e-8 與 torch 相同）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run_dir = os.path.join(a.out, a.name)
    os.makedirs(run_dir, exist_ok=True)
    snaps = sorted(int(x) for x in a.snapshots.split(","))
    assert snaps[-1] <= a.total, "snapshots 不能超過 total"
    seed = a.seed if a.seed is not None else (31 if a.target == "T2" else 41)
    draw = draw_gauss if a.target == "T2" else draw_mix
    evaluate = eval_T2 if a.target == "T2" else eval_T3

    m = build(a.d, a.heads, a.L, seed)
    torch.manual_seed(seed * 7919 + 1)   # 訓練的亂數流（資料抽樣、時間步、雜訊）由種子決定
    m.train()
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=a.eps, weight_decay=a.wd)
    sched = None
    if a.sched == "cosine":
        sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=a.warmup, num_training_steps=a.total)
    elif a.sched == "constwarm":
        sched = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=a.warmup, num_training_steps=a.total)
    ema = [p.detach().clone() for p in params]
    ema2 = [p.detach().clone() for p in params]
    bsz = a.batch
    ab = abar()
    results = []
    t0 = time.time()
    log = open(os.path.join(run_dir, "train_log.jsonl"), "a", encoding="utf-8")
    for step in range(1, a.total + 1):
        x0 = draw(bsz)
        t = torch.randint(1, T, (bsz,))
        eps = torch.randn_like(x0)
        a_bar = ab[t].float().view(bsz, 1, 1)
        s_bar = (1 - ab[t]).float().view(bsz, 1, 1)
        xt = a_bar.sqrt() * x0 + s_bar.sqrt() * eps
        out = eps_fn(m, xt, t)
        loss = ((out - eps) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step()
        if sched is not None:
            sched.step()
        with torch.no_grad():
            for e, e2, p in zip(ema, ema2, params):
                e.mul_(EMA_DECAY).add_(p.detach(), alpha=1 - EMA_DECAY)
                e2.mul_(a.ema2).add_(p.detach(), alpha=1 - a.ema2)
        if step % 1000 == 0:
            log.write(json.dumps({"step": step, "loss": round(float(loss.item()), 6),
                                  "lr": float(opt.param_groups[0]["lr"]), "sec": round(time.time() - t0, 1)}) + "\n")
            log.flush()
        if step in snaps:
            m.eval()
            with torch.no_grad():
                raw_metric = evaluate(m)
                ema_metric = with_weights(m, params, ema, evaluate)
                ema2_metric = with_weights(m, params, ema2, evaluate)
            m.train()
            torch.save({"step": step, "model": m.state_dict(), "ema": ema, "ema2": ema2, "opt": opt.state_dict(),
                        "sched": sched.state_dict() if sched is not None else None,
                        "cfg": vars(a)}, os.path.join(run_dir, f"step{step:08d}.pt"))
            results.append({"step": step, "raw": raw_metric, "ema": ema_metric, "ema2": ema2_metric,
                            "sec": round(time.time() - t0, 1)})
            with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
                json.dump({"name": a.name, "cfg": vars(a), "target": a.target, "threshold": THR[a.target],
                           "points": results}, f, ensure_ascii=False, indent=1)
            print(f"[{a.name}] step {step}: {json.dumps({'raw': raw_metric, 'ema': ema_metric, 'ema2': ema2_metric})}", flush=True)
            if a.stop_at_last and step == snaps[-1]:
                break
    log.close()


if __name__ == "__main__":
    main()
