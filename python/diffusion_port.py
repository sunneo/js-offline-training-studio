# 狀態（2026-12-01）：訓練迴圈（移植版）；正式長跑中。續訓的逐位測試首次未通過（已修 EMA 計數），重跑結果未完成前不得宣稱續訓可用。產品路徑用的是 diffusion_ckpt_v2.py（見 ea6cf0f），本檔用 v1 容器，只供測試與 final 權重包。
"""擴散訓練（移植版，原樣的 PixArt 交叉注意力與 diffusers 的 DDPM 排程、EMA，只依賴 torch＋vendor/diffusers_port）。

來源與改動：python/vendor/diffusers_port（diffusers 0.35.2 原樣，改動見該目錄 PATCHES.md）。
本檔是訓練迴圈（照 diffusers 官方範例的結構：取批次、加噪、預測目標、MSE、AdamW、EMA 更新），不是自創的方法。
條件：三個詞元（顏色、形狀、位置）經一張 13 詞的條件詞元表送入交叉注意力；空詞元＝無條件（引導用，訓練時以 cond_drop 機率丟棄）。
  注意：詞元表與它的值域是本專案的資料定義，不屬於 diffusers 或 PixArt。

檢查點：沿用 diffusion_ckpt.py 的容器與指紋（fa-ckpt v1，fa-f32 張量，sha256，設定雜湊不符拒絕續訓）。
模型權重、EMA 與 AdamW 狀態都以 state_dict 的名稱存入（EMA 名稱加前綴 ema.）；續訓時從同一步的完整檢查點接著跑。
亂數：每一步用 (seed, step) 獨立的產生器，所以續訓與一次跑完逐位相同。

用法（資料：JSON，{"train":[{color,kind,pos,image}]}，image 為 16×16×3 列優先、值域 -0.5..0.5）：
  python diffusion_port.py --run-dir <目錄> --data <train.jsonl 或 shapes.json> --steps 1000 --seed 1 --pred sample
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
sys.path.insert(0, HERE)

from diffusers_port.ema import EMAModel  # noqa: E402
from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel  # noqa: E402
from diffusers_port.scheduling_ddpm import DDPMScheduler  # noqa: E402

import diffusion_ckpt as DCK  # noqa: E402

SIZE, CH, EMB = 16, 3, 64
VOCAB = 13
NULL_TOK = 12
COLORS = ["紅色", "藍色", "綠色", "黃色", "紫色", "橘色"]
KINDS = ["圓形", "方形", "三角形"]
POS = ["左邊", "中間", "右邊"]
TOKEN = {w: i for i, w in enumerate(COLORS + KINDS + POS)}
MODEL_NAME = "PixArt p2 h4 hd16 L4 cross64"


def build(seed, layers=4):
    torch.manual_seed(seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=4, attention_head_dim=16, in_channels=CH, out_channels=CH, num_layers=layers,
        dropout=0.0, cross_attention_dim=EMB, caption_channels=EMB, attention_bias=True, sample_size=SIZE,
        patch_size=2, activation_fn="gelu-approximate", norm_type="ada_norm_single", norm_elementwise_affine=False,
        norm_eps=1e-6, use_additional_conditions=False)
    emb = torch.nn.Embedding(VOCAB, EMB)
    torch.nn.init.normal_(emb.weight, std=0.1)
    return m, emb


def load_data(path):
    """資料：jsonl（每行一筆 {color,kind,pos,image}）或 JSON（{"train":[…]}）。
    42 組的資料小，整批讀進記憶體；換成更大的資料時改用 diffusion_cpu.py 的 JsonlPages 式分頁。"""
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            items = [json.loads(ln) for ln in f if ln.strip()]
    else:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)["train"]
    x = torch.tensor([c["image"] for c in items], dtype=torch.float32).reshape(-1, SIZE, SIZE, CH)
    x = x.permute(0, 3, 1, 2).contiguous()
    toks = torch.tensor([[TOKEN[c["color"]], TOKEN[c["kind"]], TOKEN[c["pos"]]] for c in items])
    raw = json.dumps(items, sort_keys=True).encode("utf-8")
    return x, toks, hashlib.sha256(raw).hexdigest(), len(items)


def fingerprint(a, n_items):
    job = {"T": a.T, "sched": a.beta, "pred": a.pred, "lr": a.lr, "opt": "adamw", "batch": a.batch,
           "dtype": "float32", "src": {"H": SIZE, "W": SIZE, "C": CH, "patch": 2, "T": a.T, "textCond": True,
                                       "drop": a.cond_drop, "schedule": a.beta}}
    cfg = {"seed": a.seed, "pred": a.pred, "beta": a.beta, "ema": a.ema, "model": MODEL_NAME,
           "vocab": VOCAB, "n_items": n_items}
    return DCK.fingerprint(job, cfg)


def named_params(model, emb):
    out = [("model." + n, p) for n, p in model.named_parameters()]
    out.append(("emb.weight", emb.weight))
    return out


def target_of(x0, noise, ab, pred):
    if pred == "epsilon":
        return noise
    if pred == "sample":
        return x0
    if pred == "v_prediction":
        return ab.sqrt().view(-1, 1, 1, 1) * noise - (1 - ab).sqrt().view(-1, 1, 1, 1) * x0
    raise ValueError(pred)


def train(a, log=print):
    os.makedirs(a.run_dir, exist_ok=True)
    x_all, toks_all, data_sha, n = load_data(a.data)
    fp_hash, fp_fields = fingerprint(a, n)
    model, emb = build(a.seed)
    named = named_params(model, emb)
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=a.lr)
    ema = EMAModel(params, decay=a.ema)
    step = 0
    root = a.run_dir
    latest = DCK.latest_complete(root)
    if latest is not None and os.path.basename(latest).startswith("step") and int(os.path.basename(latest)[4:]) <= a.steps:
        ck, P, M, V = DCK.load_ckpt(latest, fp_hash, fp_fields)
        step = int(ck["step"])
        with torch.no_grad():
            for name, p in named:
                p.copy_(P[name].reshape(p.shape))
            for name, p in named:
                st = opt.state.setdefault(p, {})
                st["step"] = torch.tensor(float(step))
                st["exp_avg"] = M[name].reshape(p.shape).clone()
                st["exp_avg_sq"] = V[name].reshape(p.shape).clone()
            ema.shadow_params = [P["ema." + name].reshape(p.shape).clone() for name, p in named]
            # diffusers 的 EMA 衰減依 optimization_step 而定（(1+n)/(10+n) 與 decay 取小），續訓必須還原這個計數
            ema.optimization_step = step
        log(json.dumps({"event": "resume", "step": step, "from": os.path.basename(latest)}))
    sched = DDPMScheduler(num_train_timesteps=a.T, beta_schedule=a.beta, beta_start=1e-4, beta_end=0.02,
                          prediction_type=a.pred)
    ab_all = sched.alphas_cumprod.to(torch.float32)
    model.train()
    t0 = time.time()
    while step < a.steps:
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        idx = torch.randint(0, x_all.shape[0], (a.batch,), generator=g)
        t = torch.randint(0, a.T, (a.batch,), generator=g)
        noise = torch.randn((a.batch, CH, SIZE, SIZE), generator=g)
        drop = torch.rand(a.batch, generator=g) < a.cond_drop
        tk = toks_all[idx].clone()
        tk[drop] = NULL_TOK
        x0 = x_all[idx]
        xt = sched.add_noise(x0, noise, t)
        tgt = target_of(x0, noise, ab_all[t], a.pred)
        out = model(hidden_states=xt, encoder_hidden_states=emb(tk), timestep=t).sample
        loss = torch.nn.functional.mse_loss(out, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.step(params)
        step += 1
        if step % 100 == 0 or step == a.steps:
            log(json.dumps({"event": "step", "step": step, "loss": round(float(loss.item()), 6)}))
        if step % a.ckpt_every == 0 or step == a.steps:
            save(a, root, step, named, opt, ema, n, data_sha, fp_hash, fp_fields)
    return model, emb, ema


def prune(root, keep=2):
    """只留最近 keep 份 step 檢查點（續訓只需要最近的；舊的刪掉以省空間）。"""
    steps = sorted(int(x[4:]) for x in os.listdir(root) if x.startswith("step") and x[4:].isdigit()
                   and DCK.is_complete(os.path.join(root, x)))
    import shutil
    for st in steps[:-keep]:
        shutil.rmtree(os.path.join(root, f"step{st:08d}"), ignore_errors=True)


def save(a, root, step, named, opt, ema, n, data_sha, fp_hash, fp_fields):
    L = {}
    opt_state = {}
    for name, p in named:
        L[name] = p.detach()
        st = opt.state.get(p, {})
        if "exp_avg" in st:
            opt_state[name] = (st["exp_avg"], st["exp_avg_sq"])
    for (name, _), sp in zip(named, ema.shadow_params):
        L["ema." + name] = sp.detach()
    cursor = {"k": int(step), "lines": int(n), "rs": 0, "prefix_sha": data_sha}
    DCK.save_ckpt(root, f"step{step:08d}", L, opt_state, step, cursor, fp_hash, fp_fields,
                  opt_kind="adamw", lr=a.lr, produced_by_script="diffusion_port.py", produced_by_backend="cpu-py-vendored")
    prune(root, keep=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pred", default="epsilon", choices=["epsilon", "sample", "v_prediction"])
    ap.add_argument("--beta", default="linear", choices=["linear", "squaredcos_cap_v2"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--cond-drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    a = ap.parse_args()
    train(a, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
