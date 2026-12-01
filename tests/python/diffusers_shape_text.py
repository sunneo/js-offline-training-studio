"""形狀影像的文字條件 diffusers 基準（交叉注意力）：PixArtTransformer2DModel＋DDPM 訓練＋DDIM 取樣。

與 diffusers_shape_train.py（類別條件）的差別：條件不是 42 個類別標籤，而是三個詞元 [顏色, 形狀, 位置]，
經過一張小型可學習的詞元表（13 個詞：6 色、3 形、3 位、1 個空詞），送進模型的交叉注意力。
這樣沒見過的組合（留出組）才有辦法取樣：提示的三個詞都在訓練中出現過，組合沒有。

詞元表是自己學的封閉詞表（不是預先訓練的文字編碼器）。這是有意的：不引入外部權重，也不需要網路下載。
它是「小型文字編碼」的最簡版，結果要註明。PixArt 轉換器與交叉注意力是 diffusers 原樣（Apache-2.0）。

資料：訓練 42 組（drawShapePairs）；留出 tune 6 組（調參用，只量，不訓練）；留出 final 6 組不碰（本腳本完全不讀）。
判定：diffusers_shape_judge.js（judgeShapeImage）。
用法（在 tw_stock_db\\ai-temp\\diffusers-env 的 Python 跑）：
  python diffusers_shape_text.py --run-dir <目錄> --seed 1 --pred epsilon --beta linear --steps 25000
  python diffusers_shape_text.py --run-dir <目錄> --sample-only --sample-variants raw:0,ema:3
續訓：run-dir 內有 ckpt.pt 就接續（設定不符拒絕）。
"""
import argparse
import json
import math
import os
import platform
import subprocess
import time

import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.models import PixArtTransformer2DModel

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 16
CH = 3
L_TOK = 3                 # 每個提示三個詞元：顏色、形狀、位置
EMB_DIM = 64              # 詞元嵌入維度＝caption_channels＝cross_attention_dim
COLORS = ["紅色", "藍色", "綠色", "黃色", "紫色", "橘色"]
KINDS = ["圓形", "方形", "三角形"]
POS = ["左邊", "中間", "右邊"]
VOCAB = {w: i for i, w in enumerate(COLORS + KINDS + POS)}   # 0..11
NULL_TOK = 12                                                # 空詞（引導的空條件，也是訓練時丟棄的條件）
VOCAB_SIZE = 13


def tok_of(color, kind, pos):
    return [VOCAB[color], VOCAB[kind], VOCAB[pos]]


def build_model(seed):
    torch.manual_seed(seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=4, attention_head_dim=16, in_channels=CH, out_channels=CH,
        num_layers=4, dropout=0.0, cross_attention_dim=EMB_DIM, caption_channels=EMB_DIM,
        attention_bias=True, sample_size=SIZE, patch_size=2, activation_fn="gelu-approximate",
        norm_type="ada_norm_single", norm_elementwise_affine=False, norm_eps=1e-6,
        use_additional_conditions=False,
    )
    emb = torch.nn.Embedding(VOCAB_SIZE, EMB_DIM)
    torch.nn.init.normal_(emb.weight, std=0.1)
    return m, emb


def cond(emb, toks):
    """toks：(B, 3) 詞元 id → (B, 3, EMB_DIM) 條件序列。"""
    return emb(toks)


def load_shapes(path):
    with open(path, encoding="utf-8") as f:
        S = json.load(f)
    def stack(lst):
        x = torch.tensor([c["image"] for c in lst], dtype=torch.float32)
        return x.reshape(-1, SIZE, SIZE, CH).permute(0, 3, 1, 2).contiguous()
    tr_x = stack(S["train"])
    tr_t = torch.tensor([tok_of(c["color"], c["kind"], c["pos"]) for c in S["train"]])
    return S, tr_x, tr_t


def to_eps(out, x_t, ab, pred):
    if pred == "epsilon":
        return out
    if pred == "sample":
        return (x_t - math.sqrt(ab) * out) / math.sqrt(1 - ab)
    if pred == "v_prediction":
        return math.sqrt(ab) * out + math.sqrt(1 - ab) * x_t
    raise ValueError(pred)


def train_target(x0, noise, ab_t, pred):
    if pred == "epsilon":
        return noise
    if pred == "sample":
        return x0
    if pred == "v_prediction":
        return ab_t.sqrt().view(-1, 1, 1, 1) * noise - (1 - ab_t).sqrt().view(-1, 1, 1, 1) * x0
    raise ValueError(pred)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cfg_dict(a):
    return {"seed": a.seed, "pred": a.pred, "beta": a.beta, "lr": a.lr, "batch": a.batch, "steps": a.steps,
            "T": a.T, "cond_drop": a.cond_drop, "ema": a.ema, "cond": "text tokens (closed vocab 13) + PixArt cross-attn",
            "model": "PixArt p2 h4 hd16 L4 cross64"}


def machine_info():
    return {"os": platform.platform(), "cpu": platform.processor(), "logical_cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "gpu": "none (CPU only)"}


def train(a, tr_x, tr_t):
    run = a.run_dir
    os.makedirs(run, exist_ok=True)
    ck_path = os.path.join(run, "ckpt.pt")
    model, emb = build_model(a.seed)
    ema_m, ema_e = build_model(a.seed)
    ema_m.load_state_dict(model.state_dict()); ema_e.load_state_dict(emb.state_dict())
    params = list(model.parameters()) + list(emb.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    step, elapsed_prev = 0, 0.0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["cfg"] != cfg_dict(a):
            raise SystemExit("設定與檢查點不符，拒絕續訓：" + json.dumps(ck["cfg"], ensure_ascii=False))
        model.load_state_dict(ck["model"]); emb.load_state_dict(ck["emb"])
        ema_m.load_state_dict(ck["ema"]); ema_e.load_state_dict(ck["ema_emb"]); opt.load_state_dict(ck["opt"])
        step, elapsed_prev = ck["step"], ck.get("elapsed", 0.0)
        print(f"從檢查點續訓：step {step}", flush=True)
    sched = DDPMScheduler(num_train_timesteps=a.T, beta_schedule=a.beta, beta_start=1e-4, beta_end=0.02,
                          prediction_type=a.pred)
    ab_all = sched.alphas_cumprod.to(torch.float32)
    log = open(os.path.join(run, "train_log.jsonl"), "a", encoding="utf-8")
    t0 = time.time()
    model.train()
    while step < a.steps:
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        idx = torch.randint(0, tr_x.shape[0], (a.batch,), generator=g)
        t = torch.randint(0, a.T, (a.batch,), generator=g)
        noise = torch.randn((a.batch, CH, SIZE, SIZE), generator=g)
        drop = torch.rand(a.batch, generator=g) < a.cond_drop
        toks = tr_t[idx].clone()
        toks[drop] = NULL_TOK
        x0 = tr_x[idx]
        x_t = sched.add_noise(x0, noise, t)
        tgt = train_target(x0, noise, ab_all[t], a.pred)
        out = model(hidden_states=x_t, encoder_hidden_states=cond(emb, toks), timestep=t).sample
        loss = torch.nn.functional.mse_loss(out, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(list(ema_m.parameters()) + list(ema_e.parameters()), params):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
        step += 1
        if step % 100 == 0 or step == a.steps:
            rec = {"step": step, "loss": round(loss.item(), 6), "elapsed_s": round(elapsed_prev + time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            atomic_save({"model": model.state_dict(), "emb": emb.state_dict(), "ema": ema_m.state_dict(),
                         "ema_emb": ema_e.state_dict(), "opt": opt.state_dict(), "step": step,
                         "cfg": cfg_dict(a), "elapsed": elapsed_prev + time.time() - t0}, ck_path)
    log.close()
    elapsed = elapsed_prev + time.time() - t0
    torch.save({"model": model.state_dict(), "emb": emb.state_dict()}, os.path.join(run, "raw.pt"))
    torch.save({"model": ema_m.state_dict(), "emb": ema_e.state_dict()}, os.path.join(run, "ema.pt"))
    info = {"steps": step, "train_wall_s_total_including_resumed": round(elapsed, 1),
            "machine": machine_info(), "cfg": cfg_dict(a), "torch": torch.__version__}
    with open(os.path.join(run, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("訓練完成", json.dumps(info, ensure_ascii=False), flush=True)


@torch.no_grad()
def sample_set(a, weights, prompts, guid, tag, split):
    """prompts：[{color,kind,pos,text,label}]。每個提示 per_prompt 個樣本，初始雜訊由 (種子, 提示序號, 樣本序號) 決定。"""
    model, emb = build_model(a.seed)
    w = torch.load(weights, map_location="cpu")
    model.load_state_dict(w["model"]); emb.load_state_dict(w["emb"]); model.eval(); emb.eval()
    sch = DDIMScheduler(num_train_timesteps=a.T, beta_schedule=a.beta, beta_start=1e-4, beta_end=0.02,
                        prediction_type="epsilon", set_alpha_to_one=False)
    sch.set_timesteps(a.ddim_steps)
    ab_all = sch.alphas_cumprod.to(torch.float32)
    noise_list, toks_list, meta = [], [], []
    base = 0 if split == "train" else 100000
    for pi, p in enumerate(prompts):
        for k in range(a.per_prompt):
            g = torch.Generator().manual_seed(a.seed * 10007 + base + pi * 10 + k)
            noise_list.append(torch.randn((CH, SIZE, SIZE), generator=g))
            toks_list.append(tok_of(p["color"], p["kind"], p["pos"]))
            meta.append(pi)
    x = torch.stack(noise_list)
    toks = torch.tensor(toks_list)
    null = torch.full_like(toks, NULL_TOK)
    for t in sch.timesteps:
        tb = torch.full((x.shape[0],), int(t), dtype=torch.long)
        ab = float(ab_all[int(t)])
        out_c = model(hidden_states=x, encoder_hidden_states=cond(emb, toks), timestep=tb).sample
        eps = to_eps(out_c, x, ab, a.pred)
        if guid > 0:
            out_u = model(hidden_states=x, encoder_hidden_states=cond(emb, null), timestep=tb).sample
            eps_u = to_eps(out_u, x, ab, a.pred)
            eps = eps_u + guid * (eps - eps_u)
        x = sch.step(eps, t, x).prev_sample
    samples = []
    for i in range(x.shape[0]):
        p = prompts[meta[i]]
        samples.append({"label": meta[i], "text": p["text"], "color": p["color"], "kind": p["kind"], "pos": p["pos"],
                        "image": x[i].permute(1, 2, 0).reshape(-1).tolist()})
    path = os.path.join(a.run_dir, f"samples_{split}_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"samples": samples, "size": SIZE, "split": split, "weights": os.path.basename(weights),
                   "guid": guid, "ddim_steps": a.ddim_steps, "pred": a.pred, "beta": a.beta, "seed": a.seed}, f)
    judge_out = os.path.join(a.run_dir, f"judge_{split}_{tag}.json")
    cmd = ["node", os.path.join(HERE, "diffusers_shape_judge.js"), path, judge_out, a.shapes]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    print(f"[{split} {tag}] " + (r.stdout.strip() or r.stderr.strip()), flush=True)
    return judge_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--shapes", default=None, help="diffusers_shape_data.js 輸出的 json")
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
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--sample-variants", default="raw:0,raw:3,ema:0,ema:3", help="權重:引導係數，逗號分隔")
    ap.add_argument("--splits", default="train,tune", help="取樣哪些組：train（42）、tune（6 留出）；final 不在此腳本")
    a = ap.parse_args()
    if a.shapes is None:
        a.shapes = os.path.join(os.path.dirname(a.run_dir), "shapes.json")
    if not os.path.exists(a.shapes):
        raise SystemExit("缺少資料檔 " + a.shapes + "（先跑 node tests/python/diffusers_shape_data.js）")
    S, tr_x, tr_t = load_shapes(a.shapes)
    if not a.sample_only:
        train(a, tr_x, tr_t)
    splits = {"train": S["train"], "tune": S["tune"]}
    for v in a.sample_variants.split(","):
        w, g = v.split(":")
        weights = os.path.join(a.run_dir, ("raw.pt" if w == "raw" else "ema.pt"))
        if not os.path.exists(weights):
            print("缺權重 " + weights + "，跳過", flush=True)
            continue
        for sp in a.splits.split(","):
            if sp not in splits:
                raise SystemExit("未知的組別 " + sp + "（final 不取樣）")
            sample_set(a, weights, splits[sp], float(g), f"{w}_w{g}_ddim{a.ddim_steps}", sp)


if __name__ == "__main__":
    main()
