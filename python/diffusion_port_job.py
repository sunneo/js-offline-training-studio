"""擴散訓練的產品後端（cpu-py）：呼叫 python/vendor/diffusers_port（diffusers 0.35.2 原樣）的 PixArtTransformer2DModel、DDPMScheduler、DDIMScheduler、EMAModel。
訓練迴圈照 diffusers 官方訓練範例：取批次、加噪、預測目標、MSE、AdamW、梯度裁剪、EMA。不是自創的方法。
工作檔的 diffusion 區塊（由 host/studio_server_core.js 產生，與 core/diffusion_port_core.js 同一組欄位）：
  cfg{H,W,C,patch,d,heads,L,T}、lr、batch、pred、drop、steps、seed、emaDecay、clip、wd、schedule、dtype、
  src{dataJsonl, steps?}（每行 {img: H×W×C 扁平, cap}）、fingerprint、fingerprint_fields（JS 端算好）、ckpt_dir、resume{dir,more}、ckpt_at、
  sample{k,n,seed,guidance,prompts}、emit_weights
輸出（每行一個 JSON 事件）：start、step、resume、ckpt、sample、weights（EMA 與原始權重，diffusers 鍵名）、done。
與 diffusers 的偏離（同 core/diffusion_port_core.js）：位元組詞元＋256×D 嵌入表取代文字編碼器；空 caption 用可學習的 null 嵌入；
  每步隨機只由 (seed, step) 決定（續訓與一次跑完相同）；沒用到的嵌入（文字嵌入表、null 嵌入）也每步參與更新（梯度為零，不是 None），與 JS 移植版一致。
"""
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
sys.path.insert(0, HERE)

from diffusers_port.ema import EMAModel  # noqa: E402
from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel  # noqa: E402
from diffusers_port.scheduling_ddim import DDIMScheduler  # noqa: E402
from diffusers_port.scheduling_ddpm import DDPMScheduler  # noqa: E402

import diffusion_ckpt_v2 as CK  # noqa: E402

VOCAB, MAXTOK = 256, 24


def emit(o):
    sys.stdout.write(json.dumps(o, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build(cfg, seed, dtype):
    """依設定建模型，並以種子初始化（結構與分布同 diffusers；文字嵌入 N(0,0.1²)、null 嵌入 0.1·randn）。"""
    torch.manual_seed(seed)
    d = cfg["d"]
    m = PixArtTransformer2DModel(
        num_attention_heads=cfg["heads"], attention_head_dim=d // cfg["heads"], in_channels=cfg.get("C", 1), out_channels=cfg.get("C", 1),
        num_layers=cfg["L"], dropout=0.0, cross_attention_dim=d, caption_channels=d, attention_bias=True, sample_size=cfg["H"],
        patch_size=cfg["patch"], activation_fn="gelu-approximate", norm_type="ada_norm_single", norm_elementwise_affine=False,
        norm_eps=1e-6, use_additional_conditions=False)
    emb = torch.nn.Embedding(VOCAB, d)
    torch.nn.init.normal_(emb.weight, std=0.1)
    null = torch.nn.Parameter(torch.randn(d) * 0.1)
    return m.to(dtype), emb.to(dtype), torch.nn.Parameter(null.detach().to(dtype))


def named(m, emb, null):
    out = [(n, p) for n, p in m.named_parameters()]
    out.append(("text_emb.weight", emb.weight))
    out.append(("text_null_emb", null))
    return out


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    return rows


def toks_of(cap):
    return list(str(cap or "").encode("utf-8"))[:MAXTOK]


def target_of(pred, x0, noise, ab):
    if pred == "sample":
        return x0
    if pred == "v_prediction":
        a = ab.sqrt().view(-1, 1, 1, 1)
        return a * noise - (1 - ab).sqrt().view(-1, 1, 1, 1) * x0
    return noise


def lr_at(job, step):
    lr = float(job["lr"])
    if job.get("schedule") == "cos":
        return lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / int(job["steps"]))))
    return lr


def encode_batch(m, emb, null, toks_list, d, dtype):
    """每個樣本的文字：非空走 text_emb，空 caption 走 null（長度 1）；同長度的樣本一起前向，回傳 {長度: [樣本索引]}"""
    groups = {}
    for i, tk in enumerate(toks_list):
        groups.setdefault(max(1, len(tk)), []).append(i)
    return groups


def run(job):
    cfg = job["cfg"]
    dtype = torch.float64 if job.get("dtype") == "float64" else torch.float32
    seed = int(job.get("seed", 7))
    H, W, C, T = cfg["H"], cfg["W"], cfg.get("C", 1), int(cfg.get("T", 100))
    d = cfg["d"]
    pred = job.get("pred", "epsilon")
    B = max(1, int(job.get("batch", 1)))
    drop = float(job.get("drop", 0.1))
    total = int(job["steps"])
    m, emb, null = build(cfg, seed, dtype)
    nm = named(m, emb, null)
    params = [p for _, p in nm]
    opt = torch.optim.AdamW(params, lr=float(job["lr"]), weight_decay=float(job.get("wd", 0.01)))
    ema = EMAModel(params, decay=float(job.get("emaDecay", 0.999)))
    sched = DDPMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02)
    ab_all = sched.alphas_cumprod.to(dtype)
    rows = load_rows(job["src"]["dataJsonl"])
    x_all = torch.tensor([r["img"] for r in rows], dtype=dtype).reshape(-1, H, W, C).permute(0, 3, 1, 2).contiguous()
    toks_all = [toks_of(r.get("cap")) for r in rows]
    n_img = x_all.shape[0]
    # 設定雜湊：JS 端傳來 canonical JSON 字串（瀏覽器端沒有 Node crypto），這裡算 sha256；也接受直接給 fingerprint＋fingerprint_fields
    if job.get("fingerprint_canon"):
        import hashlib
        fp_hash, fp_fields = hashlib.sha256(job["fingerprint_canon"].encode("utf-8")).hexdigest(), json.loads(job["fingerprint_canon"])
    else:
        fp_hash, fp_fields = job.get("fingerprint"), job.get("fingerprint_fields")
    ck_root = job.get("ckpt_dir")
    resume = job.get("resume")
    step = 0
    emit({"event": "start", "steps": total, "route": "diffusion", "engine": "vendored diffusers 0.35.2 (PixArtTransformer2DModel)", "dtype": str(dtype)})
    prefix_bytes = os.path.getsize(job["src"]["dataJsonl"])
    data_sha = CK.prefix_sha(job["src"]["dataJsonl"], prefix_bytes)
    if resume:
        dirp = resume["dir"]
        if not CK.is_complete(dirp):
            dirp = CK.latest_complete(dirp)
        if dirp is None:
            raise ValueError("找不到完整的檢查點：" + str(resume["dir"]))
        ck, P, M, V, E = CK.load_ckpt(dirp, fp_hash, fp_fields)
        cur = ck["cursor"]
        if os.path.getsize(job["src"]["dataJsonl"]) < int(cur.get("prefix_bytes", 0)) or CK.prefix_sha(job["src"]["dataJsonl"], int(cur.get("prefix_bytes", 0))) != cur.get("prefix_sha"):
            raise ValueError("資料拒絕續訓：檢查點記錄的前 %d 位元組與目前的 jsonl 不符（檔案被改過或刪行）" % int(cur.get("prefix_bytes", 0)))
        step = int(ck["step"])
        with torch.no_grad():
            for (name, p), sp in zip(nm, ema.shadow_params):
                p.copy_(P[name].reshape(p.shape).to(dtype))
                sp.copy_(E[name].reshape(p.shape).to(dtype))
        for name, p in nm:
            st = opt.state.setdefault(p, {})
            st["step"] = torch.tensor(float(step))
            st["exp_avg"] = M[name].reshape(p.shape).to(dtype).clone()
            st["exp_avg_sq"] = V[name].reshape(p.shape).to(dtype).clone()
        ema.optimization_step = step
        total = step + int(resume["more"])
        job = dict(job, steps=total)
        emit({"event": "resume", "from": dirp, "step": step, "target": total})
    ckpt_at = set(int(x) for x in (job.get("ckpt_at") or []))
    every = max(1, total // 10) if ck_root else 0
    loss_tail = []

    def save(tag):
        os.makedirs(ck_root, exist_ok=True)
        with torch.no_grad():
            cur = {"k": step, "lines": n_img, "prefix_bytes": prefix_bytes, "prefix_sha": data_sha}
            pth = CK.save_ckpt(
                ck_root, tag, {n: p.detach() for n, p in nm},
                {n: opt.state[p]["exp_avg"] if p in opt.state and "exp_avg" in opt.state[p] else torch.zeros_like(p) for n, p in nm},
                {n: opt.state[p]["exp_avg_sq"] if p in opt.state and "exp_avg_sq" in opt.state[p] else torch.zeros_like(p) for n, p in nm},
                {n: sp.detach() for (n, _), sp in zip(nm, ema.shadow_params)},
                step, cur, fp_hash, fp_fields, job["lr"], seed, loss_tail)
        emit({"event": "ckpt", "step": step, "dir": pth})
        CK.retain_auto(ck_root, keep=2)

    m.train()
    while step < total:
        g = torch.Generator().manual_seed((seed * 1000003 + step) % (2 ** 63))
        idx = torch.randint(0, n_img, (B,), generator=g)
        t = torch.randint(0, T, (B,), generator=g)
        noise = torch.randn((B, C, H, W), generator=g, dtype=dtype)
        dropped = torch.rand(B, generator=g) < drop
        x0 = x_all[idx]
        xt = sched.add_noise(x0, noise, t)
        tgt = target_of(pred, x0, noise, ab_all[t])
        tl = [[] if bool(dropped[i]) else toks_all[int(idx[i])] for i in range(B)]
        for gp in opt.param_groups:
            gp["lr"] = lr_at(job, step)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        per = C * H * W
        for ln, members in encode_batch(m, emb, null, tl, d, dtype).items():
            enc = torch.stack([emb(torch.tensor(tl[i])) if tl[i] else null.view(1, d) for i in members])
            mi = torch.tensor(members)
            out = m(hidden_states=xt[mi], encoder_hidden_states=enc, timestep=t[mi]).sample
            ls = torch.nn.functional.mse_loss(out, tgt[mi], reduction="sum") / (per * B)
            ls.backward()
            loss_sum += float(ls.detach())
        (0.0 * null.sum() + 0.0 * emb.weight.sum()).backward()   # 沒用到的嵌入梯度為零（不是 None），每步都參與更新，與 JS 移植版一致
        if float(job.get("clip", 1.0)) > 0:
            torch.nn.utils.clip_grad_norm_(params, float(job.get("clip", 1.0)))
        opt.step()
        ema.step(params)
        step += 1
        loss_tail.append(loss_sum)
        emit({"step": step, "loss": loss_sum})
        if ck_root and (step % every == 0 or step in ckpt_at or step == total):
            save(("fin_%08d" if step == total else ("fix_%08d" if step in ckpt_at else "auto_%08d")) % step)
    if job.get("sample"):
        smp = job["sample"]
        emit(sample(job, m, emb, null, ema, nm, smp, dtype))
    if job.get("emit_weights"):
        def sd_of(vals):
            return {n: {"shape": list(v.shape), "data": [float(x) for x in v.detach().reshape(-1).tolist()]} for (n, _), v in zip(nm, vals)}
        emit({"event": "weights", "ema": sd_of(ema.shadow_params), "raw": sd_of([p for _, p in nm])})
    emit({"event": "done", "ok": True, "steps": step})


def sample(job, m, emb, null, ema, nm, smp, dtype):
    """DDIM（diffusers DDIMScheduler，η＝0）取樣；用 EMA 權重，無分類器引導混合模型輸出（diffusers 管線的慣例）。"""
    cfg = job["cfg"]
    H, W, C, T, d = cfg["H"], cfg["W"], cfg.get("C", 1), int(cfg.get("T", 100)), cfg["d"]
    pred = job.get("pred", "epsilon")
    ds = DDIMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02, clip_sample=False,
                       set_alpha_to_one=False, prediction_type=pred)
    ds.set_timesteps(int(smp["k"]))
    n, w = int(smp.get("n", 1)), float(smp.get("guidance", 1.0))
    prompts = smp.get("prompts") or [[]]
    keep = [p.detach().clone() for _, p in nm]
    with torch.no_grad():
        for (_, p), sp in zip(nm, ema.shadow_params):
            p.copy_(sp)
    m.eval()
    groups, finite = [], True
    for tok in prompts:
        imgs = []
        for i in range(n):
            gen = torch.Generator().manual_seed(int(smp["seed"]) + i)
            x = torch.randn((1, C, H, W), generator=gen, dtype=dtype)
            for tt in ds.timesteps:
                with torch.no_grad():
                    enc_c = emb(torch.tensor(tok)).unsqueeze(0) if tok else null.view(1, 1, d)
                    t_ = torch.tensor([int(tt)])
                    o = m(hidden_states=x, encoder_hidden_states=enc_c, timestep=t_).sample
                    if tok and w != 1.0:
                        ou = m(hidden_states=x, encoder_hidden_states=null.view(1, 1, d), timestep=t_).sample
                        o = ou + w * (o - ou)
                    x = ds.step(o, int(tt), x).prev_sample
            finite = finite and bool(torch.isfinite(x).all())
            imgs.append([round(float(v), 4) for v in x[0].permute(1, 2, 0).reshape(-1).tolist()])
        groups.append({"tokens": tok, "images": imgs})
    with torch.no_grad():
        for (_, p), k in zip(nm, keep):
            p.copy_(k)
    m.train()
    return {"event": "sample", "k": int(smp["k"]), "n": n, "guidance": w, "H": H, "W": W, "C": C, "finite": finite, "images": groups[0]["images"], "groups": groups}


if __name__ == "__main__":
    with open(sys.argv[sys.argv.index("--job") + 1], encoding="utf-8") as f:
        run(json.load(f))
