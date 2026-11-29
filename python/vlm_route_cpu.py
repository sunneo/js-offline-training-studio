"""VLM 路由的 cpu-py 訓練（B3）：與 core/vlm_run.js 的 cudaweb 迴圈同一套步驟與超參數。

  影像與 patch：與 core/vision_core.js 同式（合成影像，v = ((7y+13x+29c+31·seed) mod 255)/255 − 0.5；patch 列優先）。
  編碼器：pe = patches·Wp + pos；pref = pe·Wproj（線性，無注意力；誠實標示）。
  LM：full_param_ref_torch 的 L 層密集 Block（與 llm_full 的 cfg 相同，qk-norm），輸入列 ＝ [pref ; emb[tokens[:T]]]。
  損失遮罩：只計文字目標（tokens[1..T]，遮罩 0／1）；影像位置不在窗口裡、不計損失；tokens[0] 的預測（第 N−1 列）權重 0。
  損失 ＝ Σ 計入位置的交叉熵 ÷ 計入數（與 cudaweb 的 seqLossOf 相同）。
  最佳化：AdamW（LM 與編碼器同一組，betas 0.9/0.999、eps 1e-8、decoupled wd）；裁剪只作用於 LM 參數（與 cudaweb 相同）。
由 llm_full_cpu.py 的 run(job) 在 job 含 "vision" 時呼叫。沒有檢查點（與 cudaweb 相同）。
"""
import math
import time

import torch
import torch.nn.functional as F

import full_param_ref_torch as R


def synth_image(seed, H, W, C):
    out = []
    for y in range(H):
        for x in range(W):
            for c in range(C):
                out.append(((7 * y + 13 * x + 29 * c + 31 * seed) % 255) / 255.0 - 0.5)
    return out


def patchify(img, H, W, C, p):
    gy, gx = H // p, W // p
    out = []
    for py in range(gy):
        for px in range(gx):
            for iy in range(p):
                for ix in range(p):
                    for c in range(C):
                        out.append(img[((py * p + iy) * W + (px * p + ix)) * C + c])
    return out


def lm_logits_prefix(lm, pref, toks, cfg):
    """[pref ; emb[toks[:T]]] 過 L 層密集 Block → 文字列的 logits（形狀 T×V，對應 tokens[1..T] 的預測）。"""
    d, H, kvH = cfg["d"], cfg["H"], cfg["kvH"]
    hd = d // H
    rep = H // kvH
    N = pref.shape[0]
    T = len(toks) - 1
    h = torch.cat([pref, lm["emb"][toks[:T]]], dim=0)
    TT = h.shape[0]
    causal = torch.ones(TT, TT, dtype=torch.bool).tril()
    for L in lm["layers"]:
        n1 = R.rms(h, L["n1"])
        q = (n1 @ L["Wq"]).reshape(TT, H, hd)
        k = (n1 @ L["Wk"]).reshape(TT, kvH, hd)
        v = (n1 @ L["Wv"]).reshape(TT, kvH, hd)
        q = R.rms(q, L["qn"])
        k = R.rms(k, L["kn"])
        q = R.rope(q.reshape(TT, H * hd), TT, H, hd, 1.0).reshape(TT, H, hd).permute(1, 0, 2)
        k = R.rope(k.reshape(TT, kvH * hd), TT, kvH, hd, 1.0).reshape(TT, kvH, hd).permute(1, 0, 2)
        vh = v.permute(1, 0, 2)
        kx = k.repeat_interleave(rep, dim=0)
        vx = vh.repeat_interleave(rep, dim=0)
        sc = (q @ kx.transpose(-1, -2)) / math.sqrt(hd)
        sc = sc.masked_fill(~causal, float("-inf"))
        P_ = torch.softmax(sc, dim=-1)
        ao = (P_ @ vx).permute(1, 0, 2).reshape(TT, d)
        h1 = h + ao @ L["Wo"]
        n2 = R.rms(h1, L["n2"])
        h = h1 + (F.silu(n2 @ L["Wg"]) * (n2 @ L["Wu"])) @ L["Wd"]
    nf = R.rms(h, lm["nf"])
    return (nf @ lm["emb"].t())[N:]


def run_vlm(job, decode_tensors, emit):
    cfg = job["cfg"]
    vis = job["vision"]
    dtype = torch.float64 if job.get("dtype") == "float64" else torch.float32
    d, F_, V, L = cfg["d"], cfg["F"], cfg["V"], cfg["L"]
    hd = d // cfg["H"]
    kd = cfg["kvH"] * hd
    shapes = {"emb": (V, d), "nf": (d,)}
    lshape = {"n1": (d,), "n2": (d,), "Wq": (d, d), "Wk": (d, kd), "Wv": (d, kd), "Wo": (d, d), "qn": (hd,), "kn": (hd,),
              "Wg": (d, F_), "Wu": (d, F_), "Wd": (F_, d)}
    init = decode_tensors(open(job["init_file"], "rb").read())
    byname = {k: v.to(dtype) for k, v in init.items()}
    lm = {"emb": byname["emb"].reshape(shapes["emb"]).clone().requires_grad_(True),
          "nf": byname["nf"].reshape(shapes["nf"]).clone().requires_grad_(True), "layers": []}
    for li in range(L):
        lm["layers"].append({k: byname["L%d.%s" % (li, k)].reshape(s).clone().requires_grad_(True) for k, s in lshape.items()})
    lm_params = [lm["emb"], lm["nf"]] + [t for Lx in lm["layers"] for t in Lx.values()]
    enc = {"Wp": torch.tensor(vis["enc"]["Wp"], dtype=dtype).reshape(vis["pd"], vis["de"]).clone().requires_grad_(True),
           "pos": torch.tensor(vis["enc"]["pos"], dtype=dtype).reshape(vis["P"], vis["de"]).clone().requires_grad_(True),
           "Wproj": torch.tensor(vis["enc"]["Wproj"], dtype=dtype).reshape(vis["de"], d).clone().requires_grad_(True)}
    opt = torch.optim.AdamW(lm_params + list(enc.values()), lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=job["wd"])
    with open(job["rows_file"], encoding="utf-8") as f:
        import json
        rows = json.load(f)
    masks = None
    if job.get("masks_file"):
        with open(job["masks_file"], encoding="utf-8") as f:
            masks = json.load(f)
    images = vis.get("images")
    emit({"event": "start", "steps": job["steps"], "rows": len(rows), "start_step": 0, "dtype": str(dtype), "route": "vlm"})
    P, pd, de, H, W, C, p = vis["P"], vis["pd"], vis["de"], vis["H"], vis["W"], vis["C"], vis["patch"]
    for s in range(job["steps"]):
        idx = s % len(rows)
        seed = images[idx] if images and images[idx] is not None else 0
        patches = torch.tensor(patchify(synth_image(seed, H, W, C), H, W, C, p), dtype=dtype).reshape(P, pd)
        t0 = time.perf_counter()
        pe = patches @ enc["Wp"] + enc["pos"]
        pref = pe @ enc["Wproj"]
        toks = rows[idx]
        logits = lm_logits_prefix(lm, pref, toks, cfg)            # T×V
        tgt = torch.tensor(toks[1:], dtype=torch.long)
        w = torch.ones(len(toks) - 1, dtype=dtype) if masks is None else torch.tensor(masks[idx], dtype=dtype)
        if float(w.sum()) > 0:
            ce = F.cross_entropy(logits, tgt, reduction="none")
            loss = (ce * w).sum() / w.sum()
        else:
            loss = logits.sum() * 0.0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm_params, job["clip"])
        opt.step()
        ms = (time.perf_counter() - t0) * 1000.0
        emit({"step": s + 1, "loss": float(loss.detach()), "ms": round(ms, 3)})
    emit({"event": "done", "ok": True, "step": job["steps"], "next_batch": job["steps"]})
