"""cpu-py 的全參數訓練（llm_full）：用 llm_scratch.py 自己的 LM，與 JS 的 fullParamStepDevice 同一套訓練步與超參數。

設計原則：兩條路徑（cudaweb、cpu-py）共用同一份「模型定義＋初始權重＋資料列」，後端只換運算。
  · 工作檔（由 JS 產生，見 llm_full_data.js）：
      job.json    {cfg:{V,d,L,H,kvH,F,T}, lr, wd, clip, steps, rows_file, init_file, out_dir, dtype, resume_dir?}
      init_file   params.f32（fa-f32 張量檔，名稱與 JS 相同：emb、nf、L<l>.<n1|n2|Wq|Wk|Wv|Wo|qn|kn|Wg|Wu|Wd>）
      rows_file   rows.json（每列 T+1 個詞元 id；第 k 步用第 (k-1) mod 列）
  · 訓練步：交叉熵（對 T 個位置取平均）→ 全域梯度範數裁剪（coef = min(1, clip/(norm+1e-6))）→ AdamW（decoupled wd、betas 0.9/0.999、eps 1e-8）。
  · 輸出（stdout，每行一個 JSON）：{"step","loss","ms"}；結尾 {"event":"done",...}。
  · 檢查點（checkpoint_core 格式 fa-ckpt，與 full_param_train.js 的 saveState 相同檔名）：
      ckpt.json、params.f32、opt_m.f32、opt_v.f32（sha256 寫進 ckpt.json）。續訓：--resume 指向該資料夾。
  · 亂數：這條訓練路徑沒有隨機抽樣（資料順序固定），所以檢查點不含亂數狀態；資料位置存 next_batch。

用法：python llm_full_cpu.py --job <job.json>
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_scratch as LS  # noqa: E402

FORMAT, VERSION = "fa-ckpt", 1
TENSOR_FILES = ["params.f32", "opt_m.f32", "opt_v.f32"]
KEYS = ["n1", "n2", "Wq", "Wk", "Wv", "Wo", "qn", "kn", "Wg", "Wu", "Wd"]


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def encode_tensors(named):
    """fa-f32：4 位元組長度 + JSON 表頭（依名稱排序）+ 連續 float32（小端）。與 checkpoint_core.encodeTensors 相同。"""
    items = sorted(named, key=lambda kv: kv[0])
    meta, off, chunks = [], 0, []
    for name, t in items:
        flat = t.detach().reshape(-1).to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
        n = len(flat) // 4
        meta.append({"name": name, "shape": [n], "offset": off, "length": n})
        off += n
        chunks.append(flat)
    head = json.dumps({"format": "fa-f32", "tensors": meta}, ensure_ascii=False).encode("utf-8")
    return struct.pack("<I", len(head)) + head + b"".join(chunks)


def decode_tensors(buf):
    hl = struct.unpack("<I", buf[:4])[0]
    head = json.loads(buf[4:4 + hl].decode("utf-8"))
    if head.get("format") != "fa-f32":
        raise ValueError("不是 fa-f32 張量檔")
    base = 4 + hl
    out = {}
    for m in head["tensors"]:
        raw = buf[base + m["offset"] * 4: base + (m["offset"] + m["length"]) * 4]
        out[m["name"]] = torch.tensor(list(struct.unpack("<%df" % m["length"], raw)), dtype=torch.float64)
    return out


def js_names(L):
    """固定的參數順序（與 JS eachParam 一致）。回傳 [(js 名稱, torch 參數名, 是否為權重矩陣需轉置)]。"""
    out = [("emb", "emb.weight", False), ("nf", "norm.weight", False)]
    tmap = {"Wq": "q", "Wk": "k", "Wv": "v", "Wo": "o", "Wg": "mlp.gate", "Wu": "mlp.up", "Wd": "mlp.down"}
    for l in range(L):
        p = "layers.%d." % l
        for k in KEYS:
            if k in tmap:
                out.append(("L%d.%s" % (l, k), p + tmap[k] + ".weight", True))
            else:
                out.append(("L%d.%s" % (l, k), p + {"n1": "n1", "n2": "n2", "qn": "qn", "kn": "kn"}[k] + ".weight", False))
    return out


def build(cfg, dtype):
    hd = cfg["d"] // cfg["H"]
    mc = LS.make_config(cfg["V"], "tiny", layers=cfg["L"], heads=cfg["H"], kv_heads=cfg["kvH"], head_dim=hd,
                        hidden=cfg["d"], intermediate=cfg["F"], rope_theta=10000.0, max_pos=max(64, cfg["T"] + 1), eps=1e-6)
    model = LS.build_model_classes()(mc)
    model = model.to(dtype)
    return model


def load_params(model, names, flat):
    """flat：{js 名稱: 1 維張量}（JS 的 [輸入, 輸出] 佈局）→ 寫進 torch 參數（nn.Linear 是 [輸出, 輸入]）。"""
    sd = dict(model.named_parameters())
    with torch.no_grad():
        for js, tn, tr in names:
            p = sd[tn]
            v = flat[js].to(p.dtype)
            if tr:
                p.copy_(v.reshape(p.shape[1], p.shape[0]).t())
            else:
                p.copy_(v.reshape(p.shape))


def export_params(model, names):
    sd = dict(model.named_parameters())
    out = []
    for js, tn, tr in names:
        p = sd[tn].detach()
        out.append((js, p.t().reshape(-1) if tr else p.reshape(-1)))
    return out


def export_state(opt, model, names, key):
    sd = dict(model.named_parameters())
    out = []
    for js, tn, tr in names:
        st = opt.state.get(sd[tn], {})
        t = st.get(key)
        if t is None:
            t = torch.zeros_like(sd[tn].detach())
        out.append((js, t.t().reshape(-1) if tr else t.reshape(-1)))
    return out


def save_ckpt(out_dir, model, opt, names, step, next_batch, job):
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "params.f32": encode_tensors(export_params(model, names)),
        "opt_m.f32": encode_tensors(export_state(opt, model, names, "exp_avg")),
        "opt_v.f32": encode_tensors(export_state(opt, model, names, "exp_avg_sq")),
    }
    for fn, buf in files.items():
        with open(os.path.join(out_dir, fn), "wb") as f:
            f.write(buf)
    ck = {
        "format": FORMAT, "version": VERSION, "step": int(step), "next_batch": int(next_batch), "dtype": "float32",
        "cfg": job["cfg"],
        "optimizer": {"name": "adamw", "lr": job["lr"], "b1": 0.9, "b2": 0.999, "eps": 1e-8, "wd": job["wd"], "clip": job["clip"]},
        "sha256": {fn: sha256_bytes(buf) for fn, buf in files.items()},
        "produced_by": "llm_full_cpu.py",
    }
    with open(os.path.join(out_dir, "ckpt.json"), "w", encoding="utf-8") as f:
        json.dump(ck, f, ensure_ascii=False, indent=1)
    return ck


def load_ckpt(in_dir, model, opt, names):
    with open(os.path.join(in_dir, "ckpt.json"), encoding="utf-8") as f:
        ck = json.load(f)
    if ck.get("format") != FORMAT or ck.get("version") != VERSION:
        raise ValueError("檢查點格式或版本不合")
    bufs = {}
    for fn in TENSOR_FILES:
        with open(os.path.join(in_dir, fn), "rb") as f:
            b = f.read()
        if sha256_bytes(b) != ck["sha256"].get(fn):
            raise ValueError("檢查點拒絕載入：%s（sha256 不符）" % fn)
        bufs[fn] = decode_tensors(b)
    load_params(model, names, bufs["params.f32"])
    sd = dict(model.named_parameters())
    for js, tn, tr in names:
        p = sd[tn]
        m = bufs["opt_m.f32"][js].to(p.dtype)
        v = bufs["opt_v.f32"][js].to(p.dtype)
        if tr:
            m = m.reshape(p.shape[1], p.shape[0]).t()
            v = v.reshape(p.shape[1], p.shape[0]).t()
        else:
            m = m.reshape(p.shape)
            v = v.reshape(p.shape)
        opt.state[p] = {"step": torch.tensor(float(ck["step"])), "exp_avg": m.clone(), "exp_avg_sq": v.clone()}
    return ck


def moe_names(cfg, E):
    """MoE 路由的參數名稱與形狀（JS 版面、列優先；與 core/llm_full_data.js 的 makeMoeInit 相同）。"""
    d, Fd, V, L = cfg["d"], cfg["F"], cfg["V"], cfg["L"]
    hd = d // cfg["H"]
    kd = cfg["kvH"] * hd
    shapes = {"emb": (V, d), "nf": (d,)}
    for l in range(L):
        p = "L%d." % l
        shapes.update({p + "n1": (d,), p + "n2": (d,), p + "Wq": (d, d), p + "Wk": (d, kd), p + "Wv": (d, kd), p + "Wo": (d, d),
                       p + "qn": (hd,), p + "kn": (hd,), p + "Wr": (d, E), p + "Wg": (E, d, Fd), p + "Wu": (E, d, Fd), p + "Wd": (E, Fd, d)})
    return shapes


def moe_forward(P, toks, cfg, E, K):
    """MoE 語言模型前向（單一序列）：與 full_param_ref_torch 的密集區塊相同，只把 MLP 換成 MoE（moe_cpu.moe_mlp）。
    回傳 (文字列的 logits [T×V], 各層 aux 的總和)。因果注意力、qk-norm、RoPE 與密集路徑一致。"""
    import moe_cpu
    import full_param_ref_torch as R
    d, H, kvH = cfg["d"], cfg["H"], cfg["kvH"]
    hd = d // H
    rep = H // kvH
    T = len(toks) - 1
    h = P["emb"][toks[:T]]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    aux_total = 0.0
    for l in range(cfg["L"]):
        p = "L%d." % l
        n1 = R.rms(h, P[p + "n1"])
        q = (n1 @ P[p + "Wq"]).reshape(T, H, hd)
        k = (n1 @ P[p + "Wk"]).reshape(T, kvH, hd)
        v = (n1 @ P[p + "Wv"]).reshape(T, kvH, hd)
        q = R.rms(q, P[p + "qn"])
        k = R.rms(k, P[p + "kn"])
        q = R.rope(q.reshape(T, H * hd), T, H, hd, 1.0).reshape(T, H, hd).permute(1, 0, 2)
        k = R.rope(k.reshape(T, kvH * hd), T, kvH, hd, 1.0).reshape(T, kvH, hd).permute(1, 0, 2)
        vh = v.permute(1, 0, 2)
        kx = k.repeat_interleave(rep, dim=0)
        vx = vh.repeat_interleave(rep, dim=0)
        sc = (q @ kx.transpose(-1, -2)) / math.sqrt(hd)
        sc = sc.masked_fill(~causal, float("-inf"))
        ao = (torch.softmax(sc, dim=-1) @ vx).permute(1, 0, 2).reshape(T, d)
        h1 = h + ao @ P[p + "Wo"]
        n2 = R.rms(h1, P[p + "n2"])
        y, aux = moe_cpu.moe_mlp(n2, P[p + "Wr"], P[p + "Wg"], P[p + "Wu"], P[p + "Wd"], E, K)
        h = h1 + y
        aux_total = aux_total + aux
    nf = R.rms(h, P["nf"])
    return nf @ P["emb"].t(), aux_total


def save_moe_ckpt(out_dir, P, opt, names, step, next_batch, job):
    """檢查點（fa-ckpt，與密集路由相同的三個檔與 ckpt.json）；參數名稱含 Wr、Wg、Wu、Wd（3D 專家）。"""
    os.makedirs(out_dir, exist_ok=True)
    flat = {n: P[n] for n in names}
    st = {n: opt.state.get(P[n], {}) for n in names}
    files = {
        "params.f32": encode_tensors([(n, flat[n]) for n in names]),
        "opt_m.f32": encode_tensors([(n, st[n].get("exp_avg", torch.zeros_like(flat[n].detach()))) for n in names]),
        "opt_v.f32": encode_tensors([(n, st[n].get("exp_avg_sq", torch.zeros_like(flat[n].detach()))) for n in names]),
    }
    for fn, buf in files.items():
        with open(os.path.join(out_dir, fn), "wb") as f:
            f.write(buf)
    ck = {
        "format": FORMAT, "version": VERSION, "step": int(step), "next_batch": int(next_batch), "dtype": "float32",
        "cfg": job["cfg"], "moe": job["moe"],
        "optimizer": {"name": "adamw", "lr": job["lr"], "b1": 0.9, "b2": 0.999, "eps": 1e-8, "wd": job["wd"], "clip": job["clip"]},
        "sha256": {fn: sha256_bytes(buf) for fn, buf in files.items()},
        "produced_by": "llm_full_cpu.py（moe）",
    }
    with open(os.path.join(out_dir, "ckpt.json"), "w", encoding="utf-8") as f:
        json.dump(ck, f, ensure_ascii=False, indent=1)
    return ck


def load_moe_ckpt(in_dir, P, opt, names):
    with open(os.path.join(in_dir, "ckpt.json"), encoding="utf-8") as f:
        ck = json.load(f)
    if ck.get("format") != FORMAT or ck.get("version") != VERSION:
        raise ValueError("檢查點格式或版本不合")
    bufs = {}
    for fn in TENSOR_FILES:
        with open(os.path.join(in_dir, fn), "rb") as f:
            b = f.read()
        if sha256_bytes(b) != ck["sha256"].get(fn):
            raise ValueError("檢查點拒絕載入：%s（sha256 不符）" % fn)
        bufs[fn] = decode_tensors(b)
    with torch.no_grad():
        for n in names:
            P[n].copy_(bufs["params.f32"][n].to(P[n].dtype).reshape(P[n].shape))
    for n in names:
        opt.state[P[n]] = {"step": torch.tensor(float(ck["step"])),
                           "exp_avg": bufs["opt_m.f32"][n].to(P[n].dtype).reshape(P[n].shape).clone(),
                           "exp_avg_sq": bufs["opt_v.f32"][n].to(P[n].dtype).reshape(P[n].shape).clone()}
    return ck


def run_moe(job):
    """MoE 路由（A1）：cpu-py 的 MoE 語言模型訓練。損失＝文字位置的交叉熵（遮罩平均）＋ alpha·Σ_層 aux；AdamW；裁剪作用於全部參數。
    job：cfg、moe{E,K,alpha}、lr、wd、clip、steps、rows_file、init_file、masks_file?、out_dir?、resume_dir?。"""
    cfg = job["cfg"]
    E, K, alpha = int(job["moe"]["E"]), int(job["moe"]["K"]), float(job["moe"]["alpha"])
    dtype = torch.float64 if job.get("dtype") == "float64" else torch.float32
    shapes = moe_names(cfg, E)
    init = decode_tensors(open(job["init_file"], "rb").read())
    names = sorted(shapes)
    P = {}
    for n in names:
        if n not in init:
            raise ValueError("初始權重缺少 " + n)
        P[n] = init[n].reshape(shapes[n]).to(dtype).clone().requires_grad_(True)
    params = [P[n] for n in names]
    opt = torch.optim.AdamW(params, lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=job["wd"])
    with open(job["rows_file"], encoding="utf-8") as f:
        rows = json.load(f)
    masks = None
    if job.get("masks_file"):
        with open(job["masks_file"], encoding="utf-8") as f:
            masks = json.load(f)
    start_step, next_batch = 0, 0
    if job.get("resume_dir"):
        ck = load_moe_ckpt(job["resume_dir"], P, opt, names)
        start_step, next_batch = ck["step"], ck["next_batch"]
        emit({"event": "resume", "step": start_step, "next_batch": next_batch})
    emit({"event": "start", "steps": job["steps"], "rows": len(rows), "start_step": start_step, "dtype": str(dtype), "route": "moe", "experts": E, "k": K, "aux": alpha})
    step = start_step
    for s in range(int(job["steps"])):
        idx = (next_batch + s) % len(rows)
        toks = rows[idx]
        T = len(toks) - 1
        t0 = time.perf_counter()
        logits, aux = moe_forward(P, toks, cfg, E, K)
        tgt = torch.tensor(toks[1:], dtype=torch.long)
        w = torch.ones(T, dtype=dtype) if masks is None else torch.tensor(masks[idx], dtype=dtype)
        ce_rows = F.cross_entropy(logits, tgt, reduction="none")
        ce = (ce_rows * w).sum() / w.sum() if float(w.sum()) > 0 else logits.sum() * 0.0
        loss = ce + alpha * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, job["clip"])
        opt.step()
        ms = (time.perf_counter() - t0) * 1000.0
        step += 1
        emit({"step": step, "loss": float(loss.detach()), "ce": float(ce.detach()), "aux": float(aux.detach()), "ms": round(ms, 3)})
    next_b = next_batch + int(job["steps"])
    if job.get("out_dir"):
        ck = save_moe_ckpt(job["out_dir"], P, opt, names, step, next_b, job)
        emit({"event": "done", "ok": True, "step": step, "next_batch": next_b, "ckpt": job["out_dir"], "sha256": ck["sha256"]})
    else:
        emit({"event": "done", "ok": True, "step": step, "next_batch": next_b})


def run(job):
    if job.get("diffusion"):   # 擴散路由：移植自 diffusers v0.35.2 的 PixArt（python/vendor/diffusers_port）；工作檔的 diffusion 區塊見 diffusion_port_job.py
        import diffusion_port_job
        return diffusion_port_job.run(job["diffusion"])
    if job.get("vision"):   # B3：VLM 路由（最小視覺編碼器＋LM 前置嵌入；見 vlm_route_cpu.py）
        import vlm_route_cpu
        return vlm_route_cpu.run_vlm(job, decode_tensors, emit)
    if job.get("moe"):      # A1：MoE 路由（3D 專家、top-k、aux 加進總損失；見上面的 run_moe）
        return run_moe(job)
    cfg = job["cfg"]
    dtype = torch.float64 if job.get("dtype") == "float64" else torch.float32
    T = cfg["T"]
    model = build(cfg, dtype)
    names = js_names(cfg["L"])
    load_params(model, names, decode_tensors(open(job["init_file"], "rb").read()))
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=job["wd"])
    with open(job["rows_file"], encoding="utf-8") as f:
        rows = json.load(f)
    # 損失遮罩（與 JS 的 lossMask 同一約定）：masks_file 內每列長 T，對應目標位置 tokens[1..T]，1＝計入、0＝忽略（標籤設為 -100）。
    masks = None
    if job.get("masks_file"):
        with open(job["masks_file"], encoding="utf-8") as f:
            masks = json.load(f)
        if len(masks) != len(rows) or any(len(mk) != T for mk in masks):
            raise ValueError("masks_file 的列數或長度與 rows 不符（應為 %d 列，每列長 %d）" % (len(rows), T))
    start_step, next_batch = 0, 0
    if job.get("resume_dir"):
        ck = load_ckpt(job["resume_dir"], model, opt, names)
        start_step, next_batch = ck["step"], ck["next_batch"]
        emit({"event": "resume", "step": start_step, "next_batch": next_batch})
    emit({"event": "start", "steps": job["steps"], "rows": len(rows), "start_step": start_step, "dtype": str(dtype)})
    pos = torch.arange(T).reshape(1, T)
    am = torch.ones(1, T, dtype=dtype)
    step = start_step
    for s in range(job["steps"]):
        idx = (next_batch + s) % len(rows)
        toks = torch.tensor(rows[idx], dtype=torch.long)
        t0 = time.perf_counter()
        logits, _ = model(toks[:T].reshape(1, T), am, pos)
        tgt = toks[1:].clone()
        if masks is not None:
            tgt[torch.tensor(masks[idx], dtype=torch.bool) == False] = -100   # 被遮的位置不計損失（ignore_index＝-100）
        if bool((tgt != -100).any()):
            loss = F.cross_entropy(logits[0], tgt, ignore_index=-100)
        else:
            loss = logits[0].sum() * 0.0   # 整列都被遮：損失 0、梯度 0（與 JS 相同）
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, job["clip"])
        opt.step()
        ms = (time.perf_counter() - t0) * 1000.0
        step += 1
        emit({"step": step, "loss": float(loss.detach()), "ms": round(ms, 3)})
    next_b = next_batch + job["steps"]
    if job.get("out_dir"):
        ck = save_ckpt(job["out_dir"], model, opt, names, step, next_b, job)
        emit({"event": "done", "ok": True, "step": step, "next_batch": next_b, "ckpt": job["out_dir"], "sha256": ck["sha256"]})
    else:
        emit({"event": "done", "ok": True, "step": step, "next_batch": next_b})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    a = ap.parse_args()
    with open(a.job, encoding="utf-8") as f:
        job = json.load(f)
    run(job)


if __name__ == "__main__":
    main()
