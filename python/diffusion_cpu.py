"""擴散模型的 cpu-py 參考與訓練路由（P7 最薄版，torch，f32）。

  · 噪聲排程（線性、餘弦）、q_sample、ddim_step、epsilon 的 MSE：與 core/diffusion_core.js 同式，用來對拍。
  · 最小 DiT：patch 線性嵌入＋位置＋時間向量（正弦 → 學習的 d×d 投影，直接加到每個 token），
    2 個非因果 transformer 區塊（RMSNorm → 單頭／多頭注意力 → 殘差 → RMSNorm → SwiGLU → 殘差），輸出投影回 patch（預測 ε）。
  · 損失＝mean((ε̂ − ε)²)；SGD（lr）。AdamW 已在語言模型路線驗證，這裡只用 SGD，寫明。
  · 取樣：DDIM（η＝0，確定性）。

工作檔（job.json，由 JS 產生）：cfg{H,W,patch,d,F,heads,L,T}、lr、steps、items[{t, xt, eps}]（每步一筆，列優先扁平）、
init（扁平權重，見 core/diffusion_core.js 的 ditInit）、sample{k, n, seed, guidance, prompts[詞元列]}（可選）、emit_weights（可選，訓練後送出權重供之後取樣）。
文字條件：cfg.textCond＝true 時，每筆 items 可帶 tok（位元組列表，空＝空條件）；取樣的 prompts 與 guidance 啟用無分類器引導。items 為空＋sample＝只取樣（從 init 權重）。
輸出（stdout，每行一個 JSON）：{"step","loss"}；第 1 步另有 "grads"（裁剪前、更新前）；可選 {"event":"sample", ...}；結尾 {"event":"done"}。

用法：python diffusion_cpu.py --job <job.json>
"""
import json
import math
import sys

import torch
import torch.nn.functional as F

EPS = 1e-6


def betas_linear(T, b0=1e-4, b1=0.02):
    return torch.tensor([b0 + (b1 - b0) * t / (T - 1) if T > 1 else b0 for t in range(T)], dtype=torch.float64)


def betas_cosine(T, s=0.008):
    def abar(u):
        c = math.cos((u / T + s) / (1 + s) * math.pi / 2)
        return c * c
    return torch.tensor([min(1 - abar(t + 1) / abar(t), 0.999) for t in range(T)], dtype=torch.float64)


def alpha_bars(betas):
    return torch.cumprod(1 - betas, dim=0)


def q_sample(x0, eps, abar_t):
    return math.sqrt(abar_t) * x0 + math.sqrt(1 - abar_t) * eps


def pred_x0(xt, eps_hat, abar_t):
    return (xt - math.sqrt(1 - abar_t) * eps_hat) / math.sqrt(abar_t)


def ddim_step(xt, eps_hat, abar_t, abar_prev):
    x0 = pred_x0(xt, eps_hat, abar_t)
    return math.sqrt(abar_prev) * x0 + math.sqrt(1 - abar_prev) * eps_hat


def sinusoidal(t, d):
    half = d // 2
    out = torch.zeros(d, dtype=torch.float64)
    for i in range(half):
        w = t * (10000.0 ** (-i / half))
        out[i] = math.sin(w)
        out[half + i] = math.cos(w)
    return out


def rms(x, g):
    inv = 1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)
    return x * inv * g


def dims(cfg):
    N = (cfg["H"] // cfg["patch"]) * (cfg["W"] // cfg["patch"])
    pd = cfg["patch"] * cfg["patch"] * cfg.get("C", 1)
    return N, pd


def cond_vec(P, tok, d):
    """詞元（位元組）嵌入的平均；沒有詞元（空條件）是零向量。"""
    if not tok:
        return torch.zeros(d, dtype=P["Wc"].dtype)
    return P["Emb"][torch.tensor(tok, dtype=torch.long)].mean(0)


def dit_forward(P, xt, t, cfg, tok=None):
    """xt：N×pd（加噪後的 patch），t：整數時間步，tok：條件詞元（位元組列表；None 或空＝空條件）。回傳 ε̂（N×pd）。非因果注意力（沒有遮罩）。"""
    N, pd = xt.shape
    d, H = cfg["d"], cfg["heads"]
    hd = d // H
    h = xt @ P["Wpe"] + P["pos"]
    s = sinusoidal(float(t), d).to(h.dtype)
    c = s @ P["Wt"]
    if cfg.get("textCond"):
        c = c + cond_vec(P, tok, d) @ P["Wc"]
    h = h + c.reshape(1, d)
    for l in range(cfg["L"]):
        B = P["b%d" % l]
        if cfg.get("cEvery") and l > 0:
            h = h + c.reshape(1, d)   # 實驗用：每個區塊前再加一次時間＋條件向量
        n1 = rms(h, B["g1"])
        q = (n1 @ B["Wq"]).reshape(N, H, hd).permute(1, 0, 2)
        k = (n1 @ B["Wk"]).reshape(N, H, hd).permute(1, 0, 2)
        v = (n1 @ B["Wv"]).reshape(N, H, hd).permute(1, 0, 2)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        ao = (torch.softmax(sc, dim=-1) @ v).permute(1, 0, 2).reshape(N, d)
        h = h + ao @ B["Wo"]
        n2 = rms(h, B["g2"])
        h = h + (F.silu(n2 @ B["Wg"]) * (n2 @ B["Wu"])) @ B["Wd"]
    nf = rms(h, P["gf"])
    return nf @ P["Wout"]


def dit_loss(P, xt, eps, t, cfg, tok=None):
    eh = dit_forward(P, xt, t, cfg, tok)
    return ((eh - eps) ** 2).mean()


def to_params(init, cfg, dtype):
    N, pd = dims(cfg)
    d, F_ = cfg["d"], cfg["F"]
    P = {"Wpe": torch.tensor(init["Wpe"], dtype=dtype).reshape(pd, d),
         "pos": torch.tensor(init["pos"], dtype=dtype).reshape(N, d),
         "Wt": torch.tensor(init["Wt"], dtype=dtype).reshape(d, d),
         "gf": torch.tensor(init["gf"], dtype=dtype).reshape(d),
         "Wout": torch.tensor(init["Wout"], dtype=dtype).reshape(d, pd)}
    if cfg.get("textCond"):
        P["Emb"] = torch.tensor(init["Emb"], dtype=dtype).reshape(256, d)
        P["Wc"] = torch.tensor(init["Wc"], dtype=dtype).reshape(d, d)
    for l in range(cfg["L"]):
        b = init["blocks"][l]
        P["b%d" % l] = {"g1": torch.tensor(b["g1"], dtype=dtype), "Wq": torch.tensor(b["Wq"], dtype=dtype).reshape(d, d),
                        "Wk": torch.tensor(b["Wk"], dtype=dtype).reshape(d, d), "Wv": torch.tensor(b["Wv"], dtype=dtype).reshape(d, d),
                        "Wo": torch.tensor(b["Wo"], dtype=dtype).reshape(d, d), "g2": torch.tensor(b["g2"], dtype=dtype),
                        "Wg": torch.tensor(b["Wg"], dtype=dtype).reshape(d, F_), "Wu": torch.tensor(b["Wu"], dtype=dtype).reshape(d, F_),
                        "Wd": torch.tensor(b["Wd"], dtype=dtype).reshape(F_, d)}
    return P


def leaves(P):
    """展平成 {名稱: 葉張量}（需要梯度的），名稱與 JS 端相同：Wpe、pos、Wt、gf、Wout、b0.g1…"""
    out = {}
    for k, v in P.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                out["%s.%s" % (k, kk)] = vv
        else:
            out[k] = v
    return out


def eps_guided(P, x, t, cfg, tok, w):
    """無分類器引導：有條件時 ε̂＝ε_空 ＋ w·(ε_條件 − ε_空)；沒有條件（或模型沒開文字條件）就是一般預測。"""
    if not (cfg.get("textCond") and tok):
        return dit_forward(P, x, t, cfg, None)
    ec = dit_forward(P, x, t, cfg, tok)
    if w == 1.0:
        return ec
    eu = dit_forward(P, x, t, cfg, None)
    return eu + w * (ec - eu)


def ddim_sample(P, cfg, betas, k, seed, tok=None, w=1.0):
    """DDIM（η＝0）取樣 k 步，從標準常態雜訊開始；回傳最後的 x0 估計（N×pd）。tok＋w 為文字條件與引導係數。"""
    T = betas.shape[0]
    abar = alpha_bars(betas)
    N, pd = dims(cfg)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, pd, generator=g, dtype=P["Wpe"].dtype)
    ts = [int((T - 1) * (1 - i / k) + 0.5) for i in range(k)]   # 與 JS 的 Math.round 相同（正數取半進位）
    with torch.no_grad():
        for i, t in enumerate(ts):
            prev = ts[i + 1] if i + 1 < len(ts) else None
            abar_prev = float(abar[prev]) if prev is not None else 1.0
            eh = eps_guided(P, x, t, cfg, tok, w)
            x = ddim_step_t(x, eh, float(abar[t]), abar_prev)
    return x


def unpatchify(x, cfg):
    """N×pd 的 patch 列還原成 H×W×C（列優先、通道相鄰）攤平串列；與 core/diffusion_core.js 的 unpatchifyC 同式。"""
    p, H, W, C = cfg["patch"], cfg["H"], cfg["W"], cfg.get("C", 1)
    gx, gy = W // p, H // p
    out = [0.0] * (H * W * C)
    flat = x.reshape(-1).tolist()
    k = 0
    for py in range(gy):
        for px in range(gx):
            for iy in range(p):
                for ix in range(p):
                    for c in range(C):
                        out[((py * p + iy) * W + (px * p + ix)) * C + c] = flat[k]
                        k += 1
    return out


def to_init(P, cfg):
    """目前的權重轉回 init 格式（扁平串列），讓之後的取樣作業可以從它開始。"""
    f = lambda t_: t_.detach().reshape(-1).tolist()
    out = {"Wpe": f(P["Wpe"]), "pos": f(P["pos"]), "Wt": f(P["Wt"]), "gf": f(P["gf"]), "Wout": f(P["Wout"]), "blocks": []}
    if cfg.get("textCond"):
        out["Emb"] = f(P["Emb"]); out["Wc"] = f(P["Wc"])
    for l in range(cfg["L"]):
        B = P["b%d" % l]
        out["blocks"].append({k: f(B[k]) for k in ["g1", "Wq", "Wk", "Wv", "Wo", "g2", "Wg", "Wu", "Wd"]})
    return out


def ddim_step_t(x, eh, abar_t, abar_prev):
    x0 = (x - math.sqrt(1 - abar_t) * eh) / math.sqrt(abar_t)
    return math.sqrt(abar_prev) * x0 + math.sqrt(1 - abar_prev) * eh


def emit(o):
    print(json.dumps(o), flush=True)


def adam_step(L, st, lr, k, opt):
    """SGD（預設）或 Adam（β1 0.9、β2 0.999、ε 1e-8；沒有權重衰減）。沒用到的參數（空條件那步的嵌入表）梯度為零，跳過。"""
    for name, t_ in L.items():
        g = t_.grad
        if g is None:
            continue
        if opt != "adam":
            t_ -= lr * g
            continue
        m, v = st.setdefault(name, (torch.zeros_like(t_), torch.zeros_like(t_)))
        m.mul_(0.9).add_(g, alpha=0.1)
        v.mul_(0.999).addcmul_(g, g, value=0.001)
        mh = m / (1 - 0.9 ** k)
        vh = v / (1 - 0.999 ** k)
        t_ -= lr * mh / (vh.sqrt() + 1e-8)


def run(job):
    cfg = job["cfg"]
    N, pd = dims(cfg)
    dt = torch.float64 if job.get("dtype") == "float64" else torch.float32
    P = to_params(job["init"], cfg, dt)
    L = leaves(P)
    for t_ in L.values():
        t_.requires_grad_(True)
    emit({"event": "start", "steps": len(job["items"]), "N": N, "pd": pd, "dtype": str(dt), "route": "diffusion"})
    lr = float(job["lr"])
    opt_state = {}
    for s, it in enumerate(job["items"]):
        xt = torch.tensor(it["xt"], dtype=dt).reshape(N, pd)
        eps = torch.tensor(it["eps"], dtype=dt).reshape(N, pd)
        for t_ in L.values():
            t_.grad = None
        loss = dit_loss(P, xt, eps, it["t"], cfg, it.get("tok"))
        loss.backward()
        out = {"step": s + 1, "loss": float(loss.detach())}
        if s == 0:
            out["grads"] = {k: (v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1).tolist() for k, v in L.items()}   # 空條件那一步沒用到嵌入表，梯度視為零
        emit(out)
        with torch.no_grad():
            adam_step(L, opt_state, float(it.get("lr", lr)), s + 1, job.get("opt", "sgd"))
    if job.get("sample"):
        smp = job["sample"]
        betas = betas_linear(int(job.get("T", 100)))
        n = int(smp.get("n", 1))
        w = float(smp.get("guidance", 1.0))
        prompts = smp.get("prompts")           # 每個提示是一串詞元（位元組）；沒有 prompts 就是一組無條件
        if not prompts:
            prompts = [None]
        groups, finite = [], True
        for tok in prompts:
            imgs = []
            for i in range(n):
                with torch.no_grad():
                    xi = ddim_sample(P, cfg, betas, int(smp["k"]), int(smp["seed"]) + i, tok, w)
                finite = finite and bool(torch.isfinite(xi).all())
                imgs.append([round(float(v), 4) for v in unpatchify(xi, cfg)])
            groups.append({"tokens": tok, "images": imgs})
        emit({"event": "sample", "k": int(smp["k"]), "n": n, "guidance": w, "H": cfg["H"], "W": cfg["W"], "C": cfg.get("C", 1), "finite": finite,
              "shape": [N, pd], "images": groups[0]["images"], "groups": groups})
    if job.get("emit_weights"):
        emit({"event": "weights", "init": to_init(P, cfg)})
    emit({"event": "done", "ok": True, "steps": len(job["items"])})


if __name__ == "__main__":
    with open(sys.argv[sys.argv.index("--job") + 1], encoding="utf-8") as f:
        run(json.load(f))
