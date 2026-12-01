# 舊實作，非移植，不作為對外主張，預設不用：本檔是自設計的小 DiT，不是 diffusers 的移植。產品與頁面不引用本檔；
# 產品路徑是 python/diffusion_port_job.py（呼叫 python/vendor/diffusers_port，diffusers 0.35.2 原樣）。保留原因：讀舊檢查點（版本 1）、歷史數字的出處。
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
import os
import sys

import torch
import torch.nn.functional as F

import diffusion_ckpt as DCK  # 檢查點（續訓）：格式與語言模型 fa-ckpt 相同，見 diffusion_ckpt.py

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
    """詞元（位元組）嵌入的平均；沒有詞元（空條件）是零向量。
    實驗旗標 condPos（P 裡有 Pp 時）：每個位元組加上它在句中的位置向量後「加總」再除以根號長度，保留詞序與長度資訊。"""
    if not tok:
        return torch.zeros(d, dtype=P["Wc"].dtype)
    e = P["Emb"][torch.tensor(tok, dtype=torch.long)]
    if "Pp" in P:
        n = min(len(tok), P["Pp"].shape[0])
        return (e[:n] + P["Pp"][:n]).sum(0) / math.sqrt(n)
    return e.mean(0)


def dit_forward(P, xt, t, cfg, tok=None):
    """xt：N×pd（加噪後的 patch），t：整數時間步，tok：條件詞元（位元組列表；None 或空＝空條件）。回傳 ε̂（N×pd）。非因果注意力（沒有遮罩）。"""
    N, pd = xt.shape
    d, H = cfg["d"], cfg["heads"]
    hd = d // H
    pm = cfg.get("posMode", "learned")   # 實驗旗標：learned（預設，與原本相同）、off（位置嵌入歸零）、sin（固定正弦二維位置，不訓練）
    if pm == "off":
        pos_term = torch.zeros_like(P["pos"])
    elif pm == "sin":
        pos_term = P["sinpos"]
    else:
        pos_term = P["pos"]
    h = xt @ P["Wpe"] + pos_term
    s = sinusoidal(float(t), d).to(h.dtype)
    c = s @ P["Wt"]
    prefix = cfg.get("textMode") == "prefix" and cfg.get("textCond") and tok and "Pp" in P
    if cfg.get("textCond") and not prefix:
        c = c + cond_vec(P, tok, d) @ P["Wc"]
    h = h + c.reshape(1, d)
    nt = 0
    if prefix:
        # 實驗旗標 textMode＝prefix：文字詞元（嵌入＋位置向量）接在圖塊前面一起做注意力，不再用加在每個位置上的常數向量
        n_ = min(len(tok), P["Pp"].shape[0])
        Tt = P["Emb"][torch.tensor(tok[:n_], dtype=torch.long)] + P["Pp"][:n_]
        h = torch.cat([Tt, h], 0)
        nt = n_
    NN = h.shape[0]
    for l in range(cfg["L"]):
        B = P["b%d" % l]
        if cfg.get("cEvery") and l > 0:
            h = h + c.reshape(1, d)   # 實驗用：每個區塊前再加一次時間＋條件向量
        n1 = rms(h, B["g1"])
        q = (n1 @ B["Wq"]).reshape(NN, H, hd).permute(1, 0, 2)
        k = (n1 @ B["Wk"]).reshape(NN, H, hd).permute(1, 0, 2)
        v = (n1 @ B["Wv"]).reshape(NN, H, hd).permute(1, 0, 2)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        ao = (torch.softmax(sc, dim=-1) @ v).permute(1, 0, 2).reshape(NN, d)
        h = h + ao @ B["Wo"]
        n2 = rms(h, B["g2"])
        h = h + (F.silu(n2 @ B["Wg"]) * (n2 @ B["Wu"])) @ B["Wd"]
    nf = rms(h, P["gf"])
    return (nf @ P["Wout"])[nt:]


_ABAR_LIN = None


def job_betas(job):
    """工作檔的排程：sched＝cos 用餘弦、lin10 用放大 10 倍的線性、其餘（預設）用線性 0.0001 到 0.02。"""
    T_ = int(job.get("T", 100))
    if job.get("sched") == "cos":
        return betas_cosine(T_)
    if job.get("sched") == "lin10":
        return betas_linear(T_, 1e-3, 0.2)
    return betas_linear(T_)


def _abar_lin(t):
    """本次工作的 ᾱ_t（由 run() 設定），給 x0 預測與換算用。沒設定時用預設線性排程。"""
    global _ABAR_LIN
    if _ABAR_LIN is None:
        _ABAR_LIN = alpha_bars(betas_linear(100))
    return float(_ABAR_LIN[t])


def dit_forward_batch(P, xt, ts, cfg, toks=None):
    """批次版前向（與 dit_forward 同式，不含前置文字詞元與實驗旗標 prefix）。xt：B×N×pd，ts：長度 B 的時間步，toks：長度 B 的詞元列表（None＝空條件）。回傳 B×N×pd。"""
    Bn, N, pd = xt.shape
    d, H = cfg["d"], cfg["heads"]
    hd = d // H
    pm = cfg.get("posMode", "learned")
    pos_term = P["sinpos"] if pm == "sin" else (torch.zeros_like(P["pos"]) if pm == "off" else P["pos"])
    h = xt @ P["Wpe"] + pos_term
    s = torch.stack([sinusoidal(float(t), d).to(h.dtype) for t in ts])
    c = s @ P["Wt"]
    if cfg.get("textCond") and toks is not None:
        cv = torch.stack([cond_vec(P, tk, d) for tk in toks])
        c = c + cv @ P["Wc"]
    h = h + c[:, None, :]
    for l in range(cfg["L"]):
        B = P["b%d" % l]
        if cfg.get("cEvery") and l > 0:
            h = h + c[:, None, :]
        n1 = rms(h, B["g1"])
        q = (n1 @ B["Wq"]).reshape(Bn, N, H, hd).permute(0, 2, 1, 3)
        k = (n1 @ B["Wk"]).reshape(Bn, N, H, hd).permute(0, 2, 1, 3)
        v = (n1 @ B["Wv"]).reshape(Bn, N, H, hd).permute(0, 2, 1, 3)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        ao = (torch.softmax(sc, dim=-1) @ v).permute(0, 2, 1, 3).reshape(Bn, N, d)
        h = h + ao @ B["Wo"]
        n2 = rms(h, B["g2"])
        h = h + (F.silu(n2 @ B["Wg"]) * (n2 @ B["Wu"])) @ B["Wd"]
    nf = rms(h, P["gf"])
    return nf @ P["Wout"]


def dit_loss_batch(P, xt, eps, ts, cfg, toks=None):
    """批次損失：整批平均（與逐筆取平均相同的數學）。目標依 cfg.pred（ε 或 x0）。"""
    if cfg.get("pred") == "x0":
        tgt = torch.stack([(xt[i] - math.sqrt(1 - _abar_lin(ts[i])) * eps[i]) / math.sqrt(_abar_lin(ts[i])) for i in range(xt.shape[0])])
    else:
        tgt = eps
    out = dit_forward_batch(P, xt, ts, cfg, toks)
    return ((out - tgt) ** 2).mean()


def dit_loss(P, xt, eps, t, cfg, tok=None):
    """預測目標：cfg.pred＝x0 時網路直接預測乾淨的 x0（由 xt、ε 精確算出），否則預測 ε（預設）。"""
    if cfg.get("pred") == "x0":
        a = _abar_lin(t)
        x0 = (xt - math.sqrt(1 - a) * eps) / math.sqrt(a)
        x0h = dit_forward(P, xt, t, cfg, tok)
        return ((x0h - x0) ** 2).mean()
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
    if cfg.get("posMode") == "sin":   # 固定二維正弦位置（前半維度編碼列、後半編碼行；每個維度一組 sin、cos 交錯）
        gy, gx = cfg["H"] // cfg["patch"], cfg["W"] // cfg["patch"]
        half = d // 2
        rows = torch.zeros(N, d, dtype=dtype)
        for n_ in range(N):
            py, px = n_ // gx, n_ % gx
            for i in range(half // 2):
                w = 10000.0 ** (-i / max(1, half // 2))
                rows[n_, 2 * i] = math.sin(py * w); rows[n_, 2 * i + 1] = math.cos(py * w)
                rows[n_, half + 2 * i] = math.sin(px * w); rows[n_, half + 2 * i + 1] = math.cos(px * w)
        P["sinpos"] = rows
    if cfg.get("textCond"):
        P["Emb"] = torch.tensor(init["Emb"], dtype=dtype).reshape(256, d)
        P["Wc"] = torch.tensor(init["Wc"], dtype=dtype).reshape(d, d)
        if cfg.get("condPos"):   # 實驗旗標：詞序位置向量（最多 32 個位元組位置）
            P["Pp"] = torch.tensor(init["Pp"], dtype=dtype).reshape(32, d)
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
        if k == "sinpos":   # 固定位置表不訓練
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                out["%s.%s" % (k, kk)] = vv
        else:
            out[k] = v
    return out


def eps_guided(P, x, t, cfg, tok, w):
    """無分類器引導：有條件時 ε̂＝ε_空 ＋ w·(ε_條件 − ε_空)；沒有條件（或模型沒開文字條件）就是一般預測。"""
    def out_eps(tk):
        o = dit_forward(P, x, t, cfg, tk)
        if cfg.get("pred") == "x0":   # 網路輸出的是 x0：換算成 ε 再做引導
            a = _abar_lin(t)
            return (x - math.sqrt(a) * o) / math.sqrt(1 - a)
        return o
    if not (cfg.get("textCond") and tok):
        return out_eps(None)
    ec = out_eps(tok)
    if w == 1.0:
        return ec
    eu = out_eps(None)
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


_M32 = 0xFFFFFFFF


def _imul(a, b):
    return (a * b) & _M32


class JsonlPages:
    """jsonl 分頁讀取：啟動時只掃一次每行的位移（不把內容讀進記憶體），之後依需要一頁一頁讀。
    每行一筆 JSON，例如 {"img":[扁平圖陣列],"cap":"描述"}。頁快取有上限，超出就丟最舊的頁。"""

    def __init__(self, path, page=64, max_pages=8):
        self.path = path
        self.page = page
        self.max_pages = max_pages
        self.offsets = []
        with open(path, "rb") as f:
            pos = 0
            for line in f:
                if line.strip():
                    self.offsets.append(pos)
                pos += len(line)
        self._cache = {}
        self._order = []

    def __len__(self):
        return len(self.offsets)

    def _load_page(self, pg):
        if pg in self._cache:
            return self._cache[pg]
        lo, hi = pg * self.page, min(len(self.offsets), (pg + 1) * self.page)
        recs = []
        with open(self.path, "rb") as f:
            for i in range(lo, hi):
                f.seek(self.offsets[i])
                recs.append(json.loads(f.readline().decode("utf-8")))
        self._cache[pg] = recs
        self._order.append(pg)
        while len(self._order) > self.max_pages:
            self._cache.pop(self._order.pop(0), None)
        return recs

    def get(self, i):
        return self._load_page(i // self.page)[i % self.page]


class TrainGen:
    """與 core/diffusion_core.js 的 trainItemGen 逐步同式：LCG 抽時間步與描述丟棄、mulberry32＋Box–Muller 抽雜訊（種子 1000·seed＋k＋1）。
    src：{H,W,C,patch,T,imgs(扁平圖陣列),caps,seeds,textCond,drop,steps,schedule,lr}；
    或 src.dataJsonl＝jsonl 檔路徑（每行 {img,cap}），此時圖與描述由 JsonlPages 分頁讀取，工作檔不含資料本體。
    next() 回傳第 k 筆（t、xt、eps、tok、lr）。"""

    def __init__(self, src, dt):
        self.s = src
        self.H, self.W, self.C, self.p = src["H"], src["W"], src.get("C", 1), src["patch"]
        self.N = (self.H // self.p) * (self.W // self.p)
        self.pd = self.p * self.p * self.C
        self.dt = dt
        self.abar = alpha_bars(job_betas(src))
        self.pages = JsonlPages(src["dataJsonl"]) if src.get("dataJsonl") else None
        self.useImgs = bool(self.pages is not None or src.get("imgs"))
        # 種子（src.seed，預設 0）：seed 0 時與舊版逐位相同；不同種子改變抽樣亂數與雜訊的種子
        sd = int(src.get("seed", 0) or 0)
        self.rs = (987654321 + 7919 * sd) & _M32
        self.gofs = 100000007 * sd
        self.k = 0
        self._x0 = {}

    def _nimg(self):
        return len(self.pages) if self.pages is not None else len(self.s["imgs"])

    def _img(self, idx):
        return self.pages.get(idx)["img"] if self.pages is not None else self.s["imgs"][idx]

    def _cap(self, idx):
        return self.pages.get(idx)["cap"] if self.pages is not None else self.s["caps"][idx]

    def rnd(self):
        self.rs = (_imul(self.rs, 1664525) + 1013904223) & _M32
        return self.rs / 4294967296.0

    def gauss(self, seed, n):
        a = [seed & _M32]
        def r():
            a[0] = (a[0] + 0x6D2B79F5) & _M32
            x = a[0]
            t = _imul(x ^ (x >> 15), 1 | x)
            t = (t + _imul(t ^ (t >> 7), 61 | t)) ^ t
            t &= _M32
            return ((t ^ (t >> 14)) & _M32) / 4294967296.0
        out = [0.0] * n
        for i in range(n):
            u = 0.0
            while u == 0.0:
                u = r()
            v = r()
            out[i] = math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)
        return out

    def _patch_free(self, base):
        """與 diffusion_core.js 的 patchifyC 同式：patch 內排列 iy、ix、通道。"""
        H, W, C, p = self.H, self.W, self.C, self.p
        out = []
        for py in range(H // p):
            for px in range(W // p):
                for iy in range(p):
                    for ix in range(p):
                        for c in range(C):
                            out.append(base[((py * p + iy) * W + (px * p + ix)) * C + c])
        return out

    def _patch(self, idx, base):
        if idx not in self._x0:
            self._x0[idx] = self._patch_free(base)
        return self._x0[idx]

    def next(self):
        s = self.s
        kk = self.k
        self.k += 1
        if self.useImgs:
            nimg = self._nimg()
            idx = kk % nimg
            seed = idx + 1
            t = 1 + int(self.rnd() * 99)
            base = self._img(idx)
        else:
            seeds = s["seeds"]
            seed = seeds[kk % len(seeds)]
            t = (kk * 37) % 99 + 1
            base = None
            idx = None
        if self.useImgs:
            x0 = self._patch(idx, base)
        else:
            # 合成灰階圖樣（與 diffusion_core.js 的 synthGray 同式：((7y＋13x＋31·seed) mod 255)/255 − 0.5），C＝1 時 patch 排列與圖片相同
            H_, W_ = self.H, self.W
            gray = [((7 * y + 13 * x + 31 * seed) % 255) / 255.0 - 0.5 for y in range(H_) for x in range(W_)]
            x0 = self._patch_free(gray)
        eps = self.gauss(1000 * seed + kk + 1 + self.gofs, self.N * self.pd)
        a = float(self.abar[t])
        sa, sb = math.sqrt(a), math.sqrt(1 - a)
        xt = [sa * x0[i] + sb * eps[i] for i in range(len(eps))]
        it = {"t": t, "eps": eps, "xt": xt}
        if s.get("textCond"):
            cap = self._cap(kk % self._nimg()) if self.pages is not None else s["caps"][kk % len(s["imgs"])]
            drop = self.rnd() < (0.15 if s.get("drop") is None else s["drop"])
            it["tok"] = [] if (not cap or drop) else list(cap.encode("utf-8"))[:32]
        if s.get("schedule") == "cos":
            it["lr"] = s["lr"] * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * kk / s["steps"])))
        return it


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
    global _ABAR_LIN
    _ABAR_LIN = alpha_bars(job_betas(job))   # 本次工作的排程（x0 預測與換算要用同一組 ᾱ）
    opt_state = {}
    # 每步批次 B（job.batch，預設 1＝與舊版相同）：連續 B 筆 items 為一步，損失取平均後才更新一次
    B = max(1, int(job.get("batch", 1)))
    gen = job.get("gen")   # 實驗用的即時資料：{x0:[N×pd 扁平], steps, seed}；每個樣本在這裡抽 t（1 到 99）與 ε，不必把整批寫進工作檔
    if gen:
        x0g = torch.tensor(gen["x0"], dtype=dt).reshape(N, pd)
        rg = torch.Generator().manual_seed(int(gen.get("seed", 7)))
        ab = alpha_bars(job_betas(job))
        def _chunk(s):
            out_ = []
            for _ in range(B):
                t_i = int(torch.randint(1, 100, (1,), generator=rg))
                e_i = torch.randn(N, pd, generator=rg, dtype=dt)
                a_i = float(ab[t_i])
                out_.append({"t": t_i, "xt": (math.sqrt(a_i) * x0g + math.sqrt(1 - a_i) * e_i), "eps": e_i, "lr": lr})
            return out_
        n_steps = int(gen["steps"])
    elif job.get("src"):
        # 精簡工作檔：只給種子、資料來源與設定，樣本在這裡現場產生（與 JS 的 trainItemGen 同式，不必把整批寫進檔案）
        gen = True
        src_gen = TrainGen(job["src"], dt)
        n_steps = int(job["src"]["steps"]) // B
        def _chunk(s):
            out_ = []
            for _ in range(B):
                it_ = src_gen.next()
                out_.append({"t": it_["t"], "xt": torch.tensor(it_["xt"], dtype=dt).reshape(N, pd),
                             "eps": torch.tensor(it_["eps"], dtype=dt).reshape(N, pd), "tok": it_.get("tok"), "lr": it_.get("lr", lr)})
            return out_
    else:
        items = job["items"]
        n_steps = len(items) // B
        def _chunk(s):
            return items[s * B:(s + 1) * B]
    # 檢查點與續訓（只支援 src＋jsonl 路徑：資料游標才有意義）
    src_mode = bool(job.get("src")) and not job.get("gen")
    ck_root = job.get("ckpt_dir")
    resume = job.get("resume")          # {"dir": 檢查點資料夾或根目錄, "more": 再訓的步數}
    s0 = 0
    ckpt_at = set(int(x) for x in (job.get("ckpt_at") or []))
    fp_hash = fp_fields = None
    if src_mode and (ck_root or resume):
        if not job["src"].get("dataJsonl"):
            raise ValueError("檢查點與續訓需要 jsonl 資料（src.dataJsonl）")
        fp_hash, fp_fields = DCK.fingerprint(job, cfg)
    def _cursor():
        p = job["src"]["dataJsonl"]
        nb = os.path.getsize(p)
        return {"k": int(src_gen.k), "rs": int(src_gen.rs), "lines": len(src_gen.pages), "prefix_bytes": nb, "prefix_sha": DCK.prefix_sha(p, nb)}
    if resume:
        if not src_mode:
            raise ValueError("續訓只支援 src＋jsonl 路徑（items 路徑沒有資料游標）")
        dirp = resume["dir"]
        if not DCK.is_complete(dirp):
            dirp = DCK.latest_complete(dirp)
        if dirp is None:
            raise ValueError("找不到完整的檢查點：" + str(resume["dir"]))
        ck, pp, pm, pv = DCK.load_ckpt(dirp, fp_hash, fp_fields)
        cur = ck["cursor"]
        p = job["src"]["dataJsonl"]
        if os.path.getsize(p) < int(cur["prefix_bytes"]) or DCK.prefix_sha(p, int(cur["prefix_bytes"])) != cur["prefix_sha"]:
            raise ValueError("資料拒絕續訓：檢查點記錄的前 %d 位元組與目前的 jsonl 不符（檔案被改過或刪行）" % int(cur["prefix_bytes"]))
        with torch.no_grad():
            for name, t_ in L.items():
                t_.copy_(pp[name].to(t_.dtype).reshape(t_.shape))
        opt_state = {name: (pm[name].to(dt).reshape(L[name].shape).clone(), pv[name].to(dt).reshape(L[name].shape).clone()) for name in L}
        src_gen.k = int(cur["k"]); src_gen.rs = int(cur["rs"])
        s0 = int(ck["step"])
        n_steps = s0 + int(resume["more"])
        emit({"event": "resume", "from": dirp, "step": s0, "target": n_steps, "k": src_gen.k, "lines": len(src_gen.pages), "appended": len(src_gen.pages) - int(cur["lines"])})
    every = max(1, n_steps // 10) if (src_mode and ck_root) else 0   # 每 10% 的目標步數存一份自動檢查點（依比例，不寫死）
    loss_hist = []   # 損失尾段（檢查點保存最後 50 筆）
    for s in range(s0, n_steps):
        chunk = _chunk(s)
        for t_ in L.values():
            t_.grad = None
        if B > 1:
            # 批次路徑：B 筆一起前向，損失為整批平均，更新一次
            Xs, Es = [], []
            for it in chunk:
                if gen:
                    Xs.append(it["xt"]); Es.append(it["eps"])
                else:
                    Xs.append(torch.tensor(it["xt"], dtype=dt).reshape(N, pd)); Es.append(torch.tensor(it["eps"], dtype=dt).reshape(N, pd))
            ts_ = [it["t"] for it in chunk]
            toks_ = [it.get("tok") or [] for it in chunk] if cfg.get("textCond") else None
            lb = dit_loss_batch(P, torch.stack(Xs), torch.stack(Es), ts_, cfg, toks_)
            lb.backward()
            loss = lb.detach()
        else:
            loss_sum = 0.0
            for it in chunk:
                if gen:
                    xt, eps = it["xt"], it["eps"]
                else:
                    xt = torch.tensor(it["xt"], dtype=dt).reshape(N, pd)
                    eps = torch.tensor(it["eps"], dtype=dt).reshape(N, pd)
                li = dit_loss(P, xt, eps, it["t"], cfg, it.get("tok")) / len(chunk)
                li.backward()
                loss_sum += float(li.detach()) * len(chunk)
            loss = torch.tensor(loss_sum / len(chunk))
        out = {"step": s + 1, "loss": float(loss)}
        if s == 0:
            out["grads"] = {k: (v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1).tolist() for k, v in L.items()}   # 空條件那一步沒用到嵌入表，梯度視為零
        emit(out)
        loss_hist.append(out["loss"])
        with torch.no_grad():
            adam_step(L, opt_state, float(chunk[0].get("lr", lr)), s + 1, job.get("opt", "sgd"))
        g_ = s + 1
        if ck_root and src_mode and (g_ % every == 0 or g_ in ckpt_at or g_ == n_steps):
            if g_ == n_steps:
                tag = "fin_%08d" % g_
            elif g_ in ckpt_at:
                tag = "fix_%08d" % g_
            else:
                tag = "auto_%08d" % g_
            os.makedirs(ck_root, exist_ok=True)
            with torch.no_grad():
                pth = DCK.save_ckpt(ck_root, tag, L, opt_state, g_, _cursor(), fp_hash, fp_fields,
                                    opt_kind=job.get("opt", "sgd"), lr=lr, loss_tail=loss_hist)
            emit({"event": "ckpt", "step": g_, "dir": pth})
            DCK.retain_auto(ck_root, keep=2)
    if job.get("sample"):
        smp = job["sample"]
        betas = job_betas(job)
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
