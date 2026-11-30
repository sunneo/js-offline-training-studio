"""A 層介面卡：把 diffusers 的 DiTTransformer2DModel 包成 diffusion_layerA_test.py 要求的函式。

用法：E:\\Temp\\fa-diffusers-env\\Scripts\\python.exe tests/python/diffusion_layerA_test.py --impl tests/python/diffusers_layerA_adapter.py

介面卡做的轉換（逐項寫清楚）：
  1. 輸入：A 層測試的資料是「token 空間」N×pd（N＝(H/p)(W/p)，pd＝p·p·C，每個 token 內的順序為 (ph, pw, c)）。
     轉成 diffusers 的圖像 (1, C, H, W)：token (py, px) 放在 (py·p+ph, px·p+pw)，通道 c。這與 diffusers 的 unpatchify 排列相同，是固定的一對一對應。
  2. 模型：DiTTransformer2DModel，1 個類別（標籤恆為 0，因為 A 層沒有條件），patch 大小 p，d＝heads·head_dim。
     初始化：由 diffusers 自己初始化（seed 0），**忽略** A 層測試傳入的 init（格式不同）。A 層的判定門檻不依賴初始化。
  3. 輸出：diffusers 只輸出 ε（prediction_type＝epsilon）。
     · cfg.pred＝"eps"：回傳 ε，轉回 token 空間。
     · cfg.pred＝"x0"：由 ε 換算 x0＝(x_t − √(1−ᾱ)ε)/√ᾱ 再回傳。這是換算，不是直接預測 x0（diffusers 這個模型沒有 x0 輸出）。
  4. 參數：P 是「模型參數張量」的字典（與模型參數共用記憶體），forward 用 torch.func.functional_call，所以 A 層的有限差分與最佳化都會直接改到模型參數。
  5. 排程：ᾱ 由 DDPM 線性排程（β 由 linspace(1e-4, 0.02, T) 取得，與 A 層的 betas_linear 相同式子）。取樣用 DDIMScheduler（η＝0），傳入同一組 betas。
  6. 不支援 v 目標（沒有 cfg.pred＝"v"），會報錯，不會默默通過。
"""
import math

import torch
from torch.func import functional_call

from diffusers import DDIMScheduler
from diffusers.models.transformers.dit_transformer_2d import DiTTransformer2DModel

_REG = {}   # id(第一個參數張量) → 模組；每次 to_params 都建立新模型，互不影響（A 層各測試的初始化獨立）


def betas_linear(T, b0=1e-4, b1=0.02):
    return torch.linspace(b0, b1, T, dtype=torch.float64)


def alpha_bars(betas):
    return torch.cumprod(1 - betas, dim=0)


def dims(cfg):
    N = (cfg["H"] // cfg["patch"]) * (cfg["W"] // cfg["patch"])
    pd = cfg["patch"] * cfg["patch"] * cfg.get("C", 1)
    return N, pd


def _build(cfg, dtype):
    torch.manual_seed(0)
    m = DiTTransformer2DModel(
        num_attention_heads=cfg["heads"], attention_head_dim=cfg["d"] // cfg["heads"],
        in_channels=cfg.get("C", 1), out_channels=cfg.get("C", 1), num_layers=cfg["L"], dropout=0.0,
        attention_bias=True, sample_size=cfg["H"], patch_size=cfg["patch"],
        activation_fn="gelu-approximate", num_embeds_ada_norm=1, norm_type="ada_norm_zero",
        norm_elementwise_affine=False, norm_eps=1e-5,
    ).to(dtype)
    m.eval()
    return m


def _tokens_to_image(xt, cfg):
    """N×pd（token 空間）→ 1×C×H×W（diffusers 的圖像）。"""
    p, C, H, W = cfg["patch"], cfg.get("C", 1), cfg["H"], cfg["W"]
    gh, gw = H // p, W // p
    t = xt.reshape(gh, gw, p, p, C)          # (py, px, ph, pw, c)
    t = t.permute(4, 0, 2, 1, 3)              # (c, py, ph, px, pw)
    return t.reshape(1, C, H, W)


def _image_to_tokens(img, cfg):
    """1×C×H×W → N×pd（token 空間），與 _tokens_to_image 互逆。"""
    p, C, H, W = cfg["patch"], cfg.get("C", 1), cfg["H"], cfg["W"]
    gh, gw = H // p, W // p
    t = img.reshape(C, gh, p, gw, p)          # (c, py, ph, px, pw)
    t = t.permute(1, 3, 2, 4, 0)              # (py, px, ph, pw, c)
    return t.reshape(gh * gw, p * p * C)


def to_params(init, cfg, dtype):
    """回傳模型參數的字典（值為模型自己的參數張量）。init 被忽略（見檔頭）。每次呼叫都建立新模型。"""
    m = _build(cfg, dtype)
    P = {n: p for n, p in m.named_parameters()}
    _REG[id(next(iter(P.values())))] = m
    return P


def _module_of(P):
    return _REG[id(next(iter(P.values())))]


def _eps_from_tokens(P, xt, t, cfg):
    m = _module_of(P)
    img = _tokens_to_image(xt, cfg)
    tt = torch.tensor([int(t)], dtype=torch.long)
    lab = torch.zeros(1, dtype=torch.long)
    out = functional_call(m, P, (img, tt), {"class_labels": lab}).sample
    return _image_to_tokens(out, cfg)


def dit_forward(P, xt, t, cfg):
    """回傳 cfg.pred 的目標（N×pd）：eps 或由 eps 換算的 x0。"""
    eps = _eps_from_tokens(P, xt, t, cfg)
    pred = cfg.get("pred", "eps")
    if pred == "eps":
        return eps
    if pred == "x0":
        a = float(alpha_bars(betas_linear(cfg.get("T", 100)))[t])
        return (xt - math.sqrt(1 - a) * eps) / math.sqrt(a)
    raise ValueError("介面卡不支援的預測目標：" + str(pred) + "（diffusers 只輸出 ε，v 目標未實作）")


def dit_loss(P, xt, eps, t, cfg, tok=None):
    pred = cfg.get("pred", "eps")
    if pred == "eps":
        tgt = eps
    elif pred == "x0":
        a = float(alpha_bars(betas_linear(cfg.get("T", 100)))[t])
        tgt = (xt - math.sqrt(1 - a) * eps) / math.sqrt(a)
    else:
        raise ValueError("介面卡不支援的預測目標：" + str(pred))
    return ((dit_forward(P, xt, t, cfg) - tgt) ** 2).mean()


def ddim_sample(P, cfg, betas, k, seed, tok=None, w=1.0):
    """DDIM（η＝0）取樣 k 步，從同一種子的標準常態雜訊開始；回傳最後的 x0 估計（N×pd）。"""
    T = betas.shape[0]
    N, pd = dims(cfg)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, pd, generator=g, dtype=next(iter(P.values())).dtype)
    sched = DDIMScheduler(num_train_timesteps=T, trained_betas=betas.numpy(), prediction_type="epsilon", clip_sample=False)
    sched.set_timesteps(k)
    with torch.no_grad():
        for t in sched.timesteps:
            eps = _eps_from_tokens(P, x, int(t), cfg)
            x = sched.step(eps, t, x, eta=0.0).prev_sample
    return x
