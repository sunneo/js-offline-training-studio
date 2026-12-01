"""A 層介面卡（pip 版對照）：與 diffusers_layerA_adapter_port.py 逐行相同，只把模型與排程的 import 改成 pip 安裝的 diffusers 0.35.2。
用來判斷移植是否與成熟實作一致（同種子、同訓練迴圈，結果應逐位相同）。

以下為移植版介面卡的說明：

把 vendor/diffusers_port 的 PixArtTransformer2DModel 包成 legacy 測試要求的函式。

與 diffusers_layerA_adapter.py（DiT）的差別：
  · 模型：移植版的 PixArt（交叉注意力，與正式訓練的網路相同種類），vendor 的程式（移植自 diffusers v0.35.2）。
  · 條件：A 層沒有文字條件，所以送進交叉注意力的是固定的一個「空」詞元（全零向量，長度 1）。
    這讓網路等同於只看 x 與 t 的函式（交叉注意力對常數輸入的輸出是常數），不是文字條件的測試。
  · 排程與取樣：vendor 的 DDIMScheduler（η＝0），不用 pip 版。

其餘與 DiT 介面卡相同：輸入的 token 轉換、ε 與 x0 的換算、參數字典、functional_call、不支援 v。
用法：python tests/legacy/diffusion_layerA.legacy.py --impl tests/python/diffusers_layerA_adapter_port.py
"""
import math
import os
import sys

import torch
from torch.func import functional_call

HERE = os.path.dirname(os.path.abspath(__file__))

from diffusers.models import PixArtTransformer2DModel  # noqa: E402  (pip diffusers 0.35.2)
from diffusers import DDIMScheduler  # noqa: E402  (pip diffusers 0.35.2)

EMB = 64   # 與正式訓練的交叉注意力維度相同
ETA = 0.0  # DDIM 的 η：0＝確定性（預設），1＝隨機（每步加入與 DDPM 相同的變異數）；可由測試 runner 設定
_REG = {}  # id(第一個參數張量) → 模組；每次 to_params 都建立新模型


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
    m = PixArtTransformer2DModel(
        num_attention_heads=cfg["heads"], attention_head_dim=cfg["d"] // cfg["heads"],
        in_channels=cfg.get("C", 1), out_channels=cfg.get("C", 1), num_layers=cfg["L"], dropout=0.0,
        cross_attention_dim=cfg["d"], caption_channels=EMB, attention_bias=True, sample_size=cfg["H"],
        patch_size=cfg["patch"], activation_fn="gelu-approximate", norm_type="ada_norm_single",
        norm_elementwise_affine=False, norm_eps=1e-6, use_additional_conditions=False,
    ).to(dtype)
    m.eval()
    return m


def _tokens_to_image(xt, cfg):
    """N×pd（token 空間）→ 1×C×H×W（與 DiT 介面卡相同的固定排列）。"""
    p, C, H, W = cfg["patch"], cfg.get("C", 1), cfg["H"], cfg["W"]
    gh, gw = H // p, W // p
    t = xt.reshape(gh, gw, p, p, C)
    t = t.permute(4, 0, 2, 1, 3)
    return t.reshape(1, C, H, W)


def _image_to_tokens(img, cfg):
    p, C, H, W = cfg["patch"], cfg.get("C", 1), cfg["H"], cfg["W"]
    gh, gw = H // p, W // p
    t = img.reshape(C, gh, p, gw, p)
    t = t.permute(1, 3, 2, 4, 0)
    return t.reshape(gh * gw, p * p * C)


def to_params(init, cfg, dtype):
    """回傳模型參數的字典（值為模型自己的參數張量）。init 被忽略（格式不同，見 DiT 介面卡）。"""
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
    enc = torch.zeros(1, 1, EMB, dtype=img.dtype)   # 固定的空詞元（A 層沒有條件）
    out = functional_call(m, P, (), {"hidden_states": img, "encoder_hidden_states": enc, "timestep": tt}).sample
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
    raise ValueError("介面卡不支援的預測目標：" + str(pred) + "（v 目標未實作）")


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
    """DDIM（η＝0，vendor 排程）取樣 k 步，從同一種子的標準常態雜訊開始；回傳最後的 x0 估計（N×pd）。"""
    T = betas.shape[0]
    N, pd = dims(cfg)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, pd, generator=g, dtype=next(iter(P.values())).dtype)
    sched = DDIMScheduler(num_train_timesteps=T, trained_betas=betas.numpy(), prediction_type="epsilon",
                          clip_sample=False)
    sched.set_timesteps(k)
    gs = torch.Generator().manual_seed(seed + 7919)   # η>0 時的每步雜訊（與初始雜訊的種子分開）
    with torch.no_grad():
        for t in sched.timesteps:
            eps = _eps_from_tokens(P, x, int(t), cfg)
            x = sched.step(eps, t, x, eta=ETA, generator=gs).prev_sample
    return x
