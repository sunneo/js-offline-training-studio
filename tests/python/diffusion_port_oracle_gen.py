"""移植驗收用 oracle 產生器：由 python vendored 版（python/vendor/diffusers_port，diffusers 0.35.2 原樣）以種子產生初始權重，
匯出成 diffusers state_dict 鍵名，再給 JS 端（js-gpgpu ops/pixart_*）載入，逐元素比前向、一步梯度、一步 AdamW。

為什麼這樣做：JS 無法位元相同重現 torch 的亂數，所以「初始化」的驗收分兩層：
  1. oracle.json：同權重、同輸入下，JS 與 torch（float64）逐元素一致（本腳本）。
  2. init_stats.json：另一個較大的設定下，每個張量的形狀、平均、標準差、最大絕對值與 Kolmogorov–Smirnov 統計量（對照理論分布），
     JS 端的初始化（js-gpgpu ops/pixart_init.js）必須同形狀、同分布（tests/core/diffusion_port_init_test.js）。

用法（tw_stock_db\\ai-temp\\diffusers-env 的 Python；不需要 pip 版 diffusers，只用 vendored）：
  python diffusion_port_oracle_gen.py [--out-dir <目錄>]
輸出：tests/fixtures/diffusion_port/{oracle.json,init_stats.json}（已提交；改設定時重新產生）。
"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python", "vendor"))
from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel  # noqa: E402
from diffusers_port.scheduling_ddpm import DDPMScheduler  # noqa: E402

VOCAB = 256


def build(heads, hd, layers, size, ch, seed):
    torch.manual_seed(seed)
    d = heads * hd
    m = PixArtTransformer2DModel(
        num_attention_heads=heads, attention_head_dim=hd, in_channels=ch, out_channels=ch, num_layers=layers,
        dropout=0.0, cross_attention_dim=d, caption_channels=d, attention_bias=True, sample_size=size,
        patch_size=2, activation_fn="gelu-approximate", norm_type="ada_norm_single", norm_elementwise_affine=False,
        norm_eps=1e-6, use_additional_conditions=False)
    emb = torch.nn.Embedding(VOCAB, d)
    torch.nn.init.normal_(emb.weight, std=0.1)
    null = torch.nn.Parameter(torch.randn(d) * 0.1)
    return m, emb, null


def flat(t):
    return [float(v) for v in t.detach().reshape(-1).to(torch.float64).tolist()]


def named(m, emb, null):
    out = {n: p for n, p in m.named_parameters()}
    out["text_emb.weight"] = emb.weight
    out["text_null_emb"] = null
    return out


def ks_uniform(x, b):
    """與 U(−b, b) 的 KS 統計量"""
    x = torch.sort(x.reshape(-1).double()).values
    n = x.numel()
    cdf = ((x + b) / (2 * b)).clamp(0, 1)
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(torch.max(torch.maximum(i / n - cdf, cdf - (i - 1) / n)))


def ks_normal(x, s):
    x = torch.sort(x.reshape(-1).double()).values
    n = x.numel()
    cdf = 0.5 * (1 + torch.erf(x / (s * math.sqrt(2))))
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(torch.max(torch.maximum(i / n - cdf, cdf - (i - 1) / n)))


def kind_of(name, shape, d, ch, p):
    """理論分布：lin＝U(±1/√fan_in)、sst＝N(0, 1/D)、emb＝N(0, 0.1²)；fan_in 由形狀推（Linear＝輸入維、Conv＝C·P·P）"""
    if name.endswith("scale_shift_table"):
        return "sst", 1.0 / math.sqrt(d)
    if name.startswith("text_"):
        return "emb", 0.1
    if name == "pos_embed.proj.weight" or name == "pos_embed.proj.bias":
        return "lin", 1.0 / math.sqrt(ch * p * p)
    if name.endswith(".weight"):
        return "lin", 1.0 / math.sqrt(shape[1])
    # bias：fan_in 為同層權重的輸入維
    return "lin-bias", None


def init_stats(path):
    heads, hd, layers, size, ch = 4, 16, 3, 16, 3
    d = heads * hd
    m, emb, null = build(heads, hd, layers, size, ch, 11)
    P = named(m, emb, null)
    sd = {n: p for n, p in P.items()}
    stats = {}
    for n, p in sd.items():
        shape = list(p.shape)
        kind, scale = kind_of(n, shape, d, ch, 2)
        if kind == "lin-bias":
            w = sd[n[:-4] + "weight"]
            scale = 1.0 / math.sqrt(w.shape[1] if w.ndim == 2 else ch * 4)
            kind = "lin"
        x = p.detach()
        ks = ks_uniform(x, scale) if kind == "lin" else ks_normal(x, scale)
        stats[n] = {"shape": shape, "n": x.numel(), "kind": kind, "scale": scale, "mean": float(x.mean()),
                    "std": float(x.double().std()), "absmax": float(x.abs().max()), "ks": ks}
    out = {"cfg": {"heads": heads, "hd": hd, "L": layers, "size": size, "C": ch, "P": 2, "vocab": VOCAB, "seed": 11},
           "stats": stats, "note": "python vendored 版（diffusers 0.35.2）的初始化統計；kind＝lin（U(±scale)）、sst／emb（N(0, scale²)）"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return out


def oracle(path):
    heads, hd, layers, size, ch, P = 2, 8, 2, 8, 3, 2
    d = heads * hd
    seed = 5
    m, emb, null = build(heads, hd, layers, size, ch, seed)
    m, emb = m.double(), emb.double()
    null = torch.nn.Parameter(null.detach().double())
    prm = named(m, emb, null)
    g = torch.Generator().manual_seed(77)
    sched = DDPMScheduler(num_train_timesteps=100, beta_schedule="linear", beta_start=1e-4, beta_end=0.02)
    ab = sched.alphas_cumprod.double()
    cases = []
    specs = [{"pred": "epsilon", "toks": [[3, 77, 200, 9], [65, 66, 67, 68]], "t": [17, 63]},
             {"pred": "v_prediction", "toks": [[]], "t": [41]},
             {"pred": "sample", "toks": [[1, 2, 3]], "t": [5]}]
    sd0 = {n: flat(p) for n, p in prm.items()}
    for sp in specs:
        B = len(sp["t"])
        x0 = (torch.rand(B, ch, size, size, generator=g, dtype=torch.float64) - 0.5)
        noise = torch.randn(B, ch, size, size, generator=g, dtype=torch.float64)
        t = torch.tensor(sp["t"])
        xt = sched.add_noise(x0, noise, t)
        a = ab[t].view(-1, 1, 1, 1)
        tgt = {"epsilon": noise, "sample": x0, "v_prediction": a.sqrt() * noise - (1 - a).sqrt() * x0}[sp["pred"]]
        # 文字：非空走 text_emb；空 caption 走 text_null_emb（長度 1 的序列）。同一批的長度需一致
        enc = []
        for tk in sp["toks"]:
            enc.append(emb(torch.tensor(tk)) if tk else null.view(1, d))
        enc = torch.stack(enc)
        for p in prm.values():
            p.grad = None
        out = m(hidden_states=xt, encoder_hidden_states=enc, timestep=t).sample
        # 沒用到 null 嵌入的批次：torch 的 AdamW 會略過 grad 為 None 的參數（連權重衰減也不做）；移植版每步都更新全部參數，所以讓 null 嵌入與文字嵌入表的梯度是零而不是 None
        loss = torch.nn.functional.mse_loss(out, tgt) + 0.0 * null.sum() + 0.0 * emb.weight.sum()
        loss.backward()
        grads = {n: flat(p.grad) if p.grad is not None else [0.0] * p.numel() for n, p in prm.items()}
        # 一步 AdamW（torch.optim.AdamW 預設 β、ε、wd 0.01；lr 1e-3），在複本上做，不動原權重
        keep = {n: p.detach().clone() for n, p in prm.items()}
        opt = torch.optim.AdamW(list(prm.values()), lr=1e-3)
        opt.step()
        after = {n: flat(p) for n, p in prm.items()}
        with torch.no_grad():
            for n, p in prm.items():
                p.copy_(keep[n])
        opt.state.clear()
        hwc = lambda z: flat(z.permute(0, 2, 3, 1))
        cases.append({"pred": sp["pred"], "toks": sp["toks"], "t": sp["t"], "B": B, "x0": hwc(x0), "noise": hwc(noise), "xt": hwc(xt),
                      "target": hwc(tgt), "out": hwc(out), "loss": loss.item(), "grads": grads, "after_adamw": after})
    pos = flat(m.pos_embed.pos_embed)
    o = {"cfg": {"heads": heads, "hd": hd, "L": layers, "size": size, "C": ch, "P": P, "vocab": VOCAB, "seed": seed, "T": 100,
                 "dtype": "float64", "lr": 1e-3},
         "shapes": {n: list(p.shape) for n, p in prm.items()}, "state_dict": sd0, "pos": pos, "cases": cases,
         "note": "python vendored 版（diffusers 0.35.2 原樣，float64）；影像為 HWC（由 NCHW 轉）；loss＝MSE（整批元素平均）；after_adamw＝一步 AdamW（lr 1e-3，預設 β、ε、wd）後的權重"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(o, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.normpath(os.path.join(HERE, "..", "fixtures", "diffusion_port")))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    oracle(os.path.join(a.out_dir, "oracle.json"))
    s = init_stats(os.path.join(a.out_dir, "init_stats.json"))
    print("ok", len(s["stats"]), "個張量")
