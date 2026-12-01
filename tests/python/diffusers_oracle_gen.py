# 狀態（2026-12-01）：已執行（diffusers 0.35.2、torch 2.9.1+cpu、Python 3.13.14，Windows 11），fixtures 在 tests/fixtures/diffusion_oracle/。檢查：fixture 的前向輸出與 vendor 模型逐元素相同（最大絕對差 0.0）。
"""移植用 oracle：固定種子下，diffusers 原樣的 PixArt 交叉注意力轉換器、DDPM 訓練與 DDIM 取樣的中間值。

產物（寫到 --out-dir，預設 js-offline-training-studio/tests/fixtures/diffusion_oracle/）：
  manifest.json       版本（diffusers、torch、python）、設定、每個參數的名稱與形狀、各 fixture 的說明與容差
  weights.json        固定種子初始化的全部參數（名稱→扁平陣列，列優先，float32 精度的十進位）
  forward.json        固定輸入（x_t、時間步、條件詞元）下的模型輸出（ε、x0 或 v 三種目標都存模型原始輸出）
  schedule.json       DDPM 排程（線性與 squaredcos_cap_v2）的 ᾱ，與 add_noise 的結果
  loss.json           固定目標下的 MSE 損失，與指定參數的一步梯度（AdamW 之前的梯度）
  ddim.json           DDIM（η＝0）取樣的每一步：時間步、ᾱ、模型輸出、轉成 ε、更新後的 x
  ema.json            EMA 一步更新前後的值（decay 0.999）

為什麼要 oracle：移植端（JS／WebGPU）逐項對拍時，需要 diffusers 的標準答案；不要在移植端重新猜排程公式。
本腳本只產生 oracle，不是產品依賴。

用法（在 tw_stock_db\\ai-temp\\diffusers-env 的 Python）：
  python diffusers_oracle_gen.py [--out-dir <目錄>] [--layers 1]
  fixture 用的層數預設 1（比訓練配方的 4 層小，方便移植端對拍）；其他設定與訓練配方相同。
"""
import argparse
import json
import math
import os
import platform

import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.models import PixArtTransformer2DModel

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "fixtures", "diffusion_oracle"))
SIZE, CH, EMB = 16, 3, 64
NULL_TOK = 12
VOCAB = 13
GRAD_NAMES = ["pos_embed.proj.weight", "proj_out_2.weight", "transformer_blocks.0.attn1.to_q.weight",
              "transformer_blocks.0.attn2.to_k.weight"]


def build(layers, seed):
    torch.manual_seed(seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=4, attention_head_dim=16, in_channels=CH, out_channels=CH,
        num_layers=layers, dropout=0.0, cross_attention_dim=EMB, caption_channels=EMB,
        attention_bias=True, sample_size=SIZE, patch_size=2, activation_fn="gelu-approximate",
        norm_type="ada_norm_single", norm_elementwise_affine=False, norm_eps=1e-6,
        use_additional_conditions=False,
    )
    emb = torch.nn.Embedding(VOCAB, EMB)
    torch.nn.init.normal_(emb.weight, std=0.1)
    return m, emb


def flat(t):
    return [float(v) for v in t.detach().reshape(-1).to(torch.float32).tolist()]


def to_eps(out, x_t, ab, pred):
    if pred == "epsilon":
        return out
    if pred == "sample":
        return (x_t - math.sqrt(ab) * out) / math.sqrt(1 - ab)
    if pred == "v_prediction":
        return math.sqrt(ab) * out + math.sqrt(1 - ab) * x_t
    raise ValueError(pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    versions = {"diffusers": __import__("diffusers").__version__, "torch": torch.__version__,
                "python": platform.python_version(), "platform": platform.platform()}
    model, emb = build(a.layers, a.seed)
    model.eval(); emb.eval()

    # 1. 權重（固定種子）
    weights = {}
    for name, p in list(model.state_dict().items()) + [("emb." + k, v) for k, v in emb.state_dict().items()]:
        weights[name] = {"shape": list(p.shape), "data": flat(p)}
    with open(os.path.join(a.out_dir, "weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights, f)

    # 2. 固定輸入與前向
    g = torch.Generator().manual_seed(123)
    x = torch.randn(2, CH, SIZE, SIZE, generator=g)
    t = torch.tensor([37, 812], dtype=torch.long)
    toks = torch.tensor([[0, 6, 9], [NULL_TOK, NULL_TOK, NULL_TOK]])
    with torch.no_grad():
        out = model(hidden_states=x, encoder_hidden_states=emb(toks), timestep=t).sample
    with open(os.path.join(a.out_dir, "forward.json"), "w", encoding="utf-8") as f:
        json.dump({"x": {"shape": list(x.shape), "data": flat(x)}, "t": t.tolist(), "tokens": toks.tolist(),
                   "out": {"shape": list(out.shape), "data": flat(out)}}, f)

    # 3. 排程與 add_noise
    sched_out = {}
    for beta in ["linear", "squaredcos_cap_v2"]:
        s = DDPMScheduler(num_train_timesteps=1000, beta_schedule=beta, beta_start=1e-4, beta_end=0.02,
                          prediction_type="epsilon")
        sched_out[beta] = {"alphas_cumprod": flat(s.alphas_cumprod.to(torch.float64)), "betas": flat(s.betas.to(torch.float64))}
    s = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                      prediction_type="epsilon")
    noise = torch.randn(2, CH, SIZE, SIZE, generator=torch.Generator().manual_seed(7))
    x0 = torch.randn(2, CH, SIZE, SIZE, generator=torch.Generator().manual_seed(8))
    noisy = s.add_noise(x0, noise, t)
    sched_out["add_noise"] = {"x0": flat(x0), "noise": flat(noise), "t": t.tolist(), "out": flat(noisy)}
    with open(os.path.join(a.out_dir, "schedule.json"), "w", encoding="utf-8") as f:
        json.dump(sched_out, f)

    # 4. 損失與一步梯度（三種目標）
    loss_out = {}
    ab_all = s.alphas_cumprod.to(torch.float32)
    for pred in ["epsilon", "sample", "v_prediction"]:
        model.zero_grad(set_to_none=True); emb.zero_grad(set_to_none=True)
        ab_t = ab_all[t]
        xt = s.add_noise(x0, noise, t)
        if pred == "epsilon":
            tgt = noise
        elif pred == "sample":
            tgt = x0
        else:
            tgt = ab_t.sqrt().view(-1, 1, 1, 1) * noise - (1 - ab_t).sqrt().view(-1, 1, 1, 1) * x0
        o = model(hidden_states=xt, encoder_hidden_states=emb(toks), timestep=t).sample
        loss = torch.nn.functional.mse_loss(o, tgt)
        loss.backward()
        named = dict(model.named_parameters())
        grads = {k: flat(named[k].grad) for k in GRAD_NAMES if k in named and named[k].grad is not None}
        grads["emb.weight"] = flat(emb.weight.grad)
        loss_out[pred] = {"loss": float(loss.item()), "grad": grads,
                          "target": flat(tgt), "pred_out": flat(o)}
    with open(os.path.join(a.out_dir, "loss.json"), "w", encoding="utf-8") as f:
        json.dump(loss_out, f)

    # 5. EMA 一步
    decay = 0.999
    p0 = torch.tensor(flat(next(model.parameters())))
    cur = p0 * 0.5 + 0.01                       # 假設這一步訓練後的權重（固定）
    ema_after = decay * p0 + (1 - decay) * cur  # EMA 更新式：ema ← d·ema + (1−d)·θ
    ema_out = {"decay": decay, "ema_before": p0.tolist(), "theta_current": cur.tolist(), "ema_after": ema_after.tolist()}
    with open(os.path.join(a.out_dir, "ema.json"), "w", encoding="utf-8") as f:
        json.dump(ema_out, f)

    # 6. DDIM 取樣中間值（η＝0，5 步，從固定雜訊；sample、v、ε 各一條）
    ddim = {}
    for pred in ["epsilon", "sample", "v_prediction"]:
        sch = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                            prediction_type="epsilon", set_alpha_to_one=False)
        sch.set_timesteps(5)
        ab_s = sch.alphas_cumprod.to(torch.float32)
        xs = torch.randn(1, CH, SIZE, SIZE, generator=torch.Generator().manual_seed(99))
        toks1 = torch.tensor([[1, 7, 10]])
        steps = []
        cur = xs.clone()
        with torch.no_grad():
            for tt in sch.timesteps:
                ti = int(tt)
                tb = torch.tensor([ti], dtype=torch.long)
                ab = float(ab_s[ti])
                o = model(hidden_states=cur, encoder_hidden_states=emb(toks1), timestep=tb).sample
                e = to_eps(o, cur, ab, pred)
                nxt = sch.step(e, tt, cur).prev_sample
                steps.append({"t": ti, "alpha_bar": ab, "model_out": flat(o), "eps": flat(e), "x_in": flat(cur), "x_out": flat(nxt)})
                cur = nxt
        ddim[pred] = {"timesteps": [int(v) for v in sch.timesteps], "steps": steps}
    with open(os.path.join(a.out_dir, "ddim.json"), "w", encoding="utf-8") as f:
        json.dump(ddim, f)

    manifest = {"versions": versions, "layers": a.layers, "seed": a.seed,
                "config": {"num_attention_heads": 4, "attention_head_dim": 16, "in_channels": CH, "out_channels": CH,
                           "cross_attention_dim": EMB, "caption_channels": EMB, "sample_size": SIZE, "patch_size": 2,
                           "norm_type": "ada_norm_single", "norm_elementwise_affine": False, "norm_eps": 1e-6,
                           "activation_fn": "gelu-approximate", "attention_bias": True, "use_additional_conditions": False,
                           "vocab": VOCAB, "null_token": NULL_TOK, "T": 1000, "ddim_steps_fixture": 5, "ema_decay": 0.999},
                "note": "fixture 用 layers＝1；訓練配方為 layers＝4。權重全部為 float32 精度。",
                "tolerances": {"forward": "max abs 1e-4", "loss": "rel 1e-5", "grad": "max abs 1e-4", "ddim_step": "max abs 1e-4"},
                "params": {k: v["shape"] for k, v in weights.items()}}
    with open(os.path.join(a.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("oracle 寫出", a.out_dir, json.dumps(versions, ensure_ascii=False))


if __name__ == "__main__":
    main()
