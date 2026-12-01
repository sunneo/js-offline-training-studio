"""C 層（端到端）參考：Python 原樣版（python/vendor/diffusers_port，diffusers 0.35.2 原樣）訓練形狀文字條件模型，同時把「每步的資料」與「初始權重」「最終權重」傾倒成二進位檔，
讓 JS 移植版（CPU 與 GPU）用同一組初始權重、同一批次順序（同樣的索引、時間步、丟條件遮罩、雜訊）逐步對拍。

配方（與 tests/python/diffusers_shape_text.py 相同）：x0 預測（prediction_type=sample）、β 線性、T＝1000、AdamW lr 1e-4（預設 wd 0.01、無梯度裁剪）、批次 16、EMA（vendored EMAModel，decay 0.999）、
PixArt p2／4 頭／每頭 16／4 層、13 詞條件（顏色、形狀、位置各一詞，空詞＝id 12，訓練時以 0.1 機率整句換成空詞）。步數由 --steps 決定（縮小規模，見 PLAN）。
用法（tw_stock_db/ai-temp/diffusers-env 的 Python）：python ref_train.py --shapes <shapes.json> --out-dir <目錄> --steps 1000 --seed 1
輸出：init.json／init.bin、data.json／data.bin、loss_py.json、raw.json／raw.bin、ema.json／ema.bin、timing.json
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python", "vendor"))
from diffusers_port.ema import EMAModel  # noqa: E402
from diffusers_port.pixart_transformer_2d import PixArtTransformer2DModel  # noqa: E402
from diffusers_port.scheduling_ddpm import DDPMScheduler  # noqa: E402

SIZE, CH, EMB, VOCAB, NULL_TOK = 16, 3, 64, 13, 12
COLORS = ["紅色", "藍色", "綠色", "黃色", "紫色", "橘色"]
KINDS = ["圓形", "方形", "三角形"]
POS = ["左邊", "中間", "右邊"]
TOKEN = {w: i for i, w in enumerate(COLORS + KINDS + POS)}


def build(seed):
    torch.manual_seed(seed)
    m = PixArtTransformer2DModel(
        num_attention_heads=4, attention_head_dim=16, in_channels=CH, out_channels=CH, num_layers=4, dropout=0.0,
        cross_attention_dim=EMB, caption_channels=EMB, attention_bias=True, sample_size=SIZE, patch_size=2,
        activation_fn="gelu-approximate", norm_type="ada_norm_single", norm_elementwise_affine=False, norm_eps=1e-6,
        use_additional_conditions=False)
    emb = torch.nn.Embedding(VOCAB, EMB)
    torch.nn.init.normal_(emb.weight, std=0.1)
    return m, emb


def named(m, emb):
    out = [(n, p) for n, p in m.named_parameters()]
    out.append(("text_emb.weight", emb.weight))
    return out


def export(prefix, items):
    """items：[(名稱, 張量)] → prefix.json（名稱、形狀、偏移）＋prefix.bin（float32 小端）"""
    man, off, chunks = [], 0, []
    for n, t in items:
        a = t.detach().to(torch.float32).contiguous().numpy().reshape(-1)
        man.append({"name": n, "shape": list(t.shape), "offset": off, "length": int(a.size)})
        off += int(a.size)
        chunks.append(a)
    with open(prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(man, f)
    np.concatenate(chunks).astype("<f4").tofile(prefix + ".bin")


def main():
    torch.set_num_threads(int(os.environ.get("FA_TORCH_THREADS", "0")) or torch.get_num_threads())
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cond-drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.shapes, encoding="utf-8") as f:
        S = json.load(f)
    x_all = torch.tensor([c["image"] for c in S["train"]], dtype=torch.float32).reshape(-1, SIZE, SIZE, CH).permute(0, 3, 1, 2).contiguous()
    t_all = torch.tensor([[TOKEN[c["color"]], TOKEN[c["kind"]], TOKEN[c["pos"]]] for c in S["train"]])
    model, emb = build(a.seed)
    nm = named(model, emb)
    params = [p for _, p in nm]
    export(os.path.join(a.out_dir, "init"), nm)
    opt = torch.optim.AdamW(params, lr=a.lr)
    ema = EMAModel(params, decay=a.ema)
    sched = DDPMScheduler(num_train_timesteps=a.T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02, prediction_type="sample")
    model.train()
    losses, B = [], a.batch
    idx_f, t_f, drop_f, noise_f = [], [], [], []
    t0 = time.time()
    for step in range(a.steps):
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        idx = torch.randint(0, x_all.shape[0], (B,), generator=g)
        t = torch.randint(0, a.T, (B,), generator=g)
        noise = torch.randn((B, CH, SIZE, SIZE), generator=g)
        drop = torch.rand(B, generator=g) < a.cond_drop
        idx_f.append(idx.numpy().astype("<i4")); t_f.append(t.numpy().astype("<i4")); drop_f.append(drop.numpy().astype("<i4"))
        noise_f.append(noise.permute(0, 2, 3, 1).contiguous().numpy().astype("<f4"))
        toks = t_all[idx].clone()
        toks[drop] = NULL_TOK
        x0 = x_all[idx]
        x_t = sched.add_noise(x0, noise, t)
        out = model(hidden_states=x_t, encoder_hidden_states=emb(toks), timestep=t).sample
        loss = torch.nn.functional.mse_loss(out, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.step(params)
        losses.append(float(loss.item()))
        if (step + 1) % 100 == 0:
            print(json.dumps({"step": step + 1, "loss": losses[-1], "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    wall = time.time() - t0
    with open(os.path.join(a.out_dir, "data.json"), "w", encoding="utf-8") as f:
        json.dump({"steps": a.steps, "batch": B, "T": a.T, "seed": a.seed, "layout": "per step: idx int32[B], t int32[B], drop int32[B], noise float32[B*16*16*3] (HWC)", "pred": "sample"}, f)
    with open(os.path.join(a.out_dir, "data.bin"), "wb") as f:
        for s in range(a.steps):
            f.write(idx_f[s].tobytes()); f.write(t_f[s].tobytes()); f.write(drop_f[s].tobytes()); f.write(noise_f[s].tobytes())
    with open(os.path.join(a.out_dir, "loss_py.json"), "w") as f:
        json.dump(losses, f)
    export(os.path.join(a.out_dir, "raw"), nm)
    export(os.path.join(a.out_dir, "ema"), [(n, s) for (n, _), s in zip(nm, ema.shadow_params)])
    with open(os.path.join(a.out_dir, "timing.json"), "w") as f:
        json.dump({"steps": a.steps, "wall_s": wall, "ms_per_step": 1000 * wall / a.steps, "torch": torch.__version__, "threads": torch.get_num_threads(), "device": "cpu"}, f)
    print("done", a.steps, "steps", round(wall, 1), "s")


if __name__ == "__main__":
    main()
