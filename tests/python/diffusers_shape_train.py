"""形狀影像的 diffusers 基準：類別條件 DiT（DiTTransformer2DModel）＋DDPM 訓練＋DDIM 取樣（可選無分類器引導）。

這是重寫的版本（原腳本在另一台機器、不在 repo）。依接手文件描述的設定：
  種子 1、ε 預測（可選 sample／v_prediction）、線性 β（可選 squaredcos_cap_v2）、lr 1e-4、批次 16、
  25000 次更新、42 類別標籤、DDIM 50 步、EMA、無分類器引導 w=3 需要空類別。
本檔沒有的（原腳本的細節，這裡自己定，並在結果中註明）：
  - 模型大小：patch 2、4 頭、每頭 16 維（d＝64）、4 層、輸出 3 通道。
  - 訓練時間步總數 T＝1000（diffusers 預設）。
  - 空類別的訓練比例 0.1（標籤 42 為空類別；引導要用到）。
  - EMA 衰減 0.999（每步更新）。
  - 取樣：42 組各取 4 個樣本，共 168 個，初始雜訊由 (種子, 組, 樣本序號) 決定，所以不同權重與不同引導設定用同一批初始雜訊。
資料與判定：資料來自 tests/python/diffusers_shape_data.js（由 core/guided_entry.js 的 drawShapePairs 產生），
判定來自 tests/python/diffusers_shape_judge.js（用 core/guided_entry.js 的 judgeShapeImage）。

用法（在 tw_stock_db\\ai-temp\\diffusers-env 的 Python 跑，不要用全域 Python 安裝套件）：
  python diffusers_shape_train.py --run-dir <目錄> --seed 1 --pred epsilon --beta linear --steps 25000
  python diffusers_shape_train.py --run-dir <目錄> --sample-only --ema-sampling-only 等，見 --help。
續訓：run-dir 內有 ckpt.pt 就從它接續（每 --ckpt-every 步存一次，原子寫入）。
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.models.transformers.dit_transformer_2d import DiTTransformer2DModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_JS = os.path.normpath(os.path.join(HERE, "..", ".."))
NULL_LABEL = 42          # 42 類別以外的第 43 個標籤＝空類別（引導用）
N_CLASSES = 42
SIZE = 16
CH = 3


def build_model(seed):
    torch.manual_seed(seed)
    m = DiTTransformer2DModel(
        num_attention_heads=4, attention_head_dim=16, in_channels=CH, out_channels=CH,
        num_layers=4, dropout=0.0, attention_bias=True, sample_size=SIZE, patch_size=2,
        activation_fn="gelu-approximate", num_embeds_ada_norm=N_CLASSES + 1,
        norm_type="ada_norm_zero", norm_elementwise_affine=False, norm_eps=1e-5,
    )
    return m


def load_shapes(path):
    with open(path, encoding="utf-8") as f:
        S = json.load(f)
    x = torch.tensor([c["image"] for c in S["train"]], dtype=torch.float32)  # (42, 768) 列優先、通道相鄰
    x = x.reshape(-1, SIZE, SIZE, CH).permute(0, 3, 1, 2).contiguous()        # (42, 3, 16, 16)
    return S, x


def to_eps(out, x_t, ab, pred):
    """把模型輸出換成 ε（取樣引導要在 ε 空間混合）。"""
    if pred == "epsilon":
        return out
    if pred == "sample":
        return (x_t - math.sqrt(ab) * out) / math.sqrt(1 - ab)
    if pred == "v_prediction":
        return math.sqrt(ab) * out + math.sqrt(1 - ab) * x_t
    raise ValueError(pred)


def train_target(x0, noise, ab_t, pred):
    if pred == "epsilon":
        return noise
    if pred == "sample":
        return x0
    if pred == "v_prediction":
        return ab_t.sqrt().view(-1, 1, 1, 1) * noise - (1 - ab_t).sqrt().view(-1, 1, 1, 1) * x0
    raise ValueError(pred)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(a, shapes_x):
    run = a.run_dir
    os.makedirs(run, exist_ok=True)
    ck_path = os.path.join(run, "ckpt.pt")
    model = build_model(a.seed)
    ema = build_model(a.seed)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    step = 0
    elapsed_prev = 0.0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["cfg"] != cfg_dict(a):
            raise SystemExit("設定與檢查點不符，拒絕續訓：" + json.dumps(ck["cfg"], ensure_ascii=False))
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]; elapsed_prev = ck.get("elapsed", 0.0)
        print(f"從檢查點續訓：step {step}", flush=True)
    sched = DDPMScheduler(num_train_timesteps=a.T, beta_schedule=a.beta, beta_start=1e-4, beta_end=0.02,
                          prediction_type=a.pred)
    ab_all = sched.alphas_cumprod.to(torch.float32)
    log = open(os.path.join(run, "train_log.jsonl"), "a", encoding="utf-8")
    t0 = time.time()
    model.train()
    while step < a.steps:
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        idx = torch.randint(0, shapes_x.shape[0], (a.batch,), generator=g)
        t = torch.randint(0, a.T, (a.batch,), generator=g)
        noise = torch.randn((a.batch, CH, SIZE, SIZE), generator=g)
        drop = torch.rand(a.batch, generator=g) < a.label_drop
        labels = torch.where(drop, torch.full_like(idx, NULL_LABEL), idx)
        x0 = shapes_x[idx]
        x_t = sched.add_noise(x0, noise, t)
        tgt = train_target(x0, noise, ab_all[t], a.pred)
        out = model(hidden_states=x_t, timestep=t, class_labels=labels).sample
        loss = torch.nn.functional.mse_loss(out, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
        step += 1
        if step % 100 == 0 or step == a.steps:
            rec = {"step": step, "loss": round(loss.item(), 6), "elapsed_s": round(elapsed_prev + time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "step": step, "cfg": cfg_dict(a), "elapsed": elapsed_prev + time.time() - t0}, ck_path)
    log.close()
    elapsed = elapsed_prev + time.time() - t0
    torch.save(model.state_dict(), os.path.join(run, "raw.pt"))
    torch.save(ema.state_dict(), os.path.join(run, "ema.pt"))
    info = {"steps": step, "train_wall_s_total_including_resumed": round(elapsed, 1),
            "machine": machine_info(), "cfg": cfg_dict(a), "torch": torch.__version__}
    with open(os.path.join(run, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("訓練完成", json.dumps(info, ensure_ascii=False), flush=True)


def cfg_dict(a):
    return {"seed": a.seed, "pred": a.pred, "beta": a.beta, "lr": a.lr, "batch": a.batch, "steps": a.steps,
            "T": a.T, "label_drop": a.label_drop, "ema": a.ema, "model": "DiT p2 h4 hd16 L4"}


def machine_info():
    return {"os": platform.platform(), "cpu": platform.processor(), "logical_cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "gpu": "none (CPU only)"}


@torch.no_grad()
def sample(a, weights_path, shapes, guid, tag):
    """DDIM（η＝0）取樣：每組 4 個樣本（共 42×4＝168），guid＝0 為不引導，>0 為無分類器引導。"""
    model = build_model(a.seed)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    sch = DDIMScheduler(num_train_timesteps=a.T, beta_schedule=a.beta, beta_start=1e-4, beta_end=0.02,
                        prediction_type="epsilon", set_alpha_to_one=False)
    sch.set_timesteps(a.ddim_steps)
    ab_all = sch.alphas_cumprod.to(torch.float32)
    labels_all, gens, noise_list = [], [], []
    for lab in range(N_CLASSES):
        for k in range(a.per_prompt):
            g = torch.Generator().manual_seed(a.seed * 10007 + lab * 10 + k)
            noise_list.append(torch.randn((CH, SIZE, SIZE), generator=g))
            labels_all.append(lab)
    x = torch.stack(noise_list)
    labels = torch.tensor(labels_all)
    null = torch.full_like(labels, NULL_LABEL)
    for t in sch.timesteps:
        tb = torch.full((x.shape[0],), int(t), dtype=torch.long)
        ab = float(ab_all[int(t)])
        out_c = model(hidden_states=x, timestep=tb, class_labels=labels).sample
        eps = to_eps(out_c, x, ab, a.pred)
        if guid > 0:
            out_u = model(hidden_states=x, timestep=tb, class_labels=null).sample
            eps_u = to_eps(out_u, x, ab, a.pred)
            eps = eps_u + guid * (eps - eps_u)
        x = sch.step(eps, t, x).prev_sample
    samples = [{"label": labels_all[i], "image": x[i].permute(1, 2, 0).reshape(-1).tolist()} for i in range(x.shape[0])]
    path = os.path.join(a.run_dir, f"samples_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"samples": samples, "size": SIZE, "weights": os.path.basename(weights_path), "guid": guid,
                   "ddim_steps": a.ddim_steps, "pred": a.pred, "beta": a.beta, "seed": a.seed}, f)
    judge_out = os.path.join(a.run_dir, f"judge_{tag}.json")
    cmd = ["node", os.path.join(HERE, "diffusers_shape_judge.js"), path, judge_out, a.shapes]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    print(f"[{tag}] " + (r.stdout.strip() or r.stderr.strip()), flush=True)
    return judge_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--shapes", default=None, help="diffusers_shape_data.js 輸出的 json")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pred", default="epsilon", choices=["epsilon", "sample", "v_prediction"])
    ap.add_argument("--beta", default="linear", choices=["linear", "squaredcos_cap_v2"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--label-drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--sample-only", action="store_true", help="不訓練，只用 raw.pt／ema.pt 取樣與判定")
    ap.add_argument("--sample-variants", default="raw:0,raw:3,ema:0,ema:3",
                    help="權重種類:引導係數，逗號分隔")
    a = ap.parse_args()
    if a.shapes is None:
        a.shapes = os.path.join(os.path.dirname(a.run_dir), "shapes.json")
    if not os.path.exists(a.shapes):
        raise SystemExit("缺少資料檔 " + a.shapes + "（先跑 node tests/python/diffusers_shape_data.js）")
    S, shapes_x = load_shapes(a.shapes)
    if not a.sample_only:
        train(a, shapes_x)
    for v in a.sample_variants.split(","):
        w, g = v.split(":")
        weights = os.path.join(a.run_dir, ("raw.pt" if w == "raw" else "ema.pt"))
        if not os.path.exists(weights):
            print("缺權重 " + weights + "，跳過", flush=True)
            continue
        sample(a, weights, S, float(g), f"{w}_w{g}_ddim{a.ddim_steps}")


if __name__ == "__main__":
    main()
