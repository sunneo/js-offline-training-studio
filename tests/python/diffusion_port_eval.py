# 狀態（2026-12-01）：首次評估 KeyError（EMA 鍵前綴，已修）；sample seed1 的重跑待完成。
"""移植版訓練完成後的判定：用 vendor/diffusers_port 的模型與排程取樣，再以 judgeShapeImage 判定。

組別：
  train  ：42 組見過的組合（每組 4 個樣本）
  tune   ：調參留出 6 組（每組 4 個樣本）
  final  ：最終留出 6 組（每組 4 個樣本）。只在 --split final 時取樣，且只能在配方與步數寫進 PLAN 之後跑。
權重：檢查點目錄（diffusion_port.py 存的 stepXXXXXXXX）內的 model.*、emb.weight、ema.*。
取樣：DDIM 50 步（η＝0），不引導（w＝0）。初始雜訊由 (種子, 組, 樣本序號) 決定。
輸出：judge_<split>_<權重>.json、summary_<split>_<權重>.json，與取樣的 samples 檔。

用法（在 ai-temp\\diffusers-env 的 Python，但只 import vendor，不 import pip diffusers）：
  python diffusion_port_eval.py --ckpt-dir <run-dir> --shapes <shapes.json> --split train,tune --weights ema,raw --out-dir <目錄>
"""
import argparse
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python"))
sys.path.insert(0, os.path.join(JS, "python", "vendor"))

import diffusion_ckpt as DCK  # noqa: E402
import diffusion_port as DP  # noqa: E402
from diffusers_port.scheduling_ddim import DDIMScheduler  # noqa: E402

SIZE, CH = 16, 3
NULL_TOK = DP.NULL_TOK


def latest_ckpt(run_dir):
    d = DCK.latest_complete(run_dir)
    if d is None:
        raise SystemExit("沒有完整的檢查點：" + run_dir)
    return d


def load_model(ckpt_dir, weights, seed, fp_args):
    """weights：raw（model.*）或 ema（ema.*）。回傳 (model, emb)。"""
    fp_hash, fp_fields = DP.fingerprint(fp_args, fp_args.n_items)
    ck, P, _, _ = DCK.load_ckpt(ckpt_dir, fp_hash, fp_fields)
    model, emb = DP.build(seed)
    names = [n for n, _ in model.named_parameters()]
    with torch.no_grad():
        for i, n in enumerate(names):
            src = P[("ema." if weights == "ema" else "") + "model." + n]
            pm = dict(model.named_parameters())[n]
            pm.copy_(src.reshape(pm.shape))
        emb.weight.copy_(P[("ema." if weights == "ema" else "") + "emb.weight"].reshape(emb.weight.shape))
    model.eval(); emb.eval()
    return model, emb, int(ck["step"])


def token_of(c):
    return [DP.TOKEN[c["color"]], DP.TOKEN[c["kind"]], DP.TOKEN[c["pos"]]]


def groups(S, split):
    if split == "train":
        return S["train"]
    if split == "tune":
        return S["tune"]
    if split == "final":
        return S["final"]
    raise ValueError(split)


@torch.no_grad()
def sample(model, emb, items, pred, seed, per=4, ddim_steps=50, T=1000, beta="linear"):
    sch = DDIMScheduler(num_train_timesteps=T, beta_schedule=beta, beta_start=1e-4, beta_end=0.02,
                        prediction_type="epsilon", set_alpha_to_one=False)
    sch.set_timesteps(ddim_steps)
    ab_all = sch.alphas_cumprod.to(torch.float32)
    noise, toks, meta = [], [], []
    for pi, c in enumerate(items):
        for k in range(per):
            g = torch.Generator().manual_seed(seed * 10007 + pi * 10 + k)
            noise.append(torch.randn((CH, SIZE, SIZE), generator=g))
            toks.append(token_of(c))
            meta.append(pi)
    x = torch.stack(noise)
    toks = torch.tensor(toks)
    for t in sch.timesteps:
        ti = int(t)
        tb = torch.full((x.shape[0],), ti, dtype=torch.long)
        ab = float(ab_all[ti])
        out = model(hidden_states=x, encoder_hidden_states=emb(toks), timestep=tb).sample
        if pred == "epsilon":
            eps = out
        elif pred == "sample":
            eps = (x - ab ** 0.5 * out) / ((1 - ab) ** 0.5)
        else:  # v_prediction
            eps = ab ** 0.5 * out + (1 - ab) ** 0.5 * x
        x = sch.step(eps, t, x).prev_sample
    samples = []
    for i in range(x.shape[0]):
        c = items[meta[i]]
        samples.append({"label": meta[i], "text": c.get("text", ""), "color": c["color"], "kind": c["kind"],
                        "pos": c["pos"], "image": x[i].permute(1, 2, 0).reshape(-1).tolist()})
    return samples


def judge(samples, path_base, shapes):
    sp = path_base + ".samples.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump({"samples": samples, "size": SIZE}, f)
    jp = path_base + ".judge.json"
    r = subprocess.run(["node", os.path.join(HERE, "diffusers_shape_judge.js"), sp, jp, shapes],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("判定失敗：" + r.stderr)
    with open(jp, encoding="utf-8") as f:
        j = json.load(f)
    return {k: j[k] for k in ["n", "all", "color", "shape", "pos"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, help="diffusion_port.py 的 run-dir")
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="train,tune")
    ap.add_argument("--weights", default="ema,raw")
    ap.add_argument("--seed", type=int, default=1, help="模型的訓練種子（決定架構與 emb 的初始化形狀）")
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--pred", default="sample", choices=["epsilon", "sample", "v_prediction"])
    ap.add_argument("--beta", default="linear")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    S = json.load(open(a.shapes, encoding="utf-8"))
    fa = argparse.Namespace(T=1000, beta=a.beta, pred=a.pred, lr=1e-4, batch=16, cond_drop=0.1, ema=0.999,
                            seed=a.seed)
    fa.n_items = len(S["train"])
    d = latest_ckpt(a.ckpt_dir)
    results = {}
    for w in a.weights.split(","):
        model, emb, step = load_model(d, w, a.seed, fa)
        for sp in a.split.split(","):
            items = groups(S, sp)
            samples = sample(model, emb, items, a.pred, a.sample_seed, beta=a.beta)
            base = os.path.join(a.out_dir, f"{sp}_{w}_step{step}")
            res = judge(samples, base, a.shapes)
            results[f"{sp}/{w}"] = {"step": step, **res}
            print(f"[{sp} {w} step{step}] 整句 {res['all']}/{res['n']}｜顏色 {res['color']}｜形狀 {res['shape']}｜位置 {res['pos']}", flush=True)
    with open(os.path.join(a.out_dir, f"summary_{a.split.replace(',', '+')}_{a.weights.replace(',', '+')}.json"), "w", encoding="utf-8") as f:
        json.dump({"ckpt_dir": d, "pred": a.pred, "beta": a.beta, "seed": a.seed, "results": results}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
