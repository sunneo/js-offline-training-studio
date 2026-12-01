"""C 層取樣（Python 原樣版）：載入一組權重（ref_train.py／js_cpu_train.js／GPU 頁輸出的 json＋bin，diffusers 鍵名），
用 vendored 的 DDIMScheduler（x0 預測、T＝1000、50 步、η＝0、不引導＝只用條件）從「同一批初始雜訊」取樣，輸出判定器格式的 json。
同一批提示與雜訊：調參留出組（tune）6 組 × 8 張，加訓練組 42 組 × 1 張；雜訊由本檔以固定種子產生並存成 samples_in.json／noise_s.bin（已存在就沿用，JS 取樣讀同一份）。
用法：python sample_py.py --shapes <shapes.json> --weights <前綴> --out <輸出.json> --work-dir <放 samples_in／noise_s 的目錄>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_train import SIZE, CH, TOKEN, build, named  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "python", "vendor"))
from diffusers_port.scheduling_ddim import DDIMScheduler  # noqa: E402


def ensure_inputs(shapes, work):
    pin, nb = os.path.join(work, "samples_in.json"), os.path.join(work, "noise_s.bin")
    if os.path.exists(pin) and os.path.exists(nb):
        return json.load(open(pin, encoding="utf-8"))
    S = json.load(open(shapes, encoding="utf-8"))
    items = []
    for sp, lst, per in (("tune", S["tune"], 8), ("train", S["train"], 1)):
        for pi, c in enumerate(lst):
            for k in range(per):
                items.append({"split": sp, "label": c["label"], "text": c["text"], "color": c["color"], "kind": c["kind"], "pos": c["pos"],
                              "tok": [TOKEN[c["color"]], TOKEN[c["kind"]], TOKEN[c["pos"]]], "k": k})
    g = torch.Generator().manual_seed(20241201)
    noise = torch.randn((len(items), CH, SIZE, SIZE), generator=g).permute(0, 2, 3, 1).contiguous().numpy().astype("<f4")
    noise.tofile(nb)
    json.dump({"items": items, "T": 1000, "ddim_steps": 50, "pred": "sample", "guidance": "none (conditional only)"}, open(pin, "w", encoding="utf-8"), ensure_ascii=False)
    return json.load(open(pin, encoding="utf-8"))


def load_weights(prefix, model, emb):
    man = json.load(open(prefix + ".json")); buf = np.fromfile(prefix + ".bin", dtype="<f4")
    nm = dict(named(model, emb))
    with torch.no_grad():
        for m in man:
            nm[m["name"]].copy_(torch.from_numpy(buf[m["offset"]:m["offset"] + m["length"]].reshape(m["shape"]).copy()))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("FA_TORCH_THREADS", "0")) or torch.get_num_threads())
    meta = ensure_inputs(a.shapes, a.work_dir)
    items = meta["items"]
    noise = np.fromfile(os.path.join(a.work_dir, "noise_s.bin"), dtype="<f4").reshape(len(items), SIZE, SIZE, CH)
    x = torch.from_numpy(noise.copy()).permute(0, 3, 1, 2).contiguous()
    toks = torch.tensor([it["tok"] for it in items])
    model, emb = build(1)
    load_weights(a.weights, model, emb)
    model.eval()
    sch = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02, clip_sample=False,
                        set_alpha_to_one=False, prediction_type="sample")
    sch.set_timesteps(50)
    for t in sch.timesteps:
        tb = torch.full((x.shape[0],), int(t), dtype=torch.long)
        out = model(hidden_states=x, encoder_hidden_states=emb(toks), timestep=tb).sample
        x = sch.step(out, int(t), x).prev_sample
    res = []
    for i, it in enumerate(items):
        res.append(dict(it, image=x[i].permute(1, 2, 0).reshape(-1).tolist()))
    json.dump({"samples": res, "size": SIZE, "weights": os.path.basename(a.weights), "engine": "python vendored diffusers 0.35.2"}, open(a.out, "w"))
    print("ok", len(res))


if __name__ == "__main__":
    main()
