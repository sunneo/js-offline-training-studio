"""SDEdit 量測（移植版）：用 vendor/diffusers_port 的 PixArt 正式訓練權重（EMA，不引導）改圖，判定由 judgeShapeImage 做。

流程：
  1. 來源原圖：42 組見過的組合（訓練組）＋6 組調參留出組（shapes.json 的渲染圖）。
  2. 每張原圖各只改一個屬性（顏色、形狀或位置，改成清單中的下一個值）。目標組合若落在最終留出 6 組，跳過（最終留出不碰）。
  3. 設定：t0 ∈ {0.3, 0.5, 0.7}：原圖加噪到比例 t0 的時間步（SDEdit），再以改過的文字去噪（DDIM 50 步的子序列，η＝0）。
     基線 scratch：不用原圖，從純雜訊以改過的文字生成（等同 t0＝1）。
  4. 量：(a) 編輯達成：被改屬性對目標判對的比例；(b1) 其他屬性保留：未改的兩個屬性對目標（＝來源）判對的比例；
     (b2) 像素層：前景遮罩 IoU（與原圖；與 core/guided_entry.js 的 measureShapeImage 相同的前景門檻）；(c) RMS 距離（輸出與原圖）。
  5. 權重：正式訓練的 EMA（ckpt 的 ema.*），不引導（w＝0）。目標 x0（sample）與 v_prediction，各 3 個種子。

用法（ai-temp\\diffusers-env 的 Python；只 import vendor，不 import pip diffusers）：
  python tests/python/diffusion_port_edit.py --run-dir <…\\runs\\sample_seed1> --shapes <shapes.json> --out-dir <目錄> --pred sample --seed 1
輸出：out-dir\\result_<t0或scratch>_seed<種子>.json（每筆與摘要）、result_all_seed<種子>.json、judge_* 與 samples_*。
"""
import argparse
import json
import math
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python"))
sys.path.insert(0, os.path.join(JS, "python", "vendor"))
sys.path.insert(0, HERE)

import diffusion_port as DP  # noqa: E402
import diffusion_port_eval as E  # noqa: E402
from diffusers_port.scheduling_ddim import DDIMScheduler  # noqa: E402

SIZE, CH = 16, 3
T = 1000
DDIM_STEPS = 50
T0S = [0.3, 0.5, 0.7]
COLORS = ["紅色", "藍色", "綠色", "黃色", "紫色", "橘色"]
KINDS = ["圓形", "方形", "三角形"]
POS = ["左邊", "中間", "右邊"]


def next_val(lst, v):
    return lst[(lst.index(v) + 1) % len(lst)]


def build_items(S):
    final = {(c["color"], c["kind"], c["pos"]) for c in S["final"]}
    items, skipped = [], 0
    sources = [("train", i, c) for i, c in enumerate(S["train"])] + [("tune", i, c) for i, c in enumerate(S["tune"])]
    for group, i, c in sources:
        for edited in ["color", "kind", "pos"]:
            tgt = {"color": c["color"], "kind": c["kind"], "pos": c["pos"]}
            if edited == "color":
                tgt["color"] = next_val(COLORS, c["color"])
            elif edited == "kind":
                tgt["kind"] = next_val(KINDS, c["kind"])
            else:
                tgt["pos"] = next_val(POS, c["pos"])
            if (tgt["color"], tgt["kind"], tgt["pos"]) in final:
                skipped += 1
                continue
            items.append({"id": f"{group}{i}_{edited}", "group": group, "src_idx": i, "edited": edited,
                          "src": {"color": c["color"], "kind": c["kind"], "pos": c["pos"]}, "src_image": c["image"],
                          "tgt": tgt})
    return items, skipped


def img_tensor(flat):
    x = torch.tensor(flat, dtype=torch.float32).reshape(SIZE, SIZE, CH)
    return x.permute(2, 0, 1).contiguous()


def fg_mask(x):
    """與 core/guided_entry.js 的 measureShapeImage 相同：前景＝最大通道（加 0.5）≥ 0.25。x：(3,16,16)。"""
    return (x + 0.5).max(dim=0).values >= 0.25


def to_eps(out, x, ab, pred):
    if pred == "epsilon":
        return out
    if pred == "sample":
        return (x - ab ** 0.5 * out) / ((1 - ab) ** 0.5)
    if pred == "v_prediction":
        return ab ** 0.5 * out + (1 - ab) ** 0.5 * x
    raise ValueError(pred)


@torch.no_grad()
def generate(model, emb, items, pred, t0, seed, src_imgs):
    """t0 為 None 表示 scratch（從純雜訊生成）。回傳 (N,3,16,16)。"""
    sch = DDIMScheduler(num_train_timesteps=T, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                        prediction_type="epsilon", set_alpha_to_one=False)
    sch.set_timesteps(DDIM_STEPS)
    ab_all = sch.alphas_cumprod.to(torch.float32)
    noise, toks = [], []
    for n, it in enumerate(items):
        g = torch.Generator().manual_seed(seed * 100003 + n)
        noise.append(torch.randn((CH, SIZE, SIZE), generator=g))
        toks.append(E.token_of(it["tgt"]))
    noise = torch.stack(noise)
    toks = torch.tensor(toks)
    ts = [int(t) for t in sch.timesteps]
    if t0 is None:
        x = noise.clone()
        kept = ts
    else:
        t_star = t0 * (T - 1)
        kept = [t for t in ts if t <= t_star]
        ab = float(ab_all[kept[0]])
        x = math.sqrt(ab) * src_imgs + math.sqrt(1 - ab) * noise
    for t in kept:
        tb = torch.full((x.shape[0],), t, dtype=torch.long)
        ab = float(ab_all[t])
        out = model(hidden_states=x, encoder_hidden_states=emb(toks), timestep=tb).sample
        eps = to_eps(out, x, ab, pred)
        x = sch.step(eps, torch.tensor(t), x).prev_sample
    return x


def judge_outputs(out_path, items, x, shapes_path, tag):
    samples = []
    for n, it in enumerate(items):
        samples.append({"label": n, "text": "", "color": it["tgt"]["color"], "kind": it["tgt"]["kind"],
                        "pos": it["tgt"]["pos"], "image": x[n].permute(1, 2, 0).reshape(-1).tolist()})
    sp = out_path + ".samples.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump({"samples": samples, "size": SIZE}, f)
    jp = out_path + ".judge.json"
    r = subprocess.run(["node", os.path.join(HERE, "diffusers_shape_judge.js"), sp, jp, shapes_path],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("判定失敗 " + tag + "：" + r.stderr)
    with open(jp, encoding="utf-8") as f:
        return json.load(f)["rows"]


def metrics(items, x, rows, src_imgs):
    per = []
    for n, it in enumerate(items):
        row = rows[n]
        out = x[n]
        src = src_imgs[n]
        e = it["edited"]
        if e == "color":
            a, keep = row["color"], [row["shape"], row["pos"]]
        elif e == "kind":
            a, keep = row["shape"], [row["color"], row["pos"]]
        else:
            a, keep = row["pos"], [row["color"], row["shape"]]
        m_out, m_src = fg_mask(out), fg_mask(src)
        inter = float((m_out & m_src).sum())
        union = float((m_out | m_src).sum())
        per.append({"id": it["id"], "edited": e, "group": it["group"], "a": bool(a),
                    "b1": sum(bool(k) for k in keep) / 2.0, "b2_iou": inter / union if union > 0 else 0.0,
                    "c_rms": float(((out - src) ** 2).mean().sqrt())})
    return per


def summarize(per):
    def agg(sub):
        return {"n": len(sub), "a_edit_ok": round(sum(p["a"] for p in sub) / len(sub), 4),
                "b1_other_attrs_ok": round(sum(p["b1"] for p in sub) / len(sub), 4),
                "b2_mask_iou": round(sum(p["b2_iou"] for p in sub) / len(sub), 4),
                "c_rms": round(sum(p["c_rms"] for p in sub) / len(sub), 4)}
    out = {e: agg([p for p in per if p["edited"] == e]) for e in ["color", "kind", "pos"]}
    out["all"] = agg(per)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="正式訓練的 run 資料夾（含 step 檢查點）")
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pred", required=True, choices=["sample", "v_prediction"])
    ap.add_argument("--seed", type=int, required=True, help="訓練種子（與取樣雜訊種子相同）")
    ap.add_argument("--beta", default="linear")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.shapes, encoding="utf-8") as f:
        S = json.load(f)
    items, skipped = build_items(S)
    src_imgs = torch.stack([img_tensor(it["src_image"]) for it in items])
    fa = argparse.Namespace(T=T, beta=a.beta, pred=a.pred, lr=1e-4, batch=16, cond_drop=0.1, ema=0.999,
                            seed=a.seed, n_items=len(S["train"]))
    ckpt = E.latest_ckpt(a.run_dir)
    model, emb, step = E.load_model(ckpt, "ema", a.seed, fa)
    meta = {"items": len(items), "skipped_final_targets": skipped, "t0s": T0S + ["scratch"], "ddim_steps": DDIM_STEPS,
            "weights": "ema", "guid": 0, "pred": a.pred, "seed": a.seed, "step": step,
            "ckpt": os.path.basename(ckpt), "impl": "vendor/diffusers_port (diffusers 0.35.2)"}
    with open(os.path.join(a.out_dir, "edit_items.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": [{k: v for k, v in it.items() if k != "src_image"} for it in items]},
                  f, ensure_ascii=False)
    settings = {}
    for t0 in T0S + ["scratch"]:
        tag = f"t{t0}" if t0 != "scratch" else "scratch"
        out_json = os.path.join(a.out_dir, f"result_{tag}_seed{a.seed}.json")
        if os.path.exists(out_json):
            with open(out_json, encoding="utf-8") as f:
                settings[tag] = json.load(f)
            print("已存在，跳過 " + tag, flush=True)
            continue
        x = generate(model, emb, items, a.pred, None if t0 == "scratch" else t0, a.seed, src_imgs)
        rows = judge_outputs(os.path.join(a.out_dir, f"judge_{tag}_seed{a.seed}"), items, x, a.shapes, tag)
        per = metrics(items, x, rows, src_imgs)
        dump = {"summary": summarize(per), "per_item": per}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=1)
        torch.save({"out": x[:24].clone(), "src": src_imgs[:24].clone()},
                   os.path.join(a.out_dir, f"imgs_{tag}_seed{a.seed}.pt"))
        settings[tag] = dump
        s = dump["summary"]["all"]
        print(f"[{tag}] all: 編輯達成 {s['a_edit_ok']}｜其他屬性 {s['b1_other_attrs_ok']}｜IoU {s['b2_mask_iou']}｜RMS {s['c_rms']}", flush=True)
    with open(os.path.join(a.out_dir, f"result_all_seed{a.seed}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "settings": {k: v["summary"] for k, v in settings.items()}}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
