# 狀態（2026-12-01）：尚未完整跑通。SDEdit 量測等量測鎖；首次嘗試的鎖事故見 ai-temp\lock-incident-2026-12-01.txt。
"""以文字改圖（SDEdit 式）與無 SDEdit 的基線，用文字條件模型（diffusers_shape_text.py 的權重）。

流程：
  1. 來源原圖：42 組見過的組合（訓練組）＋6 組留出調參組的渲染圖（shapes.json，由 core/guided_entry.js 產生）。
  2. 每張原圖做三種編輯，各只改一個屬性：改顏色、改形狀、改位置（改成清單中的下一個值）。
     目標組合若落在最終留出 6 組，跳過（最終留出不碰）。
  3. 設定：t0 ∈ {0.3, 0.5, 0.7}：把原圖加噪到比例 t0 的時間步（SDEdit），再用改過的文字去噪（DDIM 50 步的子序列）。
     另一個基線 scratch：不用原圖，直接從雜訊以改過的文字生成（等同 t0＝1）。
  4. 量三件事：
     (a) 編輯達成：judgeShapeImage 對目標組合的被改屬性（顏色、形狀或位置）是否判對。
     (b) 保留：未被改的屬性是否仍然相同。(b1) 判定層：未改的兩個屬性判對目標（＝來源）的比例。
         (b2) 像素層：輸出的前景遮罩與原圖前景遮罩的交並比（IoU）。因為文字本身也會指定未改的屬性，
         只看 (b1) 會把「文字給的」誤當「原圖保留的」，所以加 (b2)，而且基線要比較。
     (c) 距離：輸出與原圖的 RMS 差（值域 -0.5 到 0.5）。
  5. 權重：EMA，不引導（w＝0）。目標 x0 與 v 各 3 個種子。

用法（在 tw_stock_db\\ai-temp\\diffusers-env 的 Python 跑）：
  python diffusers_shape_edit.py --run-dir <txt_x0_linear_seed1 等> --out-dir <輸出目錄> --shapes <shapes.json>
權重來自 run-dir 內的 ema.pt（文字條件模型）。續跑：已存在的設定會跳過。
"""
import argparse
import json
import math
import os
import subprocess
import sys

import torch
from diffusers import DDIMScheduler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diffusers_shape_text import (COLORS, KINDS, POS, NULL_TOK, SIZE, CH, build_model, cond, to_eps,  # noqa: E402
                                  tok_of)

T_STEPS = 1000
DDIM_STEPS = 50
T0S = [0.3, 0.5, 0.7]


def combo_key(c, k, p):
    return (c, k, p)


def next_val(lst, v):
    return lst[(lst.index(v) + 1) % len(lst)]


def build_items(S):
    """回傳 items 與被跳過的數目。items：每個來源×每種編輯一筆。"""
    final = {combo_key(c["color"], c["kind"], c["pos"]) for c in S["final"]}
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
            if combo_key(tgt["color"], tgt["kind"], tgt["pos"]) in final:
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


@torch.no_grad()
def generate(model, emb, items, pred, guid_weights_tag, t0, seed, src_imgs):
    """t0 為 None 表示 scratch（從純雜訊生成）。回傳 (N,3,16,16) 的輸出。"""
    sch = DDIMScheduler(num_train_timesteps=T_STEPS, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                        prediction_type="epsilon", set_alpha_to_one=False)
    sch.set_timesteps(DDIM_STEPS)
    ab_all = sch.alphas_cumprod.to(torch.float32)
    noise, toks, null = [], [], []
    for n, it in enumerate(items):
        g = torch.Generator().manual_seed(seed * 100003 + n)
        noise.append(torch.randn((CH, SIZE, SIZE), generator=g))
        toks.append(tok_of(it["tgt"]["color"], it["tgt"]["kind"], it["tgt"]["pos"]))
    noise = torch.stack(noise)
    toks = torch.tensor(toks)
    null_t = torch.full_like(toks, NULL_TOK)
    ts = [int(t) for t in sch.timesteps]
    if t0 is None:
        x = noise.clone()
        kept = ts
    else:
        t_star = t0 * (T_STEPS - 1)
        kept = [t for t in ts if t <= t_star]
        t_start = kept[0]
        ab = float(ab_all[t_start])
        x = math.sqrt(ab) * src_imgs + math.sqrt(1 - ab) * noise
    for t in kept:
        tb = torch.full((x.shape[0],), t, dtype=torch.long)
        ab = float(ab_all[t])
        out = model(hidden_states=x, encoder_hidden_states=cond(emb, toks), timestep=tb).sample
        eps = to_eps(out, x, ab, pred)
        x = sch.step(eps, torch.tensor(t), x).prev_sample
    return x


def load_weights(path):
    model, emb = build_model(0)
    w = torch.load(path, map_location="cpu")
    model.load_state_dict(w["model"]); emb.load_state_dict(w["emb"])
    model.eval(); emb.eval()
    return model, emb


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


def metrics(items, x, rows):
    per = []
    for n, it in enumerate(items):
        row = rows[n]
        out = x[n]
        src = img_tensor(it["src_image"])
        e = it["edited"]
        if e == "color":
            a = row["color"]; keep = [row["shape"], row["pos"]]
        elif e == "kind":
            a = row["shape"]; keep = [row["color"], row["pos"]]
        else:
            a = row["pos"]; keep = [row["color"], row["shape"]]
        m_out, m_src = fg_mask(out), fg_mask(src)
        inter = float((m_out & m_src).sum()); union = float((m_out | m_src).sum())
        iou = inter / union if union > 0 else 0.0
        rms = float(((out - src) ** 2).mean().sqrt())
        per.append({"id": it["id"], "edited": e, "group": it["group"], "a": bool(a),
                    "b1": sum(bool(k) for k in keep) / 2.0, "b2_iou": iou, "c_rms": rms})
    return per


def summarize(per):
    out = {}
    for e in ["color", "kind", "pos"]:
        sub = [p for p in per if p["edited"] == e]
        out[e] = {"n": len(sub), "a_edit_ok": round(sum(p["a"] for p in sub) / len(sub), 4),
                  "b1_other_attrs_ok": round(sum(p["b1"] for p in sub) / len(sub), 4),
                  "b2_mask_iou": round(sum(p["b2_iou"] for p in sub) / len(sub), 4),
                  "c_rms": round(sum(p["c_rms"] for p in sub) / len(sub), 4)}
    out["all"] = {"n": len(per), "a_edit_ok": round(sum(p["a"] for p in per) / len(per), 4),
                  "b1_other_attrs_ok": round(sum(p["b1"] for p in per) / len(per), 4),
                  "b2_mask_iou": round(sum(p["b2_iou"] for p in per) / len(per), 4),
                  "c_rms": round(sum(p["c_rms"] for p in per) / len(per), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="文字條件訓練的資料夾（含 ema.pt）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--pred", required=True, choices=["epsilon", "sample", "v_prediction"])
    ap.add_argument("--seed", type=int, default=1, help="取樣雜訊的種子（與訓練種子相同即可）")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.shapes, encoding="utf-8") as f:
        S = json.load(f)
    items, skipped = build_items(S)
    src_imgs = torch.stack([img_tensor(it["src_image"]) for it in items])
    model, emb = load_weights(os.path.join(a.run_dir, "ema.pt"))
    meta = {"items": len(items), "skipped_final_targets": skipped, "t0s": T0S + ["scratch"], "ddim_steps": DDIM_STEPS,
            "weights": "ema.pt", "guid": 0, "pred": a.pred, "seed": a.seed, "run_dir": os.path.basename(a.run_dir)}
    with open(os.path.join(a.out_dir, "edit_items.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": [{k: v for k, v in it.items() if k != "src_image"} for it in items]},
                  f, ensure_ascii=False)
    results = {"meta": meta, "settings": {}}
    for t0 in T0S + ["scratch"]:
        tag = f"t{t0}" if t0 != "scratch" else "scratch"
        out_json = os.path.join(a.out_dir, f"result_{tag}_seed{a.seed}.json")
        if os.path.exists(out_json):
            with open(out_json, encoding="utf-8") as f:
                results["settings"][tag] = json.load(f)
            print("已存在，跳過 " + tag, flush=True)
            continue
        x = generate(model, emb, items, a.pred, "ema", None if t0 == "scratch" else t0, a.seed, src_imgs)
        rows = judge_outputs(os.path.join(a.out_dir, f"judge_{tag}_seed{a.seed}"), items, x, a.shapes, tag)
        per = metrics(items, x, rows)
        summ = summarize(per)
        # 存幾張樣本圖（原圖、輸出）用的資料：每種編輯各取前 4 筆
        dump = {"summary": summ, "per_item": per}
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=1)
        torch.save({"out": x[:24].clone(), "src": src_imgs[:24].clone()}, os.path.join(a.out_dir, f"imgs_{tag}_seed{a.seed}.pt"))
        results["settings"][tag] = dump
        print(f"[{tag}] all: 編輯達成 {summ['all']['a_edit_ok']}｜其他屬性 {summ['all']['b1_other_attrs_ok']}｜IoU {summ['all']['b2_mask_iou']}｜RMS {summ['all']['c_rms']}", flush=True)
    with open(os.path.join(a.out_dir, f"result_all_seed{a.seed}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "settings": {k: v["summary"] for k, v in results["settings"].items()}},
                  f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
