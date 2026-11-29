"""B2-3 cpu-py 參考：最小視覺編碼器＋LM 前置嵌入路徑（float64，autograd）。

結構（刻意最小，標示清楚）：
  影像 8×8×3，patch 4×4 → P=4 個 patch，每個 patch 攤平成 pd=48 維（順序：列、欄、通道）
  pe   = patches · Wp + pos          （P×de，線性 patch 嵌入＋學習位置，無注意力）
  pref = pe · Wproj                   （P×d，投影到 LM 維度，作為 LM 的前置嵌入列）
  LM   = full_param_ref_torch 的 L=1 密集 Block（因果注意力、RMSNorm、SwiGLU、綁定輸出頭），輸入＝[pref ; emb[文字輸入]]
  損失 = 文字位置的交叉熵（平均）：前置最後一列預測 text[0]，之後每個文字輸入位置預測下一個 token，共 Tt+1 列。

輸出 fixture（JSON）：輸入（LM 初始權重、編碼器權重、patch、文字）與參考結果（前置值、損失、LM 全部梯度、
前置列梯度 dPref、編碼器梯度 dWp、dpos、dWproj）。這些數字給 cudaweb 評估檔對拍。
用法：python vision_prefix_cpu.py --out <fixture.json>
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_param_ref_torch as R  # noqa: E402  (rope、rms、init_weights 沿用全參數參考)

CFG = dict(V=258, d=16, L=1, H=2, kvH=1, F=32, T=12, qkNorm=True)
IMG_H, IMG_W, IMG_C, PATCH = 8, 8, 3, 4
DE = 12
TEXT = [20, 21, 22, 23, 24, 25]
SEED_ENC = 77


def make_image():
    # 確定性的像素（與 JS 端同式）：v(y,x,c) = ((7y + 13x + 29c) mod 255)/255 − 0.5
    return [[[((7 * y + 13 * x + 29 * c) % 255) / 255.0 - 0.5 for c in range(IMG_C)]
             for x in range(IMG_W)] for y in range(IMG_H)]


def patchify(img):
    rows = []
    for py in range(IMG_H // PATCH):
        for px in range(IMG_W // PATCH):
            flat = []
            for iy in range(PATCH):
                for ix in range(PATCH):
                    flat.extend(img[py * PATCH + iy][px * PATCH + ix])
            rows.append(flat)
    return rows


def encoder_init(pd, d, P):
    g = torch.Generator().manual_seed(SEED_ENC)
    Wp = torch.randn(pd, DE, generator=g, dtype=torch.float64) * 0.2
    pos = torch.randn(P, DE, generator=g, dtype=torch.float64) * 0.1
    Wproj = torch.randn(DE, d, generator=g, dtype=torch.float64) * 0.3
    return Wp, pos, Wproj


def lm_forward_prefix(p, pref, text, cfg):
    """與 full_param_ref_torch.forward_loss 相同的層迴圈；輸入列＝[pref ; emb[text[:-1]]]。"""
    d, H, kvH = cfg["d"], cfg["H"], cfg["kvH"]
    hd = d // H
    rep = H // kvH
    N = pref.shape[0]
    inp = text[:-1]
    h = torch.cat([pref, p["emb"][inp]], dim=0)
    T = h.shape[0]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    for L in p["layers"]:
        n1 = R.rms(h, L["n1"])
        q = (n1 @ L["Wq"]).reshape(T, H, hd)
        k = (n1 @ L["Wk"]).reshape(T, kvH, hd)
        v = (n1 @ L["Wv"]).reshape(T, kvH, hd)
        q = R.rms(q, L["qn"])
        k = R.rms(k, L["kn"])
        q = R.rope(q.reshape(T, H * hd), T, H, hd, 1.0).reshape(T, H, hd).permute(1, 0, 2)
        k = R.rope(k.reshape(T, kvH * hd), T, kvH, hd, 1.0).reshape(T, kvH, hd).permute(1, 0, 2)
        vh = v.permute(1, 0, 2)
        kx = k.repeat_interleave(rep, dim=0)
        vx = vh.repeat_interleave(rep, dim=0)
        sc = (q @ kx.transpose(-1, -2)) / (hd ** 0.5)
        sc = sc.masked_fill(~causal, float("-inf"))
        P_ = torch.softmax(sc, dim=-1)
        ao = (P_ @ vx).permute(1, 0, 2).reshape(T, d)
        h1 = h + ao @ L["Wo"]
        n2 = R.rms(h1, L["n2"])
        h = h1 + (F.silu(n2 @ L["Wg"]) * (n2 @ L["Wu"])) @ L["Wd"]
    nf = R.rms(h, p["nf"])
    logits = nf @ p["emb"].t()
    # 文字損失列：第 N−1 列起（前置最後一列預測 text[0]），共 len(text) 列
    return F.cross_entropy(logits[N - 1:], torch.tensor(text, dtype=torch.long))


def run():
    w = R.init_weights(CFG, torch.float64)
    init_json = {"emb": w["emb"].reshape(-1).tolist(), "nf": w["nf"].reshape(-1).tolist(), "layers": []}
    for L in w["layers"]:
        init_json["layers"].append({k: v.reshape(-1).tolist() for k, v in L.items()})
    patches = torch.tensor(patchify(make_image()), dtype=torch.float64)  # P×pd
    P, pd = patches.shape
    d = CFG["d"]
    Wp, pos, Wproj = encoder_init(pd, d, P)
    for t in (Wp, pos, Wproj):
        t.requires_grad_(True)
    model = {"emb": w["emb"].clone().requires_grad_(True), "nf": w["nf"].clone().requires_grad_(True), "layers": []}
    for L in w["layers"]:
        model["layers"].append({k: v.clone().requires_grad_(True) for k, v in L.items()})
    pe = patches @ Wp + pos
    pref = pe @ Wproj
    pref.retain_grad()
    loss = lm_forward_prefix(model, pref, TEXT, CFG)
    loss.backward()
    flat_lm = {"emb": model["emb"], "nf": model["nf"]}
    for li, L in enumerate(model["layers"]):
        for k, v in L.items():
            flat_lm["L%d.%s" % (li, k)] = v
    return {
        "cfg": CFG, "dims": {"P": int(P), "pd": int(pd), "de": DE, "d": d, "N": int(P), "Tt": len(TEXT) - 1},
        "text": TEXT, "patches": patches.reshape(-1).tolist(), "init": init_json,
        "enc": {"Wp": Wp.reshape(-1).tolist(), "pos": pos.reshape(-1).tolist(), "Wproj": Wproj.reshape(-1).tolist()},
        "ref": {
            "pref": pref.detach().reshape(-1).tolist(),
            "loss": float(loss.detach()),
            "lmGrads": {n: t.grad.reshape(-1).tolist() for n, t in flat_lm.items()},
            "dPref": pref.grad.reshape(-1).tolist(),
            "encGrads": {"Wp": Wp.grad.reshape(-1).tolist(), "pos": pos.grad.reshape(-1).tolist(),
                         "Wproj": Wproj.grad.reshape(-1).tolist()},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = run()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("wrote", a.out, "loss", out["ref"]["loss"], "P", out["dims"]["P"], "pd", out["dims"]["pd"])


if __name__ == "__main__":
    main()
