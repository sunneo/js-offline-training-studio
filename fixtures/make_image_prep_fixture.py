# 影像前處理的 PyTorch 參考（fp64）：合成影像（不下載任何東西）→ 最近鄰縮放（F.interpolate mode='nearest'）→ /255 → 正規化 → 切 patch。
# 用法：python make_image_prep_fixture.py → 寫入同目錄的 image_prep_expected.json。對拍對象：core/image_prep_core.js（tests/core/image_prep_core_test.js）。
import json, os, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_default_dtype(torch.float64)
MEAN = [0.48, 0.46, 0.41]
STD = [0.27, 0.26, 0.28]
cases = []
for (H, W, S, P, seed) in [(8, 8, 4, 2, 1), (6, 9, 4, 2, 2)]:  # 第 2 例：非正方形來源、比例 1.5 與 2.25（非整數倍）
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 256, (H, W, 3), generator=g)  # HWC，0..255（整數，像解碼後的位元組）
    x = img.permute(2, 0, 1).unsqueeze(0).to(torch.float64)  # 1×C×H×W
    r = F.interpolate(x, size=(S, S), mode="nearest")
    n = r / 255.0
    m = torch.tensor(MEAN).view(1, 3, 1, 1)
    s = torch.tensor(STD).view(1, 3, 1, 1)
    n = (n - m) / s
    # 切 patch：N×(P·P·C)，patch 列優先，patch 內 (列, 行, 通道)
    G = S // P
    pt = n[0].permute(1, 2, 0).reshape(G, P, G, P, 3).permute(0, 2, 1, 3, 4).reshape(G * G, P * P * 3)
    cases.append({
        "H": H, "W": W, "C": 3, "S": S, "P": P, "mean": MEAN, "std": STD,
        "img": img.reshape(-1).tolist(),
        "expected": pt.reshape(-1).tolist(),
    })
json.dump({"cases": cases, "torch": torch.__version__}, open(os.path.join(HERE, "image_prep_expected.json"), "w", encoding="utf-8"))
print("cases", len(cases), "torch", torch.__version__)
