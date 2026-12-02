"""圖片像素解碼檢查（給 core/image_text_io.js 呼叫；只用 PIL）。

輸入（stdin，JSON）：{"files": [絕對路徑, ...], "pixels": true|false}
輸出（stdout，JSON 陣列，與 files 同序）：每筆 {"ok", "w", "h", "error"}；pixels 為 true 且成功時另有
  "rgb_b64"：整張圖的 RGB 位元組（列優先、每像素 3 個位元組），base64。

完整解碼：Image.load() 會真的解碼整張圖；截斷或損毀的檔案在這裡失敗（不是只看表頭）。
本檔不 import 資料夾內的任何模組；路徑只當字串讀，不執行檔案內容。
"""
import base64
import json
import sys

from PIL import Image

MAX_PIXELS = 50_000_000  # 超過這個面積直接拒絕（避免解壓炸彈耗光記憶體）


def check(path, want_pixels):
    try:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > MAX_PIXELS:
                return {"ok": False, "w": w, "h": h, "error": "too_many_pixels"}
            im.load()  # 完整解碼；截斷檔在這裡丟出例外
            out = {"ok": True, "w": w, "h": h, "error": None}
            if want_pixels:
                rgb = im.convert("RGB")
                out["rgb_b64"] = base64.b64encode(rgb.tobytes()).decode("ascii")
            return out
    except Exception as e:  # 任何錯誤都變成結構化結果，不中斷整批
        return {"ok": False, "w": None, "h": None, "error": (type(e).__name__ + ": " + str(e))[:160]}


def main():
    req = json.load(sys.stdin)
    files = req.get("files") or []
    want = bool(req.get("pixels"))
    json.dump([check(p, want) for p in files], sys.stdout)


if __name__ == "__main__":
    main()
