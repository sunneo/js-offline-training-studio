# 狀態（2026-12-01）：首次執行未通過（params 不符：EMA 衰減依 optimization_step，續訓未還原，已修）。修正後的重跑結果：ai-temp/diffusion/final/resume_test_after_fix.log（待完成）。在通過前，續訓不得宣稱可用。
"""移植版訓練的續訓測試：500＋500 與一次 1000 步的檢查點逐位相同（參數、EMA、AdamW 狀態）。

做法：
  A：從頭跑到 1000 步（每 500 步存檔）。
  B：先跑到 500 步（存檔），再以同一個目錄續跑到 1000 步（從 step00000500 接著跑）。
比較兩邊 step00001000 的三個張量檔（params.f32、opt_m.f32、opt_v.f32）的 sha256 與 ckpt.json 的設定雜湊；
另外檢查續訓拒絕（改 seed 後續訓要被拒絕）。

用法：python tests/python/diffusion_port_resume_test.py --data <shapes.json> [--steps 1000]
輸出：PASS／FAIL 各項；失敗時結束碼 1。
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python"))

import diffusion_port as DP  # noqa: E402
import diffusion_ckpt as DCK  # noqa: E402


def args(run_dir, data, steps, seed=1, pred="sample"):
    return argparse.Namespace(run_dir=run_dir, data=data, seed=seed, pred=pred, beta="linear", lr=1e-4, batch=16,
                              steps=steps, T=1000, cond_drop=0.1, ema=0.999, ckpt_every=500)


def ck_of(run_dir, step):
    d = os.path.join(run_dir, f"step{step:08d}")
    with open(os.path.join(d, "ckpt.json"), encoding="utf-8") as f:
        ck = json.load(f)
    return ck, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--keep", action="store_true", help="保留暫存目錄")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="dp_resume_")
    fails = []
    try:
        dA = os.path.join(tmp, "A")
        dB = os.path.join(tmp, "B")
        DP.train(args(dA, a.data, a.steps), log=lambda s: None)
        DP.train(args(dB, a.data, a.steps // 2), log=lambda s: None)
        DP.train(args(dB, a.data, a.steps), log=lambda s: None)   # 續訓
        ckA, pathA = ck_of(dA, a.steps)
        ckB, pathB = ck_of(dB, a.steps)
        for fn in DCK.TENSOR_FILES:
            ok = ckA["sha256"][fn] == ckB["sha256"][fn]
            print(("PASS " if ok else "FAIL ") + f"{fn} 逐位相同（sha256）", flush=True)
            if not ok:
                fails.append(fn)
        ok = ckA["fingerprint"] == ckB["fingerprint"] and ckA["step"] == ckB["step"] == a.steps
        print(("PASS " if ok else "FAIL ") + "設定雜湊與步數一致", flush=True)
        if not ok:
            fails.append("fingerprint")
        # 續訓拒絕：改 seed 後，原目錄的續訓要被拒絕
        rejected = False
        try:
            DP.train(args(dB, a.data, a.steps + 500, seed=2), log=lambda s: None)
        except ValueError as e:
            rejected = "設定雜湊不符" in str(e)
        print(("PASS " if rejected else "FAIL ") + "改 seed 後續訓被拒絕（設定雜湊不符）", flush=True)
        if not rejected:
            fails.append("reject")
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("保留目錄：", tmp)
    print(("全部通過" if not fails else "失敗：" + "、".join(fails)), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
