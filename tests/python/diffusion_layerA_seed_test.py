"""單元測試：A 層收斂掃描的種子必須生效。

通過條件：
  1. 同一個種子（41）跑兩次，第 2000 步的訓練損失逐字相同（確定性）。
  2. 不同的種子（41 與 42）第 2000 步的訓練損失不同（每個種子有自己的亂數流）。
做法：以子行程執行 tests/python/diffusion_layerA_converge.py（與正式掃描相同的程式），讀取 train_log.jsonl 的第 2000 步損失。
用法：python tests/python/diffusion_layerA_seed_test.py
輸出：每項 PASS／FAIL；失敗時結束碼 1。
"""
import json
import os
import subprocess
import sys
import tempfile
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "diffusion_layerA_converge.py")


def run(seed, out_dir, name):
    cmd = [sys.executable, SCRIPT, "--target", "T3", "--sched", "const", "--total", "2000", "--snapshots", "2000",
           "--stop-at-last", "--d", "32", "--heads", "4", "--L", "2", "--lr", "3e-3", "--seed", str(seed),
           "--out", out_dir, "--name", name, "--threads", "4"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("執行失敗：" + r.stderr[-2000:])
    with open(os.path.join(out_dir, name, "train_log.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    for row in rows:
        if row["step"] == 2000:
            return row["loss"]
    raise SystemExit("找不到第 2000 步的損失：" + name)


def main():
    tmp = tempfile.mkdtemp(prefix="seedtest_")
    fails = []
    try:
        a1 = run(41, tmp, "s41_run1")
        a2 = run(41, tmp, "s41_run2")
        b = run(42, tmp, "s42_run1")
        same_ok = a1 == a2
        diff_ok = a1 != b
        print(("PASS " if same_ok else "FAIL ") + f"相同種子 41 兩次，第 2000 步損失逐字相同（{a1} 與 {a2}）", flush=True)
        print(("PASS " if diff_ok else "FAIL ") + f"不同種子 41 與 42，第 2000 步損失不同（{a1} 與 {b}）", flush=True)
        if not same_ok:
            fails.append("same_seed")
        if not diff_ok:
            fails.append("different_seed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("全部通過" if not fails else "失敗：" + "、".join(fails), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
