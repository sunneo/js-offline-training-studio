"""P2 S5：無遮罩路徑（預訓練：am 全為 1、每個位置都計損失）與因果遮罩、補位遮罩分開測試，互不影響。
用 llm_full_cpu.py 的 build()（與 cpu-py 訓練器同一個模型定義），torch CPU、f32。
執行：python llm_full_nomask_test.py
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_full_cpu as LF  # noqa: E402

torch.manual_seed(0)
CFG = {"V": 321, "d": 32, "L": 2, "H": 4, "kvH": 2, "F": 64, "T": 12}
T = CFG["T"]
model = LF.build(CFG, torch.float32)
model.eval()
pos = torch.arange(T).reshape(1, T)
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + detail))


def logits_of(ids, am):
    with torch.no_grad():
        out, _ = model(ids.reshape(1, -1) if ids.dim() == 1 else ids, am, pos.expand(ids.shape[0], -1) if ids.dim() == 2 else pos)
    return out


base = torch.randint(0, CFG["V"] - 2, (T,), dtype=torch.long)
am1 = torch.ones(1, T, dtype=torch.float32)

# 1) 無遮罩路徑：因果遮罩仍然有效。改第 j 個詞元，第 j 個位置之前的 logits 必須逐位相同。
for j in (0, 5, 11):
    a = logits_of(base, am1)[0]
    alt = base.clone()
    alt[j] = (alt[j] + 7) % (CFG["V"] - 2)
    b = logits_of(alt, am1)[0]
    before = torch.equal(a[:j], b[:j]) if j > 0 else True
    after_changed = bool((a[j:] - b[j:]).abs().max().item() > 0)
    check("無遮罩：改第 %d 個詞元，之前的位置逐位相同（因果遮罩有效）" % j, before,
          "前段最大差 %g" % float((a[:j] - b[:j]).abs().max().item()) if j > 0 else "")
    check("無遮罩：改第 %d 個詞元，第 %d 個位置起的 logits 有變（資料確實有流到）" % (j, j), after_changed)

# 2) 補位遮罩獨立：兩列，第 2 列尾端 4 個位置是補位（am=0）。改補位的詞元，不影響任何非補位位置；
#    第 1 列（無遮罩）與它獨自計算的結果一致（列與列之間不互相影響）。
ids = torch.stack([base, torch.randint(0, CFG["V"] - 2, (T,), dtype=torch.long)])
am2 = torch.ones(2, T, dtype=torch.float32)
am2[1, 8:] = 0.0
with torch.no_grad():
    out_a, _ = model(ids, am2, pos.expand(2, -1))
ids_b = ids.clone()
ids_b[1, 8:] = (ids_b[1, 8:] + 5) % (CFG["V"] - 2)
with torch.no_grad():
    out_b, _ = model(ids_b, am2, pos.expand(2, -1))
check("補位：改補位詞元，第 2 列未補位的位置（0–7）逐位相同",
      torch.equal(out_a[1, :8], out_b[1, :8]), "最大差 %g" % float((out_a[1, :8] - out_b[1, :8]).abs().max().item()))
with torch.no_grad():
    solo, _ = model(ids[:1], am1, pos)
dif = float((solo[0] - out_a[0]).abs().max().item())
check("無遮罩列在批次中與獨自計算一致（最大差 %g，門檻 1e-6）" % dif, dif <= 1e-6, "最大差 %g" % dif)

# 3) 預訓練損失：每個位置都計入（無損失遮罩）。手算的逐位置平均與 cross_entropy 一致；
#    這條路徑沒有任何位置被排除（位置數 = T）。
toks = torch.cat([base, base[:1]])  # 長 T+1
with torch.no_grad():
    lg, _ = model(toks[:T].reshape(1, T), am1, pos)
ce = F.cross_entropy(lg[0], toks[1:])
manual = -torch.log_softmax(lg[0], dim=-1)[torch.arange(T), toks[1:]].mean()
check("預訓練損失：cross_entropy 等於逐位置平均（T 個位置全部計入）",
      abs(float(ce) - float(manual)) <= 1e-6, "ce %g manual %g" % (float(ce), float(manual)))
check("預訓練損失：位置數為 T（無損失遮罩）", lg.shape[1] == T and toks[1:].shape[0] == T)

passed = sum(1 for _, ok in results if ok)
print("%d 通過，%d 失敗" % (passed, len(results) - passed))
sys.exit(0 if passed == len(results) else 1)
