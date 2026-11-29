# P2 打包真值（不需要 datasets 套件）：沿用 make_p2_m1_fixture.py 產生的 HF tokenizers 詞元 id（p2_m1_expected.json），
# 每列後面加 EOS（320），整條接起來，依 group_texts 的常見寫法切成長 T+1 的窗口，丟掉尾端不足一窗的部分。
# 注意：這是 datasets 的 group_texts 寫法的等價重現，不是 datasets 本身（datasets 未安裝）。
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
expected = json.load(open(os.path.join(HERE, "p2_m1_expected.json"), encoding="utf-8"))["rows"]
EOS = 320
T = 12
stream = []
for row in expected:
    stream.extend(row["ids"])
    stream.append(EOS)
W = T + 1
windows = [stream[i:i + W] for i in range(0, len(stream) - W + 1, W)]
out = {"T": T, "eos": EOS, "method": "group_texts 等價：逐列加 EOS、整條接起、切 T+1、丟尾端", "stream_len": len(stream), "windows": windows}
json.dump(out, open(os.path.join(HERE, "p2_pack_expected.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("windows", len(windows), "stream", len(stream))
