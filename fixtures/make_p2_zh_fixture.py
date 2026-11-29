# P2 S2：中文長文件打包的參考（HF tokenizers，逐 id）。
# 用法：python make_p2_zh_fixture.py <來源文字檔…>（每個檔取前 N 字；只用既有文字，不下載）
# 產出：p2_zh_long.jsonl（每行 {"text":…}，自足的輸入）與 p2_zh_expected.json（每篇的 HF 詞元 id ＋ 打包窗口）。
# 打包語意與讀取器相同：每篇詞元後面接 EOS（320），整條串流切成長 T+1 的不重疊窗口，丟掉尾端不足一窗的部分。
import json, os, sys
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
EOS, T = 320, 64
CHARS = 4000   # 每篇取到的字數上限（在換行處截斷）
# 最後加一篇很短的（測 EOS 與尾端丟棄）
docs = []
for path in sys.argv[1:]:
    s = open(path, encoding="utf-8").read()
    cut = s[:CHARS]
    nl = cut.rfind("\n")
    if nl > CHARS // 2:
        cut = cut[:nl]
    docs.append(cut)
docs.append("短文件：測試 EOS 與尾端。")
with open(os.path.join(HERE, "p2_zh_long.jsonl"), "w", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

tok = Tokenizer.from_file(os.path.join(HERE, "p2_m1_tokenizer.json"))
per_doc = [tok.encode(d, add_special_tokens=False).ids for d in docs]
stream = []
for ids in per_doc:
    stream.extend(ids)
    stream.append(EOS)
W = T + 1
windows = [stream[i:i + W] for i in range(0, len(stream) - W + 1, W)]
out = {"T": T, "eos": EOS, "method": "HF tokenizers encode(add_special_tokens=False) 逐篇，篇後接 EOS，整條切 T+1、丟尾端",
       "doc_chars": [len(d) for d in docs], "doc_ids": per_doc, "stream_len": len(stream), "windows": windows}
with open(os.path.join(HERE, "p2_zh_expected.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print("docs", len(docs), "chars", out["doc_chars"], "tokens", [len(x) for x in per_doc], "windows", len(windows), "tail_dropped", len(stream) - len(windows) * W)
