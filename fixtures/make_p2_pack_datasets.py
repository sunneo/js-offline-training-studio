# P2 S1：用真的 HF datasets（datasets.Dataset.map + group_texts）產生打包參考。
# 輸入：p2_m1_expected.json（HF tokenizers 的詞元 id，make_p2_m1_fixture.py 產生）。每列後面加 EOS（320），
# 交給 datasets 的 group_texts 串接、切 T+1、丟尾端。執行環境：E:/Temp/fa-venv-datasets（datasets 5.2.0、tokenizers 0.23.3）。
import json
import datasets
from datasets import Dataset

expected = json.load(open("p2_m1_expected.json", encoding="utf-8"))["rows"]
EOS = 320
T = 12
ids = [row["ids"] + [EOS] for row in expected]
ds = Dataset.from_dict({"input_ids": ids})

def group_texts(examples):
    concatenated = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated["input_ids"])
    total_length = (total_length // (T + 1)) * (T + 1)
    return {k: [t[i:i + T + 1] for i in range(0, total_length, T + 1)] for k, t in concatenated.items()}

out = ds.map(group_texts, batched=True, batch_size=len(ds), remove_columns=ds.column_names)
windows = [list(w) for w in out["input_ids"]]
json.dump({"T": T, "eos": EOS, "method": "datasets.Dataset.map(group_texts) with datasets " + datasets.__version__,
           "windows": windows}, open("p2_pack_expected_datasets.json", "w", encoding="utf-8"), ensure_ascii=False)
print("windows", len(windows))

# 第二份參考：同一批資料、batch_size=4（datasets 的 batched map 逐批切，每批丟自己的尾端）。
# 用來記錄「datasets 逐批打包會丟詞元」這個行為差異；讀取器採整條串流（與 batch_size＝列數時相同），不照 datasets 逐批丟尾端。
out4 = ds.map(group_texts, batched=True, batch_size=4, remove_columns=ds.column_names)
w4 = [list(w) for w in out4["input_ids"]]
json.dump({"T": T, "eos": EOS, "batch_size": 4, "method": "datasets.Dataset.map(group_texts, batch_size=4) with datasets " + datasets.__version__,
           "windows": w4}, open("p2_pack_expected_datasets_bs4.json", "w", encoding="utf-8"), ensure_ascii=False)
print("bs4 windows", len(w4))
