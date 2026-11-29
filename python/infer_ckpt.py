#!/usr/bin/env python3
"""推理參考程式：載入 `llm_scratch.py pretrain` 或 `sft` 產出的檢查點（ckpt.pt）與分詞器（tokenizer.json），貪婪生成。

用法（與 llm_scratch.py 同一資料夾）：
  python infer_ckpt.py --model <檢查點資料夾> --tok <tokenizer.json> --prompt "你好" --max-new 48

輸出一行 JSON：{"prompt": ..., "completion": ..., "new_tokens": N}。
不寫檔、不改檢查點。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description="從檢查點貪婪生成（推理參考）")
    ap.add_argument("--model", required=True, help="含 ckpt.pt 的資料夾")
    ap.add_argument("--tok", required=True, help="tokenizer.json 路徑")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", dest="max_new", type=int, default=48)
    a = ap.parse_args()

    import torch
    from tokenizers import Tokenizer
    import llm_scratch as L

    tok = Tokenizer.from_file(a.tok)
    end_id = tok.token_to_id("<|im_end|>")
    if end_id is None:
        end_id = tok.token_to_id("<|endoftext|>")
    model, cfg = L.load_ckpt(a.model)
    ids = tok.encode(a.prompt).ids
    gen = torch.Generator().manual_seed(0)
    new = L.sample_cached(model, ids, a.max_new, 0.0, gen, end_id)
    print(json.dumps({"prompt": a.prompt, "completion": tok.decode(new), "new_tokens": len(new)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
