"""文字條件（diffusion_port.py 的 text 模式）測試：詞表、編碼、遮罩、設定雜湊、續訓拒絕、續訓逐位相同、取樣的條件作用。

全部用合成資料（小圖、小步數），不依賴 Flowers。執行：python tests/python/diffusion_text_cond_test.py
輸出：每項 PASS／FAIL；全部通過結束碼 0。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(JS, "python"))

import diffusion_port as DP  # noqa: E402
import diffusion_ckpt as DCK  # noqa: E402

CAPS = ["a photo of a flower, class 77", "a photo of a flower, class 5", "red rose in the garden",
        "blue iris", "a photo of a flower, class 77", "yellow daisy close up", "pink lotus on water",
        "white lily"]


def make_data(path, n=8, seed=3):
    g = torch.Generator().manual_seed(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            img = (torch.rand((16, 16, 3), generator=g) - 0.5).reshape(-1).tolist()
            f.write(json.dumps({"image": [round(v, 6) for v in img], "text": CAPS[i % len(CAPS)]}, ensure_ascii=False) + "\n")
    return path


def targs(run_dir, data, steps, ckpt_every=10, seed=1, log_every=100000):
    return argparse.Namespace(run_dir=run_dir, data=data, seed=seed, pred="epsilon", beta="linear", lr=1e-4, batch=4,
                              steps=steps, T=1000, cond_drop=0.1, ema=0.999, ckpt_every=ckpt_every,
                              log_every=log_every, text_L=16, vocab_max=512)


def files_hash(run_dir, step):
    d = os.path.join(run_dir, "step%08d" % step)
    out = {}
    for fn in DCK.TENSOR_FILES:
        with open(os.path.join(d, fn), "rb") as f:
            out[fn] = hashlib.sha256(f.read()).hexdigest()
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="dp_textcond_")
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, True, ""))
            print("PASS " + name, flush=True)
        except Exception as e:  # 失敗要說出原因，不中斷其他項
            results.append((name, False, str(e)))
            print("FAIL " + name + " — " + str(e), flush=True)

    data = make_data(os.path.join(tmp, "rows.jsonl"))

    def t_words():
        assert DP.words_of("A photo, of CLASS 77!") == ["a", "photo", "of", "class", "77"]
        v1 = DP.build_vocab(CAPS)
        v2 = DP.build_vocab(list(reversed(CAPS)))
        assert v1 == v2, "詞表應與列的順序無關（決定性）"
        assert v1[:3] == DP.SPECIALS and v1[3] == "a", v1[:5]   # "a" 出現最多次
        assert len(DP.build_vocab(CAPS, max_vocab=6)) == 6, "上限要生效"

    def t_encode():
        vi = {w: i for i, w in enumerate(DP.build_vocab(CAPS))}
        ids, trunc = DP.encode_caption("a photo of a flower, class 77", vi, 16)
        assert len(ids) == 16 and not trunc
        assert ids[7:] == [DP.PAD_ID] * 9 and ids[0] == vi["a"]
        ids, trunc = DP.encode_caption("one two three four five six", vi, 4)
        assert trunc and len(ids) == 4
        ids, _ = DP.encode_caption("zzz unknown", vi, 4)
        assert ids == [DP.UNK_ID, DP.UNK_ID, DP.PAD_ID, DP.PAD_ID], ids
        ids, _ = DP.encode_caption("", vi, 4)
        assert ids == [DP.UNK_ID, 0, 0, 0], "空說明應是 unk，不能整列遮掉"

    def t_mask_effect():
        # 遮罩：填充位置的內容不影響輸出（PixArt 的 2 維遮罩路徑）
        torch.manual_seed(0)
        model, emb = DP.build(0, vocab_size=10)
        pos = torch.nn.Parameter(torch.randn(6, DP.EMB) * 0.1)
        x = torch.randn(2, DP.CH, DP.SIZE, DP.SIZE)
        t = torch.tensor([5, 9])
        ids = torch.tensor([[3, 4, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0]])
        mask = (ids != DP.PAD_ID).float()
        base = torch.randn(2, 6, DP.EMB)
        with torch.no_grad():
            enc1 = emb(ids) + pos.unsqueeze(0)
            o1 = model(hidden_states=x, encoder_hidden_states=enc1, timestep=t, encoder_attention_mask=mask).sample
            enc2 = enc1.clone()
            enc2[ids == 0] = base[ids == 0] * 50.0         # 只改填充位置
            o2 = model(hidden_states=x, encoder_hidden_states=enc2, timestep=t, encoder_attention_mask=mask).sample
        assert torch.allclose(o1, o2, atol=1e-5), "填充位置不應影響輸出（max diff %g）" % float((o1 - o2).abs().max())

    def t_fingerprint_legacy_unchanged():
        a = targs(os.path.join(tmp, "fp"), data, 10)
        _, fields_legacy = DP.fingerprint(a, 8, None)
        assert not any(k.startswith("cfg.cond") or k.startswith("cfg.vocab_sha") for k in fields_legacy), "舊模式不應多出文字欄位"
        meta = {"cond": "text", "text_L": 16, "vocab_sha256": "x" * 64, "vocab_size": 37}
        h_text, fields_text = DP.fingerprint(a, 8, meta)
        h_legacy, _ = DP.fingerprint(a, 8, None)
        assert h_text != h_legacy and fields_text["cfg.vocab_sha256"] == "x" * 64

    def t_resume_rejects_vocab_change():
        run = os.path.join(tmp, "rej")
        DP.train(targs(run, data, 10), log=lambda s: None)
        other = os.path.join(tmp, "rows_other.jsonl")
        with open(data, encoding="utf-8") as f, open(other, "w", encoding="utf-8") as g:
            rows = [json.loads(x) for x in f if x.strip()]
            for r in rows:
                r["text"] = r["text"] + " extra word"       # 詞表不同（資料也不同）
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        try:
            DP.train(targs(run, other, 20), log=lambda s: None)
        except ValueError as e:
            assert "設定雜湊不符" in str(e), str(e)
            return
        raise AssertionError("詞表不符卻沒有被拒絕")

    def t_resume_bitwise():
        # 100＋100 與一次 200 的檢查點逐位相同（參數、AdamW、EMA）；與 diffusion_port_resume_test.py 同一做法
        dA, dB = os.path.join(tmp, "A"), os.path.join(tmp, "B")
        DP.train(targs(dA, data, 40, ckpt_every=20), log=lambda s: None)
        DP.train(targs(dB, data, 20, ckpt_every=20), log=lambda s: None)
        DP.train(targs(dB, data, 40, ckpt_every=20), log=lambda s: None)
        ha, hb = files_hash(dA, 40), files_hash(dB, 40)
        assert ha == hb, "續訓不逐位相同：%s vs %s" % (ha, hb)

    def t_condition_effect():
        run = os.path.join(tmp, "cond")
        DP.train(targs(run, data, 30, ckpt_every=30), log=lambda s: None)
        tm = DP.load_text_model(run)
        a = DP.sample_caption(tm, "a photo of a flower, class 77", 7)
        a2 = DP.sample_caption(tm, "a photo of a flower, class 77", 7)
        b = DP.sample_caption(tm, "blue iris", 7)
        assert torch.equal(a, a2), "同一說明、同一種子應逐位相同"
        d = float((a - b).abs().mean())
        assert d > 0.0, "兩個不同說明的取樣應不同（條件有作用）"
        print("  條件差異（平均絕對差）= %.6g" % d, flush=True)

    for name, fn in [("詞表：切詞、決定性、上限", t_words), ("編碼：補齊、截斷、未知詞、空說明", t_encode),
                     ("遮罩：填充位置不影響輸出", t_mask_effect),
                     ("設定雜湊：舊模式不變、文字模式納入詞表雜湊", t_fingerprint_legacy_unchanged),
                     ("續訓：詞表不符被拒絕", t_resume_rejects_vocab_change),
                     ("續訓：100＋100 與 200 逐位相同", t_resume_bitwise),
                     ("取樣：說明有作用、同說明決定性", t_condition_effect)]:
        check(name, fn)

    shutil.rmtree(tmp, ignore_errors=True)
    ok = sum(1 for _, p, _ in results if p)
    print("\n%d/%d 通過" % (ok, len(results)), flush=True)
    sys.exit(0 if ok == len(results) else 1)


if __name__ == "__main__":
    main()
