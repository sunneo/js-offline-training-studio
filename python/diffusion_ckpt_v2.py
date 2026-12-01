"""擴散檢查點 v2（處理器端）：diffusers state_dict 鍵名的移植版格式（版本 2，kind＝diffusion）。
與 core/diffusion_port_core.js 的 packCkpt／restoreInto 同格式（互通測試 tests/python/diffusion_port_ckpt_test.py、tests/host/diffusion_port_ckpt_interop_test.js）：
  ckpt.json＋params.f32（模型）、opt_m.f32、opt_v.f32（AdamW 一階與二階矩）、ema.f32（EMA 權重）；張量容器為 fa-f32（4 位元組表頭長度＋JSON 表頭＋連續小端 float32）。
  張量鍵名＝diffusers 的 state_dict 鍵名（transformer_blocks.0.attn1.to_q.weight…），另加 text_emb.weight（位元組嵌入表）與 text_null_emb（空 caption 嵌入）。
版本 1 是舊的自設計模型（python/legacy/diffusion_ckpt.py 讀寫）：本檔辨認得出，但拒絕續訓並說明原因。
寫檔：先寫 <名稱>.tmp，所有檔案寫完才 os.replace；沒有 ckpt.json 或名稱帶 .tmp 的視為不完整，載入時忽略。
設定雜湊（fingerprint）由 JS 端算好隨工作檔傳入（同一份 canonical JSON 的 sha256），這裡只比對與存放，避免兩種語言的數字格式差異。
"""
import array
import hashlib
import json
import os
import shutil
import struct
import sys

import torch

FORMAT, VERSION, KIND = "fa-ckpt", 2, "diffusion"
TENSOR_FILES = ["params.f32", "opt_m.f32", "opt_v.f32", "ema.f32"]
SOURCE = "diffusers v0.35.2 PixArtTransformer2DModel"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def pack_f32(named):
    """fa-f32 容器。named：[(名稱, 張量)]，依名稱排序；形狀寫進表頭。"""
    items = sorted(named, key=lambda kv: kv[0])
    meta, off, chunks = [], 0, []
    for name, t in items:
        arr = array.array("f", t.detach().reshape(-1).to(torch.float32).tolist())
        if sys.byteorder != "little":
            arr.byteswap()
        flat = arr.tobytes()
        n = len(flat) // 4
        meta.append({"name": name, "shape": list(t.shape), "offset": off, "length": n})
        off += n
        chunks.append(flat)
    head = json.dumps({"format": "fa-f32", "tensors": meta}, ensure_ascii=False).encode("utf-8")
    return struct.pack("<I", len(head)) + head + b"".join(chunks)


def unpack_f32(buf):
    hl = struct.unpack("<I", buf[:4])[0]
    head = json.loads(buf[4:4 + hl].decode("utf-8"))
    if head.get("format") != "fa-f32":
        raise ValueError("不是 fa-f32 張量檔")
    base = 4 + hl
    out = {}
    for m in head["tensors"]:
        a = array.array("f")
        a.frombytes(buf[base + m["offset"] * 4: base + (m["offset"] + m["length"]) * 4])
        if sys.byteorder != "little":
            a.byteswap()
        t = torch.tensor(a.tolist(), dtype=torch.float32)
        out[m["name"]] = t
    return out


def prefix_sha(path, nbytes):
    h = hashlib.sha256()
    left = nbytes
    with open(path, "rb") as f:
        while left > 0:
            b = f.read(min(1 << 20, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def is_complete(dirp):
    return os.path.isdir(dirp) and not dirp.endswith(".tmp") and os.path.isfile(os.path.join(dirp, "ckpt.json"))


def latest_complete(root):
    best = None
    if not os.path.isdir(root):
        return None
    for name in os.listdir(root):
        d = os.path.join(root, name)
        if not is_complete(d):
            continue
        try:
            with open(os.path.join(d, "ckpt.json"), encoding="utf-8") as f:
                st = int(json.load(f)["step"])
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        if best is None or st > best[0]:
            best = (st, d)
    return best[1] if best else None


def retain_auto(root, keep=2):
    autos = [n for n in os.listdir(root) if n.startswith("auto_") and is_complete(os.path.join(root, n))]
    for name in (sorted(autos)[:-keep] if keep > 0 else sorted(autos)):
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def save_ckpt(root, tag, params, opt_m, opt_v, ema, step, cursor, fp_hash, fp_fields, lr, seed, loss_tail=None,
              produced_by_script="diffusion_port_job.py", produced_by_backend="cpu-py"):
    """params、opt_m、opt_v、ema：{鍵名: 張量}（鍵名同 diffusers state_dict）。tag 已存在就拒絕覆寫。"""
    final = os.path.join(root, tag)
    tmp = final + ".tmp"
    if os.path.exists(final):
        raise FileExistsError("檢查點已存在，不覆寫：" + final)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    names = sorted(params.keys())
    files = {
        "params.f32": pack_f32(list(params.items())),
        "opt_m.f32": pack_f32(list(opt_m.items())),
        "opt_v.f32": pack_f32(list(opt_v.items())),
        "ema.f32": pack_f32(list(ema.items())),
    }
    for fn, buf in files.items():
        with open(os.path.join(tmp, fn), "wb") as f:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
    ck = {
        "format": FORMAT, "version": VERSION, "kind": KIND, "step": int(step), "epoch": 0, "dtype": "float32",
        "model": {"family": "PixArtTransformer2DModel", "source": SOURCE, "state_dict": "diffusers-keys", "text": "byte-tokens-256+null"},
        "cursor": cursor, "rng": {"algo": "step-seeded", "seed": int(seed)},
        "optimizer": {"kind": "adamw", "lr": float(lr), "step": int(step)},
        "data_sha256": cursor.get("prefix_sha"), "compat": fp_fields, "fingerprint": fp_hash,
        "produced_by": {"backend": produced_by_backend, "script": produced_by_script},
        "loss_tail": [float(x) for x in (loss_tail or [])][-50:], "eval_check": None, "missing_files": [], "names": names,
        "sha256": {fn: sha256_bytes(buf) for fn, buf in files.items()},
    }
    with open(os.path.join(tmp, "ckpt.json"), "w", encoding="utf-8") as f:
        json.dump(ck, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    return final


def load_ckpt(dirp, fp_hash, fp_fields):
    """驗證並讀出。回傳 (ck, params, opt_m, opt_v, ema)，都是 {鍵名: 扁平張量}。格式、版本、sha256、設定雜湊任一不符就拒絕。"""
    with open(os.path.join(dirp, "ckpt.json"), encoding="utf-8") as f:
        ck = json.load(f)
    if ck.get("format") != FORMAT or ck.get("kind") != KIND:
        raise ValueError("不是擴散檢查點")
    if ck.get("version") == 1:
        raise ValueError("這是舊的自設計擴散模型（版本 1）的檢查點：可讀，但不能續訓到 diffusers 移植版；請從頭訓練或另存為新作業")
    if ck.get("version") != VERSION:
        raise ValueError("不認得的檢查點版本 %s（要 %d）" % (ck.get("version"), VERSION))
    for k in ("step", "cursor", "rng", "optimizer", "compat", "produced_by"):
        if ck.get(k) is None:
            raise ValueError("檢查點缺欄位 " + k)
    if ck.get("fingerprint") != fp_hash:
        old = ck.get("compat") or {}
        diff = sorted(k for k in set(old) | set(fp_fields) if json.dumps(old.get(k), sort_keys=True) != json.dumps(fp_fields.get(k), sort_keys=True))
        raise ValueError("設定雜湊不符，拒絕續訓（不同的欄位：%s）。請改以新工作 fork，不要硬接。" % "、".join(diff))
    bufs = {}
    for fn in TENSOR_FILES:
        with open(os.path.join(dirp, fn), "rb") as f:
            b = f.read()
        if sha256_bytes(b) != ck["sha256"].get(fn):
            raise ValueError("檢查點拒絕載入：%s（sha256 不符，可能寫到一半或檔案損毀）" % fn)
        bufs[fn] = unpack_f32(b)
    return ck, bufs["params.f32"], bufs["opt_m.f32"], bufs["opt_v.f32"], bufs["ema.f32"]
