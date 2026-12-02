"""擴散訓練的檢查點（處理器端）。格式與語言模型的 fa-ckpt v1 相同：ckpt.json＋params.f32／opt_m.f32／opt_v.f32，
張量容器是 fa-f32（4 位元組表頭長度＋JSON 表頭＋連續小端 float32），與 llm_full_cpu.encode_tensors 位元相同（測試比對）。

寫檔：每個檢查點先寫到 <名稱>.tmp 資料夾，三個張量檔與 ckpt.json 都寫完才用 os.replace 改名成正式名稱；
沒有 ckpt.json 的資料夾、或名稱帶 .tmp 的，一律視為不完整，載入時忽略。
續訓：先比對設定雜湊（超參數、模型形狀、條件旗標、預測目標、T 與 β、排程種類）、資料游標的前綴雜湊，不符就拒絕並列出不同的欄位。
"""
import array
import hashlib
import json
import os
import shutil
import struct
import sys

import torch

FORMAT, VERSION, KIND = "fa-ckpt", 1, "diffusion"
TENSOR_FILES = ["params.f32", "opt_m.f32", "opt_v.f32"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def pack_f32(named):
    """fa-f32 容器（與 llm_full_cpu.encode_tensors 相同）。named：[(名稱, 張量)]，依名稱排序。"""
    items = sorted(named, key=lambda kv: kv[0])
    meta, off, chunks = [], 0, []
    for name, t in items:
        arr = array.array("f", t.detach().reshape(-1).to(torch.float32).tolist())
        if sys.byteorder != "little":
            arr.byteswap()
        flat = arr.tobytes()
        n = len(flat) // 4
        meta.append({"name": name, "shape": [n], "offset": off, "length": n})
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
        out[m["name"]] = torch.tensor(a.tolist(), dtype=torch.float32)
    return out


def fingerprint(job, cfg):
    """設定雜湊的內容（會寫進 ckpt.json，續訓不符時用來說明差在哪）。不含總步數（續訓要能加步數）；
    排程是 cos 時 lr 依總步數變，所以總步數要納入。"""
    src = job.get("src") or {}
    fields = {"cfg." + k: v for k, v in cfg.items()}   # 攤平：不符時能說出是哪個超參數或旗標
    fields.update({
        "T": int(job.get("T", 100)),
        "sched": job.get("sched"),
        "pred": cfg.get("pred"),
        "lr": job.get("lr"),
        "opt": job.get("opt", "sgd"),
        "batch": int(job.get("batch", 1)),
        "dtype": job.get("dtype"),
        "src": {k: src.get(k) for k in ("H", "W", "C", "patch", "T", "textCond", "drop", "schedule")},
    })
    if src.get("schedule") == "cos" or job.get("sched") == "cos":
        fields["total_steps"] = int(src.get("steps", 0))
    text = json.dumps(fields, sort_keys=True, ensure_ascii=False)
    return sha256_bytes(text.encode("utf-8")), fields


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


def save_ckpt(root, tag, L, opt_state, step, cursor, fp_hash, fp_fields, opt_kind="sgd", lr=0.0, loss_tail=None,
              produced_by_script="diffusion_cpu.py", produced_by_backend="cpu-py", extra=None):
    """寫一個完整檢查點到 root/tag。tag 已存在就拒絕覆寫（每個檢查點名稱唯一）。
    欄位對齊 core/checkpoint_core.js 的 makeCheckpoint／validateCkptJson：cursor、rng、optimizer、data_sha256、compat、produced_by。"""
    final = os.path.join(root, tag)
    tmp = final + ".tmp"
    if os.path.exists(final):
        raise FileExistsError("檢查點已存在，不覆寫：" + final)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    names = sorted(L.keys())
    zeros = lambda n: torch.zeros_like(L[n].detach())
    files = {
        "params.f32": pack_f32([(n, L[n].detach()) for n in names]),
        "opt_m.f32": pack_f32([(n, opt_state[n][0] if n in opt_state else zeros(n)) for n in names]),
        "opt_v.f32": pack_f32([(n, opt_state[n][1] if n in opt_state else zeros(n)) for n in names]),
    }
    for fn, buf in files.items():
        with open(os.path.join(tmp, fn), "wb") as f:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
    lines = max(1, int(cursor.get("lines", 1)))
    ck = {
        "format": FORMAT, "version": VERSION, "kind": KIND, "step": int(step), "epoch": int(cursor["k"]) // lines,
        "dtype": "float32", "cursor": cursor,
        # 亂數：擴散的資料生成用 LCG（與 diffusion_core.trainItemGen 同式），快照寫 rs；algo 標 lcg，不冒充 pcg32
        "rng": {"algo": "lcg", "rs": int(cursor["rs"])},
        "optimizer": {"kind": opt_kind, "lr": float(lr), "step": int(step)},
        "data_sha256": cursor["prefix_sha"],     # 資料前綴的雜湊（續訓時比對前 prefix_bytes 位元組）
        "compat": fp_fields,                     # 相容欄位：超參數、形狀、旗標、預測目標、T 與 β、排程
        "produced_by": {"backend": produced_by_backend, "script": produced_by_script},
        "loss_tail": [float(x) for x in (loss_tail or [])][-50:], "eval_check": None, "missing_files": [],
        "fingerprint": fp_hash, "names": names,
        "sha256": {fn: sha256_bytes(buf) for fn, buf in files.items()},
    }
    ck.update(extra or {})       # 例如文字條件的詞表（text_vocab、text_L）；詞表的雜湊已在 fp_fields 內
    with open(os.path.join(tmp, "ckpt.json"), "w", encoding="utf-8") as f:
        json.dump(ck, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    return final


def is_complete(dirp):
    return os.path.isdir(dirp) and not dirp.endswith(".tmp") and os.path.isfile(os.path.join(dirp, "ckpt.json"))


def latest_complete(root):
    """root 底下步數最大的完整檢查點（忽略 .tmp 與沒有 ckpt.json 的資料夾）。沒有就回傳 None。"""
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


def migrate_legacy(ck):
    """舊版（尚未對齊 checkpoint_core 欄位，只有 fingerprint_fields）的 ckpt.json 補成現在的欄位。
    與 training/dit_device.js 的 migrateLegacy 相同規則，兩邊讀到的結果一致。"""
    if "compat" in ck:
        return ck
    cur = ck.get("cursor") or {}
    compat = ck.get("fingerprint_fields") or {}
    ck["compat"] = compat
    ck.setdefault("data_sha256", cur.get("prefix_sha"))
    ck.setdefault("optimizer", {"kind": compat.get("opt", "sgd"), "lr": compat.get("lr"), "step": ck.get("step")})
    ck.setdefault("produced_by", {"backend": "legacy"})
    ck.setdefault("loss_tail", [])
    ck.setdefault("eval_check", None)
    ck.setdefault("missing_files", [])
    return ck


def load_ckpt(dirp, fp_hash, fp_fields):
    """驗證並讀出檢查點。回傳 (ck, params, opt_m, opt_v)。格式、sha256、設定雜湊任一不符就拒絕。"""
    with open(os.path.join(dirp, "ckpt.json"), encoding="utf-8") as f:
        ck = migrate_legacy(json.load(f))
    if ck.get("format") != FORMAT or ck.get("version") != VERSION or ck.get("kind") != KIND:
        raise ValueError("檢查點格式、版本或種類不合（要 %s v%d %s）" % (FORMAT, VERSION, KIND))
    for k in ("step", "cursor", "rng", "optimizer", "data_sha256", "compat", "produced_by"):
        if ck.get(k) is None:
            raise ValueError("檢查點缺欄位 " + k)
    if ck.get("rng", {}).get("algo") != "lcg":
        raise ValueError("檢查點的亂數演算法不是 lcg（擴散資料生成的快照）")
    if ck.get("fingerprint") != fp_hash:
        old = ck.get("compat") or {}
        diff = sorted(k for k in set(old) | set(fp_fields) if old.get(k) != fp_fields.get(k))
        raise ValueError("設定雜湊不符，拒絕續訓（不同的欄位：%s）。請改以新工作 fork，不要硬接。" % "、".join(diff))
    bufs = {}
    for fn in TENSOR_FILES:
        with open(os.path.join(dirp, fn), "rb") as f:
            b = f.read()
        if sha256_bytes(b) != ck["sha256"].get(fn):
            raise ValueError("檢查點拒絕載入：%s（sha256 不符，可能寫到一半或檔案損毀）" % fn)
        bufs[fn] = unpack_f32(b)
    return ck, bufs["params.f32"], bufs["opt_m.f32"], bufs["opt_v.f32"]


def retain_auto(root, keep=2):
    """只保留最近 keep 份自動檢查點（名稱 auto_ 開頭），其他名稱（固定步數、最終）不動。"""
    autos = []
    for name in os.listdir(root):
        if name.startswith("auto_") and is_complete(os.path.join(root, name)):
            autos.append(name)
    for name in sorted(autos)[:-keep] if keep > 0 else sorted(autos):
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)
