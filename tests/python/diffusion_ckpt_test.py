"""擴散檢查點與續訓測試（處理器端）。模型用最小尺寸（d16、L1）、資料 4 筆，執行 python/diffusion_cpu.py 子行程。
測試項目：
  1. 容器相容：fa-f32 與語言模型 llm_full_cpu.encode_tensors 位元相同。
  2. 等價性：500＋500（中間續訓）對 1000 一次跑，最終權重與每步損失一致。
  3. 中斷接續：跑到第 300 步的自動檢查點後殺掉行程，從最後完整檢查點接續，結果同 1000 一次跑。
  4. 拒絕：設定雜湊不符（學習率、預測目標）、資料前綴被改，都要拒絕並說明。
  5. 追加資料：在 jsonl 尾端加行後可續訓，並回報追加的行數。
  6. 檢查點開關不影響訓練：有存檔與沒存檔的損失逐步相同（舊工作檔照常跑）。
執行：python tests/python/diffusion_ckpt_test.py 全部通過才會印出 OK。"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
PY = os.path.join(ROOT, "python")
sys.path.insert(0, PY)

import torch  # noqa: E402
import diffusion_ckpt as DCK  # noqa: E402

CFG = {"H": 16, "W": 16, "C": 3, "patch": 2, "d": 16, "F": 32, "heads": 2, "L": 1, "T": 100, "textCond": True, "pred": "x0"}
TMP = tempfile.mkdtemp(prefix="dck_test_")


def p(*parts):
    return os.path.join(TMP, *parts)


def make_init():
    code = ("const D=require(process.argv[1]+'/core/diffusion_core.js');"
            "process.stdout.write(JSON.stringify(D.ditInit(JSON.parse(process.argv[2]),7)));")
    r = subprocess.run(["node", "-e", code, ROOT, json.dumps(CFG)], capture_output=True, encoding="utf-8", check=True)
    return json.loads(r.stdout)


def make_data(path, n=4, seed=5):
    rnd = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            img = [round(rnd.uniform(-0.5, 0.5), 4) for _ in range(16 * 16 * 3)]
            f.write(json.dumps({"img": img, "cap": "測試圖 %d" % i}, ensure_ascii=False) + "\n")


def job(init, data, steps, **extra):
    j = {"cfg": CFG, "lr": 0.01, "opt": "adam", "items": [], "init": init, "dtype": "float32", "T": 100,
         "batch": 1, "src": {"H": 16, "W": 16, "C": 3, "patch": 2, "T": 100, "dataJsonl": data, "seeds": None,
                             "textCond": True, "drop": 0.15, "steps": steps, "schedule": None, "lr": 0.01}}
    j.update(extra)
    return j


def write_job(j, name):
    jf = p(name + ".job.json")
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(j, f, ensure_ascii=False)
    return jf


ENV = dict(os.environ, PYTHONIOENCODING="utf-8")


def run_job(j, name):
    jf = write_job(j, name)
    r = subprocess.run([sys.executable, os.path.join(PY, "diffusion_cpu.py"), "--job", jf], capture_output=True,
                       encoding="utf-8", errors="replace", env=ENV)
    if r.returncode != 0:
        raise RuntimeError("子行程失敗（%s）：%s" % (name, r.stderr[-800:]))
    return [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]


def losses_of(events):
    return {e["step"]: e["loss"] for e in events if "loss" in e}


def params_of(dirp):
    with open(os.path.join(dirp, "params.f32"), "rb") as f:
        return DCK.unpack_f32(f.read())


def max_diff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def expect_fail(j, name, needle):
    try:
        run_job(j, name)
    except RuntimeError as e:
        assert needle in str(e), "錯誤訊息應含「%s」，實得：%s" % (needle, e)
        return str(e)
    raise AssertionError("應該拒絕續訓（%s）但通過了" % name)


def test_container_parity():
    # 語言模型端的位元：由 llm_full_cpu.encode_tensors 產生，與 diffusion_ckpt.pack_f32 比對
    torch.manual_seed(3)
    named = [("b", torch.randn(5, 3)), ("a", torch.randn(7))]
    mine = DCK.pack_f32(named)
    ref_file = p("ref_f32.bin")
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); import torch, llm_full_cpu as L;"
                        "torch.manual_seed(3); named=[('b', torch.randn(5,3)), ('a', torch.randn(7))];"
                        "open(sys.argv[2],'wb').write(L.encode_tensors(named))", PY, ref_file],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    with open(ref_file, "rb") as f:
        ref = f.read()
    assert mine == ref, "fa-f32 位元與語言模型不同"
    back = DCK.unpack_f32(mine)
    assert all(torch.equal(back[n].reshape(t.shape), t) for n, t in named), "解開後與原張量不同"
    print("1 容器相容 OK（位元相同，長度 %d）" % len(mine))


def test_equivalence_and_resume():
    dA, dB = p("A"), p("B")
    data = p("data.jsonl")
    make_data(data)
    init = make_init()
    # A：一次跑 1000 步（有檢查點）
    evA = run_job(job(init, data, 1000, ckpt_dir=dA), "A1000")
    assert any(e.get("event") == "ckpt" and e["step"] == 1000 for e in evA), "1000 步結束應有最終檢查點"
    finA = params_of(os.path.join(dA, "fin_00001000"))
    # B：先 500 步，再續訓 500 步
    j500 = job(init, data, 500, ckpt_dir=dB)
    evB1 = run_job(j500, "B500")
    evB2 = run_job(dict(j500, resume={"dir": dB, "more": 500}), "B500resume")
    resume_ev = [e for e in evB2 if e.get("event") == "resume"]
    assert resume_ev and resume_ev[0]["step"] == 500 and resume_ev[0]["target"] == 1000, "續訓事件應回報從 500 續到 1000"
    finB = params_of(os.path.join(dB, "fin_00001000"))
    d = max_diff(finA, finB)
    la, lb1, lb2 = losses_of(evA), losses_of(evB1), losses_of(evB2)
    worst_loss = max([abs(la[s] - lb1[s]) for s in range(1, 501)] + [abs(la[s] - lb2[s]) for s in range(501, 1001)])
    assert d <= 1e-6, "等價性失敗：權重最大差 %g" % d
    assert worst_loss <= 1e-6, "等價性失敗：損失最大差 %g" % worst_loss
    print("2 等價性 OK（500＋500 對 1000：權重最大差 %g，損失最大差 %g）" % (d, worst_loss))
    return init, data, finA, dB


def test_interrupt_and_recover(init, data, finA):
    dC = p("C")
    jf = write_job(job(init, data, 1000, ckpt_dir=dC), "C1000")
    proc = subprocess.Popen([sys.executable, os.path.join(PY, "diffusion_cpu.py"), "--job", jf],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace", env=ENV)
    seen = None
    for line in proc.stdout:
        if line.startswith("{"):
            e = json.loads(line)
            if e.get("event") == "ckpt" and e["step"] == 300:
                seen = e
                break
    assert seen is not None, "沒有等到第 300 步的檢查點"
    proc.kill()
    proc.wait()
    # 模擬寫到一半的殘檔：沒有 ckpt.json 的資料夾與 .tmp 資料夾都要被忽略
    os.makedirs(os.path.join(dC, "auto_00000999"), exist_ok=True)
    os.makedirs(os.path.join(dC, "fin_00001000.tmp"), exist_ok=True)
    latest = DCK.latest_complete(dC)
    assert latest is not None and os.path.basename(latest) == "auto_00000300", "最後完整檢查點應為 auto_00000300，實得 %s" % latest
    ev = run_job(dict(job(init, data, 1000, ckpt_dir=dC), resume={"dir": dC, "more": 700}), "C-resume")
    assert ev and any(e.get("event") == "resume" and e["step"] == 300 for e in ev), "應從第 300 步接續"
    fin = params_of(os.path.join(dC, "fin_00001000"))
    d = max_diff(finA, fin)
    assert d <= 1e-6, "中斷接續失敗：權重最大差 %g" % d
    kept = sorted(x for x in os.listdir(dC) if x.startswith("auto_") and DCK.is_complete(os.path.join(dC, x)))
    assert kept == ["auto_00000800", "auto_00000900"], "完整的自動檢查點應只保留最近 2 份（800、900），實得 %s" % kept
    print("3 中斷接續 OK（從 300 接續，權重最大差 %g，保留的自動檢查點 %s）" % (d, kept))


def test_rejections(init, data, dB):
    ck500 = os.path.join(dB, "fin_00000500")
    expect_fail(dict(job(init, data, 500, resume={"dir": ck500, "more": 10}), lr=0.02), "lr", "lr")
    expect_fail(dict(job(init, data, 500, resume={"dir": ck500, "more": 10}), cfg=dict(CFG, pred="eps")), "pred", "pred")
    data2 = p("data_changed.jsonl")
    with open(data, encoding="utf-8") as f:
        lines = f.read().splitlines()
    lines[0] = lines[0].replace("測試圖 0", "改過的")
    with open(data2, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    expect_fail(job(init, data2, 500, resume={"dir": ck500, "more": 10}), "data", "資料拒絕續訓")
    print("4 拒絕 OK（學習率、預測目標、資料前綴被改，都拒絕並說明）")


def test_append(init, data, dB):
    data3 = p("data_appended.jsonl")
    shutil.copy(data, data3)
    with open(data3, "a", encoding="utf-8") as f:
        f.write(json.dumps({"img": [0.0] * 768, "cap": "新增"}, ensure_ascii=False) + "\n")
    ev = run_job(job(init, data3, 500, resume={"dir": os.path.join(dB, "fin_00000500"), "more": 5}), "append")
    r = [e for e in ev if e.get("event") == "resume"]
    assert r and r[0]["appended"] == 1 and r[0]["lines"] == 5, "應回報追加 1 行（共 5 行）"
    print("5 追加資料 OK（續訓時回報追加 %d 行，共 %d 行）" % (r[0]["appended"], r[0]["lines"]))


def test_checkpoint_does_not_change_training(init, data):
    off = losses_of(run_job(job(init, data, 40), "off"))
    on = losses_of(run_job(job(init, data, 40, ckpt_dir=p("on")), "on"))
    d = max(abs(off[s] - on[s]) for s in range(1, 41))
    assert d == 0.0, "開存檔後損失改變：%g" % d
    print("6 存檔不影響訓練 OK（40 步損失逐步相同，差 %g）" % d)


def test_legacy_checkpoint_resumes(init, data, finA, dB):
    """舊版檢查點（只有 fingerprint_fields、沒有 compat 等新欄位）改寫後，仍能續訓，結果與新格式的 1000 步逐位相同。"""
    src_dir = os.path.join(dB, "fin_00000500")
    legacy = p("legacy_fin_00000500")
    shutil.copytree(src_dir, legacy)
    with open(os.path.join(legacy, "ckpt.json"), encoding="utf-8") as f:
        ck = json.load(f)
    old = {"format": ck["format"], "version": ck["version"], "kind": ck["kind"], "step": ck["step"], "epoch": ck["epoch"],
           "dtype": ck["dtype"], "cursor": ck["cursor"], "rng": ck["rng"], "fingerprint": ck["fingerprint"],
           "fingerprint_fields": ck["compat"], "names": ck["names"], "sha256": ck["sha256"]}
    with open(os.path.join(legacy, "ckpt.json"), "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    ev = run_job(dict(job(init, data, 500, ckpt_dir=p("legacy_run")), resume={"dir": legacy, "more": 500}), "legacy")
    assert any(e.get("event") == "resume" and e["step"] == 500 for e in ev), "舊檔應能續訓"
    d = max_diff(finA, params_of(latest_fin_from(ev)))
    assert d <= 1e-6, "舊檔續訓結果與新格式不同：%g" % d
    print("7 舊檔相容 OK（只有 fingerprint_fields 的舊檢查點續訓 500 步，權重與新格式最大差 %g）" % d)


def latest_fin_from(events):
    for e in events:
        if e.get("event") == "ckpt" and e["step"] == 1000:
            return e["dir"]
    raise AssertionError("舊檔續訓沒有存出 1000 步的檢查點")


if __name__ == "__main__":
    try:
        test_container_parity()
        init, data, finA, dB = test_equivalence_and_resume()
        test_interrupt_and_recover(init, data, finA)
        test_rejections(init, data, dB)
        test_append(init, data, dB)
        test_checkpoint_does_not_change_training(init, data)
        test_legacy_checkpoint_resumes(init, data, finA, dB)
        print("OK")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
