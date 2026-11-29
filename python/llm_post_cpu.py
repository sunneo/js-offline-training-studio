"""cpu-py 的後訓練（最小版）：DPO（偏好對、參考模型凍結）與 GRPO（群組取樣、可驗證獎勵、優勢標準化、策略梯度）。

沿用 llm_full_cpu.py 的模型定義、權重佈局（js_names）與 fa 格式的初始權重；損失公式與 JS 的 core/posttrain_losses.js 相同。
工作檔（job.json）：
  cfg {V,d,L,H,kvH,F,T}, lr, wd, clip, steps, dtype, init_file（params.f32）, objective: "dpo" | "grpo", seed,
  dpo：beta, pairs_file（JSON 列表：{"prompt":[id…], "chosen":[id…], "rejected":[id…]}，回覆 token 計入）
  grpo：group（G）, max_new（每次取樣的回覆長度）, prompts_file（JSON 列表：{"prompt":[id…], "answer": "…"}）
  沒有 out_dir：不存檢查點（這一版只量損失與步的正確性）。
輸出（stdout，每行一個 JSON）：{"step","loss","ms", …}；結尾 {"event":"done",…}。
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import llm_full_cpu as LF  # noqa: E402

BOS, EOS = 256, 257


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def seq_logp(model, seq, resp_from, dtype):
    """序列的回覆 log 機率總和（有梯度）：位置 t 預測 seq[t+1]；只計 t+1 ≥ resp_from 的目標。"""
    x = torch.tensor(seq[:-1], dtype=torch.long).reshape(1, -1)
    n = x.shape[1]
    am = torch.ones(1, n, dtype=dtype)
    pos = torch.arange(n).reshape(1, n)
    logits, _ = model(x, am, pos)
    lp = F.log_softmax(logits[0], dim=-1)
    tgt = torch.tensor(seq[1:], dtype=torch.long)
    tok = lp.gather(1, tgt.view(-1, 1)).view(-1)
    mask = torch.zeros(n)
    mask[resp_from - 1:] = 1.0
    return (tok * mask).sum()


def sample(model, prompt, n_new, dtype, gen):
    """自回歸取樣（多項式，固定種子）：每一步把整段重算一次（小模型，不做 KV 快取）。回傳回覆 token（不含 prompt）。"""
    ids = list(prompt)
    out = []
    with torch.no_grad():
        for _ in range(n_new):
            x = torch.tensor(ids, dtype=torch.long).reshape(1, -1)
            n = x.shape[1]
            logits, _ = model(x, torch.ones(1, n, dtype=dtype), torch.arange(n).reshape(1, n))
            p = F.softmax(logits[0, -1].double(), dim=-1)
            nxt = int(torch.multinomial(p, 1, generator=gen).item())
            ids.append(nxt)
            out.append(nxt)
            if nxt == EOS:
                break
    return out


def arith_reward(text, answer):
    """與 core/posttrain_losses.js 的 arithReward 相同語意：</think> 之後第一個數字與答案相等得 1，否則 0。"""
    import re
    k = text.find("</think>")
    if k < 0:
        return 0.0
    m = re.search(r"-?\d+(\.\d+)?", text[k + len("</think>"):])
    if not m:
        return 0.0
    try:
        return 1.0 if abs(float(m.group(0)) - float(answer)) < 1e-9 else 0.0
    except ValueError:
        return 0.0


def dump_grads(model, names, path):
    """第 1 步的梯度（裁剪前、更新前）寫成 JSON：{js 名稱: 扁平列表}，佈局與 JS 的 [輸入, 輸出] 相同（與 load_params 反向）。"""
    sd = dict(model.named_parameters())
    out = {}
    for js, tn, tr in names:
        g = sd[tn].grad.detach().to(torch.float64)
        if tr:
            g = g.t()
        out[js] = g.contiguous().reshape(-1).tolist()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)


def run(job):
    cfg = job["cfg"]
    dtype = torch.float64 if job.get("dtype") == "float64" else torch.float32
    torch.manual_seed(int(job.get("seed", 1)))
    gen = torch.Generator().manual_seed(int(job.get("seed", 1)))
    names = LF.js_names(cfg["L"])
    flat = LF.decode_tensors(open(job["init_file"], "rb").read())
    model = LF.build(cfg, dtype)
    LF.load_params(model, names, flat)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    model.train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=job["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=job["wd"])
    objective = job["objective"]
    emit({"event": "start", "objective": objective, "steps": job["steps"], "dtype": str(dtype)})

    if objective == "dpo":
        beta = float(job["beta"])
        pairs = json.load(open(job["pairs_file"], encoding="utf-8"))
    elif objective == "grpo":
        G, n_new = int(job["group"]), int(job["max_new"])
        prompts = json.load(open(job["prompts_file"], encoding="utf-8"))
    else:
        raise ValueError("未知的目標：" + str(objective))

    for s in range(job["steps"]):
        t0 = time.perf_counter()
        extra = {}
        if objective == "dpo":
            pr = pairs[s % len(pairs)]
            P = len(pr["prompt"])
            pc = seq_logp(model, pr["prompt"] + pr["chosen"], P, dtype)
            pj = seq_logp(model, pr["prompt"] + pr["rejected"], P, dtype)
            with torch.no_grad():
                rc = seq_logp(ref, pr["prompt"] + pr["chosen"], P, dtype)
                rj = seq_logp(ref, pr["prompt"] + pr["rejected"], P, dtype)
            z = beta * ((pc - rc) - (pj - rj))
            loss = -F.logsigmoid(z)
            extra = {"pc": float(pc), "pr": float(pj), "rc": float(rc), "rr": float(rj)}
        else:
            item = prompts[s % len(prompts)]
            P = len(item["prompt"])
            if job.get("samples_file"):
                # 固定取樣（對拍用）：每一步的 G 條回覆 token 由檔案給定，不重新取樣
                groups = json.load(open(job["samples_file"], encoding="utf-8"))
                samples = groups[s % len(groups)]
            else:
                samples = [sample(model, item["prompt"], n_new, dtype, gen) for _ in range(G)]
            rewards = [arith_reward(bytes([t for t in smp if t < 256]).decode("utf-8", "replace"), item["answer"]) for smp in samples]
            r = torch.tensor(rewards, dtype=torch.float64)
            adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
            terms = []
            for smp, a in zip(samples, adv):
                if not smp:
                    continue
                lp_sum = seq_logp(model, item["prompt"] + smp, P, dtype)
                n_resp = max(1, len(smp))
                terms.append(-float(a) * lp_sum / (n_resp * G))
            loss = torch.stack(terms).sum() if terms else torch.zeros(())
            extra = {"rewards": rewards, "adv": [float(x) for x in adv]}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if s == 0 and job.get("grads_file"):
            dump_grads(model, names, job["grads_file"])
        gn = torch.nn.utils.clip_grad_norm_(params, job["clip"])
        opt.step()
        ms = (time.perf_counter() - t0) * 1000.0
        emit({"step": s + 1, "loss": float(loss.detach()), "ms": round(ms, 3), "gradNorm": float(gn), **extra})
    emit({"event": "done", "ok": True, "steps": job["steps"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    a = ap.parse_args()
    with open(a.job, encoding="utf-8") as f:
        run(json.load(f))


if __name__ == "__main__":
    main()
