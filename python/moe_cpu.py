"""cpu-py 的 MoE 層參考（torch，f32）：與 core/moe_core.js 同一個前向（softmax 路由、top-k 重新正規化、SwiGLU 專家、aux 負載平衡），
用 autograd 算梯度，跑 SGD 數步。用來與 cudaweb 的裝置路徑（training/moe_layer_device.js）對拍。
工作檔（job.json）：cfg {T,D,F,E,K}, alpha, lr, steps, x, C, Wr, Wg, Wu, Wd（扁平列表，JS 的版面：Wr [D×E]、Wg/Wu [E×D×F]、Wd [E×F×D]）。
輸出（stdout，每行一個 JSON）：{"step","loss","aux"}；第 1 步另有 "grads"（裁剪前、更新前；扁平列表，JS 版面）。
"""
import json
import sys

import torch
import torch.nn.functional as F


def forward(cfg, x, Wr, Wg, Wu, Wd, C, alpha):
    T, D, FH, E, K = cfg["T"], cfg["D"], cfg["F"], cfg["E"], cfg["K"]
    p = F.softmax(x @ Wr, dim=-1)
    topi = p.topk(K, dim=-1).indices
    mask = torch.zeros(T, E, dtype=p.dtype).scatter_(1, topi, 1.0)
    Z = (p * mask).sum(-1, keepdim=True)
    g = p * mask / Z
    y = torch.zeros(T, D, dtype=p.dtype)
    for e in range(E):
        h = F.silu(x @ Wg[e]) * (x @ Wu[e])
        y = y + g[:, e:e + 1] * (h @ Wd[e])
    f = (mask.sum(0) / (T * K)).detach()
    Pm = p.mean(0)
    aux = E * (f * Pm).sum()
    loss = (y * C).sum() + alpha * aux
    return loss, aux


def moe_mlp(x, Wr, Wg, Wu, Wd, E, K):
    """LM 路由用的 MoE 區塊（與 forward 相同式子，不含損失）：x [T×D] → (y [T×D], aux 純量)。
    Wr [D×E]、Wg/Wu [E×D×F]、Wd [E×F×D]。aux＝E·Σ_e f_e·Pm_e，f 不可微（分派比例）。"""
    p = F.softmax(x @ Wr, dim=-1)
    topi = p.topk(K, dim=-1).indices
    mask = torch.zeros(x.shape[0], E, dtype=p.dtype).scatter_(1, topi, 1.0)
    Z = (p * mask).sum(-1, keepdim=True)
    g = p * mask / Z
    y = torch.zeros_like(x)
    for e in range(E):
        h = F.silu(x @ Wg[e]) * (x @ Wu[e])
        y = y + g[:, e:e + 1] * (h @ Wd[e])
    f = (mask.sum(0) / (x.shape[0] * K)).detach()
    aux = E * (f * p.mean(0)).sum()
    return y, aux


def run(job):
    cfg = job["cfg"]
    T, D, FH, E = cfg["T"], cfg["D"], cfg["F"], cfg["E"]
    dt = torch.float32
    x = torch.tensor(job["x"], dtype=dt).reshape(T, D)
    C = torch.tensor(job["C"], dtype=dt).reshape(T, D)
    Wr = torch.tensor(job["Wr"], dtype=dt).reshape(D, E).clone().requires_grad_(True)
    Wg = torch.tensor(job["Wg"], dtype=dt).reshape(E, D, FH).clone().requires_grad_(True)
    Wu = torch.tensor(job["Wu"], dtype=dt).reshape(E, D, FH).clone().requires_grad_(True)
    Wd = torch.tensor(job["Wd"], dtype=dt).reshape(E, FH, D).clone().requires_grad_(True)
    params = [Wr, Wg, Wu, Wd]
    for s in range(int(job["steps"])):
        loss, aux = forward(cfg, x, Wr, Wg, Wu, Wd, C, float(job["alpha"]))
        for q in params:
            q.grad = None
        loss.backward()
        out = {"step": s + 1, "loss": float(loss.detach()), "aux": float(aux.detach())}
        if s == 0:
            out["grads"] = {
                "Wr": Wr.grad.reshape(-1).tolist(),
                "Wg": Wg.grad.reshape(-1).tolist(),
                "Wu": Wu.grad.reshape(-1).tolist(),
                "Wd": Wd.grad.reshape(-1).tolist(),
            }
        print(json.dumps(out), flush=True)
        with torch.no_grad():
            for q in params:
                q -= float(job["lr"]) * q.grad
    print(json.dumps({"event": "done"}), flush=True)


if __name__ == "__main__":
    with open(sys.argv[sys.argv.index("--job") + 1], encoding="utf-8") as f:
        run(json.load(f))
