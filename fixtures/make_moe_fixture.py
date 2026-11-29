# MoE 層的 PyTorch 參考（autograd，fp64）：top-k 路由（softmax 閘門，k=2，取出後重新正規化）、SwiGLU 專家 FFN、
# 負載平衡輔助損失 aux = E · Σ_e f_e · Pm_e（f 為分派比例、不可微；Pm 為平均路由機率）。
# 用法：python make_moe_fixture.py  → 寫入同目錄的 moe_expected.json。對拍對象：core/moe_core.js（tests/core/moe_core_test.js）。
import json, os, torch
import torch.nn.functional as F

torch.manual_seed(11)
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
T, D, FH, E, K = 6, 4, 5, 4, 2
ALPHA = 0.01

def leaf(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).detach().requires_grad_(True)

x = leaf(T, D)
Wr = leaf(D, E)
Wg = leaf(E, D, FH, scale=0.5)
Wu = leaf(E, D, FH, scale=0.5)
Wd = leaf(E, FH, D, scale=0.5)
C = torch.randn(T, D)  # 上游梯度（dL/dy）：讓每個輸出都有梯度

p = F.softmax(x @ Wr, dim=-1)
topv, topi = p.topk(K, dim=-1)
mask = torch.zeros(T, E).scatter_(1, topi, 1.0)
Z = (p * mask).sum(-1, keepdim=True)
g = p * mask / Z                      # 重新正規化的閘門（只有被選到的專家非零）
y = torch.zeros(T, D)
for e in range(E):
    h = F.silu(x @ Wg[e]) * (x @ Wu[e])
    y = y + g[:, e:e + 1] * (h @ Wd[e])
f = (mask.sum(0) / (T * K)).detach()  # 分派比例（不可微）
Pm = p.mean(0)
aux = E * (f * Pm).sum()
loss = (y * C).sum() + ALPHA * aux
loss.backward()

out = {
    "cfg": {"T": T, "D": D, "F": FH, "E": E, "K": K, "alpha": ALPHA},
    "x": x.detach().reshape(-1).tolist(), "Wr": Wr.detach().reshape(-1).tolist(),
    "Wg": Wg.detach().reshape(-1).tolist(), "Wu": Wu.detach().reshape(-1).tolist(), "Wd": Wd.detach().reshape(-1).tolist(),
    "C": C.reshape(-1).tolist(), "topi": topi.tolist(),
    "y": y.detach().reshape(-1).tolist(), "aux": float(aux.detach()), "loss": float(loss.detach()),
    "grad": {
        "x": x.grad.reshape(-1).tolist(), "Wr": Wr.grad.reshape(-1).tolist(),
        "Wg": Wg.grad.reshape(-1).tolist(), "Wu": Wu.grad.reshape(-1).tolist(), "Wd": Wd.grad.reshape(-1).tolist(),
    },
    "torch": torch.__version__,
}
json.dump(out, open(os.path.join(HERE, "moe_expected.json"), "w", encoding="utf-8"))
print("loss", out["loss"], "aux", out["aux"], "topi", out["topi"], "torch", torch.__version__)
