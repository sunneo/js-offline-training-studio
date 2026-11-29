# 後訓練損失的 PyTorch 參考（autograd，fp64）：DPO 與 GRPO 的小型 fixture。
# 用法：python make_posttrain_fixture.py   → 寫入 posttrain_expected.json（同目錄）。
# 對拍對象：core/posttrain_losses.js 的 dpoLoss、grpoLoss（tests/core/posttrain_losses_test.js）。
import json, os, torch
import torch.nn.functional as F

torch.manual_seed(7)
HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_default_dtype(torch.float64)
T, V, BETA = 4, 6, 0.5

def seq_logp(logits, targets, mask):
    lp = F.log_softmax(logits, dim=-1)
    tok = lp.gather(1, targets.view(-1, 1)).view(-1)
    return (tok * mask).sum()

# ---- DPO：N=2 對偏好 ----
pairs_in, pairs_out = [], []
for i in range(2):
    Lc = torch.randn(T, V, requires_grad=True)
    Lr = torch.randn(T, V, requires_grad=True)
    Rc = torch.randn(T, V)
    Rr = torch.randn(T, V)
    tc = torch.randint(0, V, (T,))
    tr = torch.randint(0, V, (T,))
    mc = torch.tensor([0., 0., 1., 1.])
    mr = torch.tensor([0., 1., 1., 1.])
    pairs_in.append({"Lc": Lc.detach().tolist(), "Lr": Lr.detach().tolist(), "Rc": Rc.tolist(), "Rr": Rr.tolist(),
                     "tc": tc.tolist(), "tr": tr.tolist(), "mc": mc.tolist(), "mr": mr.tolist()})
    pairs_out.append((Lc, Lr, Rc, Rr, tc, tr, mc, mr))
pc = torch.stack([seq_logp(p[0], p[4], p[6]) for p in pairs_out])
pr = torch.stack([seq_logp(p[1], p[5], p[7]) for p in pairs_out])
rc = torch.stack([seq_logp(p[2], p[4], p[6]) for p in pairs_out])
rr = torch.stack([seq_logp(p[3], p[5], p[7]) for p in pairs_out])
dpo_loss = -F.logsigmoid(BETA * ((pc - rc) - (pr - rr))).mean()
dpo_loss.backward()
dpo = {"beta": BETA, "pairs": pairs_in, "loss": dpo_loss.item(),
       "grad_Lc": [p[0].grad.tolist() for p in pairs_out], "grad_Lr": [p[1].grad.tolist() for p in pairs_out]}

# ---- GRPO：一題 G=4 個取樣，每個取樣 n_i 個回覆 token，V=6 ----
G = 4
lens = [3, 5, 2, 4]
rewards = [1.0, 0.0, 0.0, 1.0]
Ls, Ys = [], []
for n in lens:
    Ls.append(torch.randn(n, V, requires_grad=True))
    Ys.append(torch.randint(0, V, (n,)))
rew = torch.tensor(rewards)
adv = (rew - rew.mean()) / (rew.std(unbiased=False) + 1e-4)
loss_terms = []
for L, y, a in zip(Ls, Ys, adv):
    lp = F.log_softmax(L, dim=-1).gather(1, y.view(-1, 1)).view(-1)
    loss_terms.append(-a * lp.mean() / G)
grpo_loss = torch.stack(loss_terms).sum()
grpo_loss.backward()
grpo = {"rewards": rewards, "lens": lens, "samples": [{"L": L.detach().tolist(), "y": y.tolist()} for L, y in zip(Ls, Ys)],
        "adv": adv.tolist(), "loss": grpo_loss.item(), "grad_L": [L.grad.tolist() for L in Ls]}

json.dump({"dpo": dpo, "grpo": grpo, "torch": torch.__version__}, open(os.path.join(HERE, "posttrain_expected.json"), "w", encoding="utf-8"))
print("dpo loss", dpo["loss"], "grpo loss", grpo["loss"], "adv", grpo["adv"], "torch", torch.__version__)
