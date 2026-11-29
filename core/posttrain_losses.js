(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaPosttrainLosses = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 後訓練的損失（純函式，CPU，f64）：DPO 與 GRPO 的最小版。與 PyTorch（autograd）的小型 fixture 對拍（tests/core/posttrain_losses_test.js）。
// 約定：logits 為 T×V（列優先）；targets 長 T；mask 長 T（1＝這個位置是回覆、計入 log 機率）。
// 序列的 log 機率＝Σ_t mask_t · log softmax(logits_t)[targets_t]。

function logsumexpRow(lg, off, V) {
  let mx = -Infinity; for (let j = 0; j < V; j++) if (lg[off + j] > mx) mx = lg[off + j];
  let s = 0; for (let j = 0; j < V; j++) s += Math.exp(lg[off + j] - mx);
  return mx + Math.log(s);
}

// 序列 log 機率與它對 logits 的梯度（∂sum／∂logits）：mask_t·(onehot(target_t) − softmax_t)
function seqLogProb(logits, targets, mask, T, V) {
  let sum = 0; const grad = new Float64Array(T * V);
  for (let t = 0; t < T; t++) {
    if (!mask[t]) continue;
    const off = t * V, lse = logsumexpRow(logits, off, V);
    sum += logits[off + targets[t]] - lse;
    for (let j = 0; j < V; j++) grad[off + j] = (j === targets[t] ? 1 : 0) - Math.exp(logits[off + j] - lse);
  }
  return { sum: sum, grad: grad };
}

// 數值穩定的 logsigmoid(x) = −softplus(−x)
function logsigmoid(x) { return x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x)); }
function sigmoid(x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); }

// DPO（Rafailov et al.）：L = −mean_i logsigmoid(β·((πc−rc) − (πr−rr)))。
// pairs：[{pc, pr, rc, rr}]（序列 log 機率：策略與參考）。回傳 loss 與每對對 pc、pr 的梯度（已含 mean 的 1/N）。
function dpoLoss(pairs, beta) {
  const N = pairs.length; let loss = 0; const dpc = [], dpr = [];
  pairs.forEach((p, i) => {
    const z = beta * ((p.pc - p.rc) - (p.pr - p.rr));
    loss += -logsigmoid(z) / N;
    const g = -beta * sigmoid(-z) / N;   // dL/dz·dz/dpc 的因子：d(−logsigmoid(z))/dz = −σ(−z)
    dpc[i] = g; dpr[i] = -g;
  });
  return { loss: loss, dpc: dpc, dpr: dpr };
}

// GRPO 的優勢值：同一組（同一題）內的獎勵標準化。A_i = (r_i − mean) / (std + eps)，std 為母體標準差（與 torch.std(unbiased=False) 相同）。
function grpoAdvantages(rewards, eps) {
  const G = rewards.length, e = eps == null ? 1e-4 : eps;
  const mean = rewards.reduce((a, b) => a + b, 0) / G;
  const varr = rewards.reduce((a, b) => a + (b - mean) * (b - mean), 0) / G;
  const std = Math.sqrt(varr);
  return rewards.map((r) => (r - mean) / (std + e));
}

// GRPO 策略梯度損失（on-policy 一步）：L = −(1/G) Σ_i A_i · mean_t logp_it。
// tokLogp：每個樣本的逐 token log 機率陣列（長度 n_i）。回傳 loss 與 dL／dlogp_it（逐 token，同形狀）。
function grpoLoss(tokLogp, adv) {
  const G = tokLogp.length; let loss = 0; const grads = [];
  tokLogp.forEach((lp, i) => {
    const n = lp.length;
    let m = 0; for (let t = 0; t < n; t++) m += lp[t];
    m /= n;
    loss += -adv[i] * m / G;
    grads.push(lp.map(() => -adv[i] / (G * n)));
  });
  return { loss: loss, grads: grads };
}

// 算術題的可驗證獎勵：取 </think> 之後的答案，抽出第一個數字（可含負號與小數），與標準答案相等（數值比較）回 1，否則 0。
// 沒有數字或沒有 </think> 也回 0（格式不符不給分）。
function arithReward(text, answer) {
  const s = String(text == null ? '' : text);
  const k = s.indexOf('</think>');
  if (k < 0) return 0;
  const m = /-?\d+(\.\d+)?/.exec(s.slice(k + '</think>'.length));
  if (!m) return 0;
  return Math.abs(parseFloat(m[0]) - Number(answer)) < 1e-9 ? 1 : 0;
}

return { seqLogProb, logsigmoid, sigmoid, dpoLoss, grpoAdvantages, grpoLoss, arithReward };
});
