'use strict';
// 後訓練損失對拍（DPO、GRPO）：與 PyTorch autograd 的 fixture（fixtures/posttrain_expected.json）逐值比較（fp64，容許 1e-10）。
// 用法：node tests/core/posttrain_losses_test.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const P = require(path.join(__dirname, '../../core/posttrain_losses.js'));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, '../../fixtures/posttrain_expected.json'), 'utf8'));
const TOL = 1e-10;

let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e).slice(0, 300)); } };
const maxAbs2 = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) for (let j = 0; j < a[i].length; j++) m = Math.max(m, Math.abs(a[i][j] - b[i][j])); return m; };

// 逐 token 的 log softmax（與 PyTorch log_softmax 同義）
function tokLogp(L, y) {
  return y.map((yt, t) => {
    const row = L[t]; let mx = -Infinity; for (const x of row) if (x > mx) mx = x;
    let s = 0; for (const x of row) s += Math.exp(x - mx);
    return row[yt] - (mx + Math.log(s));
  });
}
// 對 logits 的梯度：Σ_t g_t·(onehot(y_t) − softmax_t)
function gradFromTokGrads(L, y, g) {
  return L.map((row, t) => {
    let mx = -Infinity; for (const x of row) if (x > mx) mx = x;
    let s = 0; for (const x of row) s += Math.exp(x - mx);
    return row.map((x, j) => g[t] * ((j === y[t] ? 1 : 0) - Math.exp(x - mx) / s));
  });
}

check('DPO：損失與每個 logits 的梯度 ＝ PyTorch（N=2，容許 1e-10）', () => {
  const beta = ref.dpo.beta;
  const pairs = [], sc = [];
  const flat = (M) => [].concat(...M);
  ref.dpo.pairs.forEach((p) => {
    const c = P.seqLogProb(flat(p.Lc), p.tc, p.mc, p.Lc.length, p.Lc[0].length);
    const r = P.seqLogProb(flat(p.Lr), p.tr, p.mr, p.Lr.length, p.Lr[0].length);
    const rc = P.seqLogProb(flat(p.Rc), p.tc, p.mc, p.Rc.length, p.Rc[0].length).sum;
    const rr = P.seqLogProb(flat(p.Rr), p.tr, p.mr, p.Rr.length, p.Rr[0].length).sum;
    pairs.push({ pc: c.sum, pr: r.sum, rc: rc, rr: rr });
    sc.push({ c: c.grad, r: r.grad });
  });
  const out = P.dpoLoss(pairs, beta);
  assert.ok(Math.abs(out.loss - ref.dpo.loss) < TOL, 'loss ' + out.loss + ' vs ' + ref.dpo.loss);
  for (let i = 0; i < pairs.length; i++) {
    const T = ref.dpo.pairs[i].Lc.length, V = ref.dpo.pairs[i].Lc[0].length;
    const gc = [], gr = [];
    for (let t = 0; t < T; t++) { gc.push([]); gr.push([]); for (let j = 0; j < V; j++) { gc[t].push(out.dpc[i] * sc[i].c[t * V + j]); gr[t].push(out.dpr[i] * sc[i].r[t * V + j]); } }
    assert.ok(maxAbs2(gc, ref.dpo.grad_Lc[i]) < TOL, '第 ' + i + ' 對 Lc 梯度差 ' + maxAbs2(gc, ref.dpo.grad_Lc[i]));
    assert.ok(maxAbs2(gr, ref.dpo.grad_Lr[i]) < TOL, '第 ' + i + ' 對 Lr 梯度差 ' + maxAbs2(gr, ref.dpo.grad_Lr[i]));
  }
});

check('GRPO：優勢值 ＝ PyTorch（標準化，母體標準差）', () => {
  const adv = P.grpoAdvantages(ref.grpo.rewards, 1e-4);
  adv.forEach((a, i) => assert.ok(Math.abs(a - ref.grpo.adv[i]) < TOL, '第 ' + i + ' 個優勢 ' + a + ' vs ' + ref.grpo.adv[i]));
});

check('GRPO：損失與每個取樣 logits 的梯度 ＝ PyTorch（容許 1e-10）', () => {
  const adv = P.grpoAdvantages(ref.grpo.rewards, 1e-4);
  const lps = ref.grpo.samples.map((s) => tokLogp(s.L, s.y));
  const out = P.grpoLoss(lps, adv);
  assert.ok(Math.abs(out.loss - ref.grpo.loss) < TOL, 'loss ' + out.loss + ' vs ' + ref.grpo.loss);
  ref.grpo.samples.forEach((s, i) => {
    const g = gradFromTokGrads(s.L, s.y, out.grads[i]);
    assert.ok(maxAbs2(g, ref.grpo.grad_L[i]) < TOL, '第 ' + i + ' 個取樣梯度差 ' + maxAbs2(g, ref.grpo.grad_L[i]));
  });
});

check('logsigmoid 數值穩定：大正值、大負值不溢位', () => {
  assert.ok(Math.abs(P.logsigmoid(800)) < 1e-12);
  assert.ok(Math.abs(P.logsigmoid(-800) - (-800)) < 1e-9);
  assert.ok(Math.abs(P.logsigmoid(0) - Math.log(0.5)) < 1e-15);
});
check('DPO：偏好已被滿足很多（z 很大）時梯度趨近 0，損失趨近 0', () => {
  const out = P.dpoLoss([{ pc: 100, pr: -100, rc: 0, rr: 0 }], 1);
  assert.ok(out.loss < 1e-12 && Math.abs(out.dpc[0]) < 1e-12);
});
check('GRPO：全部獎勵相同 → 優勢值全為 0（沒有相對好壞就不學）', () => {
  P.grpoAdvantages([1, 1, 1, 1], 1e-4).forEach((a) => assert.ok(Math.abs(a) < 1e-12));
});
check('GRPO：優勢值平均為 0', () => {
  const a = P.grpoAdvantages([0, 1, 0.5, 0.25], 1e-4);
  assert.ok(Math.abs(a.reduce((x, y) => x + y, 0)) < 1e-12);
});
check('算術獎勵：取 </think> 之後第一個數字，與答案數值相等才得 1；格式不符得 0', () => {
  assert.strictEqual(P.arithReward('<think>2+3</think>5', 5), 1);
  assert.strictEqual(P.arithReward('<think>2+3</think>答案是 5.0', 5), 1);
  assert.strictEqual(P.arithReward('<think>2+3</think>6', 5), 0);
  assert.strictEqual(P.arithReward('答案是 5', 5), 0);
  assert.strictEqual(P.arithReward('<think>想</think>沒有數字', 5), 0);
  assert.strictEqual(P.arithReward('<think>想</think>-3', -3), 1);
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
