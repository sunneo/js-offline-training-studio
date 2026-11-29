'use strict';
// cudaweb 損失遮罩的公式測試（不需要 GPU）：training/full_param_step_device.js 在 GPU 上的遮罩寫法是
//   dl ＝ mask_rows ⊙ crossEntropy(logits, tgt, invT＝1/cnt).dl，損失 ＝ Σ(計入位置的逐位置損失)／cnt。
// 這裡用與 GPU 核心相同的語意（crossEntropyRef：逐位置損失＝logsumexp − 目標 logit；dl＝(softmax−onehot)·invT）
// 在 CPU 上算一遍，與獨立寫的參考（只對計入位置逐一計算）逐元素比較。
// GPU 實際數值（cudaweb 對 cpu-py）需要在 Electron 渲染行程跑，見回報；本測試只保證公式本身正確。
// 用法：node tests/web/cudaweb_mask_formula.test.js
const path = require('path');
const G = require(path.join(__dirname, '../../training/full_param_step_device.js'));

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

// 與 nn_ops.crossEntropyRef 相同語意的 CPU 版（GPU 核心的數學）
function crossEntropyLike(lg, tg, T, V, invT) {
  const rows = new Float64Array(T), dl = new Float64Array(T * V);
  for (let t = 0; t < T; t++) {
    let mx = -Infinity; for (let j = 0; j < V; j++) if (lg[t * V + j] > mx) mx = lg[t * V + j];
    let s = 0; for (let j = 0; j < V; j++) s += Math.exp(lg[t * V + j] - mx);
    rows[t] = Math.log(s) - (lg[t * V + tg[t]] - mx);
    for (let j = 0; j < V; j++) dl[t * V + j] = (Math.exp(lg[t * V + j] - mx) / s - (j === tg[t] ? 1 : 0)) * invT;
  }
  return { rows, dl };
}
// 獨立參考：只對計入位置逐一算（不經過 invT 或列遮罩）
function reference(lg, tg, T, V, w) {
  const cnt = w.reduce((a, b) => a + b, 0);
  const dl = new Float64Array(T * V); let loss = 0;
  for (let t = 0; t < T; t++) {
    if (!w[t]) continue;
    let mx = -Infinity; for (let j = 0; j < V; j++) if (lg[t * V + j] > mx) mx = lg[t * V + j];
    let s = 0; for (let j = 0; j < V; j++) s += Math.exp(lg[t * V + j] - mx);
    loss += -(lg[t * V + tg[t]] - mx - Math.log(s));
    for (let j = 0; j < V; j++) dl[t * V + j] = (Math.exp(lg[t * V + j] - mx) / s - (j === tg[t] ? 1 : 0)) / cnt;
  }
  return { loss: cnt > 0 ? loss / cnt : 0, dl };
}
// GPU 寫法：invT＝1/cnt，再乘列遮罩；損失用 seqLossOf
function gpuStyle(lg, tg, T, V, mask) {
  const mk = G.lossMaskFor([mask], 0, T);
  const invT = mk.cnt > 0 ? 1 / mk.cnt : 0;
  const ce = crossEntropyLike(lg, tg, T, V, invT);
  const rowMask = G.maskRowsF32(mk.w, V);
  const dl = new Float64Array(T * V); for (let i = 0; i < dl.length; i++) dl[i] = ce.dl[i] * rowMask[i];
  const loss = G.seqLossOf({ T, w: mk.w, cnt: mk.cnt }, ce.rows);
  return { loss, dl };
}

const T_ = 6, V_ = 9;
let seed = 3; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
const lg = new Float64Array(T_ * V_); for (let i = 0; i < lg.length; i++) lg[i] = (rnd() - 0.5) * 4;
const tg = Array.from({ length: T_ }, (_, t) => (t * 5 + 1) % V_);
const mask = [0, 0, 1, 1, 0, 1];

{
  const g = gpuStyle(lg, tg, T_, V_, mask), r = reference(lg, tg, T_, V_, mask);
  check('損失：GPU 寫法 ＝ 獨立參考（絕對誤差 < 1e-12）', Math.abs(g.loss - r.loss) < 1e-12, { g: g.loss, r: r.loss });
  let dmax = 0; for (let i = 0; i < r.dl.length; i++) dmax = Math.max(dmax, Math.abs(g.dl[i] - r.dl[i]));
  check('梯度（dlogits）：GPU 寫法 ＝ 獨立參考（絕對誤差 < 1e-12）', dmax < 1e-12, { dmax });
  let zeroRows = true; for (let t = 0; t < T_; t++) if (!mask[t]) for (let j = 0; j < V_; j++) if (g.dl[t * V_ + j] !== 0) zeroRows = false;
  check('被遮的列梯度全為 0', zeroRows);
}
{
  // 提示 token 換掉（被遮位置的目標換掉）：損失與梯度完全不變
  const tg2 = tg.slice(); tg2[0] = (tg[0] + 4) % V_; tg2[1] = (tg[1] + 2) % V_; tg2[4] = (tg[4] + 3) % V_;
  const a = gpuStyle(lg, tg, T_, V_, mask), b = gpuStyle(lg, tg2, T_, V_, mask);
  check('被遮目標換掉：損失完全不變', a.loss === b.loss, { a: a.loss, b: b.loss });
  let dd = 0; for (let i = 0; i < a.dl.length; i++) dd = Math.max(dd, Math.abs(a.dl[i] - b.dl[i]));
  check('被遮目標換掉：梯度完全不變', dd === 0, { dd });
  // 對照：計入位置的目標換掉，損失會變
  const tg3 = tg.slice(); tg3[2] = (tg[2] + 1) % V_;
  check('對照：計入位置的目標換掉，損失會變', Math.abs(gpuStyle(lg, tg3, T_, V_, mask).loss - a.loss) > 1e-9);
}
{
  const z = gpuStyle(lg, tg, T_, V_, [0, 0, 0, 0, 0, 0]);
  check('全遮：損失 0、梯度 0', z.loss === 0 && z.dl.every((x) => x === 0));
}
{
  // 沒有遮罩（全 1）＝舊行為：損失 ＝ 平均（÷T），梯度 ＝ (p−onehot)/T
  const ones = [1, 1, 1, 1, 1, 1];
  const g = gpuStyle(lg, tg, T_, V_, ones), r = crossEntropyLike(lg, tg, T_, V_, 1 / T_);
  const lossOld = r.rows.reduce((a, b) => a + b, 0) / T_;
  check('全 1 遮罩：損失 ＝ 舊的平均（÷T）', Math.abs(g.loss - lossOld) < 1e-12, { g: g.loss, old: lossOld });
  let dmax = 0; for (let i = 0; i < r.dl.length; i++) dmax = Math.max(dmax, Math.abs(g.dl[i] - r.dl[i]));
  check('全 1 遮罩：梯度 ＝ 舊的 (p−onehot)/T', dmax < 1e-12, { dmax });
}
{
  let threw = false; try { G.lossMaskFor([[0, 2, 1, 0, 0, 1]], 0, T_); } catch (e) { threw = /0 或 1/.test(String(e.message)); }
  check('遮罩值不是 0／1 會丟錯', threw);
}

console.log('\n' + ok + ' passed, ' + bad + ' failed');
if (bad) process.exit(1);
