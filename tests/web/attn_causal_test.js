'use strict';
// S5 的節點版（不需要 GPU）：注意力的 CPU 參考（train_step_device.js 的 attnFwdRef／attnBwdRef）與「破壞因果遮罩」的負對照。
// 目的：證明對拍的判準抓得到因果遮罩被破壞（未來位置可見）。GPU 實機對拍結果見 Electron 評估（另記於回報）。
// 用法：node tests/web/attn_causal_test.js
const assert = require('assert');
const path = require('path');
const TSD = require(path.join(__dirname, '../../training/train_step_device.js'));

let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };

const T = 8, H = 2, hd = 8, d = H * hd;
let seed = 5; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
const mk = (n) => Float64Array.from({ length: n }, rnd);
const q = mk(T * d), k = mk(T * d), v = mk(T * d), dao = mk(T * d);

// 破壞因果遮罩：每個位置對所有 j 做 softmax（未來位置可見）
function attnNonCausal(q, k, v, T, H, hd) {
  const d = H * hd, sc = 1 / Math.sqrt(hd), ao = new Float64Array(T * d);
  for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
    const s = []; let mx = -Infinity;
    for (let j = 0; j < T; j++) { let z = 0; for (let t = 0; t < hd; t++) z += q[i * d + h * hd + t] * k[j * d + h * hd + t]; z *= sc; s.push(z); if (z > mx) mx = z; }
    let sum = 0; for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }
    for (let t = 0; t < hd; t++) { let z = 0; for (let j = 0; j < T; j++) z += (s[j] / sum) * v[j * d + h * hd + t]; ao[i * d + h * hd + t] = z; }
  }
  return ao;
}
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < b.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

const causal = TSD.attnFwdRef(q, k, v, T, H, hd);
check('因果參考：位置 0 只看自己，輸出等於 v[0]（每個頭）', () => {
  for (let h = 0; h < H; h++) for (let t = 0; t < hd; t++) assert.ok(Math.abs(causal.ao[h * hd + t] - v[h * hd + t]) < 1e-12);
});
check('因果參考：softmax 權重只在 j ≤ i，每列加總為 1', () => {
  for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
    let s = 0; for (let j = 0; j < T; j++) { const w = causal.pm[(h * T + i) * T + j]; if (j > i) assert.strictEqual(w, 0); s += w; }
    assert.ok(Math.abs(s - 1) < 1e-12);
  }
});
check('負對照：破壞因果遮罩後，輸出與因果參考差距遠大於判準（1e-3）', () => {
  const bad = attnNonCausal(q, k, v, T, H, hd);
  assert.ok(maxAbs(bad, causal.ao) > 1e-3, '負對照沒有被抓到：' + maxAbs(bad, causal.ao));
});
check('反向參考可算（dq、dk、dv 長度正確）', () => {
  const b = TSD.attnBwdRef(dao, q, k, v, causal.pm, T, H, hd);
  assert.strictEqual(b.dq.length, T * d); assert.strictEqual(b.dk.length, T * d); assert.strictEqual(b.dv.length, T * d);
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
