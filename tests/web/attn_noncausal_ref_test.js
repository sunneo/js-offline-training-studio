'use strict';
// CPU 注意力參考的 causal 旗標測試：false＝每個 (i,h) 對所有 j 做 softmax（無因果遮罩）；預設 true 與舊行為相同。
// 前向對獨立的暴力公式比對；反向用有限差分（不依賴參考本身）。用法：node tests/web/attn_noncausal_ref_test.js
const assert = require('assert');
const path = require('path');
const TSD = require(path.join(__dirname, '../../training/train_step_device.js'));
let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e).slice(0, 300)); } };
let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
const mk = (n) => Float64Array.from({ length: n }, () => rnd() * 2);
const T = 5, H = 2, hd = 3, d = H * hd;
const q = mk(T * d), k = mk(T * d), v = mk(T * d), dao = mk(T * d);
function brute(causal) {
  const ao = new Float64Array(T * d), sc = 1 / Math.sqrt(hd);
  for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
    const J = causal ? i + 1 : T; const s = [];
    for (let j = 0; j < J; j++) { let z = 0; for (let t = 0; t < hd; t++) z += q[i * d + h * hd + t] * k[j * d + h * hd + t]; s.push(Math.exp(z * sc)); }
    const Z = s.reduce((a, b) => a + b, 0);
    for (let t = 0; t < hd; t++) { let z = 0; for (let j = 0; j < J; j++) z += s[j] / Z * v[j * d + h * hd + t]; ao[i * d + h * hd + t] = z; }
  }
  return ao;
}
const maxd = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
check('非因果前向＝暴力公式（每列對所有 j 做 softmax），容許 1e-12', () => {
  const r = TSD.attnFwdRef(q, k, v, T, H, hd, false);
  assert.ok(maxd(r.ao, brute(false)) < 1e-12, maxd(r.ao, brute(false)));
});
check('預設（不傳旗標）＝因果，與舊行為相同', () => {
  const r = TSD.attnFwdRef(q, k, v, T, H, hd);
  assert.ok(maxd(r.ao, brute(true)) < 1e-12);
});
check('非因果：每列的機率和為 1，且列的上三角也有機率（不被遮）', () => {
  const r = TSD.attnFwdRef(q, k, v, T, H, hd, false);
  for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
    let s = 0; for (let j = 0; j < T; j++) s += r.pm[(h * T + i) * T + j];
    assert.ok(Math.abs(s - 1) < 1e-12, 'row sum ' + s);
    assert.ok(r.pm[(h * T + i) * T + (T - 1)] > 0, '未遮');
  }
});
check('非因果反向：dq、dk、dv 與有限差分一致（容許 1e-6）', () => {
  const fw = (qq, kk, vv) => TSD.attnFwdRef(qq, kk, vv, T, H, hd, false).ao;
  const pm = TSD.attnFwdRef(q, k, v, T, H, hd, false).pm;
  const bw = TSD.attnBwdRef(dao, q, k, v, pm, T, H, hd, false);
  const L = (qq, kk, vv) => { const a = fw(qq, kk, vv); let s = 0; for (let i = 0; i < a.length; i++) s += dao[i] * a[i]; return s; };
  const h = 1e-6;
  for (const [name, arr, grad] of [['dq', q, bw.dq], ['dk', k, bw.dk], ['dv', v, bw.dv]]) {
    for (const idx of [0, 4, 9, 13]) {
      const p = Float64Array.from(arr); p[idx] += h; const m = Float64Array.from(arr); m[idx] -= h;
      const args = { q: [q, k, v], dq: null };
      const num = name === 'dq' ? (L(p, k, v) - L(m, k, v)) / (2 * h) : name === 'dk' ? (L(q, p, v) - L(q, m, v)) / (2 * h) : (L(q, k, p) - L(q, k, m)) / (2 * h);
      assert.ok(Math.abs(num - grad[idx]) < 1e-6, name + '[' + idx + '] 解析 ' + grad[idx] + ' vs 數值 ' + num);
    }
  }
});
console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
