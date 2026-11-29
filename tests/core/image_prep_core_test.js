'use strict';
// 影像前處理對拍：與 PyTorch（F.interpolate nearest、/255、正規化、patch 切分）的小型 fixture 逐值比較（f64，容許 1e-12）。
// 用法：node tests/core/image_prep_core_test.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const IP = require(path.join(__dirname, '../../core/image_prep_core.js'));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, '../../fixtures/image_prep_expected.json'), 'utf8'));
let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e).slice(0, 300)); } };
const maxDiff = (a, b) => { assert.strictEqual(a.length, b.length, '長度 ' + a.length + ' vs ' + b.length); let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

ref.cases.forEach((c, i) => {
  check('案例 ' + i + '（' + c.H + '×' + c.W + ' → ' + c.S + '×' + c.S + '，patch ' + c.P + '）：端到端與 PyTorch 相同（容許 1e-12）', () => {
    const out = IP.preprocess(Float64Array.from(c.img), { H: c.H, W: c.W, C: c.C, S: c.S, P: c.P, mean: c.mean, std: c.std });
    assert.strictEqual(out.N, (c.S / c.P) * (c.S / c.P));
    assert.strictEqual(out.D, c.P * c.P * c.C);
    const d = maxDiff(out.patches, c.expected);
    assert.ok(d < 1e-12, '最大差 ' + d);
  });
});
check('縮放：來源索引＝floor(i·H/S)（8→4 取偶數列行）', () => {
  const img = Float64Array.from({ length: 8 * 8 * 1 }, (_, k) => k);
  const r = IP.resizeNearest(img, 8, 8, 1, 4);
  assert.deepStrictEqual(Array.from(r.slice(0, 4)), [0, 2, 4, 6]);
});
check('patch 切分：N×D 的 D 排列為 (列, 行, 通道)，並且 patch 列優先', () => {
  const S = 4, C = 1, P = 2; const arr = Float64Array.from({ length: 16 }, (_, k) => k);
  const p = IP.patchify(arr, S, C, P);
  assert.deepStrictEqual(Array.from(p.slice(0, 4)), [0, 1, 4, 5]);      // 第一個 patch：(0,0)(0,1)(1,0)(1,1)
  assert.deepStrictEqual(Array.from(p.slice(4, 8)), [2, 3, 6, 7]);      // 第二個 patch（右邊）
});
console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
