'use strict';
// MoE 純函式對拍：與 PyTorch 2.14.1 autograd 的小型 fixture（fixtures/moe_expected.json）逐值比較（f64，容許 1e-6），
// 另加一組有限差分檢查（不依賴 torch）。用法：node tests/core/moe_core_test.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const M = require(path.join(__dirname, '../../core/moe_core.js'));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, '../../fixtures/moe_expected.json'), 'utf8'));
const TOL = 1e-6;
let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e).slice(0, 400)); } };
const maxDiff = (a, b) => { assert.strictEqual(a.length, b.length, '長度不符 ' + a.length + ' vs ' + b.length); let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

const c = ref.cfg;
const input = () => ({ T: c.T, D: c.D, F: c.F, E: c.E, K: c.K, alpha: c.alpha, x: Float64Array.from(ref.x), Wr: Float64Array.from(ref.Wr), Wg: Float64Array.from(ref.Wg), Wu: Float64Array.from(ref.Wu), Wd: Float64Array.from(ref.Wd), C: Float64Array.from(ref.C) });

let fw;
check('前向：路由集合與 PyTorch topk 相同', () => {
  fw = M.forward(input());
  const got = M.routeOf(fw.cache);
  got.forEach((s, t) => assert.deepStrictEqual(s.slice().sort((a, b) => a - b), ref.topi[t].slice().sort((a, b) => a - b), 'token ' + t));
});
check('前向：輸出 y 與 PyTorch 相同（容許 1e-6）', () => { const d = maxDiff(fw.y, ref.y); assert.ok(d < TOL, 'y 最大差 ' + d); });
check('前向：輔助損失 aux 與 PyTorch 相同（容許 1e-6）', () => { assert.ok(Math.abs(fw.aux - ref.aux) < TOL, 'aux ' + fw.aux + ' vs ' + ref.aux); });
check('前向：總損失 loss 與 PyTorch 相同（容許 1e-6）', () => { assert.ok(Math.abs(fw.loss - ref.loss) < TOL, 'loss ' + fw.loss + ' vs ' + ref.loss); });

let bw;
check('反向：x、Wr、Wg、Wu、Wd 的梯度與 PyTorch 相同（容許 1e-6）', () => {
  bw = M.backward(fw.cache);
  for (const k of ['x', 'Wr', 'Wg', 'Wu', 'Wd']) {
    const d = maxDiff(bw[k], ref.grad[k]);
    assert.ok(d < TOL, k + ' 梯度最大差 ' + d);
  }
});

check('有限差分：隨機幾個參數的梯度與數值微分一致（不依賴 torch，容許 1e-5）', () => {
  const base = input();
  const lossAt = (inp) => M.forward(inp).loss;
  const picks = [['x', 3], ['Wr', 5], ['Wg', 17], ['Wu', 40], ['Wd', 22]];
  for (const [k, idx] of picks) {
    const h = 1e-6;
    const plus = Object.assign({}, base, { [k]: Float64Array.from(base[k]) }); plus[k][idx] += h;
    const minus = Object.assign({}, base, { [k]: Float64Array.from(base[k]) }); minus[k][idx] -= h;
    const num = (lossAt(plus) - lossAt(minus)) / (2 * h);
    assert.ok(Math.abs(num - bw[k][idx]) < 1e-5, k + '[' + idx + '] 解析 ' + bw[k][idx] + ' vs 數值 ' + num);
  }
});

check('負載平衡：aux 的梯度只經過路由機率（f 不可微）', () => {
  // 把 alpha 設為 0 後，路由 Wr 的梯度應只來自輸出；把輸出的上游 C 設為 0 後，只剩 aux，Wr 的梯度應不為零但專家梯度為零
  const inp = input(); inp.C = new Float64Array(c.T * c.D); inp.alpha = 1;
  const f = M.forward(inp); const g = M.backward(f.cache);
  assert.ok(g.Wd.every((v) => Math.abs(v) < 1e-12), '只有 aux 時專家梯度應為 0');
  assert.ok(g.Wr.some((v) => Math.abs(v) > 1e-6), '只有 aux 時路由梯度應不為 0');
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
