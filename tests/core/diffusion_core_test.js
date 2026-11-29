'use strict';
// P7：擴散核心的 PyTorch 逐值對拍（期望值由 python/diffusion_make_expected.py 用 torch 產生，存於 tests/core/fixtures/diffusion_expected.json）。
const assert = require('assert');
const path = require('path');
const fs = require('fs');
const C = require(path.join(__dirname, '..', '..', 'core', 'diffusion_core.js'));
const E = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'diffusion_expected.json'), 'utf8'));
const TOL = 1e-12;
let n = 0, fail = 0;
function check(name, fn) { try { fn(); n++; console.log('通過：' + name); } catch (e) { fail++; console.log('失敗：' + name + '：' + (e && e.message)); } }
const near = (a, b, tol, msg) => { const d = Math.abs(a - b); assert.ok(d <= tol, (msg || '') + ' 差 ' + d + '（JS ' + a + ' torch ' + b + '）'); };
const nearArr = (a, b, tol, msg) => { assert.strictEqual(a.length, b.length, msg + ' 長度'); for (let i = 0; i < a.length; i++) near(a[i], b[i], tol, msg + '[' + i + ']'); };

check('線性排程：前三項、後三項、總和 與 PyTorch 一致', () => {
  const b = C.betasLinear(E.T, 1e-4, 0.02);
  nearArr(Array.from(b.slice(0, 3)), E.betasLinearHead, TOL, 'linear head');
  nearArr(Array.from(b.slice(-3)), E.betasLinearTail, TOL, 'linear tail');
  near(b.reduce((s, v) => s + v, 0), E.betasLinearSum, 1e-10, 'linear sum');
});
check('餘弦排程：前三項與總和 與 PyTorch 一致（s＝0.008，上限 0.999）', () => {
  const b = C.betasCosine(E.T, 0.008);
  nearArr(Array.from(b.slice(0, 3)), E.betasCosineHead, TOL, 'cos head');
  near(b.reduce((s, v) => s + v, 0), E.betasCosineSum, 1e-10, 'cos sum');
});
check('ᾱ_t（線性，t＝20、40；餘弦 t＝40）與 PyTorch 一致', () => {
  const ab = C.alphaBars(C.betasLinear(E.T, 1e-4, 0.02));
  near(ab[40], E.abarLinear40, 1e-12, 'abar40'); near(ab[20], E.abarLinear20, 1e-12, 'abar20');
  near(C.alphaBars(C.betasCosine(E.T, 0.008))[40], E.abarCosine40, 1e-12, 'cos abar40');
});
check('前向加噪 q_sample 與 PyTorch 一致', () => {
  nearArr(Array.from(C.qSample(E.x0, E.eps, E.abarT)), E.xt, TOL, 'q_sample');
});
check('epsilon 的 MSE 與 PyTorch 一致', () => {
  near(C.epsMse(E.epsHat, E.eps), E.mse, TOL, 'mse');
});
check('DDIM 一步（η＝0）與 PyTorch 一致', () => {
  nearArr(Array.from(C.ddimStep(E.xt, E.epsHat, E.abarT, E.abarLinear20)), E.ddimPrev, TOL, 'ddim');
});
check('正弦時間嵌入（t＝5、d＝8）與 PyTorch 一致', () => {
  nearArr(Array.from(C.sinusoidal(5, 8)), E.sinusoid_t5_d8, TOL, 'sinusoid');
});
check('DDIM 時間表（T＝100、k＝5）與 PyTorch 一致', () => {
  assert.deepStrictEqual(C.ddimSchedule(E.T, 5), E.ddimSchedule_T100_k5);
});
check('x̂0 還原：先加噪再還原，得回原 x0（同一 ε）', () => {
  const xt = C.qSample(E.x0, E.eps, E.abarT);
  nearArr(Array.from(C.predX0(xt, E.eps, E.abarT)), E.x0, 1e-10, 'predX0');
});
check('合成灰階影像確定性；patch 切分長度 N·p²', () => {
  const img = C.synthGray(3, 8, 8);
  assert.deepStrictEqual(Array.from(C.synthGray(3, 8, 8)), Array.from(img));
  assert.strictEqual(C.patchifyGray(img, 8, 8, 2).length, 16 * 4);
});
console.log(fail ? '失敗 ' + fail + ' 項' : '全部通過（' + n + ' 項）');
process.exit(fail ? 1 : 0);
