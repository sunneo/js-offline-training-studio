'use strict';
// P7：擴散核心的 PyTorch 逐值對拍（期望值由 python/diffusion_make_expected.py 用 torch 產生，存於 tests/core/fixtures/diffusion_expected.json）。
const assert = require('assert');
const path = require('path');
const fs = require('fs');
const C = require(path.join(__dirname, '..', '..', 'legacy', 'core', 'diffusion_core.js'));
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
// ---- 文字條件（逐值對 PyTorch；嵌入表用公式，兩邊同式）----
const embF = Array.from({ length: 256 * 8 }, (_, i) => ((i * 37) % 101) / 100 - 0.5);
check('文字轉位元組（UTF-8）與 Python 一致；超過上限會截斷', () => {
  assert.deepStrictEqual(C.encodeText('紅色藍', 24), E['encodeText_紅色藍']);
  assert.strictEqual(C.encodeText('紅色藍', 4).length, 4);
  assert.deepStrictEqual(C.encodeText('', 24), []);
});
check('條件向量（詞元嵌入的平均）與 PyTorch 一致；空條件是零向量', () => {
  nearArr(Array.from(C.condVec(embF, 8, [3, 17, 17, 200])), E.condVec, TOL, 'condVec');
  nearArr(Array.from(C.condVec(embF, 8, [])), E.condVecEmpty, 0, 'empty');
});
check('無分類器引導混合（w＝3）與 PyTorch 一致；w＝1 就是條件預測、w＝0 就是空條件預測', () => {
  nearArr(Array.from(C.cfgMix(E.epsU, E.epsC, 3)), E.cfgMix_w3, TOL, 'cfg');
  nearArr(Array.from(C.cfgMix(E.epsU, E.epsC, 1)), E.epsC, 1e-15, 'w1');
  nearArr(Array.from(C.cfgMix(E.epsU, E.epsC, 0)), E.epsU, 0, 'w0');
});
check('彩色 patch 還原（4×4×3，patch 2）與 PyTorch 一致；切分再還原得回原圖', () => {
  nearArr(Array.from(C.unpatchifyC(E.unpatchifyC_in, 4, 4, 2, 3)), E['unpatchifyC_4x4x3'], 0, 'unpatch');
  const img = Array.from({ length: 8 * 8 * 3 }, (_, i) => Math.sin(i));
  nearArr(Array.from(C.unpatchifyC(C.patchifyC(img, 8, 8, 2, 3), 8, 8, 2, 3)), img, 0, 'roundtrip');
  assert.strictEqual(C.patchifyC(img, 8, 8, 2, 3).length, 16 * 12);
});
check('權重初始化：開文字條件才多 Emb（256×d）與 Wc（d×d），原有權重逐值不變；彩色的 patch 維度＝p²·3', () => {
  const base = { H: 8, W: 8, patch: 2, d: 8, F: 16, heads: 2, L: 1, T: 100 };
  const a = C.ditInit(base, 7), b = C.ditInit(Object.assign({}, base, { textCond: true }), 7);
  assert.ok(!('Emb' in a) && b.Emb.length === 256 * 8 && b.Wc.length === 64);
  assert.deepStrictEqual(b.Wt, a.Wt); assert.deepStrictEqual(b.blocks[0].Wq, a.blocks[0].Wq);
  assert.strictEqual(C.ditDims(Object.assign({}, base, { C: 3 })).pd, 12);
  assert.strictEqual(C.ditInit(Object.assign({}, base, { C: 3 }), 7).Wpe.length, 12 * 8);
});
check('取樣確定性：同一組種子與同一個預測函式，DDIM 結果逐值相同；不同種子不同', () => {
  const T = 100, ab = C.alphaBars(C.betasLinear(T, 1e-4, 0.02)), ts = C.ddimSchedule(T, 10);
  const run = (seed) => { let x = C.gaussArr(seed, 48, 1); for (let j = 0; j < ts.length; j++) { const eh = x.map((v) => 0.9 * v); x = C.ddimStep(x, eh, ab[ts[j]], j + 1 < ts.length ? ab[ts[j + 1]] : 1); } return Array.from(x); };
  assert.deepStrictEqual(run(3), run(3)); assert.notDeepStrictEqual(run(3), run(4));
});
console.log(fail ? '失敗 ' + fail + ' 項' : '全部通過（' + n + ' 項）');
process.exit(fail ? 1 : 0);
