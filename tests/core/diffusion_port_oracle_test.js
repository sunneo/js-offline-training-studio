'use strict';
// 同權重、同輸入下，移植版（JS，Float64）與 python vendored 版（diffusers 0.35.2 原樣，float64）逐元素一致：
//   前向輸出、批次 MSE 損失、一步梯度（所有參數）、一步 AdamW 後的權重。涵蓋三種預測目標（epsilon、v_prediction、sample）、批次 2、空 caption（null 嵌入）。
// 權重由 python 端以種子產生後匯出（tests/python/diffusion_port_oracle_gen.py），JS 載入；--mutate：放大一個權重 1%，測試必須失敗。
const assert = require('assert');
const path = require('path');
const fs = require('fs');
const DP = require('../../core/diffusion_port_core.js');
const TR = require('js-gpgpu/ops/pixart_train.js');
const PX = require('js-gpgpu/ops/pixart_cpu.js');
const o = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'fixtures', 'diffusion_port', 'oracle.json'), 'utf8'));
const c = o.cfg, cfg = { H: c.size, W: c.size, C: c.C, patch: c.P, d: c.heads * c.hd, heads: c.heads, L: c.L, T: c.T };
const sdIn = {}; for (const [n, shape] of Object.entries(o.shapes)) sdIn[n] = { shape: shape, data: o.state_dict[n].slice() };
if (process.argv.includes('--mutate')) sdIn['transformer_blocks.0.attn1.to_q.weight'].data[0] *= 1.01;
const tol = 1e-6;   // 與 js-gpgpu 的逐層對拍同門檻：時間步正弦以 float32 運算，sin／cos 實作差約 1e-8
function near(got, want, label) {
  assert.strictEqual(got.length, want.length, label + ' 長度');
  let worst = 0;
  for (let i = 0; i < want.length; i++) { const e = Math.abs(got[i] - want[i]); worst = Math.max(worst, e); assert.ok(e <= tol + tol * Math.abs(want[i]), label + ' 第 ' + i + ' 個：got ' + got[i] + ' want ' + want[i]); }
  return worst;
}
const report = {};
try {
  const W = DP.loadStateDict(sdIn, cfg, Float64Array.from(o.pos));
  o.cases.forEach((cs, ci) => {
    const per = c.size * c.size * c.C, items = [];
    for (let b = 0; b < cs.B; b++) {
      const sl = (a) => a.slice(b * per, (b + 1) * per);
      items.push({ xt: DP.patchifyC(sl(cs.xt), c.size, c.size, c.P, c.C), tgt: DP.patchifyC(sl(cs.target), c.size, c.size, c.P, c.C), tok: cs.toks[b], t: cs.t[b], out: sl(cs.out) });
    }
    let wf = 0;
    items.forEach((it) => { const f = PX.forward(W, it.xt, it.tok, it.t); wf = Math.max(wf, near(DP.unpatchifyC(f.eps, c.size, c.size, c.P, c.C), it.out, 'case' + ci + ' 前向')); });
    report['case' + ci + '_forward'] = wf;
    const G = TR.cloneStruct(W); DP.zeroGrad(G);
    const loss = DP.accumulate(W, G, items);
    assert.ok(Math.abs(loss - cs.loss) <= tol * Math.max(1, Math.abs(cs.loss)), 'case' + ci + ' 損失 ' + loss + ' vs ' + cs.loss);
    const gsd = DP.stateDict(G); let wg = 0;
    Object.keys(cs.grads).forEach((nm) => { wg = Math.max(wg, near(gsd[nm].data, cs.grads[nm], 'case' + ci + ' 梯度 ' + nm)); });
    report['case' + ci + '_grad'] = wg;
    const W2 = DP.loadStateDict(sdIn, cfg, Float64Array.from(o.pos)), opt = TR.adamwInit(W2);
    TR.adamwStep(W2, G, opt, { lr: c.lr });
    const asd = DP.stateDict(W2); let wa = 0;
    Object.keys(cs.after_adamw).forEach((nm) => { wa = Math.max(wa, near(asd[nm].data, cs.after_adamw[nm], 'case' + ci + ' AdamW ' + nm)); });
    report['case' + ci + '_adamw'] = wa;
  });
} catch (e) {
  if (process.argv.includes('--mutate')) { console.log('突變測試：比對失敗（預期）：' + String(e.message).slice(0, 120)); process.exit(0); }
  throw e;
}
if (process.argv.includes('--mutate')) { console.log('突變測試失敗：突變後仍通過，門檻無效'); process.exit(1); }
console.log('PixArt 移植版對 python vendored（diffusers 0.35.2，float64）：前向、損失、梯度、AdamW 逐元素一致（容差 ' + tol + '）：' + JSON.stringify(report));
