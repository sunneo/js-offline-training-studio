'use strict';
// C 層取樣（JS 移植版，CPU）：載入一組權重（json＋bin），用移植版的前向與 DDIM（η＝0）從「與 sample_py.py 相同的初始雜訊」取樣（x0 預測、T＝1000、50 步、不引導），輸出判定器格式的 json。
// 用法：node sample_js.js <權重前綴> <work-dir（有 samples_in.json、noise_s.bin）> <輸出.json>
const fs = require('fs');
const path = require('path');
const DP = require('../../core/diffusion_port_core.js');
const TR = require('js-gpgpu/ops/pixart_train.js');
const PX = require('js-gpgpu/ops/pixart_cpu.js');
const { readBundle, loadModel, SIZE, C, P, N, PD } = require('./js_cpu_train.js');
const [wPrefix, work, outPath] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(path.join(work, 'samples_in.json'), 'utf8')), items = meta.items;
const nb = fs.readFileSync(path.join(work, 'noise_s.bin')), noise = new Float32Array(nb.buffer, nb.byteOffset, nb.byteLength / 4);
const W = loadModel(readBundle(wPrefix));
const T = 1000, STEPS = 50, ac = TR.ddpmAlphasCumprod(T, 1e-4, 0.02), ts = TR.ddimTimesteps(T, STEPS), per = SIZE * SIZE * C;
const res = []; const t0 = Date.now();
items.forEach((it, i) => {
  let x = DP.patchifyC(noise.subarray(i * per, (i + 1) * per), SIZE, SIZE, P, C);
  for (const t of ts) {
    const out = PX.forward(W, x, it.tok, t).eps;
    x = TR.ddimStep(x, DP.toEps('sample', out, x, ac[t]), t, STEPS, ac, T);
  }
  res.push(Object.assign({}, it, { image: Array.from(DP.unpatchifyC(x, SIZE, SIZE, P, C)) }));
  if ((i + 1) % 10 === 0) console.log(JSON.stringify({ sampled: i + 1, of: items.length, elapsed_s: Math.round((Date.now() - t0) / 1000) }));
});
fs.writeFileSync(outPath, JSON.stringify({ samples: res, size: SIZE, weights: path.basename(wPrefix), engine: 'js-port CPU Float64 (pixart_cpu.forward + DDIM)' }));
console.log('ok', res.length);
