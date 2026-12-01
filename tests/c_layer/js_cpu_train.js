'use strict';
// C 層：JS 移植版（CPU，Float64）用「同一組初始權重、同一批次順序」訓練，逐步記錄損失並輸出最終權重（與 ref_train.py 的輸出格式相同）。
// 用法：node js_cpu_train.js <c-layer 目錄（有 init.*、data.*）> <shapes.json> <輸出前綴> [步數]
// 配方同 ref_train.py：x0 預測、β 線性 T＝1000、AdamW lr 1e-4（wd 0.01，無裁剪）、批次 16、EMA 0.999（pixart_train 的 emaStep＝diffusers EMAModel 暖身式）、空詞 id 12。
const fs = require('fs');
const path = require('path');
const DP = require('../../core/diffusion_port_core.js');
const TR = require('js-gpgpu/ops/pixart_train.js');
const PX = require('js-gpgpu/ops/pixart_cpu.js');
const GR = require('js-gpgpu/ops/pixart_grad.js');
const LD = require('js-gpgpu/ops/pixart_load.js');
const dir = process.argv[2], shapesPath = process.argv[3], outPrefix = process.argv[4];
const SIZE = 16, C = 3, P = 2, D = 64, HEADS = 4, HD = 16, L = 4, N = 64, PD = 12, NULL_TOK = 12;
const COLORS = ['紅色', '藍色', '綠色', '黃色', '紫色', '橘色'], KINDS = ['圓形', '方形', '三角形'], POS = ['左邊', '中間', '右邊'];
const TOKEN = {}; COLORS.concat(KINDS, POS).forEach((w, i) => { TOKEN[w] = i; });

function readBundle(prefix) {
  const man = JSON.parse(fs.readFileSync(prefix + '.json', 'utf8')), bin = fs.readFileSync(prefix + '.bin');
  const f = new Float32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4), sd = {};
  man.forEach((m) => { sd[m.name] = { shape: m.shape, data: Array.from(f.subarray(m.offset, m.offset + m.length)) }; });
  return sd;
}
function writeBundle(prefix, W) {
  const sd = LD.unloadPixart(W), names = Object.keys(sd), man = []; let off = 0; const parts = [];
  names.forEach((n) => { man.push({ name: n, shape: sd[n].shape, offset: off, length: sd[n].data.length }); off += sd[n].data.length; parts.push(Float32Array.from(sd[n].data)); });
  fs.writeFileSync(prefix + '.json', JSON.stringify(man));
  const all = new Float32Array(off); let o = 0; parts.forEach((a) => { all.set(a, o); o += a.length; });
  fs.writeFileSync(prefix + '.bin', Buffer.from(all.buffer));
}
function loadModel(sd) { return LD.loadPixart(sd, { D: D, heads: HEADS, hd: HD, L: L, C: C, P: P, N: N, vocab: 13, pos: require('js-gpgpu/ops/pixart_init.js').pixartPos(D, SIZE, P) }); }
module.exports = { readBundle, writeBundle, loadModel, TOKEN, NULL_TOK, SIZE, C, P, N, PD };
if (require.main === module) {
  const S = JSON.parse(fs.readFileSync(shapesPath, 'utf8'));
  const x0all = S.train.map((c) => DP.patchifyC(c.image, SIZE, SIZE, P, C));
  const toks = S.train.map((c) => [TOKEN[c.color], TOKEN[c.kind], TOKEN[c.pos]]);
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'data.json'), 'utf8')), data = fs.readFileSync(path.join(dir, 'data.bin'));
  const steps = parseInt(process.argv[5], 10) || meta.steps, B = meta.batch, T = meta.T;
  const W = loadModel(readBundle(path.join(dir, 'init')));
  const tr = { W: W, G: GR.zerosLike(W), opt: TR.adamwInit(W), ema: TR.emaInit(W, { decay: 0.999 }) };
  const ac = TR.ddpmAlphasCumprod(T, 1e-4, 0.02), n = N * PD, stride = B * 4 * 3 + B * SIZE * SIZE * C * 4;
  const losses = []; const t0 = Date.now();
  for (let s = 0; s < steps; s++) {
    const base = s * stride, i32 = (o) => new Int32Array(data.buffer, data.byteOffset + base + o, B), idx = i32(0), tt = i32(B * 4), drop = i32(B * 8);
    const nz = new Float32Array(data.buffer.slice(data.byteOffset + base + B * 12, data.byteOffset + base + stride));
    const items = [];
    for (let b = 0; b < B; b++) {
      const noise = DP.patchifyC(nz.subarray(b * SIZE * SIZE * C, (b + 1) * SIZE * SIZE * C), SIZE, SIZE, P, C), x0 = x0all[idx[b]];
      items.push({ xt: TR.ddpmAddNoise(x0, noise, ac[tt[b]]), tgt: x0, tok: drop[b] ? [NULL_TOK, NULL_TOK, NULL_TOK] : toks[idx[b]], t: tt[b] });
    }
    TR.leaves(tr.G).forEach((a) => a.fill(0));
    losses.push(DP.accumulate(W, tr.G, items));
    TR.adamwStep(W, tr.G, tr.opt, { lr: 1e-4, wd: 0.01 }); TR.emaStep(tr.ema, W);
    if ((s + 1) % 25 === 0) console.log(JSON.stringify({ step: s + 1, loss: losses[s], elapsed_s: Math.round((Date.now() - t0) / 1000) }));
  }
  fs.writeFileSync(outPrefix + '_loss.json', JSON.stringify(losses));
  writeBundle(outPrefix + '_raw', W); writeBundle(outPrefix + '_ema', tr.ema.shadow);
  fs.writeFileSync(outPrefix + '_timing.json', JSON.stringify({ steps: steps, wall_s: (Date.now() - t0) / 1000, ms_per_step: (Date.now() - t0) / steps, engine: 'js-port CPU Float64' }));
  console.log('done', steps);
}
