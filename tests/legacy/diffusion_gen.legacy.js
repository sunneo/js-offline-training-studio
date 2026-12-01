'use strict';
// 測試：精簡工作檔（種子＋資料來源，python 現場產生）與舊格式（整批 items）在同一種子下逐值相同。
// 做法：JS 用 core/diffusion_core.js 的 trainItemGen 產生舊格式的 items，同一份設定另外寫成精簡工作檔（src），
// 讓 python/diffusion_cpu.py 各跑幾步，比較每一步損失，並比較 python 現場產生的每一筆（t、描述、ε、xt）與 JS 的逐值。
// 涵蓋兩種資料來源：(1) 圖片＋文字條件＋餘弦學習率（形狀範例）；(2) 合成灰階圖樣（種子，無文字）。
// 執行：node tests/core/diffusion_gen_test.js（需要 python 與 torch；只跑幾步，不取量測鎖）。
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const assert = require('assert');
const DCo = require('../../legacy/core/diffusion_core.js');
const G = require('../../core/guided_entry.js');

const ROOT = path.resolve(__dirname, '..', '..');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'diffgen-'));
const steps = 3;

function runPy(f) {
  const out = cp.execFileSync('python', [path.join(ROOT, 'legacy', 'python', 'diffusion_cpu.py'), '--job', f], { encoding: 'utf8', maxBuffer: 1 << 26 });
  return out.split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l));
}

function scenario(name, o) {
  const cfg = Object.assign({ H: o.H, W: o.W, C: o.C, patch: 2, d: 64, F: 128, heads: 4, L: 3, T: 100, textCond: !!o.textCond }, o.model || {});
  const init = DCo.ditInit(cfg, 7);
  const genOpts = { H: o.H, W: o.W, C: o.C, patch: 2, T: 100, imgs: o.imgs || null, caps: o.caps || null, seeds: o.seeds || null,
    textCond: !!o.textCond, drop: 0.15, steps: steps, schedule: o.schedule || null, lr: 0.01 };
  const gen = DCo.trainItemGen(genOpts);
  const items = [];
  for (let k = 0; k < steps; k++) items.push(gen.next());
  const oldJob = { cfg, lr: 0.01, opt: 'adam', items, init, dtype: 'float32', T: 100 };
  const srcJob = { cfg, lr: 0.01, opt: 'adam', items: [], init, dtype: 'float32', T: 100,
    src: Object.assign({}, genOpts, { imgs: genOpts.imgs ? genOpts.imgs.map((a) => Array.from(a)) : null }) };
  const fo = path.join(tmp, name + '-old.json'), fsrc = path.join(tmp, name + '-src.json');
  fs.writeFileSync(fo, JSON.stringify(oldJob));
  fs.writeFileSync(fsrc, JSON.stringify(srcJob));
  const la = runPy(fo).filter((o2) => o2.step != null), lb = runPy(fsrc).filter((o2) => o2.step != null);
  assert.strictEqual(la.length, steps, name + '：舊格式步數');
  assert.strictEqual(lb.length, steps, name + '：新格式步數');
  for (let s = 0; s < steps; s++) {
    const d = Math.abs(la[s].loss - lb[s].loss);
    console.log(name, '第', s + 1, '步 損失 舊', la[s].loss.toFixed(10), '新', lb[s].loss.toFixed(10), '差', d.toExponential(2));
    assert.ok(d <= 1e-6 * Math.max(1, Math.abs(la[s].loss)), name + '：第 ' + (s + 1) + ' 步損失不同');
  }
  // 資料逐值比對：python 現場產生的每一筆 與 JS 的整批 items
  const dump = path.join(tmp, name + '-dump.json');
  cp.execFileSync('python', ['-c', [
    'import json, sys', 'sys.path.insert(0, ' + JSON.stringify(path.join(ROOT, 'python')) + ')',
    'import torch, diffusion_cpu as D',
    'job = json.load(open(' + JSON.stringify(fsrc) + ', encoding="utf-8"))',
    'g = D.TrainGen(job["src"], torch.float64)',
    'out = [g.next() for _ in range(' + steps + ')]',
    'json.dump(out, open(' + JSON.stringify(dump) + ', "w", encoding="utf-8"))',
  ].join('\n')], { encoding: 'utf8' });
  const py = JSON.parse(fs.readFileSync(dump, 'utf8'));
  let maxEps = 0, maxXt = 0;
  for (let k = 0; k < steps; k++) {
    assert.strictEqual(py[k].t, items[k].t, name + '：第 ' + (k + 1) + ' 筆時間步');
    assert.deepStrictEqual(py[k].tok || [], items[k].tok || [], name + '：第 ' + (k + 1) + ' 筆描述詞元');
    for (let i = 0; i < items[k].eps.length; i++) {
      maxEps = Math.max(maxEps, Math.abs(py[k].eps[i] - items[k].eps[i]));
      maxXt = Math.max(maxXt, Math.abs(py[k].xt[i] - items[k].xt[i]));
    }
  }
  console.log(name, '資料比對（' + steps + ' 筆）：雜訊 ε 最大差', maxEps.toExponential(2), '；xt 最大差', maxXt.toExponential(2));
  assert.ok(maxEps < 1e-9 && maxXt < 1e-9, name + '：資料不同');
}

// (1) 形狀範例：圖片＋文字條件＋餘弦學習率
const combos = G.drawShapePairs().slice(0, 6);
scenario('shape-text-cos', {
  H: 16, W: 16, C: 3, textCond: true, schedule: 'cos', model: {},
  imgs: combos.map((c) => Float64Array.from(G.shapeImage(c.color, c.kind, c.pos))),
  caps: combos.map((c) => c.text),
});
// (2) 合成灰階圖樣（種子），無文字、無排程
scenario('seeds-gray', { H: 8, W: 8, C: 1, seeds: [4, 5, 9], model: { d: 16, F: 32, heads: 2, L: 2 } });

fs.rmSync(tmp, { recursive: true, force: true });
console.log('PASS diffusion_gen_test');
