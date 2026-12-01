'use strict';
// C 層比較：Python 原樣版（參考）對 JS 移植版（CPU）與 GPU 移植版——損失曲線、最終權重、同一批雜訊取樣的差、判定通過數。
// 用法：node compare.js <c-layer 目錄（s<步數>、s<步數>_js、s<步數>_gpu 的上一層）> <shapes.json> <輸出 summary.json> [步數，預設 1000]
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const [dir, shapes, outPath, TAG] = process.argv.slice(2); const tg = TAG || '1000';
const J = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
const has = (p) => fs.existsSync(p);
const sets = { py: path.join(dir, 's' + tg), js: path.join(dir, 's' + tg + '_js'), gpu: path.join(dir, 's' + tg + '_gpu') };
const pref = { py: '', js: 'js', gpu: 'gpu' };
const lossFile = { py: path.join(sets.py, 'loss_py.json'), js: path.join(sets.js, 'js_loss.json'), gpu: path.join(sets.gpu, 'gpu_loss.json') };
const wPrefix = (k, w) => (k === 'py' ? path.join(sets.py, w) : path.join(sets[k], pref[k] + '_' + w));
const out = { steps: null, loss: {}, weights: {}, samples: {}, judge: {} };

// 1. 損失
const Lpy = J(lossFile.py); out.steps = Lpy.length;
for (const k of ['js', 'gpu']) {
  if (!has(lossFile[k])) continue;
  const L = J(lossFile[k]); const n = Math.min(L.length, Lpy.length);
  const rel = (i) => Math.abs(L[i] - Lpy[i]) / Math.abs(Lpy[i]);
  let max200 = 0, mean200 = 0, maxAll = 0; for (let i = 0; i < n; i++) { const r = rel(i); if (i < 200) { max200 = Math.max(max200, r); mean200 += r / Math.min(200, n); } maxAll = Math.max(maxAll, r); }
  const checkpoints = []; for (let s = 100; s <= n; s += 100) checkpoints.push({ step: s, py: Lpy[s - 1], [k]: L[s - 1], rel: rel(s - 1) });
  // 後段的平滑損失（每 50 步平均）：兩邊的訓練軌跡因混沌放大會逐漸分離，看平均水準是否一致
  const avg = (a, i0, i1) => a.slice(i0, i1).reduce((x, y) => x + y, 0) / (i1 - i0);
  const windows = []; for (let s = 0; s + 100 <= n; s += 100) windows.push({ steps: (s + 1) + '-' + (s + 100), py_mean: avg(Lpy, s, s + 100), [k + '_mean']: avg(L, s, s + 100) });
  out.loss[k] = { n, first200_max_rel_diff: max200, first200_mean_rel_diff: mean200, all_max_rel_diff: maxAll, checkpoints, windows_100: windows, step1_rel: rel(0), step10_rel: rel(Math.min(9, n - 1)), step50_rel: rel(Math.min(49, n - 1)), step200_rel: rel(Math.min(199, n - 1)) };
}
// 2. 權重
function bundle(prefix) { const man = J(prefix + '.json'), b = fs.readFileSync(prefix + '.bin'), f = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4), o = {}; man.forEach((m) => { o[m.name] = f.subarray(m.offset, m.offset + m.length); }); return o; }
function wdiff(a, b, ref) { let mx = 0, num = 0, den = 0, dref = 0, worst = ''; for (const k of Object.keys(a)) { let m = 0; for (let i = 0; i < a[k].length; i++) { const d = a[k][i] - b[k][i]; m = Math.max(m, Math.abs(d)); num += d * d; den += a[k][i] * a[k][i]; if (ref) { const r = a[k][i] - ref[k][i]; dref += r * r; } } if (m > mx) { mx = m; worst = k; } } return { max_abs: mx, worst_tensor: worst, rel_l2: Math.sqrt(num / den), drift_from_init_l2: ref ? Math.sqrt(dref) : null, diff_l2: Math.sqrt(num) }; }
const init = bundle(path.join(sets.py, 'init'));
for (const w of ['raw', 'ema']) for (const k of ['js', 'gpu']) {
  if (!has(wPrefix(k, w) + '.bin')) continue;
  out.weights[w + '_' + k + '_vs_py'] = wdiff(bundle(wPrefix('py', w)), bundle(wPrefix(k, w)), init);
}
// 3. 取樣差與判定
const judgeScript = path.join(__dirname, '..', 'python', 'diffusers_shape_judge.js');
function judge(samplesPath, split) {
  const d = J(samplesPath), sub = d.samples.filter((s) => s.split === split), tmp = samplesPath.replace(/\.json$/, '_' + split + '.json'), jo = tmp.replace(/\.json$/, '_judge.json');
  fs.writeFileSync(tmp, JSON.stringify({ samples: sub, size: d.size }));
  const r = cp.spawnSync(process.execPath, [judgeScript, tmp, jo, shapes], { encoding: 'utf8' });
  if (r.status !== 0) throw new Error('judge 失敗：' + r.stderr);
  const j = J(jo); return { n: j.n, all: j.all, color: j.color, shape: j.shape, pos: j.pos };
}
const names = ['py', 'js', 'gpu'], engines = ['pyengine', 'jsengine'];
const sfile = (n, e) => path.join(sets.py, 'samples_' + n + '_ema_' + e + '.json');
for (const n of names) for (const e of engines) {
  const p = sfile(n, e); if (!has(p)) continue;
  out.judge[n + '_weights_' + e] = { tune: judge(p, 'tune'), train: judge(p, 'train') };
}
function imgdiff(a, b) { const A = J(a).samples, B = J(b).samples; let mx = 0, sum = 0, cnt = 0; A.forEach((s, i) => { for (let k = 0; k < s.image.length; k++) { const d = Math.abs(s.image[k] - B[i].image[k]); mx = Math.max(mx, d); sum += d; cnt++; } }); return { max_abs: mx, mean_abs: sum / cnt, n: A.length }; }
for (const n of names) if (has(sfile(n, 'pyengine')) && has(sfile(n, 'jsengine'))) out.samples['engine_py_vs_js__weights_' + n] = imgdiff(sfile(n, 'pyengine'), sfile(n, 'jsengine'));
for (const e of engines) for (const k of ['js', 'gpu']) if (has(sfile('py', e)) && has(sfile(k, e))) out.samples['weights_py_vs_' + k + '__engine_' + e] = imgdiff(sfile('py', e), sfile(k, e));
// 時間
out.timing = {}; for (const k of ['py', 'js', 'gpu']) { const tp = k === 'py' ? path.join(sets.py, 'timing.json') : path.join(sets[k], pref[k] + '_timing.json'); if (has(tp)) out.timing[k] = J(tp); }
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
console.log(JSON.stringify({ loss: Object.fromEntries(Object.entries(out.loss).map(([k, v]) => [k, { first200_max: v.first200_max_rel_diff, first200_mean: v.first200_mean_rel_diff, step200: v.step200_rel, all_max: v.all_max_rel_diff }])), weights: out.weights, judge: out.judge, samples: out.samples, timing: out.timing }, null, 1));
