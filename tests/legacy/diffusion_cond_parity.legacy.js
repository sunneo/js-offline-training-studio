'use strict';
// P7 文字條件對拍：裝置端的一步（含條件分支）對 PyTorch（float64）逐值比較損失與全部梯度。
// 裝置用 tests/support/gpu_fakes.js 的假裝置（WGSL 由 CPU 參考執行，驗的是主機端配置、反向手推與條件分支的數學），真 GPU 的對拍見 scripts/eval 的真桌面版評估。
// 兩個案例：有條件（詞元＝「紅色」的位元組）、空條件（詞元空）。比較：損失、嵌入表 Emb、條件投影 Wc、Wt、Wpe、Wout、各區塊權重，共 5＋2＋2×9 個。
// 門檻：相對最大絕對誤差（誤差 ÷ 該梯度的最大絕對值）≤ 2e-4（f32 裝置對 f64 參考）；損失相對誤差 ≤ 2e-5。數字附在輸出（在這台）。
const fs = require('fs'), os = require('os'), path = require('path'), cp = require('child_process');
const DCo = require('../../legacy/core/diffusion_core.js');
const DDv = require('../../legacy/training/dit_device.js');
const NN = require('js-gpgpu/ops/nn_ops.js');
const FPS = require('../../training/full_param_step_device.js');
const { fakeNavigator } = require('../support/gpu_fakes.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 300)); } };
const pick = (() => { for (const c of [['python', []], ['py', ['-3']]]) { try { cp.execFileSync(c[0], c[1].concat(['-c', 'import torch']), { stdio: 'ignore' }); return c; } catch (e) { /* 下一個 */ } } return null; })();
(async () => {
  if (!pick) { console.log('略過：找不到同時有 torch 的 python（條件分支對拍沒有跑）'); process.exit(0); }
  const cfg = { H: 8, W: 8, C: 3, patch: 2, d: 16, F: 32, heads: 2, L: 2, T: 100, textCond: true, Tt: 24 };
  const D = DCo.ditDims(cfg), abar = DCo.alphaBars(DCo.betasLinear(cfg.T, 1e-4, 0.02));
  const img = new Float64Array(64 * 3); for (let i = 0; i < 64; i++) { img[i * 3] = 0.5; img[i * 3 + 1] = -0.5 + (i % 8) / 16; img[i * 3 + 2] = -0.5; }
  const init = DCo.ditInit(cfg, 7), t = 37;
  const eps = DCo.gaussArr(4242, D.N * D.pd, 1), x0 = DCo.patchifyC(img, 8, 8, 2, 3);
  const xt = Array.from(DCo.qSample(x0, eps, abar[t])), epsA = Array.from(eps);
  const nav = fakeNavigator({}).nav, g = await NN.getDevice(nav);
  check('假裝置可用', !!(g && g.dev), g && g.reason);
  for (const [label, tok] of [['有條件（紅色）', DCo.encodeText('紅色', 24)], ['空條件', []]]) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-dpar-')), jp = path.join(dir, 'job.json');
    fs.writeFileSync(jp, JSON.stringify({ cfg, lr: 0.01, opt: 'sgd', items: [{ t, xt, eps: epsA, tok }], init, dtype: 'float64', T: 100 }));
    const out = cp.execFileSync(pick[0], pick[1].concat([path.join(__dirname, '..', '..', 'legacy', 'python', 'diffusion_cpu.py'), '--job', jp]), { encoding: 'utf8', maxBuffer: 1 << 28 });
    const rec = out.split('\n').filter(Boolean).map((l) => JSON.parse(l)).find((l) => l.step === 1);
    const P = DDv.hostParams(init, cfg);
    const r = await DDv.ditStepDevice({ nn: NN, device: g.dev, cfg, P, xt, eps: epsA, t, lr: 0, extend: FPS.extend, tok, noUpdate: true });
    const lrel = Math.abs(r.loss - rec.loss) / Math.abs(rec.loss);
    check(label + '：損失相對誤差 ≤ 2e-5', lrel <= 2e-5, { dev: r.loss, torch: rec.loss, rel: lrel });
    let worst = 0, worstName = '';
    for (const nm of DDv.paramNames(cfg)) {
      const a = r.grads[nm], b = rec.grads[nm]; let mx = 0, mxd = 0;
      for (let i = 0; i < b.length; i++) { mx = Math.max(mx, Math.abs(b[i])); mxd = Math.max(mxd, Math.abs(a[i] - b[i])); }
      const rel = mx === 0 ? mxd : mxd / mx; if (rel > worst) { worst = rel; worstName = nm; }
      check(label + '：梯度 ' + nm + ' 相對誤差 ≤ 2e-4', a.length === b.length && rel <= 2e-4, { nm, rel, mx });
    }
    console.log(label + '：損失 裝置 ' + r.loss.toFixed(6) + '／torch ' + rec.loss.toFixed(6) + '（相對 ' + lrel.toExponential(2) + '）；梯度最大相對誤差 ' + worst.toExponential(2) + '（' + worstName + '）');
    if (label === '空條件') check('空條件：Emb 與 Wc 的梯度全為零（沒有條件就沒有梯度）', r.grads.Emb.every((v) => v === 0) && r.grads.Wc.every((v) => v === 0));
    else check('有條件：只有「紅色」用到的位元組列有 Emb 梯度，其他列為零', (() => { const used = new Set(tok); for (let v = 0; v < 256; v++) { let any = false; for (let j = 0; j < cfg.d; j++) if (r.grads.Emb[v * cfg.d + j] !== 0) any = true; if (any !== used.has(v)) return false; } return true; })());
    try { fs.rmSync(dir, { recursive: true, force: true }); } catch (e) { /* */ }
  }
  console.log(bad.length ? '失敗 ' + bad.length + ' 項：' + bad.join('；') : '全部通過（' + ok + ' 項）');
  process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
