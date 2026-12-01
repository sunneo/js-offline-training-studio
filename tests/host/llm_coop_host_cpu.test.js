'use strict';
// 協作的 cpu-py 資源（經 studio_host 的真 ops）：真的 Python 工作者（torch），參數與梯度經 base64 打包。
// 用法：node renderer/src/studio/llm_coop_host_cpu.test.js
// 驗證：(1) 佈局與協調端的參數順序一致；(2) 經主行程 ops 算出的梯度＝直接用同一個工作者算的梯度（逐位相同）；
//       (3) 打包往返逐位相同；(4) 順序不同時拒絕開啟。
const fs = require('fs'), os = require('os'), path = require('path');
const cp = require('child_process');
const { createStudioHost } = require('../../host/studio_host.js');
const HCPU = require('../../host/hetero_cpu_py.js');
const LFD = require('../../core/llm_full_data.js');
const C = require('../../core/llm_full_coop.js');

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-coop-host-'));
  const here = path.join(__dirname, '..', '..', 'python');
  for (const f of ['hetero_cpu_grad.py', 'llm_full_cpu.py', 'llm_scratch.py']) fs.copyFileSync(path.join(here, f), path.join(dir, f));
  // 指定有 numpy 與 torch 的 Python（測試環境；產品上由「設定」的 trainPython 決定）
  const pyPath = require('../support/py_torch.js').find();
if (!pyPath) { console.log('略過：找不到有 torch 的 Python（設 FA_TEST_PYTHON，或建立 tw_stock_db/ai-temp/diffusers-env）'); process.exit(0); }
  fs.writeFileSync(path.join(dir, 'llm-export-config.json'), JSON.stringify({ trainPython: pyPath }));
  const h = createStudioHost({ fs, path, os, cp, hostDir: dir, loraDir: path.join(dir, 'none') });
  const callHost = (op, p) => h.handle(op, p);
  const cfg = { V: 64, d: 32, L: 2, H: 4, kvH: 2, F: 64, T: 8, qkNorm: true };
  const init = LFD.makeInit(cfg, 5);
  const names = LFD.initTensorList(init).map((t) => t.name);

  let res = null;
  try {
    res = await C.createHostCpuResource({ id: 'C', callHost, cfg, names, timeoutMs: 120000 });
    check('(1) 工作者佈局與協調端參數順序一致（開啟成功）', !!res && res.layout.length === names.length);
  } catch (e) { check('(1) 工作者開啟', false, String(e && e.message)); }
  if (!res) { console.log('\n' + ok + ' passed, ' + (bad + 1) + ' failed'); process.exit(1); }

  // (2) 經主行程 ops 的梯度 vs 直接用同一個工作者（同一個 python、同樣的 cfg）
  const params = {}; LFD.initTensorList(init).forEach((t) => { params[t.name] = Float64Array.from(t.data); });
  const seqs = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]];
  const viaHost = await res.impl.gradient({ params, seqs });
  const direct = await HCPU.createCpuPyResource({ id: 'D', python: pyPath, cfg, dtype: 'float64' });
  const ref = await direct.impl.gradient({ params, seqs });
  let maxDiff = 0, sizeOk = true;
  for (const k of names) {
    if (viaHost.grads[k].length !== ref.grads[k].length) { sizeOk = false; break; }
    for (let i = 0; i < ref.grads[k].length; i++) maxDiff = Math.max(maxDiff, Math.abs(viaHost.grads[k][i] - ref.grads[k][i]));
  }
  check('(2) 梯度形狀與名稱與直接呼叫一致', sizeOk);
  check('(2) 經主行程 ops 的梯度＝直接呼叫工作者（逐位相同）', sizeOk && maxDiff === 0, { maxDiff: maxDiff });
  check('(2) 損失與序列數一致', viaHost.n === 2 && viaHost.loss === ref.loss, { n: viaHost.n, loss: viaHost.loss, refLoss: ref.loss });

  // (3) 打包往返
  const b64 = C.f64ToB64(res.layout, params);
  const back = C.b64ToF64Map(b64, res.layout);
  const rtOk = names.every((k) => back[k].length === params[k].length && back[k].every((x, i) => Object.is(x, params[k][i])));
  check('(3) 參數打包往返逐位相同', rtOk);

  // (4) 順序不同時拒絕
  let rejected = false;
  try { await C.createHostCpuResource({ id: 'C2', callHost, cfg, names: names.slice().reverse() }); } catch (e) { rejected = /參數順序與協調端不同/.test(e.message); }
  check('(4) 協調端與工作者參數順序不同 → 拒絕開啟', rejected);

  res.impl.close(); direct.impl.close();
  await new Promise((r) => setTimeout(r, 300));
  try { h.handle && 0; } catch (_) { /* */ }
  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.error('ERROR', e && e.stack); process.exit(1); });
