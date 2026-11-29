'use strict';
// 損失遮罩的跨實作對拍：同一列資料、同一組初始權重、同一份遮罩，cpu-py（llm_full_cpu.py，PyTorch）與 JS（full_param_train.js）的第一步損失必須一致。
// 另驗：全 1 遮罩 ＝ 沒有遮罩（cpu-py）。需要本機的 Python 與 torch。用法：node tests/host/llm_full_cpu_mask.test.js [python 路徑]
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const CK = require('../../core/checkpoint_core.js');
const D = require('../../core/llm_full_data.js');
const T = require('../../core/full_param_train.js');

const PY = process.argv[2] || process.env.FA_PYTHON || 'python';
const HERE = path.join(__dirname, '..', '..');
const fx = JSON.parse(fs.readFileSync(path.join(HERE, 'fixtures', 'full_param_parity_gqa_qkn_f64.json'), 'utf8'));
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-llmfull-mask-'));
let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

function initFile() {
  const list = [{ name: 'emb', shape: [fx.init.emb.length], data: Float64Array.from(fx.init.emb) }, { name: 'nf', shape: [fx.init.nf.length], data: Float64Array.from(fx.init.nf) }];
  fx.init.layers.forEach((Lw, l) => ['n1', 'n2', 'Wq', 'Wk', 'Wv', 'Wo', 'qn', 'kn', 'Wg', 'Wu', 'Wd'].forEach((k) => list.push({ name: 'L' + l + '.' + k, shape: [Lw[k].length], data: Float64Array.from(Lw[k]) })));
  const p = path.join(dir, 'params_init.f32'); fs.writeFileSync(p, CK.encodeTensors(list)); return p;
}

// 遮罩：每列後半是「回覆」（計入），前半是「提示」（不計入）。各列長度 T。
const Tn = fx.cfg.T;
const half = Math.floor(Tn / 2);
const maskRow = []; for (let t = 0; t < Tn; t++) maskRow.push(t >= half ? 1 : 0);
const masks = fx.batches.map(() => maskRow.slice());
const onesMasks = fx.batches.map(() => new Array(Tn).fill(1));

const rowsPath = path.join(dir, 'rows.json'); fs.writeFileSync(rowsPath, JSON.stringify(fx.batches));
const masksPath = path.join(dir, 'masks.json'); fs.writeFileSync(masksPath, JSON.stringify(masks));
const onesPath = path.join(dir, 'ones.json'); fs.writeFileSync(onesPath, JSON.stringify(onesMasks));
const initPath = initFile();
const baseJob = D.makeJob({ cfg: fx.cfg, lr: fx.lr, wd: fx.wd, clip: fx.clip, steps: 1, dtype: 'float64' });

function runPy(extra, tag) {
  const job = Object.assign({}, baseJob, { rows_file: rowsPath, init_file: initPath, out_dir: null }, extra);
  const jp = path.join(dir, 'job_' + tag + '.json');
  fs.writeFileSync(jp, JSON.stringify(job));
  const r = spawnSync(PY, [path.join(HERE, 'python', 'llm_full_cpu.py'), '--job', jp], { encoding: 'utf8', timeout: 300000, windowsHide: true });
  if (r.error || r.status !== 0) throw new Error('python 失敗：' + (r.error ? r.error.message : (r.stderr || '').slice(-800)));
  return r.stdout.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l)).filter((x) => x.event === undefined && x.step !== undefined);
}

(async () => {
  let pyNone, pyOnes, pyMask;
  try {
    pyNone = runPy({}, 'none');
    pyOnes = runPy({ masks_file: onesPath }, 'ones');
    pyMask = runPy({ masks_file: masksPath }, 'mask');
  } catch (e) { console.log('FAIL 執行 cpu-py 腳本：' + e.message); process.exit(1); }

  check('cpu-py：全 1 遮罩的第一步損失 ＝ 沒有遮罩（絕對誤差 < 1e-12）', Math.abs(pyOnes[0].loss - pyNone[0].loss) < 1e-12, { ones: pyOnes[0].loss, none: pyNone[0].loss });

  // JS 端：同一列（rows[0]）、同一組初始權重、同一份遮罩，第一步前向的損失
  const m = T.fromInit(fx.cfg, fx.init);
  const js = await T.forward(m, fx.batches[0], T.cpuBackend(), undefined, maskRow);
  const diff = Math.abs(js.loss - pyMask[0].loss);
  // 容許誤差 1e-6（比既有 cpu-py 對拍的 1e-5 更嚴）。實測 fp64 差約 1.7e-8，屬於數值捨入，不是遮罩錯誤。
  check('跨實作：遮罩後第一步損失 JS 與 cpu-py（PyTorch，fp64）絕對誤差 < 1e-6', diff < 1e-6, { js: js.loss, py: pyMask[0].loss, diff });
  check('遮罩確實改變損失（與沒遮罩不同）', Math.abs(pyMask[0].loss - pyNone[0].loss) > 1e-9, { mask: pyMask[0].loss, none: pyNone[0].loss });

  // 被遮的目標換掉，損失不變（cpu-py）：最後一個目標位置被遮；tokens[T] 只當目標、不是輸入
  {
    const maskLast = maskRow.slice(); maskLast[Tn - 1] = 0;
    const maskLastPath = path.join(dir, 'mask_last.json');
    fs.writeFileSync(maskLastPath, JSON.stringify(fx.batches.map(() => maskLast)));
    const swapped = fx.batches.map((r) => r.slice());
    swapped[0][Tn] = (swapped[0][Tn] + 7) % fx.cfg.V;
    const swPath = path.join(dir, 'rows_swapped.json'); fs.writeFileSync(swPath, JSON.stringify(swapped));
    try {
      const a = runPy({ masks_file: maskLastPath }, 'mlast');
      const b = runPy({ masks_file: maskLastPath, rows_file: swPath }, 'mlast_sw');
      check('cpu-py：被遮目標換掉，第一步損失不變（絕對誤差 < 1e-12）', Math.abs(a[0].loss - b[0].loss) < 1e-12, { a: a[0].loss, b: b[0].loss });
    } catch (e) { check('cpu-py：被遮目標換掉的執行', false, String(e.message)); }
  }

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  if (bad) process.exit(1);
})().catch((e) => { console.log('FAIL ' + (e && e.stack || e)); process.exit(1); });
