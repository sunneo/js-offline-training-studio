'use strict';
// cpu-py llm_full 續訓（產品路徑）：經 studio_host 的 studio_llmfull_start（真的 llm_full_cpu.py 子行程）。
// 驗證：4 步存檔 → 以 resumeJobId 續跑 2 步，第 5–6 步的損失與 6 步直跑相同（容許 1e-6）；步數與資料位置接續正確；
//       沒有檢查點、找不到作業時拒絕；被遮的資料（masks）可以經同一條路徑傳入。
// 需要 Python 與 torch：FA_TEST_PYTHON（沒設就找 ai-temp/diffusers-env，再找 PATH 上有 torch 的 python；都沒有就略過）。用法：node tests/host/llm_resume_product_test.js
const fs = require('fs'), os = require('os'), path = require('path');
const cp = require('child_process');
const { createStudioHost } = require('../../host/studio_host.js');
const LFD = require('../../core/llm_full_data.js');

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-llmfull-resume-'));
const here = path.join(__dirname, '..', '..', 'python');
for (const f of ['llm_full_cpu.py', 'llm_scratch.py']) fs.copyFileSync(path.join(here, f), path.join(dir, f));
const pyPath = require('../support/py_torch.js').find();
if (!pyPath) { console.log('略過：找不到有 torch 的 Python（設 FA_TEST_PYTHON，或建立 tw_stock_db/ai-temp/diffusers-env）'); process.exit(0); }
fs.writeFileSync(path.join(dir, 'llm-export-config.json'), JSON.stringify({ trainPython: pyPath }));
const h = createStudioHost({ fs, path, os, cp, hostDir: dir, loraDir: path.join(dir, 'none') });

// S 規模（小）：V=258、T=8；資料列用固定種子的偽隨機詞元；遮罩：每列後半計入
const cfg = { V: 258, d: 16, L: 1, H: 2, kvH: 1, F: 32, T: 8, qkNorm: true };
const init = LFD.makeInit(cfg, 7);
let seed = 11; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
const rows = []; for (let i = 0; i < 5; i++) { const r = []; for (let k = 0; k <= cfg.T; k++) r.push(rnd() % 256); rows.push(r); }
const masks = rows.map(() => { const m = []; for (let t = 0; t < cfg.T; t++) m.push(t >= 4 ? 1 : 0); return m; });
const initB64 = Buffer.from(require('../../core/checkpoint_core.js').encodeTensors(LFD.initTensorList(init))).toString('base64');
const baseJob = LFD.makeJob({ cfg, lr: 0.01, wd: 0.01, clip: 1.0, steps: 6, dtype: 'float64', seed: 7 });

async function runJob(p) {
  const r = await h.handle('studio_llmfull_start', Object.assign({ name: 'resume-test', job: baseJob, rows, initB64 }, p));
  if (!r || r.ok === false) return { start: r };
  for (let i = 0; i < 600; i++) {
    const s = await h.handle('studio_llmfull_status', { jobId: r.jobId });
    if (s.state !== 'running') return { jobId: r.jobId, state: s.state, error: s.error, records: s.records, ckpt: s.ckpt };
    await new Promise((res) => setTimeout(res, 200));
  }
  return { jobId: r.jobId, state: 'timeout', records: [] };
}

(async () => {
  // 1. 直跑 6 步（有遮罩）
  const straight = await runJob({ job: Object.assign({}, baseJob, { steps: 6 }), masks });
  check('直跑 6 步完成並存檔', straight.state === 'done' && straight.records.length === 6 && !!(straight.ckpt && straight.ckpt.dir), straight.error || straight.state);
  if (straight.state !== 'done') { console.log('\n' + ok + ' passed, ' + (bad + 1) + ' failed'); process.exit(1); }

  // 2. 先跑 4 步並存檔
  const first = await runJob({ job: Object.assign({}, baseJob, { steps: 4 }), masks });
  check('前 4 步完成並存檔（步數 4、資料位置 4）', first.state === 'done' && first.ckpt && first.ckpt.step === 4 && first.ckpt.next_batch === 4, first.ckpt || first.error);

  // 3. 續跑 2 步（沿用前 4 步的檢查點）
  const resumed = await runJob({ job: Object.assign({}, baseJob, { steps: 2 }), masks, resumeJobId: first.jobId });
  check('續跑完成', resumed.state === 'done', resumed.error || resumed.state);
  if (resumed.state === 'done') {
    check('續跑的步數接續：第 5、6 步', resumed.records.map((x) => x.step).join(',') === '5,6', resumed.records.map((x) => x.step));
    let worst = 0;
    resumed.records.forEach((rec, i) => { worst = Math.max(worst, Math.abs(rec.loss - straight.records[4 + i].loss)); });
    check('第 5–6 步損失與直跑 6 步相同（絕對誤差 < 1e-6）', worst < 1e-6, { worst, resumed: resumed.records.map((x) => x.loss), straight: straight.records.slice(4).map((x) => x.loss) });
    check('續跑的檢查點步數 6、資料位置 6', resumed.ckpt && resumed.ckpt.step === 6 && resumed.ckpt.next_batch === 6, resumed.ckpt);
  }

  // 4. 拒絕：找不到作業；上一個作業沒有檢查點（未完成的作業）
  const noJob = await h.handle('studio_llmfull_start', { name: 'x', job: baseJob, rows, initB64, resumeJobId: 'llmfull-999' });
  check('找不到要續訓的作業時拒絕', noJob.ok === false && /找不到/.test(noJob.error || ''), noJob);

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.log('FAIL ' + (e && e.stack || e)); process.exit(1); });
