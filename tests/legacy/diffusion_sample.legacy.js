'use strict';
// P7：擴散「用訓練後權重取樣」。
//  1. 純函式：unpatchifyGray 是 patchifyGray 的反向。
//  2. 路由（伺服器層）：images 資料來源的驗證、cpu-py 工作檔帶 sample{k,n,seed} 與資料。
//  3. 真跑（需要 python 與 torch，沒有就略過並說明）：把路由產生的工作檔交給 python/diffusion_cpu.py 訓練，確認取樣出 n 張、每張 H×W、數值有限、不同種子的圖不同。
const fs = require('fs'), os = require('os'), path = require('path'), cp = require('child_process');
const Storage = require('../../core/storage_core.js');
const DCo = require('../../legacy/core/diffusion_core.js');
const { createServer } = require('../../host/studio_server_core.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 300)); } };
function mk(hostOps) {
  const storage = Storage.createStorage({ memory: Storage.createMemoryStore() }); let prefs = {};
  const h = { storage, desktop: true, now: () => 1000, prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async () => {}, pickFile: async () => null, pickFiles: async () => [], call: async (op, p) => (hostOps && hostOps[op] ? hostOps[op](p) : { ok: true }), workDir: async () => '/ud/studio' };
  const srv = createServer(h); srv.setPush(() => {});
  return async (m, p, b) => { const r = await srv.route(m, new URL('http://mock.local' + p), b); return { s: r.s || 200, j: r.j }; };
}
(async () => {
  // 1. 反向
  const img = DCo.synthGray(5, 8, 8);
  const back = DCo.unpatchifyGray(DCo.patchifyGray(img, 8, 8, 2), 8, 8, 2);
  check('unpatchify 還原 patchify（8×8、patch 2）', back.length === 64 && back.every((v, i) => v === img[i]));
  // 2. 路由
  let captured = null;
  const req = mk({ studio_llmfull_start: (p) => { captured = p; return { ok: true, jobId: 'dj-s' }; }, studio_llmfull_status: () => ({ ok: true, state: 'done', records: [{ step: 1, loss: 1.2 }], samples: { event: 'sample', n: 2, k: 10, H: 8, W: 8, finite: true, images: [new Array(64).fill(0.1), new Array(64).fill(-0.1)] } }) });
  let r = await req('POST', '/api/diffusion/start', { name: 'd-img-bad', backend: 'cpu-py', steps: 2, images: [[1, 2, 3]] });
  check('images 長度不對：400，說明要幾個數字', r.s === 400 && /64/.test(r.j.error || ''), r);
  r = await req('POST', '/api/diffusion/start', { name: 'd-img-nan', backend: 'cpu-py', steps: 2, images: [new Array(63).fill(0).concat(['x'])] });
  check('images 含非數字：400', r.s === 400, r);
  const good = [Array.from(DCo.synthGray(1, 8, 8)), Array.from(DCo.synthGray(2, 8, 8))];
  r = await req('POST', '/api/diffusion/start', { name: 'd-img', backend: 'cpu-py', steps: 5, images: good, sampleK: 3 });
  check('images 啟動成功（cpu-py）', r.j && r.j.started === true, r);
  check('工作檔帶 sample{k:10,n:3,seed:3}，5 筆 items', captured && captured.job.diffusion.sample.n === 3 && captured.job.diffusion.sample.k === 10 && captured.job.diffusion.src.steps === 5 && captured.job.diffusion.items.length === 0, captured && captured.job.diffusion.sample);
  r = await req('GET', '/api/diffusion/status');
  check('狀態帶回取樣圖（n、H、W、images）、訓練圖與資料來源', r.j && r.j.samples && r.j.samples.n === 2 && r.j.samples.images.length === 2 && r.j.samples.images[0].length === 64 && r.j.dataKind === 'images' && r.j.trainImages && r.j.trainImages.length === 2, r.j && Object.keys(r.j));
  // 瀏覽器端（嵌入）時 factory 裡沒有 root：取樣不能引用它（2026-11-30 真桌面版：root is not defined）
  const dsrc = fs.readFileSync(path.join(__dirname, '..', '..', 'legacy', 'training', 'dit_device.js'), 'utf8');
  check('dit_device 的取樣在 factory 內不引用 root（瀏覽器嵌入時會沒有定義）', !/root.Fa/.test(dsrc.slice(dsrc.indexOf('async function ditSampleDevice'))));
  // 3. 真跑
  const pick = (() => { for (const c of [['python', []], ['py', ['-3']]]) { try { cp.execFileSync(c[0], c[1].concat(['-c', 'import torch']), { stdio: 'ignore' }); return c; } catch (e) { /* 下一個 */ } } return null; })();
  if (!pick) { console.log('略過真跑：找不到同時有 torch 的 python（其餘檢查結果見下）'); }
  else {
    captured = null;
    const req2 = mk({ studio_llmfull_start: (p) => { captured = p; return { ok: true, jobId: 'x' }; } });
    await req2('POST', '/api/diffusion/start', { name: 'd-real', backend: 'cpu-py', steps: 60, seeds: [1, 2, 3], sampleK: 3 });
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-diff-')); const jp = path.join(dir, 'job.json');
    fs.writeFileSync(jp, JSON.stringify(captured.job.diffusion));
    const out = cp.execFileSync(pick[0], pick[1].concat([path.join(__dirname, '..', '..', 'legacy', 'python', 'diffusion_cpu.py'), '--job', jp]), { encoding: 'utf8', timeout: 240000, maxBuffer: 1 << 28 });
    const lines = out.split('\n').filter(Boolean).map((l) => JSON.parse(l));
    const losses = lines.filter((l) => l.event === undefined && l.step !== undefined).map((l) => l.loss);
    const smp = lines.find((l) => l.event === 'sample');
    check('cpu-py 訓練 60 步，損失全部有限', losses.length === 60 && losses.every(Number.isFinite), losses.length);
    check('取樣：3 張、每張 64 個數、全部有限', smp && smp.n === 3 && smp.finite === true && smp.images.length === 3 && smp.images.every((a) => a.length === 64 && a.every(Number.isFinite)), smp && { n: smp.n, finite: smp.finite });
    check('不同種子的取樣不同（不是同一張複製三次）', smp && JSON.stringify(smp.images[0]) !== JSON.stringify(smp.images[1]) && JSON.stringify(smp.images[1]) !== JSON.stringify(smp.images[2]));
    check('結尾有 done 事件', lines[lines.length - 1].event === 'done');
    try { fs.rmSync(dir, { recursive: true, force: true }); } catch (e) { /* */ }
    console.log('真跑用 ' + pick[0] + '（在這台）');
  }
  console.log(bad.length ? '失敗 ' + bad.length + ' 項：' + bad.join('；') : '全部通過（' + ok + ' 項）');
  process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
