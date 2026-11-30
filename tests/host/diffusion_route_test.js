'use strict';
// P7：擴散訓練路由（伺服器層）。檢查：能力旗標、cudaweb 的閘門（沒有 GPU、缺 extend）、cpu-py 把工作檔（items、cfg、init）交給主行程、
// 不合法輸入回 400、狀態路由。
const Storage = require('../../core/storage_core.js');
const { createServer } = require('../../host/studio_server_core.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 400)); } };
function mk(hostOps, extra) {
  const storage = Storage.createStorage({ memory: Storage.createMemoryStore() });
  let prefs = {};
  const h = Object.assign({ storage, desktop: true, now: () => 1000, prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async () => {}, pickFile: async () => null, pickFiles: async () => null,
    call: async (op, p) => (hostOps && hostOps[op] ? hostOps[op](p) : { ok: true }), workDir: async () => '/ud/studio' }, extra || {});
  const srv = createServer(h); srv.setPush(() => {});
  const req = async (m, path, body) => { const r = await srv.route(m, new URL('http://mock.local' + path), body); return { s: r.s || 200, j: r.j }; };
  return { req, h };
}
(async () => {
  let captured = null;
  const t = mk({ studio_llmfull_start: (p) => { captured = p; return { ok: true, jobId: 'dj1' }; },
    studio_llmfull_status: () => ({ ok: true, state: 'running', records: [{ step: 1, loss: 1.5 }] }) });
  let r = await t.req('GET', '/api/llmfull/capabilities');
  check('能力旗標：diffusion 的 cpuPy 為 true、cudaweb 為 true（路由待 extend）', r.j && r.j.diffusion && r.j.diffusion.cpuPy === true && r.j.diffusion.cudaweb === true && r.j.diffusion.cudawebRoute === 'needs-extend-from-renderer', r.j);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-cw', backend: 'cudaweb', steps: 2 });
  check('cudaweb 沒有 WebGPU：409 寫明原因', r.s === 409 && /cudaweb 不可用/.test(r.j.error || ''), r);
  const t2 = mk({}, { llmFullGpu: async () => ({ device: {}, nn: {}, reason: null }) });
  r = await t2.req('POST', '/api/diffusion/start', { name: 'd-cw2', backend: 'cudaweb', steps: 2 });
  check('cudaweb 缺 extend：409 寫明缺 extend', r.s === 409 && /extend/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: '../bad', backend: 'cpu-py', steps: 2 });
  check('名稱不合法：400', r.s === 400, r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-seed', backend: 'cpu-py', steps: 2, seeds: [1.5] });
  check('seeds 非整數：400（不猜）', r.s === 400 && /seeds/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-x', backend: 'tpu', steps: 2 });
  check('未知後端：400', r.s === 400 && /未知的後端/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-cpu', backend: 'cpu-py', steps: 3, seeds: [4, 5] });
  check('cpu-py：啟動成功，步數 3', r.j && r.j.started === true && r.j.backend === 'cpu-py' && r.j.steps === 3, r.j);
  check('主行程收到 diffusion 區塊：精簡工作檔（種子與資料來源，3 步，不含整批 items）、cfg 為 8×8、patch 2', captured && captured.job.diffusion && captured.job.diffusion.src.steps === 3 && captured.job.diffusion.items.length === 0 && captured.job.diffusion.cfg.H === 8 && captured.job.diffusion.cfg.patch === 2, captured && captured.job);
  check('精簡工作檔：src 帶 H、W、patch、steps、種子（無圖時 seeds）', captured && captured.job.diffusion.src && captured.job.diffusion.src.H === 8 && captured.job.diffusion.src.patch === 2 && Array.isArray(captured.job.diffusion.src.seeds), captured && captured.job.diffusion.src);
  check('初始權重在工作檔內（init.Wpe 長度 4·16）', captured && captured.job.diffusion.init.Wpe.length === 64, captured && Object.keys(captured.job.diffusion.init));
  r = await t.req('GET', '/api/diffusion/status');
  check('狀態：cpu-py 執行中，回主行程的步損失', r.j && r.j.backend === 'cpu-py' && r.j.state === 'running' && r.j.records.length === 1 && r.j.records[0].loss === 1.5, r.j);
  console.log(bad.length ? '失敗 ' + bad.length + ' 項：' + bad.join('；') : '全部通過（' + ok + ' 項）');
  process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
