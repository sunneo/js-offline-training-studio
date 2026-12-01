'use strict';
// 擴散訓練路由（伺服器層，移植自 diffusers v0.35.2 的 PixArt）：能力旗標（js-port、cpu-py；cudaweb 因 WGSL 未完成回 409 並說明）、
// js-port 在本行程真的訓練並取樣、cpu-py 把工作檔（含指紋、diffusers 設定）交給主行程、不合法輸入回 400、狀態與引擎標示。
const Storage = require('../../core/storage_core.js');
const { createServer } = require('../../host/studio_server_core.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 400)); } };
function mk(hostOps, extra) {
  const storage = Storage.createStorage({ memory: Storage.createMemoryStore() });
  let prefs = {};
  const h = Object.assign({ storage, desktop: true, now: () => 1000, prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async () => {}, pickFile: async () => null, pickFiles: async () => [],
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
  const dc = r.j && r.j.diffusion;
  check('能力旗標：js-port、cpu-py 為 true，cudaweb 為 false 並說明，引擎標示移植自 diffusers v0.35.2', dc && dc.jsPort === true && dc.cpuPy === true && dc.cudaweb === false && /WGSL/.test(dc.cudawebReason) && /移植自 diffusers v0\.35\.2/.test(dc.engine) && dc.textCond === true, dc);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-cw', backend: 'cudaweb', steps: 2 });
  check('cudaweb：409，說明舊路徑不提供並指向 js-port、cpu-py、js-gpu', r.s === 409 && /不提供/.test(r.j.error || '') && /js-port/.test(r.j.error) && /cpu-py/.test(r.j.error) && /js-gpu/.test(r.j.error), r);
  r = await t.req('POST', '/api/diffusion/start', { name: '../bad', backend: 'cpu-py', steps: 2 });
  check('名稱不合法：400', r.s === 400, r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-seed', backend: 'cpu-py', steps: 2, seeds: [1.5] });
  check('seeds 非整數：400（不猜）', r.s === 400 && /seeds/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-x', backend: 'tpu', steps: 2 });
  check('未知後端：400', r.s === 400 && /未知的後端/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-p', backend: 'js-port', steps: 2, pred: 'zzz' });
  check('不認得的 pred：400', r.s === 400 && /prediction_type/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-sgd', backend: 'js-port', steps: 2, opt: 'sgd' });
  check('sgd：400（移植版用 AdamW）', r.s === 400 && /AdamW/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-ce', backend: 'js-port', steps: 2, images: [new Array(64).fill(0)], model: { d: 16, heads: 2, L: 1, patch: 2, cEvery: true } });
  check('舊的 cEvery 選項：400 並說明已不提供', r.s === 400 && /cEvery/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-res', backend: 'js-port', steps: 2, resumeFrom: '/x', more: 2 });
  check('js-port 的續訓：讀不到檢查點時 409 並轉述原因（不當作新訓練）', r.s === 409, r);

  // cpu-py：交給主行程的工作檔
  r = await t.req('POST', '/api/diffusion/start', { name: 'd-cpu', backend: 'cpu-py', steps: 3, seeds: [4, 5], pred: 'sample' });
  check('cpu-py：啟動成功，步數 3，回報引擎', r.j && r.j.started === true && r.j.backend === 'cpu-py' && r.j.steps === 3 && /移植自 diffusers v0\.35\.2/.test(r.j.engine) && /Python/.test(r.j.device), r.j);
  const dj = captured && captured.job.diffusion;
  check('工作檔：PixArt 設定（d16、2 頭、patch 2）、pred=sample、步數 3、AdamW 超參數、指紋與欄位', dj && dj.cfg.d === 16 && dj.cfg.heads === 2 && dj.cfg.patch === 2 && dj.pred === 'sample' && dj.steps === 3 && dj.clip === 1 && dj.wd === 0.01 && dj.emaDecay === 0.999 && JSON.parse(dj.fingerprint_canon).family === 'PixArtTransformer2DModel' && /diffusers v0.35.2/.test(JSON.parse(dj.fingerprint_canon).source), dj && Object.keys(dj));
  check('工作檔：資料是 images（由種子合成的灰階圖）而非整批 items；沒有舊模型的 init 權重', dj && Array.isArray(dj.src.imgs) && dj.src.imgs.length === 2 && dj.src.imgs[0].length === 64 && dj.init === undefined && dj.items === undefined);
  check('工作檔：取樣要求與權重回傳（EMA 與原始）', dj && dj.sample.k === 10 && dj.emit_weights === true);
  r = await t.req('GET', '/api/diffusion/status');
  check('狀態：cpu-py 執行中，回主行程的步損失，並標示引擎與裝置', r.j && r.j.backend === 'cpu-py' && r.j.state === 'running' && r.j.records.length === 1 && r.j.records[0].loss === 1.5 && /PixArt/.test(r.j.engine) && /Python/.test(r.j.device), r.j);

  // js-port：在本行程真的訓練、取樣（2 張 8×8 彩色圖配文字，8 步；小模型）
  const t2 = mk({});
  const red = new Array(192).fill(0).map((_, i) => (i % 3 === 0 ? 0.5 : -0.5)), blue = new Array(192).fill(0).map((_, i) => (i % 3 === 2 ? 0.5 : -0.5));
  r = await t2.req('POST', '/api/diffusion/start', { name: 'd-js', backend: 'js-port', steps: 8, sampleK: 1, images: [red, blue], texts: ['紅色', '藍色'], batch: 2 });
  check('js-port：啟動成功並回報裝置（JS）', r.j && r.j.started === true && r.j.backend === 'js-port' && /JS/.test(r.j.device) && r.j.textCond === true, r.j);
  let st = null;
  for (let i = 0; i < 600; i++) { await new Promise((res) => setTimeout(res, 50)); st = (await t2.req('GET', '/api/diffusion/status')).j; if (st.state !== 'running') break; }
  check('js-port：訓練完成，8 步損失皆有限，有取樣圖（每個描述一組）', st && st.state === 'done' && st.records.length === 8 && st.records.every((x) => Number.isFinite(x.loss)) && st.samples && st.samples.finite === true && st.samples.groups.length === 2 && st.samples.groups[0].images[0].length === 192 && st.sampleReady === true, st && { state: st.state, error: st.error, n: st.records && st.records.length });
  r = await t2.req('POST', '/api/diffusion/sample', { text: '紅色', guidance: 3, n: 1, seed: 5 });
  check('訓練後輸入一句話取樣：用移植版，標示引擎，文字被使用', r.s === 200 && r.j.textUsed === true && r.j.images.length === 1 && r.j.images[0].length === 192 && /PixArt/.test(r.j.engine), r);
  r = await t2.req('POST', '/api/diffusion/start', { name: 'd-js2', backend: 'js-port', steps: 2 });
  check('js-port：不帶圖就用內建合成圖樣（8×8 灰階），啟動成功', r.j && r.j.started === true && r.j.textCond === false, r);
  for (let i = 0; i < 600; i++) { await new Promise((res) => setTimeout(res, 50)); st = (await t2.req('GET', '/api/diffusion/status')).j; if (st.state !== 'running') break; }
  check('合成圖樣訓練完成，無文字', st.state === 'done' && st.records.length === 2 && st.textCond === false, st);
  // js-port 的檢查點與續訓（假主行程把檔案存在記憶體）：3 步一次跑完，對 2 步存檔再續 1 步，最後損失逐位相同
  const store = {};
  const mkS = () => mk({ studio_diffusion_ckpt_write: (p) => { store[p.tag] = p; return { ok: true, dir: '/ud/diffusion-ckpt/' + p.name + '-js/' + p.tag }; }, studio_diffusion_ckpt_read: (p) => (store[p.dir] ? { ok: true, dir: p.dir, ckpt: store[p.dir].ckpt, files: store[p.dir].files } : { ok: false, error: '找不到' }) });
  const runTo = async (tt) => { let x = null; for (let i = 0; i < 1200; i++) { await new Promise((res) => setTimeout(res, 50)); x = (await tt.req('GET', '/api/diffusion/status')).j; if (x.state !== 'running') break; } return x; };
  const body0 = { backend: 'js-port', sampleK: 1, images: [red, blue], texts: ['紅色', '藍色'], batch: 2, lr: 0.003 };
  const tA = mkS(); await tA.req('POST', '/api/diffusion/start', Object.assign({ name: 'ck-a', steps: 3 }, body0)); const sA = await runTo(tA);
  const tB = mkS(); await tB.req('POST', '/api/diffusion/start', Object.assign({ name: 'ck-b', steps: 2, ckptAt: [2] }, body0)); const sB = await runTo(tB);
  check('js-port：存最終檢查點 fin_00000002（diffusers 鍵名、含精確副檔）', sB.state === 'done' && store['fin_00000002'] && store['fin_00000002'].ckpt.version === 2 && store['fin_00000002'].files['exact.f64'] && store['fin_00000002'].ckpt.names.indexOf('transformer_blocks.0.attn1.to_q.weight') >= 0, sB.error);
  const tC = mkS(); r = await tC.req('POST', '/api/diffusion/start', Object.assign({ name: 'ck-c', resumeFrom: 'fin_00000002', more: 1, steps: 1 }, body0));
  const sC = await runTo(tC);
  check('js-port 續訓：從第 2 步接著跑 1 步，記錄的第 3 步損失與一次跑完 3 步逐位相同', r.j && r.j.started === true && sC.state === 'done' && sC.records.length === 1 && sC.records[0].step === 3 && sC.records[0].loss === sA.records[2].loss, { r: r.j, c: sC.records, a: sA.records && sA.records[2], err: sC.error });
  r = await mkS().req('POST', '/api/diffusion/start', Object.assign({ name: 'ck-d', resumeFrom: 'fin_00000002', more: 1, steps: 1 }, body0, { lr: 0.01 }));
  check('續訓：設定（lr）不同時拒絕並列出欄位', r.s === 409 || (r.j && r.j.started === true && (await (async () => { await new Promise((res) => setTimeout(res, 100)); return true; })()) && false), r);
  // GPU 移植版（js-gpu，實驗、預設關）：預設後端不變；沒有裝置時說明原因並照 CPU 移植版跑；GPU 執行失敗時永久退回 CPU（跨啟動記在偏好）
  const cap0 = (await mk({}).req('GET', '/api/llmfull/capabilities')).j.diffusion;
  check('能力旗標：jsGpu 可用但預設關（jsGpuDefault false）', cap0.jsGpu === true && cap0.jsGpuDefault === false && /實驗/.test(cap0.jsGpuNote), cap0);
  const tg0 = mk({}); r = await tg0.req('POST', '/api/diffusion/start', { name: 'g0', steps: 2 });
  check('不指定後端：預設仍是 js-port（沒有改預設值）', r.j && r.j.backend === 'js-port', r.j);
  const tg1 = mk({}); r = await tg1.req('POST', '/api/diffusion/start', { name: 'g1', backend: 'js-gpu', steps: 2 });
  let sg = await runTo(tg1);
  check('js-gpu 沒有 WebGPU 裝置：照 CPU 移植版跑完，頁面據實標示退回與原因', r.j && r.j.started === true && r.j.backend === 'js-gpu' && /處理器（JS，Float64；GPU 失敗後永久退回/.test(r.j.device) && sg.state === 'done' && sg.records.length === 2 && /WebGPU/.test(sg.gpuFallback || ''), { r: r.j, sg: sg.gpuFallback, err: sg.error });
  let prefs = {}; const boom = { llmFullGpu: async () => ({ device: { createBuffer: () => { throw new Error('模擬的 GPU 執行失敗'); } } }), prefsGet: () => prefs, prefsSet: (o) => { prefs = o; } };
  const tg2 = mk({}, boom); r = await tg2.req('POST', '/api/diffusion/start', { name: 'g2', backend: 'js-gpu', steps: 3 });
  sg = await runTo(tg2);
  check('js-gpu 第一步 GPU 失敗：永久退回 CPU 移植版，3 步跑完，記進偏好', sg.state === 'done' && sg.records.length === 3 && /模擬的 GPU 執行失敗/.test(sg.gpuFallback || '') && /模擬的 GPU 執行失敗/.test(prefs.diffusionGpuBroken || ''), { sg: sg.gpuFallback, err: sg.error, prefs });
  const capB = (await tg2.req('GET', '/api/llmfull/capabilities')).j.diffusion;
  check('失敗後能力旗標 jsGpu 變 false（永久）', capB.jsGpu === false, capB);
  const tg3 = mk({}, Object.assign({}, boom, { llmFullGpu: async () => { throw new Error('不應再嘗試 GPU'); } })); r = await tg3.req('POST', '/api/diffusion/start', { name: 'g3', backend: 'js-gpu', steps: 1 });
  sg = await runTo(tg3);
  check('重啟後（偏好已記）再要 js-gpu：不再嘗試 GPU，說明先前失敗', sg.state === 'done' && /先前 GPU 移植版失敗過/.test(sg.gpuFallback || ''), sg.gpuFallback);
  console.log(bad.length ? '失敗 ' + bad.length + ' 項：' + bad.join('；') : '全部通過（' + ok + ' 項）');
  process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
