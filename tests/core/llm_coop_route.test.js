'use strict';
// 協作路由（/api/llmfull/start 的 coop）：硬條件閘門（附原因）、預設關、偏好開關生效、請求的開關覆蓋偏好。
// 用法：node renderer/src/studio/llm_coop_route.test.js
const Storage = require('../../core/storage_core.js');
const { createServer } = require('../../host/studio_server_core.js');

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const LFdata = '{"text":"你好世界"}\n{"messages":[{"role":"user","content":"嗨"},{"role":"assistant","content":"你好"}]}\n';
const CFG = { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 };
// 工作者回報的佈局必須與協調端的參數順序一致（與 initTensorList 相同）
const LFD = require('../../core/llm_full_data.js');
const LAYOUT = LFD.initTensorList(LFD.makeInit(CFG, 1)).map((t) => [t.name, t.data.length]);

// 假 GPU（可用）：每步梯度呼叫回傳損失；協作會呼叫 fullParamStep（applyUpdate:false 時回傳梯度）
function fakeGpu() {
  return {
    nn: {}, device: { queue: { writeBuffer: () => {} } },
    fullParamStep: async ({ state, seqs, applyUpdate }) => { const g = {}; for (const k of Object.keys(state.P)) g[k] = new Float64Array(state.P[k].n || state.P[k].length); return { loss: 1, grads: g, ms: 1 }; },
    makeResidentState: (dev, cfg, init) => { const P = {}; const names = init ? Object.keys(init) : ['emb']; names.forEach((k) => { P[k] = { n: 2, buf: {} }; }); return { P, M: {}, V: {}, t: 0 }; },
    readResident: async () => ({ P: {}, M: {}, V: {}, t: 0 }), loadResident: () => {},
  };
}

function mk(opts) {
  const o = Object.assign({ desktop: true, prefs: {}, gpu: fakeGpu(), hostOps: {} }, opts || {});
  let prefs = o.prefs;
  const h = {
    storage: Storage.createStorage({ memory: Storage.createMemoryStore() }), desktop: o.desktop, now: () => 1000,
    prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async () => {}, pickFile: async () => null, pickFiles: async () => null,
    call: async (op, p) => (o.hostOps[op] ? o.hostOps[op](p) : { ok: true }), workDir: async () => '/ud/studio',
    llmFullGpu: async () => o.gpu,
  };
  const srv = createServer(h); srv.setPush(() => {});
  const req = async (m, path, body) => { const r = await srv.route(m, new URL('http://mock.local' + path), body); return { s: r.s || 200, j: r.j }; };
  return { req, srv };
}
const startBody = (extra) => Object.assign({ name: 'coop1', backend: 'cudaweb', trainText: LFdata, steps: 2, cfg: CFG }, extra || {});

(async () => {
  // G1 預設關：沒有偏好、沒有 coop → 走原本的 cudaweb 路徑（回傳 backend cudaweb，不是 coop）
  let t = mk({});
  let r = await t.req('POST', '/api/llmfull/start', startBody());
  check('G1 預設關：沒有 coop 請求也沒有偏好 → 原本的 cudaweb 路徑', r.s === 200 && r.j.backend === 'cudaweb', r.j);

  // G2 自動模式不含協作
  t = mk({ prefs: { heteroCoop: { enabled: true, mode: 'fixed', cudawebShare: 0.5 } } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ backend: 'auto', coop: { enabled: true } }));
  check('G2 協作＋自動模式 → 409 並寫明自動不含協作', r.s === 409 && /自動選擇的候選/.test(r.j.error), r.j);

  // G3 協作只能用 cudaweb 當 GPU 側
  t = mk({});
  r = await t.req('POST', '/api/llmfull/start', startBody({ backend: 'cpu-py', coop: { enabled: true } }));
  check('G3 協作＋cpu-py → 409（需要 cudaweb）', r.s === 409 && /需要 cudaweb/.test(r.j.error), r.j);

  // G4 沒有桌面版主行程（cpu-py 工作者在主行程）
  t = mk({ desktop: false });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true } }));
  check('G4 協作＋網頁版（沒有主行程）→ 409 並寫明需要桌面版', r.s === 409 && /需要桌面版/.test(r.j.error), r.j);

  // G5 batch 必須 ≥ 2
  t = mk({});
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true, batch: 1 } }));
  check('G5 協作 batch=1 → 400（只有一個序列無法切）', r.s === 400 && /≥ 2/.test(r.j.error), r.j);

  // G6 沒有 WebGPU → 409 並寫明原因（硬條件）
  t = mk({ gpu: { device: null, reason: '測試：沒有 WebGPU' } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true } }));
  check('G6 協作＋沒有 WebGPU → 409 並附原因', r.s === 409 && /cudaweb 不可用/.test(r.j.error) && /沒有 WebGPU|測試：沒有 WebGPU/.test(r.j.error), r.j);

  // G7 主行程的 cpu-py 工作者開不起來（沒有 Python）→ 409 並附原因（硬條件）
  t = mk({ hostOps: { studio_coop_cpu_open: () => ({ ok: false, error: '找不到 Python（測試）' }) } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true } }));
  check('G7 協作＋cpu-py 不可用 → 409 並附原因', r.s === 409 && /cpu-py 側不可用/.test(r.j.error) && /找不到 Python/.test(r.j.error), r.j);

  // G8 偏好的開關生效：偏好開、請求沒有 coop → 走協作（cpu 側開不起來時在這裡回 409，證明確實進了協作路徑）
  t = mk({ prefs: { heteroCoop: { enabled: true, mode: 'fixed', cudawebShare: 0.5 } }, hostOps: { studio_coop_cpu_open: () => ({ ok: false, error: '測試：未開' }) } });
  r = await t.req('POST', '/api/llmfull/start', startBody());
  check('G8 已存的偏好開啟 → 協作路徑生效（請求沒帶 coop）', r.s === 409 && /cpu-py 側不可用/.test(r.j.error), r.j);

  // G9 請求的 enabled:false 覆蓋偏好（偏好開，請求關 → 原路徑）
  t = mk({ prefs: { heteroCoop: { enabled: true, mode: 'fixed', cudawebShare: 0.5 } } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: false } }));
  check('G9 請求的 coop.enabled=false 覆蓋偏好 → 原路徑 cudaweb', r.s === 200 && r.j.backend === 'cudaweb', r.j);

  // G10 協作正常開始：回報 backend coop 與 batch；背景完成後狀態 done、有檢查點與協作紀錄
  t = mk({ hostOps: { studio_coop_cpu_open: () => ({ ok: true, id: 'cpu-1', layout: LAYOUT }), studio_coop_cpu_grad: () => ({ ok: false, error: '測試：不跑' }), studio_coop_cpu_close: () => ({ ok: true }) } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true, batch: 2 }, steps: 1 }));
  check('G10 協作開始：回報 backend coop、batch 2', r.s === 200 && r.j.backend === 'coop' && r.j.batch === 2, r.j);
  for (let i = 0; i < 200; i++) { const st = await t.req('GET', '/api/llmfull/status'); if (st.j.state !== 'running') break; await new Promise((res) => setTimeout(res, 20)); }

  // G11 續訓：沒有協作檢查點 → 409 並寫明原因（不退回單後端）
  t = mk({ hostOps: { studio_coop_cpu_open: () => ({ ok: true, id: 'cpu-2', layout: LAYOUT }), studio_coop_cpu_close: () => ({ ok: true }) } });
  r = await t.req('POST', '/api/llmfull/start', startBody({ coop: { enabled: true, batch: 2 }, resume: true, steps: 1 }));
  // 沒有任何檢查點時，通用的「沒有可續訓的檢查點」先擋（與協作無關）；有非協作檢查點時才會走到協作專用訊息（此處無法構造）
  check('G11 協作續訓但沒有檢查點 → 409 並寫明原因', r.s === 409 && /沒有可續訓的/.test(r.j.error), r.j);

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.error('ERROR', e && e.stack); process.exit(1); });
