'use strict';
// A1：llm_full 的 MoE 路由（伺服器層）。檢查：能力旗標、cudaweb 誠實擋下、cpu-py 把 MoE 設定與 3D 專家初始權重交給主行程、
// 不合法設定回 400、沒有 moe 的請求仍走密集路徑（job 不帶 moe）。
const Storage = require('../../core/storage_core.js');
const { createServer } = require('../../host/studio_server_core.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 400)); } };
function mk(hostOps) {
  const storage = Storage.createStorage({ memory: Storage.createMemoryStore() });
  let prefs = {};
  const h = { storage, desktop: true, now: () => 1000, prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async () => {}, pickFile: async () => null, pickFiles: async () => null,
    call: async (op, p) => (hostOps && hostOps[op] ? hostOps[op](p) : { ok: true }), workDir: async () => '/ud/studio' };
  const srv = createServer(h); srv.setPush(() => {});
  const req = async (m, path, body) => { const r = await srv.route(m, new URL('http://mock.local' + path), body); return { s: r.s || 200, j: r.j }; };
  return { req };
}
const TRAIN = '{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"嗨"}]}\n{"messages":[{"role":"user","content":"數"},{"role":"assistant","content":"三"}]}\n';
const CFG = { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 };
(async () => {
  let captured = null;
  const t = mk({ studio_llmfull_start: (p) => { captured = p; return { ok: true, jobId: 'm1' }; } });
  let r = await t.req('GET', '/api/llmfull/capabilities');
  check('能力旗標：cpuPy true、cudaweb false', r.j && r.j.moe && r.j.moe.cpuPy === true && r.j.moe.cudaweb === false, r.j);
  r = await t.req('POST', '/api/llmfull/start', { name: 'moe-cw', backend: 'cudaweb', trainText: TRAIN, steps: 2, cfg: CFG, moe: { experts: 2, k: 1, aux: 0.01 } });
  check('cudaweb + MoE：誠實回 409（尚未接上）', r.s === 409 && /cudaweb 尚未接上 MoE/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/llmfull/start', { name: 'moe-bad', backend: 'cpu-py', trainText: TRAIN, steps: 2, cfg: CFG, moe: { experts: 1, k: 1, aux: 0.01 } });
  check('專家數 1：400（不猜）', r.s === 400 && /experts/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/llmfull/start', { name: 'moe-k', backend: 'cpu-py', trainText: TRAIN, steps: 2, cfg: CFG, moe: { experts: 2, k: 3, aux: 0.01 } });
  check('k 大於專家數：400', r.s === 400 && /moe\.k/.test(r.j.error || ''), r);
  r = await t.req('POST', '/api/llmfull/start', { name: 'moe-cpu', backend: 'cpu-py', trainText: TRAIN, steps: 2, cfg: CFG, moe: { experts: 2, k: 1, aux: 0.01 } });
  check('cpu-py + MoE：啟動成功', r.j && r.j.started === true && r.j.backend === 'cpu-py', r.j);
  check('主行程收到 job.moe（E、K、alpha）', captured && captured.job.moe && captured.job.moe.E === 2 && captured.job.moe.K === 1 && captured.job.moe.alpha === 0.01, captured && captured.job);
  check('initB64 非空（含路由與 3D 專家權重）', captured && typeof captured.initB64 === 'string' && captured.initB64.length > 0, captured && Object.keys(captured));
  // 同一請求的初始權重含 Wr、Wg（3D）：解碼 fa-f32 表頭
  if (captured && captured.initB64) {
    const buf = Buffer.from(captured.initB64, 'base64'); const hl = buf.readUInt32LE(0);
    const head = JSON.parse(buf.slice(4, 4 + hl).toString('utf8'));
    const names = head.tensors.map((x) => x.name);
    check('初始權重表頭含 L0.Wr 與 L0.Wg（E×D×F＝2×8×16）', names.indexOf('L0.Wr') >= 0 && names.indexOf('L0.Wg') >= 0 && head.tensors.find((x) => x.name === 'L0.Wg').length === 2 * 8 * 16, names);
  }
  // 新的伺服器實例（上面的 MoE 作業仍在跑，同一實例會回 409）
  captured = null;
  const t2 = mk({ studio_llmfull_start: (p) => { captured = p; return { ok: true, jobId: 'd1' }; } });
  r = await t2.req('POST', '/api/llmfull/start', { name: 'dense', backend: 'cpu-py', trainText: TRAIN, steps: 2, cfg: CFG });
  check('沒有 moe：密集路徑（job 不帶 moe）', r.j && r.j.started === true && captured && !captured.job.moe, captured && captured.job);
  console.log(bad.length ? '失敗 ' + bad.length + ' 項：' + bad.join('；') : '全部通過（' + ok + ' 項）');
  process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
