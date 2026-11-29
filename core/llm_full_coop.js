(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaLlmFullCoop = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// llm_full 的協作（cudaweb＋cpu-py）執行器：純核心，資源由呼叫端注入（hetero_resources 的資源集合）。
//
// 與單後端的差別（使用者指示與設計）：
//   - 協作一步用 B 個序列（B ≥ 2；只有一個序列就無法切給兩邊）。資料位置：第 k 步用列 (nextBatch + (k−1)·B + j) mod n，j＝0..B−1。
//     B 會寫進檢查點；續訓的 B 必須與檢查點相同，否則拒絕（資料位置會對不上）。
//   - 排程（逾時移走、探測回線）由 hetero_step.js 負責；本檔只做「跑步、記錄、存檔、續訓」。
//   - 檢查點用 float64 二進位（不是 float32）：float32 截斷會讓續訓與不中斷的執行不同，無法談位元一致。
//     files：params.f64、opt_m.f64、opt_v.f64（依名稱排序、串接；ckpt.json 的 layout 記名稱與長度）。
//   - 分派紀錄：每步的分派（資源、種類、序列的批次位置）存進 ckpt.coop.dispatch。
//     位元一致的條件（寫明，見計畫檔）：續跑時以「重放」方式套用紀錄中的分派，而且資源 id 與種類都相同。
//     否則（分派不同或後端不同）只保證數值在容許誤差內，不承諾位元一致。
//
//   coopBatchIndices(nextBatch, k, B, n) → [位置…]
//   runCoop({ job, rows, batch, resources, params, steps, startStep, nextBatch, resumeState, resumeBatch, replayPlans,
//             onStep, saveCheckpoint, sha256, timeoutMult, probeEvery, producedBy })
//     → { records, dispatch, step, nextBatch, checkpoint? }
//   planFromDispatch(stepDispatch) → 重放用的計畫（只取狀態 ok 的工作）
//   loadCheckpoint(ckpt, files) → { state, step, nextBatch, batch, dispatch, backends, layout }（驗證並解出 f64 狀態）
//   verifyReplayable(ckpt, resources) → null（可重放）或原因字串

const HS = (typeof module === 'object' && module.exports) ? require('./hetero_step.js') : (typeof self !== 'undefined' ? self : globalThis).FaHeteroStep;

const CKPT_FORMAT = 'fa-ckpt';
const CKPT_VERSION = 1;
const FILES = ['params.f64', 'opt_m.f64', 'opt_v.f64'];
const MAP_KEYS = ['P', 'M', 'V'];

function coopBatchIndices(nextBatch, k, B, n) {
  if (!(n > 0)) throw new Error('協作：沒有資料列');
  const out = [];
  for (let j = 0; j < B; j++) out.push((nextBatch + (k - 1) * B + j) % n);
  return out;
}

function summarizeDispatch(dispatch) {
  return dispatch.map((d) => ({ round: d.round, id: d.id, kind: d.kind, idx: d.idx.slice(), status: d.status }));
}

// 重放計畫：每個工作的資源 id、種類、批次位置（只取狀態 ok；逾時丟棄的工作不計入梯度，不需要重放）
function planFromDispatch(stepDispatch) {
  return (stepDispatch || []).filter((d) => d.status === 'ok').map((d) => ({ id: d.id, kind: d.kind, idx: d.idx.slice() }));
}

// 把 f64 狀態串成三個檔（依名稱排序）
function packState(st) {
  const names = Object.keys(st.P).sort();
  const layout = names.map((k) => [k, st.P[k].length]);
  const files = {};
  for (let f = 0; f < 3; f++) {
    const m = st[MAP_KEYS[f]];
    const total = layout.reduce((a, x) => a + x[1], 0);
    const buf = new Float64Array(total);
    let off = 0;
    for (const [k, len] of layout) { buf.set(m[k], off); off += len; }
    files[FILES[f]] = new Uint8Array(buf.buffer.slice(0));
  }
  return { layout, files };
}

function unpackState(layout, files, t) {
  const st = { P: {}, M: {}, V: {}, t: t };
  for (let f = 0; f < 3; f++) {
    const bytes = files[FILES[f]];
    if (!bytes || bytes.byteLength % 8 !== 0) throw new Error('檢查點 ' + FILES[f] + ' 不是 float64 陣列');
    const flat = new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    let off = 0;
    for (const [k, len] of layout) { st[MAP_KEYS[f]][k] = flat.slice(off, off + len); off += len; }
    if (off !== flat.length) throw new Error('檢查點 ' + FILES[f] + ' 長度與佈局不符');
  }
  return st;
}

// 協作的 cpu-py 資源（經主行程）：每次梯度呼叫把參數打包成 base64（float64 小端序，依工作者回報的佈局順序），
// 主行程（studio_host 的 studio_coop_cpu_grad）回傳同樣打包的梯度。callHost(op, payload, timeoutMs) → Promise。
function f64ToB64(layout, map) {
  let total = 0; layout.forEach((x) => { total += x[1]; });
  const buf = new Float64Array(total); let off = 0;
  for (const [name, len] of layout) { const a = map[name]; if (!a || a.length !== len) throw new Error('參數 ' + name + ' 長度不符'); buf.set(a, off); off += len; }
  const u8 = new Uint8Array(buf.buffer);
  let s = ''; const CH = 0x8000; for (let i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
  return btoa(s);
}
function b64ToF64Map(b64, layout) {
  const bin = atob(b64); const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const all = new Float64Array(u8.buffer);
  const out = {}; let off = 0;
  for (const [name, len] of layout) { out[name] = all.slice(off, off + len); off += len; }
  if (off !== all.length) throw new Error('梯度長度與工作者佈局不符');
  return out;
}
async function createHostCpuResource(o) {
  if (typeof o.callHost !== 'function') throw new Error('createHostCpuResource 需要 callHost');
  const r = await o.callHost('studio_coop_cpu_open', { cfg: o.cfg }, 120000);
  if (!r || r.ok === false) throw new Error('cpu-py 協作無法開啟：' + String((r && r.error) || '未知原因'));
  const layout = r.layout;
  if (o.names) {
    const a = layout.map((x) => x[0]).join(','), b = o.names.join(',');
    if (a !== b) { try { o.callHost('studio_coop_cpu_close', { id: r.id }, 20000).catch(() => {}); } catch (_) { /* 已關閉 */ } throw new Error('cpu-py 工作者的參數順序與協調端不同（工作者 ' + layout.length + ' 個，協調端 ' + o.names.length + ' 個）'); }
  }
  const id = r.id;
  const impl = {
    async gradient({ params, seqs }) {
      const g = await o.callHost('studio_coop_cpu_grad', { id: id, paramsB64: f64ToB64(layout, params), seqs: seqs }, o.timeoutMs || 600000);
      if (!g || g.ok === false) throw new Error('cpu-py 梯度失敗：' + String((g && g.error) || '未知原因'));
      return { loss: g.loss, n: g.n, grads: b64ToF64Map(g.gradsB64, layout), ms: g.ms };
    },
    close() { try { o.callHost('studio_coop_cpu_close', { id: id }, 20000).catch(() => {}); } catch (_) { /* 已關閉 */ } },
  };
  return { id: o.id || 'C', kind: 'cpu-py', rate: null, impl: impl, layout: layout };
}

function backendsOf(resources) {
  const out = {};
  resources.snapshot().forEach((r) => { out[r.id] = r.kind; });
  return out;
}

function runCoop(o) {
  return runCoopAsync(o);
}

async function runCoopAsync(o) {
  const B = o.batch;
  if (!Number.isInteger(B) || B < 2) throw new Error('協作的每步序列數 batch 必須是 ≥ 2 的整數（只有一個序列無法切給兩邊）');
  const rows = o.rows || [];
  if (!rows.length) throw new Error('協作：沒有資料列');
  const job = o.job || {};
  const steps = o.steps;
  if (!Number.isInteger(steps) || steps < 1) throw new Error('協作：steps 必須是正整數');
  let startStep = o.startStep || 0, nextBatch = o.nextBatch || 0;
  const coord = HS.createCoordinator({
    resources: o.resources, params: o.params, lr: job.lr, wd: job.wd, clip: job.clip,
    timeoutMult: o.timeoutMult, probeEvery: o.probeEvery,
  });
  if (o.resumeState) {
    if (o.resumeBatch !== undefined && o.resumeBatch !== B) throw new Error('續訓的每步序列數 ' + B + ' 與檢查點的 ' + o.resumeBatch + ' 不同（資料位置會對不上，拒絕續訓）');
    coord.loadState(o.resumeState);
  }
  if (o.replayPlans && o.replayPlans.length !== steps) throw new Error('重放計畫的步數 ' + o.replayPlans.length + ' 與 steps ' + steps + ' 不符');
  const records = [], dispatch = [];
  for (let k = 1; k <= steps; k++) {
    const idx = coopBatchIndices(nextBatch, k, B, rows.length);
    const seqs = idx.map((i) => rows[i]);
    const plan = o.replayPlans ? o.replayPlans[k - 1] : null;
    const r = await coord.step(seqs, plan ? { replay: plan } : undefined);
    const dsum = summarizeDispatch(r.dispatch);
    const rec = { step: startStep + k, loss: r.loss, ms: Math.round(r.phases.tTotal * 1000) / 1000, shares: r.shares, failures: r.failures.length, dispatch: dsum, replay: !!plan, rows: idx };
    records.push(rec); dispatch.push(dsum);
    if (o.onStep) o.onStep(rec);
  }
  const outNext = nextBatch + steps * B;
  let checkpoint = null;
  if (o.saveCheckpoint) {
    const st = coord.getState();
    const pk = packState(st);
    const sha = {}; FILES.forEach((f) => { sha[f] = o.sha256(pk.files[f]); });
    checkpoint = {
      ckpt: {
        format: CKPT_FORMAT, version: CKPT_VERSION, step: startStep + steps, next_batch: outNext, dtype: 'float64', cfg: job.cfg,
        optimizer: { name: 'adamw', lr: job.lr, b1: 0.9, b2: 0.999, eps: 1e-8, wd: job.wd, clip: job.clip, t: st.t },
        layout: pk.layout, sha256: sha, produced_by: o.producedBy || 'llm_full_coop.js',
        coop: { batch: B, backends: backendsOf(o.resources), dispatch: dispatch, bitReplayable: true },
      },
      files: pk.files,
    };
  }
  return { records, dispatch, step: startStep + steps, nextBatch: outNext, checkpoint, params: coord.getParams() };
}

// 載入檢查點（驗證 sha256、格式、佈局）。回傳 f64 狀態，供 runCoop 的 resumeState 使用。
function loadCheckpoint(ckpt, files, sha256) {
  if (!ckpt || ckpt.format !== CKPT_FORMAT) throw new Error('檢查點格式不是 ' + CKPT_FORMAT);
  if (ckpt.dtype !== 'float64' || !ckpt.coop) throw new Error('這不是協作檢查點（缺 coop 或 dtype 不是 float64）');
  for (const f of FILES) {
    if (!files || !files[f]) throw new Error('檢查點檔案不見：' + f);
    if (sha256 && ckpt.sha256 && sha256(files[f]) !== ckpt.sha256[f]) throw new Error('檢查點 ' + f + ' 的 sha256 不符');
  }
  const st = unpackState(ckpt.layout, files, ckpt.optimizer.t);
  return { state: st, step: ckpt.step, nextBatch: ckpt.next_batch, batch: ckpt.coop.batch, dispatch: ckpt.coop.dispatch, backends: ckpt.coop.backends, layout: ckpt.layout };
}

// 能否重放：同一組資源 id 與種類；否則只能容許誤差續訓
function verifyReplayable(ckpt, resources) {
  const want = ckpt && ckpt.coop && ckpt.coop.backends ? ckpt.coop.backends : null;
  if (!want) return '檢查點沒有分派後端紀錄';
  const have = backendsOf(resources);
  const wk = Object.keys(want).sort(), hk = Object.keys(have).sort();
  if (wk.join(',') !== hk.join(',')) return '後端不同：檢查點 ' + wk.join(',') + '，目前 ' + hk.join(',');
  for (const k of wk) if (want[k] !== have[k]) return '後端種類不同：' + k + ' 檢查點 ' + want[k] + '，目前 ' + have[k];
  return null;
}

return { CKPT_FORMAT, CKPT_VERSION, coopBatchIndices, runCoop, planFromDispatch, loadCheckpoint, verifyReplayable, packState, unpackState, f64ToB64, b64ToF64Map, createHostCpuResource };
});
