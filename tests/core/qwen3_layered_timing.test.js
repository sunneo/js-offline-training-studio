'use strict';
// node renderer/src/studio-lib/tests/core/qwen3_layered_timing.test.js
// 逐層引擎的計時／重用統計（效率量測用）。用假的 ORT（不跑真模型）與假的建圖位元組：
//  - keepSessions:true：第一步全部建立（created＝5、reused＝0），第二步全部命中快取（created＝0、reused＝5）
//  - keepSessions:false：每一步都重建，第二步 recompiles＝5（同一張圖建了第二次）
//  - 每次建 session 都有一筆紀錄（key、bytes、buildMs、createMs），sessCreateMs 反映 InferenceSession.create 的耗時
const Q = require('../../core/qwen3_graph.js');
const { LayeredEngine } = require('../../core/qwen3_layered_engine.js');

let fail = 0; const ok = (c, n, e) => { if (!c) fail++; console.log((c ? 'ok   ' : 'FAIL ') + n + (e === undefined ? '' : '  ' + JSON.stringify(e).slice(0, 200))); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// 不跑真的 embedding：固定回傳 T×1024 的零
Q.embed = (M, ids) => new Float64Array(ids.length * 1024);

class FakeTensor { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } }
function fakeOrt(createMs) {
  const stat = { creates: 0 };
  const sessionFor = (bytes) => {
    const key = bytes[0];   // 假位元組的第一個 byte 當作 kind 代號：1=F、2=B、3=H
    if (key === 3) return { inputNames: ['h', 'rowmask'], outputNames: ['loss', 'dh'], run: async () => ({ loss: { data: Float32Array.of(1.5) }, dh: { data: new Float32Array(4 * 1024) } }) };
    if (key === 1) return { inputNames: ['x'], outputNames: ['out'], run: async () => ({ out: { data: new Float32Array(4 * 1024) } }) };
    const names = ['dx'].concat(Array.from({ length: 14 }, (_, i) => 'g' + i));
    return { inputNames: ['x', 'dy'], outputNames: names, run: async () => { const o = {}; for (const n of names) o[n] = { data: new Float32Array(4096) }; return o; } };
  };
  return {
    stat,
    Tensor: FakeTensor,
    InferenceSession: { create: async (bytes) => { stat.creates++; await sleep(createMs); return sessionFor(bytes); } },
  };
}
// 假建圖位元組：第一個 byte 表示 kind；長度依 layer 不同，讓紀錄可以分辨
const layerSource = async (kind, layer) => { const b = new Uint8Array(16 + layer); b[0] = kind === 'F' ? 1 : kind === 'B' ? 2 : 3; return b; };
const M = { ix: { inits: new Map([['model.embed_tokens.weight_quantized', { dims: [16, 1024] }]]) } };
const T = 4, LAYERS = 2, RANK = 1;
const ids = [1, 2, 3, 4], tgt = [2, 3, 4, 5];

async function run(keep, createMs) {
  const ort = fakeOrt(createMs);
  const eng = new LayeredEngine({ ort, ep: 'wasm', M, T, rank: RANK, layers: LAYERS, headChunks: 2, keepSessions: keep, layerSource });
  eng.initParams(null, 7);
  const s1 = await eng.step(ids, tgt, 0.001);
  const s2 = await eng.step(ids, tgt, 0.001);
  return { eng, ort, s1, s2 };
}

(async () => {
  // ---- keepSessions:true：第一步建立、第二步全部重用
  const a = await run(true, 0);
  const perStep = 2 * LAYERS + 1;   // F×L + H + B×L
  ok(a.s1.stepStats.created === perStep && a.s1.stepStats.reused === 0, '保留 session：第一步全部建立，沒有重用', a.s1.stepStats);
  ok(a.s2.stepStats.created === 0 && a.s2.stepStats.reused === perStep, '保留 session：第二步全部命中快取', a.s2.stepStats);
  ok(a.s2.stepStats.recompiles === 0, '保留 session：沒有重建（recompiles＝0）', a.s2.stepStats);
  ok(a.eng.stats.distinct === perStep && a.eng.stats.created === perStep, '保留 session：不同的圖＝建立次數＝' + perStep, { distinct: a.eng.stats.distinct, created: a.eng.stats.created });
  ok(a.ort.stat.creates === perStep, '假 ORT 的 create 呼叫次數與統計一致', a.ort.stat.creates);
  ok(a.eng.stats.log.length === perStep && a.eng.stats.log.every((e) => typeof e.key === 'string' && typeof e.bytes === 'number' && typeof e.buildMs === 'number' && typeof e.createMs === 'number'), '每次建 session 都有一筆紀錄（key、bytes、buildMs、createMs）');
  ok(a.eng.stats.log.map((e) => e.key).join(',') === 'F0,F1,H0,B1,B0', '建立順序：前向 F0,F1 → 頭 H0 → 反向 B1,B0', a.eng.stats.log.map((e) => e.key));
  ok(a.eng.stats.log.every((e) => e.bytes === 16 + Number(e.key.slice(1))), '紀錄的位元組長度對應各層（16 + layer）', a.eng.stats.log.map((e) => e.bytes));
  ok(typeof a.s1.stepStats.runMs === 'number' && a.s1.stepStats.runMs >= 0 && a.s1.stepStats.sessCreateMs >= 0, 'stepStats 含 runMs、sessCreateMs（數字）', a.s1.stepStats);

  // ---- keepSessions:false：每一步都重建，第二步的建立全部是「重建」
  const b = await run(false, 0);
  ok(b.s1.stepStats.created === perStep && b.s1.stepStats.recompiles === 0, '不保留：第一步建立，沒有重建', b.s1.stepStats);
  ok(b.s2.stepStats.created === perStep && b.s2.stepStats.recompiles === perStep, '不保留：第二步全部是重建（recompiles＝' + perStep + '）', b.s2.stepStats);
  ok(b.eng.stats.created === 2 * perStep && b.eng.stats.distinct === perStep, '不保留：總建立＝2×' + perStep + '，不同的圖仍是 ' + perStep, { created: b.eng.stats.created, distinct: b.eng.stats.distinct });
  ok(b.eng.stats.reused === 0, '不保留：沒有快取命中', b.eng.stats.reused);

  // ---- 建立時間拆分：sessCreateMs 應反映 InferenceSession.create 的等待（每次 20ms，共 5 次 ≈ 100ms）
  const c = await run(true, 20);
  ok(c.s1.stepStats.sessCreateMs >= 80, '建立時間：sessCreateMs 反映 create 的等待（≥80ms，20ms×5）', c.s1.stepStats.sessCreateMs);
  ok(c.s1.stepStats.createMs >= c.s1.stepStats.sessCreateMs && c.s1.stepStats.buildMs >= 0, 'createMs（含建圖）≥ sessCreateMs，buildMs ≥ 0', c.s1.stepStats);
  ok(c.s2.stepStats.sessCreateMs === 0, '第二步（全部重用）sessCreateMs＝0', c.s2.stepStats.sessCreateMs);

  // ---- 數值不變：假 ORT 的 loss 是 1.5，stepStats 不改 step 的原有欄位
  ok(a.s1.loss === 1.5 && typeof a.s1.gradNorm === 'number' && typeof a.s1.ms === 'number', 'step 原有欄位（loss、gradNorm、ms）仍在');

  console.log(fail ? 'FAILED ' + fail : 'ALL PASS');
  process.exit(fail ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外 ' + (e && e.stack || e)); process.exit(1); });
