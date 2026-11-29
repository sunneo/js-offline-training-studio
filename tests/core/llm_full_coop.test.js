'use strict';
// 協作執行器（llm_full_coop.js）測試：假資源（確定性梯度）、真的 float64 檢查點往返。
// 用法：node renderer/src/studio/llm_full_coop.test.js
// 涵蓋：批次位置（含環繞）、續訓的批次大小檢查、檢查點 sha 與佈局、後端不同時拒絕重放、
//       位元一致續訓（不中斷 5 步 vs 3 步＋存檔＋續 2 步，兩邊都重放同一份分派紀錄 → 最終參數逐位相同）。
const crypto = require('crypto');
const R = require('../../core/hetero_resources.js');
const C = require('../../core/llm_full_coop.js');

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };
const sha = (b) => crypto.createHash('sha256').update(Buffer.from(b.buffer ? new Uint8Array(b.buffer, b.byteOffset, b.byteLength) : b)).digest('hex');

const LEN = { w: 6, b: 3 };
function gradOf(seqs, params) {
  const acc = { w: new Float64Array(LEN.w), b: new Float64Array(LEN.b) }; let loss = 0;
  for (const s of seqs) {
    for (let i = 0; i < LEN.w; i++) acc.w[i] += (Math.sin(s[0] * 0.7 + i) * 0.3 + params.w[i] * 0.2 + s[1] * 0.01) / seqs.length;
    for (let i = 0; i < LEN.b; i++) acc.b[i] += (Math.cos(s[1] * 0.3 + i) * 0.4 - params.b[i] * 0.1) / seqs.length;
    loss += (1 + s[0] * 0.05 + params.w[0] * 0.01) / seqs.length;
  }
  return { grads: acc, loss, n: seqs.length };
}
function fake(id, kind) {
  return { id, kind, rate: null, impl: { gradient: async ({ params, seqs }) => gradOf(seqs, params) } };
}
function resources() {
  const set = R.createResourceSet();
  set.add(fake('G', 'cudaweb')); set.add(fake('C', 'cpu-py'));
  return set;
}
function initParams() { return { w: Float64Array.from([0.1, -0.2, 0.3, 0.05, -0.4, 0.25]), b: Float64Array.from([0.02, -0.01, 0.07]) }; }
const ROWS = []; for (let i = 0; i < 11; i++) ROWS.push([(i * 3) % 7, (i * 5) % 9]);
const JOB = { lr: 1e-2, wd: 0.01, clip: 1.0, cfg: { V: 8 } };
const same = (a, b) => Object.keys(a).every((k) => a[k].length === b[k].length && a[k].every((x, i) => Object.is(x, b[k][i])));

(async () => {
  // T1 批次位置
  check('T1 批次位置：步 1 取 0..B-1', JSON.stringify(C.coopBatchIndices(0, 1, 3, 11)) === '[0,1,2]', C.coopBatchIndices(0, 1, 3, 11));
  check('T1 批次位置：步 4 接續且環繞（n=11）', JSON.stringify(C.coopBatchIndices(0, 4, 3, 11)) === '[9,10,0]', C.coopBatchIndices(0, 4, 3, 11));
  check('T1 批次不足 2 拒絕', await (async () => { try { await C.runCoop({ job: JOB, rows: ROWS, batch: 1, resources: resources(), params: initParams(), steps: 1 }); return false; } catch (e) { return /≥ 2/.test(e.message); } })());

  // 不中斷的參考：5 步，記錄分派
  const ref = await C.runCoop({ job: JOB, rows: ROWS, batch: 4, resources: resources(), params: initParams(), steps: 5 });
  check('T1 參考執行 5 步有分派紀錄', ref.dispatch.length === 5 && ref.dispatch.every((d) => d.length > 0), ref.dispatch.length);
  const planAll = ref.dispatch.map((d) => C.planFromDispatch(d));

  // 位元一致續訓：3 步（重放前 3 步的分派）→ 存檔 → 續 2 步（重放後 2 步的分派，資源相同）
  const first = await C.runCoop({ job: JOB, rows: ROWS, batch: 4, resources: resources(), params: initParams(), steps: 3, saveCheckpoint: true, sha256: sha, replayPlans: planAll.slice(0, 3) });
  const cp = first.checkpoint;
  check('T2 檢查點格式與 f64 型別', cp.ckpt.format === C.CKPT_FORMAT && cp.ckpt.dtype === 'float64' && cp.ckpt.coop.batch === 4, cp.ckpt);
  check('T2 檢查點的 coop 紀錄含後端與分派', cp.ckpt.coop.backends.G === 'cudaweb' && cp.ckpt.coop.dispatch.length === 3, cp.ckpt.coop);
  const loaded = C.loadCheckpoint(cp.ckpt, cp.files, sha);
  check('T3 檢查點 sha 驗證通過並解出狀態', loaded.step === 3 && loaded.nextBatch === 12 && loaded.batch === 4, { step: loaded.step, nb: loaded.nextBatch });
  check('T3 後端可重放（同 id 同種類）', C.verifyReplayable(cp.ckpt, resources()) === null, C.verifyReplayable(cp.ckpt, resources()));
  const cont = await C.runCoop({ job: JOB, rows: ROWS, batch: 4, resources: resources(), params: initParams(), steps: 2, startStep: loaded.step, nextBatch: loaded.nextBatch, resumeState: loaded.state, resumeBatch: loaded.batch, replayPlans: planAll.slice(3, 5) });
  check('T4 位元一致續訓：3 步＋存檔＋續 2 步（重放）＝ 不中斷 5 步，逐位相同', same(cont.params, ref.params), { maxAbs: Math.max(...Object.keys(ref.params).map((k) => Math.max(...Array.from(ref.params[k]).map((x, i) => Math.abs(x - cont.params[k][i]))))) });
  check('T4 續訓的步數與資料位置正確', cont.step === 5 && cont.nextBatch === 20, { step: cont.step, nb: cont.nextBatch });

  // T5 續訓的批次大小不同 → 拒絕
  let rejected = false;
  try { await C.runCoop({ job: JOB, rows: ROWS, batch: 2, resources: resources(), params: initParams(), steps: 1, startStep: 3, nextBatch: 12, resumeState: loaded.state, resumeBatch: loaded.batch }); } catch (e) { rejected = /拒絕續訓/.test(e.message); }
  check('T5 續訓的 batch 與檢查點不同 → 拒絕（不靜默錯位）', rejected);

  // T6 後端不同 → 不可重放（回傳原因）
  const other = R.createResourceSet(); other.add(fake('G', 'cudaweb')); other.add(fake('C', 'cudaweb'));
  check('T6 後端種類不同 → 回報不可重放的原因', typeof C.verifyReplayable(cp.ckpt, other) === 'string' && /種類/.test(C.verifyReplayable(cp.ckpt, other)), C.verifyReplayable(cp.ckpt, other));

  // T7 sha 被竄改 → 拒絕載入
  const tampered = Object.assign({}, cp.files, { 'opt_m.f64': new Uint8Array(cp.files['opt_m.f64']) });
  tampered['opt_m.f64'][0] ^= 1;
  let shaRej = false;
  try { C.loadCheckpoint(cp.ckpt, tampered, sha); } catch (e) { shaRej = /sha256 不符/.test(e.message); }
  check('T7 檢查點被竄改（opt_m）→ sha 不符拒絕載入', shaRej);

  // T8 pack／unpack 往返逐位相同
  const pk = C.packState(loaded.state);
  const back = C.unpackState(pk.layout, pk.files, loaded.state.t);
  check('T8 f64 打包／解包往返逐位相同', same(back.P, loaded.state.P) && same(back.M, loaded.state.M) && same(back.V, loaded.state.V));

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  if (bad) process.exit(1);
})().catch((e) => { console.error('ERROR', e && e.stack); process.exit(1); });
