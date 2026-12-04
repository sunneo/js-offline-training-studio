'use strict';
// node renderer/src/studio-lib/tests/core/train_processor_core.test.js
// 訓練處理器：預設 wasm 不變；WebNN 不可用／裝置未通過／session 建立失敗 → 退回 wasm 並記原因。不跑真模型（真 ORT／真 WebNN 見 INVESTIGATE）。
const TP = require('../../core/train_processor_core.js');
let fail = 0; const ok = (c, n, e) => { if (!c) fail++; console.log((c ? 'ok   ' : 'FAIL ') + n + (e === undefined ? '' : '  ' + JSON.stringify(e).slice(0, 200))); };

const ml = { createContext: async () => ({}) };
const r0 = TP.resolveTrainProcessor(undefined, {});
ok(r0.processor === 'wasm' && r0.ep === 'wasm' && r0.reason === '', '沒指定 → wasm（預設不變）', r0);
ok(TP.resolveTrainProcessor('wasm', { webnn: ml, devices: { npu: true } }).ep === 'wasm', 'wasm 不受 WebNN 影響');
const rBad = TP.resolveTrainProcessor('webnn-npu', {});
ok(rBad.ep === 'wasm' && /WebNN 不可用/.test(rBad.reason) && /退回/.test(rBad.reason), '沒有 navigator.ml → 退回 wasm 並說明', rBad);
const rDev = TP.resolveTrainProcessor('webnn-gpu', { webnn: ml, devices: { npu: true, gpu: false, cpu: true } });
ok(rDev.ep === 'wasm' && /gpu 裝置/.test(rDev.reason), 'gpu 未通過探測 → 退回', rDev);
const rOk = TP.resolveTrainProcessor('webnn-npu', { webnn: ml, devices: { npu: true } });
ok(rOk.ep === 'webnn' && rOk.deviceType === 'npu' && rOk.reason === '', 'npu 可用 → webnn/npu', rOk);
ok(TP.resolveTrainProcessor('no-such', {}).processor === 'wasm', '不認得的名稱 → wasm 並說明');

// session 建立：mock ORT，webnn 成功／失敗（算子不支援）
function mockOrt(failWebnn) {
  const calls = [];
  return { calls, InferenceSession: { create: async (bytes, opts) => { const ep = opts.executionProviders[0]; calls.push(ep); if (failWebnn && typeof ep === 'object') throw new Error('op Foo not supported'); return { ep }; } } };
}
(async () => {
  const good = mockOrt(false);
  const a = await TP.createSessionWithFallback(good, new Uint8Array(1), {}, { ep: 'webnn', deviceType: 'npu' });
  ok(a.ep === 'webnn' && a.reason === '' && good.calls[0].name === 'webnn' && good.calls[0].deviceType === 'npu', 'webnn session 建立成功 → 用 webnn/npu', a.ep);
  const bad = mockOrt(true);
  const b = await TP.createSessionWithFallback(bad, new Uint8Array(1), {}, { ep: 'webnn', deviceType: 'gpu' });
  ok(b.ep === 'wasm' && /op Foo not supported/.test(b.reason) && bad.calls[1] === 'wasm', 'webnn 建立失敗 → 重建 wasm 並記原因', b.reason);
  const w = mockOrt(true);
  const c = await TP.createSessionWithFallback(w, new Uint8Array(1), {}, { ep: 'wasm' });
  ok(c.ep === 'wasm' && c.reason === '' && w.calls.length === 1 && w.calls[0] === 'wasm', 'wasm 路徑：只建一次、無原因');

  // 引擎：webnn 失敗後整個引擎改回 wasm（webnnOff），stats.fallback 有原因
  const E = require('../../core/qwen3_layered_engine.js');
  const M = { ix: { inits: new Map([['model.embed_tokens.weight_quantized', { dims: [6400] }]]) } };
  const eng = new E.LayeredEngine({ ort: mockOrt(true), ep: 'webnn', deviceType: 'npu', M, T: 8, rank: 8, layers: 1, keepSessions: true });
  // 直接呼叫內部建立（layerSource 給位元組，不建真圖）
  eng.layerSource = async () => new Uint8Array(1);
  await eng._session('F', 0); await eng._session('B', 0);
  ok(eng.webnnOff === true && /op Foo/.test(eng.stats.fallback || '') && eng.stats.created === 2, '引擎：webnn 失敗 → 整體改 wasm 並記原因', eng.stats);
  const eng2 = new E.LayeredEngine({ ort: mockOrt(false), ep: 'wasm', M, T: 8, rank: 8, layers: 1 });
  eng2.layerSource = async () => new Uint8Array(1);
  await eng2._session('F', 0);
  ok(eng2.webnnOff === false && eng2.stats.fallback === undefined && eng2.stats.ep === undefined, '引擎預設 wasm：行為與原本相同（不設 stats.ep／fallback）');

  console.log(fail ? fail + ' 項失敗' : '全部通過'); process.exit(fail ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
