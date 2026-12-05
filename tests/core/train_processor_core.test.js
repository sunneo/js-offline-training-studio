'use strict';
// node renderer/src/studio-lib/tests/core/train_processor_core.test.js
// 訓練處理器退路鏈：webnn-<dev> → webgpu → wasm。每個位置都測：第一步成功、第一步失敗退到 webgpu、前兩步失敗退到 wasm、
// 不可用直接跳過、預設（沒指定）完全不變。引擎層：失敗的步驟不重試、原因逐步累積在 stats.fallback（list）。不跑真模型。
const TP = require('../../core/train_processor_core.js');
TP.setWebnnEnabledForTest(true); // 既有測試是 WebNN 開啟時的行為（正式程式 WEBNN_ENABLED 為 false）；關閉的行為在檔尾測
const E = require('../../core/qwen3_layered_engine.js');
let fail = 0; const ok = (c, n, e) => { if (!c) fail++; console.log((c ? 'ok   ' : 'FAIL ') + n + (e === undefined ? '' : '  ' + JSON.stringify(e).slice(0, 220))); };
const ml = { createContext: async () => ({}) };
const ALL = { webnn: ml, devices: { npu: true, gpu: true, cpu: true }, webgpu: true };
const chainOf = (r) => r.chain.map((c) => c.step).join('>');

// ---- 選擇器 ----
const d = TP.resolveTrainProcessor(undefined, {});
ok(d.processor === 'wasm' && d.ep === 'wasm' && d.reason === '' && chainOf(d) === 'wasm', '沒指定 → 只有 wasm，沒有原因（預設不變）', d);
ok(chainOf(TP.resolveTrainProcessor('webnn-npu', ALL)) === 'webnn-npu>webgpu>wasm', '全部可用 → 鏈為 webnn-npu>webgpu>wasm');
ok(TP.resolveTrainProcessor('webnn-npu', ALL).reason === '', '全部可用 → 沒有退回原因');
const noWn = TP.resolveTrainProcessor('webnn-npu', { webgpu: true });
ok(chainOf(noWn) === 'webgpu>wasm' && /WebNN 不可用/.test(noWn.reason), 'WebNN 不可用 → 跳過直接試 webgpu，原因記下', noWn.reasons);
const devBad = TP.resolveTrainProcessor('webnn-gpu', { webnn: ml, devices: { npu: true, gpu: false, cpu: true }, webgpu: false });
ok(chainOf(devBad) === 'wasm' && devBad.reasons.length === 2, 'gpu 裝置未通過且 webgpu 不可用 → 直接 wasm，兩個原因都記', devBad.reasons);
ok(chainOf(TP.resolveTrainProcessor('webgpu', { webgpu: false })) === 'wasm', 'webgpu 不可用 → wasm');
ok(chainOf(TP.resolveTrainProcessor('webgpu', { webgpu: true })) === 'webgpu>wasm', 'webgpu 可用 → webgpu>wasm');
ok(TP.resolveTrainProcessor('no-such', {}).processor === 'wasm' && chainOf(TP.resolveTrainProcessor('no-such', {})) === 'wasm', '不認得的名稱 → wasm 並說明');

// ---- session 退路：mock ORT，依 executionProviders 的 name 決定成功或失敗 ----
function mockOrt(failSet) {
  const calls = [];
  return { calls, InferenceSession: { create: async (bytes, opts) => {
    const e = opts.executionProviders[0]; const name = typeof e === 'string' ? e : (e.name === 'webnn' ? 'webnn-' + e.deviceType : e.name);
    calls.push(name); if (failSet.includes(name)) throw new Error(name + ' 不支援這個算子'); return { ep: name }; } } };
}
(async () => {
  const plan = TP.resolveTrainProcessor('webnn-npu', ALL);
  // 位置 1：第一步成功
  let o = mockOrt([]); let r = await TP.createSessionWithFallback(o, new Uint8Array(1), {}, plan);
  ok(r.step === 'webnn-npu' && r.reasons.length === 0 && o.calls.length === 1, '位置 1：webnn-npu 成功，不退回', r.step);
  // 位置 2：webnn 失敗 → webgpu 成功
  o = mockOrt(['webnn-npu']); r = await TP.createSessionWithFallback(o, new Uint8Array(1), {}, plan);
  ok(r.step === 'webgpu' && r.reasons.length === 1 && /webnn-npu/.test(r.reasons[0]), '位置 2：webnn 失敗 → webgpu，原因一行', r.reasons);
  // 位置 3：webnn 與 webgpu 都失敗 → wasm
  o = mockOrt(['webnn-npu', 'webgpu']); r = await TP.createSessionWithFallback(o, new Uint8Array(1), {}, plan);
  ok(r.step === 'wasm' && r.reasons.length === 2 && o.calls.join('>') === 'webnn-npu>webgpu>wasm', '位置 3：前兩步失敗 → wasm，兩個原因都記', o.calls);
  // 位置 4（最後）：wasm 也失敗 → 照實丟錯，不假裝成功
  o = mockOrt(['webnn-npu', 'webgpu', 'wasm']); let thrown = null; try { await TP.createSessionWithFallback(o, new Uint8Array(1), {}, plan); } catch (e) { thrown = e; }
  ok(!!thrown && /wasm/.test(thrown.message), '最後一步 wasm 也失敗 → 丟出錯誤', thrown && thrown.message);
  // 舊呼叫方式（沒有 chain，只有 ep）：wasm 直接成功
  o = mockOrt([]); r = await TP.createSessionWithFallback(o, new Uint8Array(1), {}, { ep: 'wasm' });
  ok(r.ep === 'wasm' && r.reasons.length === 0 && o.calls.length === 1, '舊呼叫（只給 ep）→ wasm 只建一次', o.calls);

  // ---- 引擎：退路鏈、失敗步驟不重試、stats.fallback 是 list ----
  const M = { ix: { inits: new Map([['model.embed_tokens.weight_quantized', { dims: [6400] }]]) } };
  const mkEng = (ort, plan2) => { const eng = new E.LayeredEngine({ ort, ep: plan2 ? plan2.chain[0].ep : 'wasm', deviceType: plan2 ? plan2.chain[0].deviceType : null, plan: plan2, M, T: 8, rank: 8, layers: 1, keepSessions: true }); eng.layerSource = async () => new Uint8Array(1); return eng; };
  let eng = mkEng(mockOrt(['webnn-npu']), plan);
  await eng._session('F', 0); await eng._session('B', 0);
  ok(eng.stats.step === 'webgpu' && eng.chainPos === 1 && Array.isArray(eng.stats.fallback) && eng.stats.fallback.length === 1, '引擎：webnn 失敗 → webgpu；之後各層不再試 webnn（只記一次）', { step: eng.stats.step, fb: eng.stats.fallback.length });
  ok(eng.ort.calls.join('>') === 'webnn-npu>webgpu>webgpu', '引擎：失敗步驟只試一次，之後直接用 webgpu', eng.ort.calls);
  eng = mkEng(mockOrt(['webnn-npu', 'webgpu']), plan);
  await eng._session('F', 0);
  ok(eng.stats.step === 'wasm' && eng.stats.fallback.length === 2, '引擎：webnn、webgpu 都失敗 → wasm，原因兩筆', eng.stats.fallback);
  eng = mkEng(mockOrt([]), plan);
  await eng._session('F', 0);
  ok(eng.stats.step === 'webnn-npu' && eng.stats.fallback === undefined, '引擎：第一步成功 → 沒有 fallback');
  eng = new E.LayeredEngine({ ort: mockOrt([]), ep: 'wasm', M, T: 8, rank: 8, layers: 1 }); eng.layerSource = async () => new Uint8Array(1);
  await eng._session('F', 0);
  ok(eng.stats.step === undefined && eng.stats.fallback === undefined && eng.ort.calls[0] === 'wasm', '預設 wasm（沒有 plan）：走原本路徑，不設 step／fallback');

  // ---- 總開關關閉（正式設定 WEBNN_ENABLED＝false）：webnn-* 不進鏈、不探測、不記原因 ----
  TP.setWebnnEnabledForTest(false);
  { const r = TP.resolveTrainProcessor('webnn-gpu', ALL); ok(!chainOf(r).includes('webnn') && r.processor !== 'webnn-gpu' && !(r.reasons || []).some((x) => /WebNN/.test(x)), '關閉：webnn-gpu 不進鏈，沒有 WebNN 原因', { chain: chainOf(r), reasons: r.reasons }); }
  { const r = TP.resolveTrainProcessor('webnn-npu', null); ok(chainOf(r) === 'wasm' && !r.reason.includes('WebNN'), '關閉：webnn-npu 沒有探測結果也退回 wasm，不記 WebNN 原因', chainOf(r)); }
  ok(TP.WEBNN_ENABLED === false && TP.webnnEnabled() === false, '預設 WEBNN_ENABLED 為 false');
  TP.setWebnnEnabledForTest(true);
  console.log(fail ? fail + ' 項失敗' : '全部通過'); process.exit(fail ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
