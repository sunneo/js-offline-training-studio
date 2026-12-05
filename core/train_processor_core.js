'use strict';
// 訓練處理器選擇與退路（純函式，不碰 DOM、網路、模型）。
// 預設（沒有指定）一律是 'wasm'（WebAssembly 處理器，onnxruntime-web），行為與原本完全相同。
// 使用者指定 WebNN 時的退路鏈（2026-12-04 使用者指示：「webnn->webgpu(cudaweb) -> wasm 一路fallback」）：
//   webnn-<dev> → webgpu → wasm
// 每一步不可用或建立失敗都記一行原因（list）；最後一步 wasm 不會失敗（若連 wasm 都失敗，會丟出原本的錯誤）。
// 「webgpu」在逐層引擎裡是 ORT 的 webgpu 執行提供者。cudaweb 的裝置訓練路徑（training/train_step_device.js 等）是另一套步驟函式，
// 目前逐層引擎不能直接換成它，所以這裡的 webgpu 步驟只用 ORT webgpu EP（未接 cudaweb 步驟，見 docs/INVESTIGATE.webnn.md §10）。
// WebNN 沒有自動微分：這裡不另寫反向，只把已經是 ONNX 的梯度圖交給各執行提供者執行。

const PROCESSORS = {
  'wasm':        { chain: ['wasm'], label: 'WebAssembly 處理器（預設）' },
  'webgpu':      { chain: ['webgpu', 'wasm'], label: 'WebGPU 處理器' },
  'webnn-npu':   { chain: ['webnn-npu', 'webgpu', 'wasm'], label: 'WebNN（NPU）' },
  'webnn-gpu':   { chain: ['webnn-gpu', 'webgpu', 'wasm'], label: 'WebNN（GPU）' },
  'webnn-cpu':   { chain: ['webnn-cpu', 'webgpu', 'wasm'], label: 'WebNN（CPU）' },
};
const DEFAULT_PROCESSOR = 'wasm';
// WebNN 總開關（2026-12-06 使用者決定：WebNN 不成熟，只留設計、不在 GUI 與功能中啟用）。false＝webnn-* 不加入任何鏈：不探測、不試、不記原因，退回 webgpu／wasm。
// 要重新啟用改成 true（或測試時呼叫 setWebnnEnabledForTest(true)）。
const WEBNN_ENABLED = false;
let webnnOn = WEBNN_ENABLED;
function webnnEnabled() { return webnnOn; }
function setWebnnEnabledForTest(v) { webnnOn = !!v; }
const STEP = {
  'wasm':   { ep: 'wasm', deviceType: null, graphOpt: 'disabled', label: 'WebAssembly 處理器' },
  'webgpu': { ep: 'webgpu', deviceType: null, graphOpt: 'basic', label: 'WebGPU（ORT webgpu EP）' },
  'webnn-npu': { ep: 'webnn', deviceType: 'npu', graphOpt: 'disabled', label: 'WebNN（NPU）' },
  'webnn-gpu': { ep: 'webnn', deviceType: 'gpu', graphOpt: 'disabled', label: 'WebNN（GPU）' },
  'webnn-cpu': { ep: 'webnn', deviceType: 'cpu', graphOpt: 'disabled', label: 'WebNN（CPU）' },
};

// env: { webnn: navigator.ml 或 undefined, devices?: {npu,gpu,cpu: bool}（createContext 探測結果）, webgpu: bool（navigator.gpu 可用且 requestAdapter 成功）}
function webnnStatus(env) {
  const ml = env && env.webnn;
  if (!ml || typeof ml.createContext !== 'function') return { present: false, devices: {} };
  return { present: true, devices: Object.assign({ npu: false, gpu: false, cpu: false }, (env && env.devices) || {}) };
}

// 回傳 { processor, requested, chain: [{step, ep, deviceType, graphOpt, label}], reasons: [..], ep, deviceType, reason }
// chain 只含「目前看起來可用」的步驟（不可用的步驟已記進 reasons）；最後一步一定是 wasm。
// ep／deviceType 是 chain[0]；reason 是 reasons 串起來的一行（空字串表示照第一步執行、沒有退回）。
function resolveTrainProcessor(wanted, env) {
  const req = (wanted === undefined || wanted === null || wanted === '') ? DEFAULT_PROCESSOR : String(wanted);
  // WebNN 總開關關閉：webnn-* 直接當成 webgpu（鏈的下一步），不記 WebNN 原因
  const eff = (!webnnOn && req.indexOf('webnn-') === 0) ? 'webgpu' : req;
  const spec = PROCESSORS[eff];
  if (!spec) return finish(DEFAULT_PROCESSOR, PROCESSORS[DEFAULT_PROCESSOR].chain, [], env, '不認得的處理器「' + req + '」', req);
  return finish(eff, spec.chain, [], env, null, req);
}

function finish(processor, chainNames, reasons, env, unknownNote, requested) {
  const chain = []; const rs = reasons.slice();
  if (unknownNote) rs.push(unknownNote + '，改用 ' + PROCESSORS[DEFAULT_PROCESSOR].label);
  const wn = webnnStatus(env);
  for (const name of chainNames) {
    const s = STEP[name];
    if (name === 'wasm') { chain.push(stepOut(name)); continue; }
    if (name === 'webgpu') {
      if (env && env.webgpu) chain.push(stepOut(name));
      else rs.push('WebGPU 不可用（navigator.gpu 或 requestAdapter 不可用）');
      continue;
    }
    // WebNN 步驟（總開關關閉時直接跳過：不記原因、不探測）
    if (!webnnOn) continue;
    if (!wn.present) rs.push('WebNN 不可用（這個環境沒有 navigator.ml；桌面版需開啟 WebNN，網頁版需在 chrome://flags 開啟）');
    else if (!wn.devices[s.deviceType]) rs.push('WebNN 的 ' + s.deviceType + ' 裝置沒有通過 createContext 探測');
    else chain.push(stepOut(name));
  }
  if (!chain.length || chain[chain.length - 1].step !== 'wasm') chain.push(stepOut('wasm'));
  const first = chain[0];
  return { processor: processor, requested: requested, chain: chain, reasons: rs, ep: first.ep, deviceType: first.deviceType, reason: rs.length ? rs.join('；') + '；最後退回 WebAssembly 處理器' : '' };
}
function stepOut(name) { const s = STEP[name]; return { step: name, ep: s.ep, deviceType: s.deviceType, graphOpt: s.graphOpt, label: s.label }; }

// 依序嘗試退路鏈建立 ORT session。plan.chain 來自 resolveTrainProcessor；沒有 chain 時只用 plan.ep（舊呼叫方式）。
// 回傳 { session, ep, step, reasons }：reasons 是每一步失敗的一行原因（沒有退回則為空陣列）。
async function createSessionWithFallback(ort, bytes, opts, plan) {
  const base = Object.assign({ graphOptimizationLevel: 'disabled', logSeverityLevel: 3 }, opts || {});
  const chain = (plan && plan.chain) ? plan.chain : [{ step: plan && plan.ep === 'webnn' ? 'webnn' : (plan && plan.ep) || 'wasm', ep: (plan && plan.ep) || 'wasm', deviceType: (plan && plan.deviceType) || null, graphOpt: 'disabled' }];
  const reasons = [];
  for (let i = 0; i < chain.length; i++) {
    const st = chain[i];
    const isLast = i === chain.length - 1;
    const ep = st.ep === 'webnn' ? { name: 'webnn', deviceType: st.deviceType } : st.ep;
    try {
      const o = Object.assign({}, base, { graphOptimizationLevel: st.graphOpt || base.graphOptimizationLevel, executionProviders: [ep] });
      const session = await ort.InferenceSession.create(bytes, o);
      return { session: session, ep: st.ep, step: st.step, reasons: reasons };
    } catch (e) {
      if (isLast) throw e;   // 最後一步（wasm）失敗就照實丟出，不假裝成功
      reasons.push((st.step || st.ep) + ' 建立 session 失敗：' + String((e && e.message) || e).slice(0, 200) + '；改試下一步');
    }
  }
  throw new Error('沒有可用的執行步驟');
}

module.exports = { PROCESSORS, DEFAULT_PROCESSOR, STEP, resolveTrainProcessor, createSessionWithFallback, webnnStatus, WEBNN_ENABLED, webnnEnabled, setWebnnEnabledForTest };
