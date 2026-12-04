'use strict';
// 訓練處理器選擇（純函式，不碰 DOM、網路、模型）。
// 預設一律是 'wasm'（WebAssembly 處理器，onnxruntime-web），既有行為不變。
// 使用者選 WebNN（npu／gpu／cpu）時，逐層的 ONNX 梯度圖（前向＋反向）改由 ORT 的 webnn 執行提供者跑；
// WebNN 不可用、createContext 失敗、或 session 建立時丟例外（算子不支援）一律退回 wasm，並記一行原因。
// 注意：WebNN 沒有自動微分；這裡沒有另外寫 MLGraphBuilder 的反向，只是把「已經是 ONNX 的梯度圖」交給 WebNN 執行。
// 算子覆蓋與數值是否與 wasm 相符，要靠 L1 實跑量（見 docs/INVESTIGATE.webnn.md「訓練處理器」）。

const PROCESSORS = {
  'wasm':        { ep: 'wasm',  deviceType: null,  label: 'WebAssembly 處理器（預設）' },
  'webnn-npu':   { ep: 'webnn', deviceType: 'npu', label: 'WebNN（NPU）' },
  'webnn-gpu':   { ep: 'webnn', deviceType: 'gpu', label: 'WebNN（GPU）' },
  'webnn-cpu':   { ep: 'webnn', deviceType: 'cpu', label: 'WebNN（CPU）' },
};
const DEFAULT_PROCESSOR = 'wasm';

// env: { webnn: navigator.ml 物件或 undefined, devices?: { npu:bool, gpu:bool, cpu:bool } }（devices 未給時視為都沒探過，WebNN 選項不可用）
function webnnStatus(env) {
  const ml = env && env.webnn;
  if (!ml || typeof ml.createContext !== 'function') return { present: false, devices: {} };
  return { present: true, devices: Object.assign({ npu: false, gpu: false, cpu: false }, (env && env.devices) || {}) };
}

// 回傳 { processor, ep, deviceType, requested, reason }；reason 為空字串表示照使用者所選執行
function resolveTrainProcessor(wanted, env) {
  const req = (wanted === undefined || wanted === null || wanted === '') ? DEFAULT_PROCESSOR : String(wanted);
  const spec = PROCESSORS[req];
  if (!spec) return { processor: DEFAULT_PROCESSOR, ep: 'wasm', deviceType: null, requested: req, reason: '不認得的處理器「' + req + '」，改用 ' + PROCESSORS[DEFAULT_PROCESSOR].label };
  if (spec.ep === 'wasm') return { processor: req, ep: 'wasm', deviceType: null, requested: req, reason: '' };
  const st = webnnStatus(env);
  if (!st.present) return fallback(req, 'WebNN 不可用（這個環境沒有 navigator.ml；桌面版需開啟 WebNN，網頁版需在 chrome://flags 開啟）');
  if (!st.devices[spec.deviceType]) return fallback(req, 'WebNN 的 ' + spec.deviceType + ' 裝置沒有通過 createContext 探測');
  return { processor: req, ep: 'webnn', deviceType: spec.deviceType, requested: req, reason: '' };
}

function fallback(req, why) {
  return { processor: DEFAULT_PROCESSOR, ep: 'wasm', deviceType: null, requested: req, reason: why + '；退回 ' + PROCESSORS[DEFAULT_PROCESSOR].label };
}

// 建立一個 ORT session；webnn 失敗就用 wasm 重建一次。回傳 { session, ep, reason }（reason 非空表示退回了）
async function createSessionWithFallback(ort, bytes, opts, plan) {
  const base = Object.assign({ graphOptimizationLevel: 'disabled', logSeverityLevel: 3 }, opts || {});
  const p = plan || { ep: 'wasm' };
  if (p.ep !== 'webnn') return { session: await ort.InferenceSession.create(bytes, Object.assign({}, base, { executionProviders: ['wasm'] })), ep: 'wasm', reason: '' };
  try {
    const session = await ort.InferenceSession.create(bytes, Object.assign({}, base, { executionProviders: [{ name: 'webnn', deviceType: p.deviceType }] }));
    return { session, ep: 'webnn', reason: '' };
  } catch (e) {
    const why = 'WebNN（' + p.deviceType + '）建立 session 失敗：' + String((e && e.message) || e).slice(0, 200);
    return { session: await ort.InferenceSession.create(bytes, Object.assign({}, base, { executionProviders: ['wasm'] })), ep: 'wasm', reason: why + '；退回 WebAssembly 處理器' };
  }
}

module.exports = { PROCESSORS, DEFAULT_PROCESSOR, resolveTrainProcessor, createSessionWithFallback, webnnStatus };
