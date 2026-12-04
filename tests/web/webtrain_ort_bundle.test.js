'use strict';
// node renderer/src/studio-lib/tests/web/webtrain_ort_bundle.test.js
// 訓練 Worker 載入哪個 ORT 套件檔：wasm（預設）用 wasm-only 版（不變）；webnn-*／webgpu 用含 WebGPU／WebNN 執行提供者的 webgpu 版（同 CDN、同版本）。
const W = require('../../web/webtrain_worker_core.js');
let fail = 0; const ok = (c, n, e) => { if (!c) fail++; console.log((c ? 'ok   ' : 'FAIL ') + n + (e === undefined ? '' : '  ' + JSON.stringify(e).slice(0, 160))); };
ok(W.ortBundleFor(undefined) === 'ort.wasm.min.mjs', '沒指定 → wasm-only 版（預設不變）');
ok(W.ortBundleFor('') === 'ort.wasm.min.mjs' && W.ortBundleFor('wasm') === 'ort.wasm.min.mjs', 'wasm → wasm-only 版');
for (const p of ['webnn-npu', 'webnn-gpu', 'webnn-cpu', 'webgpu']) ok(W.ortBundleFor(p) === 'ort.webgpu.min.mjs', p + ' → 含 WebNN／WebGPU 的版本', W.ortBundleFor(p));
ok(W.ORT_BASE_CDN === 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/', '同一個 CDN 與版本（1.22.0）');
console.log(fail ? fail + ' 項失敗' : '全部通過'); process.exit(fail ? 1 : 0);
