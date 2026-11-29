(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaImagePrep = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 影像前處理（純函式，CPU，f64）：解碼後的影像（H×W×C，列優先、值 0..255）→ 最近鄰縮放到 S×S → 除以 255 → 逐通道正規化 → 切成 P×P 的 patch。
// 最近鄰的來源索引＝floor(i·H/S)（與 torch 的 interpolate(mode='nearest') 相同）。patch 的展開順序：patch 列優先，每個 patch 內為 (列, 行, 通道)。
// 與 PyTorch 的小型參考逐值對拍（fixtures/make_image_prep_fixture.py；tests/core/image_prep_core_test.js）。

// img：長度 H·W·C 的陣列；回傳長度 S·S·C 的 Float64Array
function resizeNearest(img, H, W, C, S) {
  const out = new Float64Array(S * S * C);
  for (let i = 0; i < S; i++) {
    const si = Math.floor(i * H / S);
    for (let j = 0; j < S; j++) {
      const sj = Math.floor(j * W / S);
      for (let c = 0; c < C; c++) out[(i * S + j) * C + c] = img[(si * W + sj) * C + c];
    }
  }
  return out;
}

// 除以 255 再逐通道 (v − mean_c) / std_c
function normalize(arr, C, mean, std) {
  const out = new Float64Array(arr.length);
  for (let k = 0; k < arr.length; k++) { const c = k % C; out[k] = (arr[k] / 255 - mean[c]) / std[c]; }
  return out;
}

// S×S×C → N×(P·P·C)，N＝(S/P)²；patch 列優先，patch 內 (列, 行, 通道)
function patchify(arr, S, C, P) {
  if (S % P !== 0) throw new Error('S 必須是 P 的倍數');
  const G = S / P, D = P * P * C, out = new Float64Array(G * G * D);
  for (let pi = 0; pi < G; pi++) for (let pj = 0; pj < G; pj++) {
    const n = pi * G + pj;
    for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) for (let c = 0; c < C; c++) {
      const si = pi * P + a, sj = pj * P + b;
      out[n * D + (a * P + b) * C + c] = arr[(si * S + sj) * C + c];
    }
  }
  return out;
}

// 完整前處理：{H, W, C, S, P, mean, std} → { patches: N×D, N, D }
function preprocess(img, o) {
  const r = resizeNearest(img, o.H, o.W, o.C, o.S);
  const n = normalize(r, o.C, o.mean, o.std);
  const patches = patchify(n, o.S, o.C, o.P);
  const G = o.S / o.P;
  return { patches: patches, N: G * G, D: o.P * o.P * o.C };
}

return { resizeNearest, normalize, patchify, preprocess };
});
