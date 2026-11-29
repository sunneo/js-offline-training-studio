(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaVisionEncoderDevice = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// B2-3：最小視覺編碼器（裝置端，批次 API）。結構與 python/vision_prefix_cpu.py 相同：
//   pe   = patches·Wp + pos        （P×de，線性 patch 嵌入＋位置，無注意力）
//   pref = pe·Wproj                 （P×d，投影到 LM 維度，作為 fullParamStepDevice 的前置嵌入）
// 反向：給定 dPref（P×d），回傳 dWproj（de×d）、dWp（pd×de）、dpos（P×de）。
// 所有矩陣乘法都走 B.matmul（轉置旗標），加法走 B.axpy（x + s·y）。

// 前向：回傳 pref 的裝置控制代碼（呼叫端負責 B.read）。
function encForward(B, o) {
  const { patches, Wp, pos, Wproj, P, pd, de, d } = o;
  const pH = B.upload(patches), wH = B.upload(Wp), posH = B.upload(pos), wpH = B.upload(Wproj);
  const pe = B.axpy(B.matmul(pH, wH, P, pd, de), posH, 1);
  return { pref: B.matmul(pe, wpH, P, de, d) };
}

// 反向：dPref 由 fullParamStepDevice 的 prefixGrads 給出（P·d 個值）。
function encBackward(B, o) {
  const { patches, Wp, pos, Wproj, P, pd, de, d, dPref } = o;
  const pH = B.upload(patches), wH = B.upload(Wp), posH = B.upload(pos), wpH = B.upload(Wproj);
  const dH = B.upload(dPref);
  const pe = B.axpy(B.matmul(pH, wH, P, pd, de), posH, 1);
  const dWproj = B.matmul(pe, dH, de, P, d, { transA: true });   // peᵀ·dPref（de×d）
  const dpe = B.matmul(dH, wpH, P, d, de, { transB: true });     // dPref·Wprojᵀ（P×de）
  const dWp = B.matmul(pH, dpe, pd, P, de, { transA: true });    // patchesᵀ·dpe（pd×de）
  return { dWproj: dWproj, dWp: dWp, dpos: dpe };
}

return { encForward, encBackward };
});
