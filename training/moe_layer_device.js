'use strict';
// MoE 層的裝置路徑（最薄版，先求「有」）：
//  - 路由（logits、softmax、top-k、閘門、aux）在 CPU 算（logits 很小，讀回成本可忽略）；
//  - 逐專家：把被路由到的 token 列在 CPU 上收成連續緩衝（gather）、上傳，專家 FFN 用既有的裝置 matmul／silu／mul；
//  - 專家輸出讀回，依閘門加權 scatter-add 回 y（CPU）；
//  - 反向：路由部分在 CPU（dgate、dp、dz、dWr、路由對 x 的梯度）；專家部分在裝置（dH＝dY·Wdᵀ、dWd、X.mlpBwd、dWg、dWu、dX）。
// 版面與 core/moe_core.js 相同（x [T×D]、Wr [D×E]、Wg/Wu [E×D×F]、Wd [E×F×D]）。參數放 CPU、每步上傳（薄版；不做 AdamW，對拍用 SGD）。
const M = require('../core/moe_core.js');

async function moeStepDevice(o) {
  const { nn, device, extend, cfg, alpha, x, C, Wr, Wg, Wu, Wd } = o;
  const { T, D, F, E, K } = cfg;
  const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
  const R = M.route(x, Wr, T, D, E, K);
  const g = R.g, f = R.f, Pm = R.Pm, p = R.p;
  // 分派表：每個專家收到的 token 列
  const rows = [];
  for (let e = 0; e < E; e++) { const r = []; for (let t = 0; t < T; t++) if (g[t * E + e] !== 0) r.push(t); rows.push(r); }

  // ---- 前向：專家在裝置上 ----
  const y = new Float64Array(T * D);
  const ce = [];
  for (let e = 0; e < E; e++) {
    const idx = rows[e], n = idx.length;
    if (n === 0) { ce.push(null); continue; }
    const Xe = new Float32Array(n * D);            // gather：被路由的列連續排好
    idx.forEach((t, r) => { for (let i = 0; i < D; i++) Xe[r * D + i] = x[t * D + i]; });
    const Wge = Wg.slice(e * D * F, (e + 1) * D * F), Wue = Wu.slice(e * D * F, (e + 1) * D * F), Wde = Wd.slice(e * F * D, (e + 1) * F * D);
    const B = nn.createBatch(device);
    const hx = B.upload(Xe), hg = B.upload(Wge), hu = B.upload(Wue), hd = B.upload(Wde);
    const Gh = B.matmul(hx, hg, n, D, F), Uh = B.matmul(hx, hu, n, D, F);
    const Hh = B.mul(B.silu(Gh), Uh);
    const Yh = B.matmul(Hh, hd, n, F, D);
    const r = await B.read([[Yh, n * D], [Gh, n * F], [Uh, n * F], [Hh, n * F]]);
    ce.push({ idx: idx, n: n, Xe: Xe, Ye: r[0], G: r[1], U: r[2], H: r[3] });
    idx.forEach((t, rr) => { const ge = g[t * E + e]; for (let j = 0; j < D; j++) y[t * D + j] += ge * r[0][rr * D + j]; });
  }
  // 損失：Σ y·C + α·aux，aux = E·Σ_e f_e·Pm_e
  let aux = 0; for (let e = 0; e < E; e++) aux += E * f[e] * Pm[e];
  let loss = alpha * aux; for (let i = 0; i < T * D; i++) loss += y[i] * C[i];

  // ---- 反向：路由部分（CPU） ----
  const dgate = new Float64Array(T * E);
  for (let e = 0; e < E; e++) {
    const c = ce[e]; if (!c) continue;
    c.idx.forEach((t, rr) => { let s = 0; for (let j = 0; j < D; j++) s += C[t * D + j] * c.Ye[rr * D + j]; dgate[t * E + e] = s; });
  }
  const dp = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    let S = 0; for (let e = 0; e < E; e++) if (g[t * E + e] !== 0) S += dgate[t * E + e] * p[t * E + e];
    for (let e = 0; e < E; e++) {
      const v = g[t * E + e] !== 0 ? dgate[t * E + e] / R.Z[t] - S / (R.Z[t] * R.Z[t]) : 0;
      dp[t * E + e] = v + alpha * E * f[e] / T;
    }
  }
  const dz = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    let s = 0; for (let e = 0; e < E; e++) s += p[t * E + e] * dp[t * E + e];
    for (let e = 0; e < E; e++) dz[t * E + e] = p[t * E + e] * (dp[t * E + e] - s);
  }
  const dWr = new Float64Array(D * E), dx = new Float64Array(T * D);
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) {
    const v = dz[t * E + e];
    for (let i = 0; i < D; i++) { dWr[i * E + e] += x[t * D + i] * v; dx[t * D + i] += v * Wr[i * E + e]; }
  }

  // ---- 反向：專家部分（裝置） ----
  const dWg = new Float64Array(E * D * F), dWu = new Float64Array(E * D * F), dWd = new Float64Array(E * F * D);
  for (let e = 0; e < E; e++) {
    const c = ce[e]; if (!c) continue;
    const n = c.n;
    const dY = new Float32Array(n * D);            // dL/dY_te = g_te·C_t
    c.idx.forEach((t, rr) => { const ge = g[t * E + e]; for (let j = 0; j < D; j++) dY[rr * D + j] = ge * C[t * D + j]; });
    const Wge = Wg.slice(e * D * F, (e + 1) * D * F), Wue = Wu.slice(e * D * F, (e + 1) * D * F), Wde = Wd.slice(e * F * D, (e + 1) * F * D);
    const B = nn.createBatch(device);
    const X = extend(B, 1);
    const hdY = B.upload(dY), hx = B.upload(c.Xe), hg = B.upload(Wge), hu = B.upload(Wue), hd = B.upload(Wde);
    const hG = B.upload(c.G), hU = B.upload(c.U), hH = B.upload(c.H);
    const dH = B.matmul(hdY, hd, n, D, F, { transB: true });          // dH = dY·Wdᵀ
    const dWdH = B.matmul(hH, hdY, F, n, D, { transA: true });        // dWd = Hᵀ·dY
    const mg = X.mlpBwd(dH, hG, hU, n * F);                           // dg、du（a = silu(g)·u）
    const dWgH = B.matmul(hx, mg.dg, D, n, F, { transA: true });      // dWg = Xᵀ·dg
    const dWuH = B.matmul(hx, mg.du, D, n, F, { transA: true });      // dWu = Xᵀ·du
    const dXH = B.axpy(B.matmul(mg.dg, hg, n, F, D, { transB: true }), B.matmul(mg.du, hu, n, F, D, { transB: true }), 1);
    const r = await B.read([[dWgH, D * F], [dWuH, D * F], [dWdH, F * D], [dXH, n * D]]);
    dWg.set(r[0], e * D * F); dWu.set(r[1], e * D * F); dWd.set(r[2], e * F * D);
    c.idx.forEach((t, rr) => { for (let j = 0; j < D; j++) dx[t * D + j] += r[3][rr * D + j]; });
  }
  const ms = (typeof performance !== 'undefined' ? performance : Date).now() - t0;
  return { loss: loss, aux: aux, y: y, grads: { Wr: dWr, Wg: dWg, Wu: dWu, Wd: dWd }, dx: dx, rows: rows.map((r) => r.length), ms: ms };
}

module.exports = { moeStepDevice };
