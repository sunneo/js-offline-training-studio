(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaMoe = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// MoE 層的純函式（CPU，f64）：top-k 路由（softmax 閘門，取出後重新正規化）、SwiGLU 專家 FFN、負載平衡輔助損失 aux。
// 版面（列優先，扁平陣列）：x [T×D]；Wr [D×E]；Wg、Wu [E×D×F]；Wd [E×F×D]。損失＝Σ(y·C) + alpha·aux，aux＝E·Σ_e f_e·Pm_e，f 不可微。
// 反向是手推的（見 backward 註解），與 PyTorch autograd 的小型 fixture 逐值對拍（tests/core/moe_core_test.js，容許 1e-6）。
// 路由的選擇（top-k）不可微；同分時取較小的專家編號（與 PyTorch 的 topk 在無同分時相同）。

function silu(v) { return v / (1 + Math.exp(-v)); }
function siluD(v) { const s = 1 / (1 + Math.exp(-v)); return s * (1 + v * (1 - s)); }

// 前向：回傳 y、aux、loss 之外，還保留反向需要的快取。
function forward(o) {
  const { T, D, F, E, K, alpha, x, Wr, Wg, Wu, Wd, C } = o;
  // 路由：logits = x·Wr；p = softmax(logits)
  const p = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    const lg = new Float64Array(E);
    for (let e = 0; e < E; e++) { let z = 0; for (let i = 0; i < D; i++) z += x[t * D + i] * Wr[i * E + e]; lg[e] = z; }
    let mx = -Infinity; for (let e = 0; e < E; e++) if (lg[e] > mx) mx = lg[e];
    let s = 0; for (let e = 0; e < E; e++) { lg[e] = Math.exp(lg[e] - mx); s += lg[e]; }
    for (let e = 0; e < E; e++) p[t * E + e] = lg[e] / s;
  }
  // top-k 選擇（同分取較小編號），Z＝選到的機率和，g＝p/Z（只有選到的非零）
  const sel = new Int32Array(T * K), Z = new Float64Array(T), g = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    const idx = []; for (let e = 0; e < E; e++) idx.push(e);
    idx.sort((a, b) => (p[t * E + b] - p[t * E + a]) || (a - b));
    for (let k = 0; k < K; k++) sel[t * K + k] = idx[k];
    let z = 0; for (let k = 0; k < K; k++) z += p[t * E + idx[k]];
    Z[t] = z;
    for (let k = 0; k < K; k++) g[t * E + idx[k]] = p[t * E + idx[k]] / z;
  }
  // 專家：稠密算每個專家（每個 token），再依閘門加權（未選到的閘門為 0，對輸出與梯度都沒有貢獻）
  const y = new Float64Array(T * D);
  const gate = [], up = [], act = [], hid = [], ye = [];
  for (let e = 0; e < E; e++) {
    const G = new Float64Array(T * F), U = new Float64Array(T * F), H = new Float64Array(T * F), Y = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      for (let f = 0; f < F; f++) {
        let gz = 0, uz = 0;
        for (let i = 0; i < D; i++) { const xi = x[t * D + i]; gz += xi * Wg[(e * D + i) * F + f]; uz += xi * Wu[(e * D + i) * F + f]; }
        G[t * F + f] = gz; U[t * F + f] = uz; H[t * F + f] = silu(gz) * uz;
      }
      for (let j = 0; j < D; j++) { let z = 0; for (let f = 0; f < F; f++) z += H[t * F + f] * Wd[(e * F + f) * D + j]; Y[t * D + j] = z; }
    }
    gate.push(G); up.push(U); hid.push(H); ye.push(Y);
    for (let t = 0; t < T; t++) { const ge = g[t * E + e]; if (ge === 0) continue; for (let j = 0; j < D; j++) y[t * D + j] += ge * Y[t * D + j]; }
  }
  // 輔助損失：f_e＝分派次數／(T·K)（不可微），Pm_e＝平均路由機率
  const f = new Float64Array(E), Pm = new Float64Array(E);
  for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) f[sel[t * K + k]] += 1 / (T * K);
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) Pm[e] += p[t * E + e] / T;
  let aux = 0; for (let e = 0; e < E; e++) aux += E * f[e] * Pm[e];
  let yc = 0; for (let i = 0; i < T * D; i++) yc += y[i] * C[i];
  return { y, aux, loss: yc + alpha * aux, cache: { p, sel, Z, g, gate, up, hid, ye, f, Pm, x, Wr, Wg, Wu, Wd, C, T, D, F, E, K, alpha } };
}

// 反向（手推）：
//  y_t = Σ_{e∈S_t} g_te·Y_te，g_te = p_te/Z_t。
//  dL/dY_te = g_te·C_t；dL/dg_te = C_t·Y_te；
//  dL/dp_i（i∈S）= dL/dg_i / Z − (Σ_{j∈S} dL/dg_j·p_j) / Z²；aux 的項：α·E·f_e/T（對所有 e）。
//  softmax：dz_e = p_e·(dp_e − Σ_j p_j·dp_j)。dWr = xᵀ·dz；dx += dz·Wrᵀ。
//  專家：dh = dY·Wdᵀ；dWd += hᵀ·dY；da = dh⊙u，du = dh⊙a（a＝silu(g)），dg = da⊙silu'(g)；
//        dWg += xᵀ·dg，dWu += xᵀ·du，dx += dg·Wgᵀ + du·Wuᵀ。
function backward(c) {
  const { p, sel, Z, g, gate, up, hid, ye, f, Pm, x, Wr, Wg, Wu, Wd, C, T, D, F, E, K, alpha } = c;
  const dx = new Float64Array(T * D), dWr = new Float64Array(D * E), dWg = new Float64Array(E * D * F), dWu = new Float64Array(E * D * F), dWd = new Float64Array(E * F * D);
  // 1) 對閘門的梯度 dg_te（只對選到的）
  const dgate = new Float64Array(T * E);
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) {
    if (g[t * E + e] === 0) continue;
    let s = 0; for (let j = 0; j < D; j++) s += C[t * D + j] * ye[e][t * D + j];
    dgate[t * E + e] = s;
  }
  // 2) 對機率的梯度 dp（路由輸出項＋輔助損失項）
  const dp = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    let S = 0; for (let e = 0; e < E; e++) if (g[t * E + e] !== 0) S += dgate[t * E + e] * p[t * E + e];
    for (let e = 0; e < E; e++) {
      let v = 0;
      if (g[t * E + e] !== 0) v = dgate[t * E + e] / Z[t] - S / (Z[t] * Z[t]);
      dp[t * E + e] = v + alpha * E * f[e] / T;
    }
  }
  // 3) softmax 反向 → dz；4) 線性層反向 → dWr、dx
  const dz = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    let s = 0; for (let e = 0; e < E; e++) s += p[t * E + e] * dp[t * E + e];
    for (let e = 0; e < E; e++) dz[t * E + e] = p[t * E + e] * (dp[t * E + e] - s);
  }
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) {
    const dzv = dz[t * E + e];
    for (let i = 0; i < D; i++) { dWr[i * E + e] += x[t * D + i] * dzv; dx[t * D + i] += dzv * Wr[i * E + e]; }
  }
  // 5) 專家反向（只對選到的 token：dY＝g·C，其餘為 0）
  for (let e = 0; e < E; e++) {
    const G = gate[e], U = up[e], H = hid[e];
    const dY = new Float64Array(T * D);
    for (let t = 0; t < T; t++) { const ge = g[t * E + e]; if (ge === 0) continue; for (let j = 0; j < D; j++) dY[t * D + j] = ge * C[t * D + j]; }
    for (let t = 0; t < T; t++) {
      const dh = new Float64Array(F);
      for (let f2 = 0; f2 < F; f2++) {
        let s = 0; for (let j = 0; j < D; j++) s += dY[t * D + j] * Wd[(e * F + f2) * D + j];
        dh[f2] = s;
        for (let j = 0; j < D; j++) dWd[(e * F + f2) * D + j] += H[t * F + f2] * dY[t * D + j];
      }
      for (let f2 = 0; f2 < F; f2++) {
        const gz = G[t * F + f2], uz = U[t * F + f2];
        const da = dh[f2] * uz, du = dh[f2] * silu(gz), dg = da * siluD(gz);
        for (let i = 0; i < D; i++) {
          const xi = x[t * D + i];
          dWg[(e * D + i) * F + f2] += xi * dg;
          dWu[(e * D + i) * F + f2] += xi * du;
          dx[t * D + i] += dg * Wg[(e * D + i) * F + f2] + du * Wu[(e * D + i) * F + f2];
        }
      }
    }
  }
  return { x: dx, Wr: dWr, Wg: dWg, Wu: dWu, Wd: dWd };
}

// 路由表（逐 token 的選擇專家編號，供評量與對拍檢查）
function routeOf(c) { const out = []; for (let t = 0; t < c.T; t++) out.push(Array.from(c.sel.slice(t * c.K, t * c.K + c.K))); return out; }

// 只做路由（給裝置路徑用）：回傳 p（T×E）、sel（T×K）、Z（T）、g（T×E，只有選到的非零）、f（E，分派比例）、Pm（E）
function route(x, Wr, T, D, E, K) {
  const p = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    const lg = new Float64Array(E);
    for (let e = 0; e < E; e++) { let z = 0; for (let i = 0; i < D; i++) z += x[t * D + i] * Wr[i * E + e]; lg[e] = z; }
    let mx = -Infinity; for (let e = 0; e < E; e++) if (lg[e] > mx) mx = lg[e];
    let s = 0; for (let e = 0; e < E; e++) { lg[e] = Math.exp(lg[e] - mx); s += lg[e]; }
    for (let e = 0; e < E; e++) p[t * E + e] = lg[e] / s;
  }
  const sel = new Int32Array(T * K), Z = new Float64Array(T), g = new Float64Array(T * E);
  for (let t = 0; t < T; t++) {
    const idx = []; for (let e = 0; e < E; e++) idx.push(e);
    idx.sort((a, b) => (p[t * E + b] - p[t * E + a]) || (a - b));
    for (let k = 0; k < K; k++) sel[t * K + k] = idx[k];
    let z = 0; for (let k = 0; k < K; k++) z += p[t * E + idx[k]];
    Z[t] = z;
    for (let k = 0; k < K; k++) g[t * E + idx[k]] = p[t * E + idx[k]] / z;
  }
  const f = new Float64Array(E), Pm = new Float64Array(E);
  for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) f[sel[t * K + k]] += 1 / (T * K);
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) Pm[e] += p[t * E + e] / T;
  return { p, sel, Z, g, f, Pm };
}

return { forward, backward, routeOf, route, silu, siluD };
});
