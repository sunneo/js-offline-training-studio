// 【舊實作，非移植，不作為對外主張，預設不用】本檔是自設計的最小 DiT（RMSNorm、SwiGLU、時間向量加到每個 token），不是 diffusers 的移植。
// 對外說明與產品路徑請改用移植版（js-gpgpu ops/pixart_cpu.js、ops/pixart_load.js，來源：diffusers v0.35.2 PixArtTransformer2DModel，Apache-2.0）。
// 保留原因：現有測試與頁面仍引用本檔，待移植版接上整步訓練後再搬到 legacy/。
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaDiffusionCore = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 擴散模型的純函式（P7 最薄版）：噪聲排程（線性與餘弦）、前向加噪 q_sample、以 epsilon 為預測目標的損失、
// 由 epsilon 還原 x0、DDIM 確定性取樣一步（eta＝0）、正弦時間嵌入、合成灰階影像與 patch 切分、最小 DiT 的初始權重。
// 預測目標選 epsilon（不用 v）：損失＝ mean((ε̂ − ε)²)。與 PyTorch 逐值對拍（tests/core/diffusion_core_test.js，由 python/diffusion_cpu.py 產生期望值）。
// 誠實標示：影像是合成的灰階圖樣（由種子決定），不是真實照片；模型是最小 DiT，沒有卷積與上下採樣。

// 線性排程（DDPM）：β_t 從 b0 線性到 b1，t＝0..T−1
function betasLinear(T, b0, b1) {
  const out = new Float64Array(T);
  for (let t = 0; t < T; t++) out[t] = T === 1 ? b0 : b0 + (b1 - b0) * t / (T - 1);
  return out;
}
// 餘弦排程（Nichol & Dhariwal）：ᾱ(t)＝cos²(((t/T)+s)/(1+s)·π/2)，β_t＝min(1 − ᾱ(t+1)/ᾱ(t), 0.999)
function betasCosine(T, s) {
  const S = s == null ? 0.008 : s;
  const abar = (u) => { const c = Math.cos((u / T + S) / (1 + S) * Math.PI / 2); return c * c; };
  const out = new Float64Array(T);
  for (let t = 0; t < T; t++) out[t] = Math.min(1 - abar(t + 1) / abar(t), 0.999);
  return out;
}
// ᾱ_t＝∏_{i≤t}(1 − β_i)
function alphaBars(betas) {
  const out = new Float64Array(betas.length); let p = 1;
  for (let t = 0; t < betas.length; t++) { p *= (1 - betas[t]); out[t] = p; }
  return out;
}
// 前向加噪（單一時間步）：x_t＝√ᾱ_t·x0 + √(1−ᾱ_t)·ε，逐元素
function qSample(x0, eps, abT) {
  const a = Math.sqrt(abT), b = Math.sqrt(1 - abT);
  const out = new Float64Array(x0.length);
  for (let i = 0; i < x0.length; i++) out[i] = a * x0[i] + b * eps[i];
  return out;
}
// 由 ε̂ 還原 x0：x̂0＝(x_t − √(1−ᾱ_t)·ε̂)/√ᾱ_t
function predX0(xt, epsHat, abT) {
  const a = Math.sqrt(abT), b = Math.sqrt(1 - abT);
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) out[i] = (xt[i] - b * epsHat[i]) / a;
  return out;
}
// ε 預測的損失：平均平方誤差（逐元素平均）
function epsMse(epsHat, eps) {
  let s = 0; for (let i = 0; i < eps.length; i++) { const d = epsHat[i] - eps[i]; s += d * d; }
  return s / eps.length;
}
// DDIM 確定性一步（η＝0）：x_{t−1}＝√ᾱ_{t−1}·x̂0 + √(1−ᾱ_{t−1})·ε̂
function ddimStep(xt, epsHat, abT, abPrev) {
  const x0 = predX0(xt, epsHat, abT);
  const a = Math.sqrt(abPrev), b = Math.sqrt(1 - abPrev);
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) out[i] = a * x0[i] + b * epsHat[i];
  return out;
}
// 正弦時間嵌入（長度 d，前半 sin、後半 cos；頻率 10000^(−i/(d/2))）
function sinusoidal(t, d) {
  const half = d / 2, out = new Float64Array(d);
  for (let i = 0; i < half; i++) {
    const w = t * Math.pow(10000, -i / half);
    out[i] = Math.sin(w); out[half + i] = Math.cos(w);
  }
  return out;
}
// 合成灰階影像（H×W，v(y,x)＝((7y + 13x + 31·seed) mod 255)/255 − 0.5），列優先
function synthGray(seed, H, W) {
  const out = new Float64Array(H * W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = ((7 * y + 13 * x + 31 * seed) % 255) / 255 - 0.5;
  return out;
}
// patch 切分（灰階）：每個 patch p×p 攤平成 p·p 維，patch 列優先
function patchifyGray(img, H, W, p) {
  const gy = H / p, gx = W / p, pd = p * p;
  const out = new Float64Array(gy * gx * pd); let k = 0;
  for (let py = 0; py < gy; py++) for (let px = 0; px < gx; px++) for (let iy = 0; iy < p; iy++) for (let ix = 0; ix < p; ix++) {
    out[k++] = img[(py * p + iy) * W + (px * p + ix)];
  }
  return out;
}
// patch 切分的反向（灰階）：N×pd 的 patch 列還原成 H×W 影像（列優先）
function unpatchifyGray(x, H, W, p) {
  const gx = W / p, pd = p * p, out = new Float64Array(H * W);
  const gy = H / p; let k = 0;
  for (let py = 0; py < gy; py++) for (let px = 0; px < gx; px++) for (let iy = 0; iy < p; iy++) for (let ix = 0; ix < p; ix++) {
    out[(py * p + iy) * W + (px * p + ix)] = x[k++];
  }
  return out;
}
// 高斯亂數（確定性；mulberry32＋Box–Muller，與其他核心同式）
function rngOf(seed) {
  let a = seed >>> 0;
  return function () { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function gaussArr(seed, n, scale) {
  const r = rngOf(seed); const out = new Float64Array(n);
  for (let i = 0; i < n; i++) { let u = 0; while (u === 0) u = r(); const v = r(); out[i] = scale * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  return out;
}
// 最小 DiT 的初始權重（列優先扁平陣列）。形狀見 cfg：pd＝p·p（灰階）、N＝(H/p)·(W/p)、d、F＝2d、2 個區塊、單一注意力頭（H＝heads）。
function ditDims(cfg) {
  const N = (cfg.H / cfg.patch) * (cfg.W / cfg.patch), pd = cfg.patch * cfg.patch * (cfg.C || 1);   // C＝通道數（灰階 1、彩色 3），patch 內的排列是 iy、ix、通道
  return { N, pd, d: cfg.d, F: cfg.F, heads: cfg.heads, L: cfg.L, C: cfg.C || 1, textCond: !!cfg.textCond, V: 256 };
}
function ditInit(cfg, seed) {
  const D = ditDims(cfg), d = D.d, F = D.F;
  const n = (k, s, sd) => Array.from(gaussArr(seed * 1000 + sd, k, s));
  const ones = (k) => new Array(k).fill(1);
  const blocks = [];
  for (let l = 0; l < D.L; l++) {
    const b = 100 * (l + 1);
    blocks.push({ g1: ones(d), Wq: n(d * d, 0.1, b + 1), Wk: n(d * d, 0.1, b + 2), Wv: n(d * d, 0.1, b + 3), Wo: n(d * d, 0.1, b + 4), g2: ones(d), Wg: n(d * F, 0.1, b + 5), Wu: n(d * F, 0.1, b + 6), Wd: n(F * d, 0.1, b + 7) });
  }
  const init = { Wpe: n(D.pd * d, 0.2, 1), pos: n(D.N * d, 0.1, 2), Wt: n(d * d, 0.2, 3), blocks: blocks, gf: ones(d), Wout: n(d * D.pd, 0.2, 4) };
  // 文字條件（cfg.textCond）：位元組嵌入表 Emb（256×d）與條件投影 Wc（d×d）；沒開條件時不多這兩個，舊權重格式不變
  if (cfg.textCond) { init.Emb = n(256 * d, 0.1, 5); init.Wc = n(d * d, 0.2, 6); }
  return init;
}
// 彩色（或任意通道數）影像與 patch 的互轉：影像列優先、每個像素的通道相鄰（H×W×C）；patch 內排列 iy、ix、通道
function patchifyC(img, H, W, p, C) {
  const gy = H / p, gx = W / p, pd = p * p * C, out = new Float64Array(gy * gx * pd); let k = 0;
  for (let py = 0; py < gy; py++) for (let px = 0; px < gx; px++) for (let iy = 0; iy < p; iy++) for (let ix = 0; ix < p; ix++) for (let c = 0; c < C; c++) out[k++] = img[((py * p + iy) * W + (px * p + ix)) * C + c];
  return out;
}
function unpatchifyC(x, H, W, p, C) {
  const gy = H / p, gx = W / p, out = new Float64Array(H * W * C); let k = 0;
  for (let py = 0; py < gy; py++) for (let px = 0; px < gx; px++) for (let iy = 0; iy < p; iy++) for (let ix = 0; ix < p; ix++) for (let c = 0; c < C; c++) out[((py * p + iy) * W + (px * p + ix)) * C + c] = x[k++];
  return out;
}
// 文字轉詞元：UTF-8 位元組（0 到 255），最多 maxLen 個。理由：不需要詞表、任何語言（含中文）都能用、不會有沒看過的字，最薄版夠用。
function encodeText(text, maxLen) {
  const s = String(text == null ? '' : text); let b;
  if (typeof TextEncoder !== 'undefined') b = Array.from(new TextEncoder().encode(s)); else b = Array.from(Buffer.from(s, 'utf8'));
  return b.slice(0, maxLen == null ? 24 : maxLen);
}
// 條件向量：詞元嵌入的平均（d 維）；沒有詞元（空條件）就是零向量。emb 為 256×d 扁平陣列。
function condVec(emb, d, toks) {
  const out = new Float64Array(d); if (!toks || !toks.length) return out;
  for (const t of toks) for (let j = 0; j < d; j++) out[j] += emb[t * d + j];
  for (let j = 0; j < d; j++) out[j] /= toks.length;
  return out;
}
// 無分類器引導：ε̂＝ε_空 ＋ w·(ε_條件 − ε_空)（w＝1 就是純條件預測）
function cfgMix(epsU, epsC, w) {
  const out = new Float64Array(epsU.length);
  for (let i = 0; i < out.length; i++) out[i] = epsU[i] + w * (epsC[i] - epsU[i]);
  return out;
}
// 線性排程的 T 步（與 PyTorch 對拍用）與取樣時間表（DDIM 等距取 k 步，由 T−1 往下）
function ddimSchedule(T, k) {
  const ts = []; for (let i = 0; i < k; i++) ts.push(Math.round((T - 1) * (1 - i / k)));
  return ts;
}

// 訓練資料的即時產生器：第 k 筆的時間步、雜訊、描述全由種子（LCG 與 gaussArr 的種子 1000·seed＋k＋1）決定，不必把整批先算好放進工作檔。
// 與 python/diffusion_cpu.py 的 TrainGen 逐步同式（測試 tests/core/diffusion_gen_test.js 對拍）。
// o：{ H, W, C, patch, T, betas(可省，預設線性), imgs(可省，圖陣列，值 -0.5 到 0.5), caps(可省，與 imgs 一樣長), seeds(非圖時用), textCond, drop(預設 0.15), steps, schedule('cos'|可省), lr }
function trainItemGen(o) {
  const H = o.H, W = o.W, C = o.C || 1, p = o.patch, N = (H / p) * (W / p), pd = p * p * C;
  const T = o.T || 100, abar = alphaBars(o.betas || betasLinear(T, 1e-4, 0.02));
  const useImgs = !!(o.imgs && o.imgs.length);
  let rs = 987654321; const rnd = () => { rs = (Math.imul(rs, 1664525) + 1013904223) >>> 0; return rs / 4294967296; };
  let k = 0;
  return {
    next() {
      const kk = k++;
      const seed = useImgs ? (kk % o.imgs.length) + 1 : o.seeds[kk % o.seeds.length];
      const t = useImgs ? 1 + Math.floor(rnd() * 99) : (kk * 37) % 99 + 1;
      const base = useImgs ? o.imgs[kk % o.imgs.length] : synthGray(seed, H, W);
      const x0 = patchifyC(base, H, W, p, C);
      const eps = gaussArr(1000 * seed + kk + 1, N * pd, 1);
      const it = { t: t, xt: Array.from(qSample(x0, eps, abar[t])), eps: Array.from(eps) };
      if (o.textCond) { const cap = o.caps[kk % o.imgs.length]; const drop = rnd() < (o.drop == null ? 0.15 : o.drop); it.tok = (!cap || drop) ? [] : encodeText(cap, 32); }
      if (o.schedule === 'cos') it.lr = o.lr * (0.02 + 0.98 * 0.5 * (1 + Math.cos(Math.PI * kk / o.steps)));
      return it;
    },
    // 游標（檢查點用）：k 是已產出的筆數，rs 是 LCG 狀態；restore 讓續訓從同一筆接著產生（與 python 的 TrainGen.k／rs 相同意義）
    state() { return { k: k, rs: rs }; },
    restore(s) { k = s.k | 0; rs = s.rs >>> 0; },
  };
}

return { betasLinear, betasCosine, alphaBars, qSample, predX0, epsMse, ddimStep, sinusoidal, synthGray, patchifyGray, unpatchifyGray, patchifyC, unpatchifyC, encodeText, condVec, cfgMix, gaussArr, ditDims, ditInit, ddimSchedule, trainItemGen };
});
