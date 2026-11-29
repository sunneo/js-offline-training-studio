(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaVisionCore = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// VLM 路由的共用純函式（B3）：合成影像、patch 切分、最小視覺編碼器的初始權重、編碼器的 AdamW（主機端）。
// 兩條後端（cudaweb、cpu-py）都用這裡產生的同一份影像與初始權重；cpu-py 端在 python/vlm_route_cpu.py 照同一式子重算影像與 patch（逐值對拍）。
// 誠實標示：編碼器只有 patch 線性嵌入＋位置＋線性投影（無注意力）；影像是合成的（由種子決定的確定性圖樣），不是真實照片。
//
// 影像：H×W×C（預設 8×8×3），像素 v(y,x,c) = ((7y + 13x + 29c + 31·seed) mod 255)/255 − 0.5，扁平成 y 列優先、再 x、再 c。
// patch：邊長 p（預設 4），P＝(H/p)·(W/p) 個 patch（列優先），每個 patch 攤平成 pd＝p·p·C 維（依 iy、ix、c 順序）。

const DEF = { H: 8, W: 8, C: 3, patch: 4, de: 12 };

function visionCfg(o) {
  const v = Object.assign({}, DEF, o || {});
  if (v.H % v.patch !== 0 || v.W % v.patch !== 0) throw new Error('vision：影像邊長必須是 patch 的整數倍');
  v.P = (v.H / v.patch) * (v.W / v.patch);
  v.pd = v.patch * v.patch * v.C;
  return v;
}

function synthImage(seed, H, W, C) {
  const out = new Float64Array(H * W * C);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < C; c++) {
    out[(y * W + x) * C + c] = ((7 * y + 13 * x + 29 * c + 31 * seed) % 255) / 255 - 0.5;
  }
  return out;
}

function patchify(img, H, W, C, p) {
  const gy = H / p, gx = W / p, pd = p * p * C;
  const out = new Float64Array(gy * gx * pd);
  let r = 0;
  for (let py = 0; py < gy; py++) for (let px = 0; px < gx; px++) {
    let k = r * pd;
    for (let iy = 0; iy < p; iy++) for (let ix = 0; ix < p; ix++) for (let c = 0; c < C; c++) {
      out[k++] = img[((py * p + iy) * W + (px * p + ix)) * C + c];
    }
    r++;
  }
  return out;
}

// 確定性的高斯亂數（mulberry32＋Box–Muller，與 llm_full_data.js 同式）
function rngOf(seed) {
  let a = seed >>> 0;
  return function () { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function encInit(seed, v) {
  const r = rngOf(seed == null ? 77 : seed);
  const gauss = () => { let u = 0; while (u === 0) u = r(); const w = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w); };
  const n = (k, s) => Array.from({ length: k }, () => s * gauss());
  return { Wp: n(v.pd * v.de, 0.2), pos: n(v.P * v.de, 0.1), Wproj: n(v.de * v.d, 0.3) };
}

// AdamW（decoupled wd；與 torch.optim.AdamW 相同：先 p ← p(1 − lr·wd)，再 Adam 步）。原地更新 p、m、v（Float64Array）。
function adamwStep(p, g, m, v, t, o) {
  const { lr, wd, b1, b2, eps } = Object.assign({ b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.01 }, o);
  const bc1 = 1 - Math.pow(b1, t), bc2 = 1 - Math.pow(b2, t);
  for (let i = 0; i < p.length; i++) {
    p[i] *= (1 - lr * wd);
    m[i] = b1 * m[i] + (1 - b1) * g[i];
    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
    p[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + eps);
  }
}

return { DEF, visionCfg, synthImage, patchify, encInit, adamwStep };
});
