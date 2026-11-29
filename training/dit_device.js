(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaDitDevice = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// P7 最小 DiT 的裝置端一步（前向＋反向＋SGD），批次 API。結構與 python/diffusion_cpu.py 相同：
//   h0 = xt·Wpe + pos + 1·(s·Wt)（時間向量 s 為正弦嵌入；直接加到每個 token）
//   每個區塊：h ← h + Attn(RMSNorm(h))·Wo（非因果）；h ← h + (silu(n·Wg) ⊙ (n·Wu))·Wd（n＝RMSNorm(h)）
//   輸出：nf＝RMSNorm(h)·gf；ε̂＝nf·Wout；損失＝mean((ε̂−ε)²)。
// 反向手推（每個運算都對應 full_param_step_device 已驗證的核心）：attnBwd、rmsnormBwd、mlpBwd、矩陣乘法的轉置旗標。
// 增益梯度＝列加總(dy ∘ x̂)，x̂＝RMSNorm(x, 1)。SGD 在主機端做（最小版）。
const EPS = 1e-6;

function sinus(t, d) {
  const half = d / 2, out = new Float32Array(d);
  for (let i = 0; i < half; i++) { const w = t * Math.pow(10000, -i / half); out[i] = Math.sin(w); out[half + i] = Math.cos(w); }
  return out;
}

// 參數名稱（與 python 端的 leaves() 相同）
function paramNames(cfg) {
  const names = ['Wpe', 'pos', 'Wt', 'gf', 'Wout'];
  if (cfg.textCond) names.push('Emb', 'Wc');   // 文字條件：位元組嵌入表與條件投影
  for (let l = 0; l < cfg.L; l++) ['g1', 'Wq', 'Wk', 'Wv', 'Wo', 'g2', 'Wg', 'Wu', 'Wd'].forEach((k) => names.push('b' + l + '.' + k));
  return names;
}

// 主機端參數：{Wpe, pos, Wt, gf, Wout, b0: {...}, ...}（扁平 Float32Array）
function hostParams(init, cfg) {
  const P = { Wpe: Float32Array.from(init.Wpe), pos: Float32Array.from(init.pos), Wt: Float32Array.from(init.Wt), gf: Float32Array.from(init.gf), Wout: Float32Array.from(init.Wout) };
  if (cfg.textCond) { P.Emb = Float32Array.from(init.Emb); P.Wc = Float32Array.from(init.Wc); }
  for (let l = 0; l < cfg.L; l++) { const b = init.blocks[l]; P['b' + l] = {}; ['g1', 'Wq', 'Wk', 'Wv', 'Wo', 'g2', 'Wg', 'Wu', 'Wd'].forEach((k) => { P['b' + l][k] = Float32Array.from(b[k]); }); }
  return P;
}
function getParam(P, name) { const m = /^b(\d+)\.(.+)$/.exec(name); return m ? P['b' + m[1]][m[2]] : P[name]; }
function setParam(P, name, v) { const m = /^b(\d+)\.(.+)$/.exec(name); if (m) P['b' + m[1]][m[2]] = v; else P[name] = v; }

// 一步：回傳 { loss, grads（名稱→Float32Array）, pred（ε̂，N×pd）}，並以 lr 做 SGD 更新主機端參數 P。
async function ditStepDevice(o) {
  const { nn, device, cfg, P, xt, eps, t, lr, extend } = o;
  const N = (cfg.H / cfg.patch) * (cfg.W / cfg.patch), pd = cfg.patch * cfg.patch * (cfg.C || 1), d = cfg.d, Fd = cfg.F, H = cfg.heads, hd = d / H;
  const B = nn.createBatch(device);
  const X = extend(B, 1);
  const up = (a) => B.upload(Float32Array.from(a));
  const hWpe = up(P.Wpe), hPos = up(P.pos), hWt = up(P.Wt), hGf = up(P.gf), hWout = up(P.Wout);
  const hXt = up(xt), hEps = up(eps), hS = up(sinus(t, d));
  const hOnesD = up(new Array(d).fill(1)), hOnesN = up(new Array(N).fill(1));
  const onesN1 = hOnesN;   // 1×N 的全 1 列（與 N×1 同一段記憶體，矩陣乘法用的形狀由呼叫端決定）
  // 時間向量：C＝s·Wt（1×d），再廣播到 N×d：Cb＝1ᵀ·C（N×1 · 1×d）
  let C = B.matmul(hS, hWt, 1, d, d);
  // 文字條件：c＝詞元嵌入的平均（主機端算，空條件＝零向量），再乘 Wc 加到時間向量上
  const tok = o.tok || [], hasCond = !!cfg.textCond;
  let hCv = null, hWc = null;
  if (hasCond) {
    const cv = new Float32Array(d); if (tok.length) { for (const tk of tok) for (let j = 0; j < d; j++) cv[j] += P.Emb[tk * d + j]; for (let j = 0; j < d; j++) cv[j] /= tok.length; }
    hCv = up(cv); hWc = up(P.Wc);
    C = B.axpy(C, B.matmul(hCv, hWc, 1, d, d), 1);
  }
  const Cb = B.matmul(hOnesN, C, N, 1, d);
  let h = B.axpy(B.matmul(hXt, hWpe, N, pd, d), hPos, 1);
  h = B.axpy(h, Cb, 1);
  const h0 = h;
  const blocks = [];
  for (let l = 0; l < cfg.L; l++) {
    const b = {}; const bp = (k) => up(P['b' + l][k]);
    const g1 = bp('g1'), Wq = bp('Wq'), Wk = bp('Wk'), Wv = bp('Wv'), Wo = bp('Wo'), g2 = bp('g2'), Wg = bp('Wg'), Wu = bp('Wu'), Wd = bp('Wd');
    b.hIn = h; b.g1 = g1; b.Wq = Wq; b.Wk = Wk; b.Wv = Wv; b.Wo = Wo; b.g2 = g2; b.Wg = Wg; b.Wu = Wu; b.Wd = Wd;
    b.n1 = B.rmsnorm(h, g1, N, d, EPS);
    b.q = B.matmul(b.n1, Wq, N, d, d); b.k = B.matmul(b.n1, Wk, N, d, d); b.v = B.matmul(b.n1, Wv, N, d, d);
    const at = X.attnFwd(b.q, b.k, b.v, N, H, hd, false); b.ao = at.ao; b.pm = at.pm;
    b.h1 = B.axpy(h, B.matmul(b.ao, Wo, N, d, d), 1);
    b.n2 = B.rmsnorm(b.h1, g2, N, d, EPS);
    b.g = B.matmul(b.n2, Wg, N, d, Fd); b.u = B.matmul(b.n2, Wu, N, d, Fd);
    b.a = B.mul(B.silu(b.g), b.u);
    b.h2 = B.axpy(b.h1, B.matmul(b.a, Wd, N, Fd, d), 1);
    blocks.push(b); h = b.h2;
  }
  const hL = h;
  const nf = B.rmsnorm(hL, hGf, N, d, EPS);
  const pred = B.matmul(nf, hWout, N, d, pd);
  const diff = B.axpy(pred, hEps, -1);                 // ε̂ − ε
  const sq = B.mul(diff, diff);
  const dOut = B.scal(diff, 2 / (N * pd));             // ∂L/∂ε̂
  // 反向：輸出投影與最終 RMSNorm
  const gWout = B.matmul(nf, dOut, d, N, pd, { transA: true });
  const dnf = B.matmul(dOut, hWout, N, pd, d, { transB: true });
  const gainGrad = (dy, x) => B.matmul(hOnesN, B.mul(dy, B.rmsnorm(x, hOnesD, N, d, EPS)), 1, N, d);
  const gGf = gainGrad(dnf, hL);
  let dh = X.rmsnormBwd(dnf, hL, hGf, N, d, EPS);
  const grads = { gf: gGf, Wout: gWout };
  for (let l = blocks.length - 1; l >= 0; l--) {
    const b = blocks[l], p = 'b' + l + '.';
    // MLP 殘差：h2 ＝ h1 ＋ a·Wd
    const dy = dh;
    grads[p + 'Wd'] = B.matmul(b.a, dy, Fd, N, d, { transA: true });
    const da = B.matmul(dy, b.Wd, N, d, Fd, { transB: true });
    const mg = X.mlpBwd(da, b.g, b.u, N * Fd);
    grads[p + 'Wg'] = B.matmul(b.n2, mg.dg, d, N, Fd, { transA: true });
    grads[p + 'Wu'] = B.matmul(b.n2, mg.du, d, N, Fd, { transA: true });
    const dn2 = B.axpy(B.matmul(mg.dg, b.Wg, N, Fd, d, { transB: true }), B.matmul(mg.du, b.Wu, N, Fd, d, { transB: true }), 1);
    grads[p + 'g2'] = gainGrad(dn2, b.h1);
    const dh1 = B.axpy(dh, X.rmsnormBwd(dn2, b.h1, b.g2, N, d, EPS), 1);
    // 注意力殘差：h1 ＝ h ＋ ao·Wo
    grads[p + 'Wo'] = B.matmul(b.ao, dh1, d, N, d, { transA: true });
    const dao = B.matmul(dh1, b.Wo, N, d, d, { transB: true });
    const ag = X.attnBwd(dao, b.q, b.k, b.v, b.ao, b.pm, N, H, hd, false);
    grads[p + 'Wq'] = B.matmul(b.n1, ag.dq, d, N, d, { transA: true });
    grads[p + 'Wk'] = B.matmul(b.n1, ag.dk, d, N, d, { transA: true });
    grads[p + 'Wv'] = B.matmul(b.n1, ag.dv, d, N, d, { transA: true });
    const dn1 = B.axpy(B.axpy(B.matmul(ag.dq, b.Wq, N, d, d, { transB: true }), B.matmul(ag.dk, b.Wk, N, d, d, { transB: true }), 1), B.matmul(ag.dv, b.Wv, N, d, d, { transB: true }), 1);
    grads[p + 'g1'] = gainGrad(dn1, b.hIn);
    dh = B.axpy(dh1, X.rmsnormBwd(dn1, b.hIn, b.g1, N, d, EPS), 1);
  }
  // 輸入端：h0 ＝ xt·Wpe ＋ pos ＋ Cb
  grads.Wpe = B.matmul(hXt, dh, pd, N, d, { transA: true });
  grads.pos = dh;
  const dC = B.matmul(hOnesN, dh, 1, N, d);            // 1×d：列加總
  grads.Wt = B.matmul(hS, dC, d, 1, d, { transA: true });   // sᵀ·dC（d×d）
  let dCv = null;
  if (hasCond) { grads.Wc = B.matmul(hCv, dC, d, 1, d, { transA: true }); dCv = B.matmul(dC, hWc, 1, d, d, { transB: true }); }   // Wc 的梯度、條件向量的梯度（1×d）
  // 讀回：損失（平方誤差總和／(N·pd)）、ε̂、各梯度
  const names = paramNames(cfg), devNames = names.filter((nm) => nm !== 'Emb');   // 嵌入表的梯度在主機端由 dCv 散回各詞元
  const readSpec = [[sq, N * pd], [pred, N * pd]].concat(devNames.map((nm) => [grads[nm], getLen(P, nm)]));
  if (hasCond) readSpec.push([dCv, d]);
  const got = await B.read(readSpec);
  let s = 0; for (let i = 0; i < N * pd; i++) s += got[0][i];
  const loss = s / (N * pd);
  const out = { loss: loss, pred: got[1], grads: {} };
  devNames.forEach((nm, k) => { out.grads[nm] = got[2 + k]; });
  if (hasCond) { const gE = new Float32Array(256 * d); if (tok.length) { const dcv = got[2 + devNames.length]; for (const tk of tok) for (let j = 0; j < d; j++) gE[tk * d + j] += dcv[j] / tok.length; } out.grads.Emb = gE; }
  // SGD（主機端）
  if (!o.noUpdate) {
    // 優化器：SGD（預設）或 Adam（β1 0.9、β2 0.999、ε 1e-8，沒有權重衰減；狀態由呼叫端用 o.optState 帶著走，o.k 是第幾步，從 1 起）
    const st = o.opt === 'adam' ? (o.optState || (o.optState = { m: {}, v: {} })) : null, kk = o.k || 1;
    names.forEach((nm) => {
      const p = getParam(P, nm), g = out.grads[nm];
      if (!st) { for (let i = 0; i < p.length; i++) p[i] -= lr * g[i]; }
      else {
        const m = st.m[nm] || (st.m[nm] = new Float32Array(p.length)), v = st.v[nm] || (st.v[nm] = new Float32Array(p.length));
        const c1 = 1 - Math.pow(0.9, kk), c2 = 1 - Math.pow(0.999, kk);
        for (let i = 0; i < p.length; i++) { m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i]; p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); }
      }
      setParam(P, nm, p);
    });
  }
  return out;
}
function getLen(P, nm) { return getParam(P, nm).length; }

// DDIM 取樣（η＝0）：用目前的主機端權重 P，從標準常態雜訊開始，steps 步，每個提示產生 n 張（種子 seed、seed+1…，各提示用同一組雜訊，差別只來自文字）。
// prompts：詞元列的陣列（每個提示一串位元組）；沒給就是一組無條件。guidance＝無分類器引導係數 w：ε̂＝ε_空＋w·(ε_條件−ε_空)；w＝1 就是純條件。
// 只做前向（沿用 ditStepDevice 的前向，noUpdate 不改權重；損失與梯度被丟棄）。回傳 { groups:[{tokens, images}], images（第一組）, finite }。
async function ditSampleDevice(o) {
  const DCo = (typeof module === 'object' && module.exports) ? require('../core/diffusion_core.js') : (typeof self !== 'undefined' ? self : globalThis).FaDiffusionCore;
  const { nn, device, cfg, P, extend } = o;
  const T = o.T || cfg.T || 100, steps = o.steps || 10, n = o.n || 1, seed = o.seed == null ? 3 : o.seed, w = o.guidance == null ? 1 : o.guidance;
  const abar = DCo.alphaBars(DCo.betasLinear(T, 1e-4, 0.02));
  const N = (cfg.H / cfg.patch) * (cfg.W / cfg.patch), pd = cfg.patch * cfg.patch * (cfg.C || 1), C = cfg.C || 1;
  const ts = DCo.ddimSchedule(T, steps), zeros = new Float32Array(N * pd), prompts = o.prompts && o.prompts.length ? o.prompts : [null], groups = []; let finite = true;
  const fwd = async (x, t, tok) => (await ditStepDevice({ nn, device, cfg, P, xt: Float32Array.from(x), eps: zeros, t, lr: 0, extend, noUpdate: true, tok: tok || [] })).pred;
  for (const tok of prompts) {
    const images = [];
    for (let i = 0; i < n; i++) {
      let x = DCo.gaussArr(seed + i, N * pd, 1);
      for (let j = 0; j < ts.length; j++) {
        const t = ts[j], prev = j + 1 < ts.length ? ts[j + 1] : null;
        let eh;
        if (cfg.textCond && tok && tok.length) { const ec = await fwd(x, t, tok); eh = w === 1 ? ec : DCo.cfgMix(await fwd(x, t, null), ec, w); } else eh = await fwd(x, t, null);
        x = DCo.ddimStep(x, eh, abar[t], prev === null ? 1 : abar[prev]);
      }
      for (let k = 0; k < x.length; k++) if (!Number.isFinite(x[k])) finite = false;
      images.push(Array.from(DCo.unpatchifyC(x, cfg.H, cfg.W, cfg.patch, C)));
    }
    groups.push({ tokens: tok || null, images });
  }
  return { groups, images: groups[0].images, finite };
}

return { ditStepDevice, ditSampleDevice, hostParams, paramNames, sinus };
});
