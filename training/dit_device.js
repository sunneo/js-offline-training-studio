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
  // 讀回與優化器。Adam：AdamW 核心（nn.WGSL_ADAMW，與 js-gpgpu 的 adamw 同式，權重衰減為 0）在同一個批次內於顯示卡上更新參數，
  // 參數、動量、二階動量都以主機陣列上傳、更新後與損失、ε̂、梯度一起在同一次回讀取回。嵌入表的梯度要在主機端由 dCv 散回各詞元，所以留在主機端更新。
  const names = paramNames(cfg), devNames = names.filter((nm) => nm !== 'Emb');   // 嵌入表的梯度在主機端由 dCv 散回各詞元
  // 空條件（沒有詞元）時，嵌入表與條件投影沒有進入計算圖：參照實作（python/diffusion_cpu.py 的 adam_step）對梯度為 None 的參數直接跳過，
  // 不做動量衰減；這裡同樣跳過，否則 Adam 的 m、v 會在空條件那步被衰減，之後的步數就對不上。
  const skipNoGrad = (nm) => hasCond && tok.length === 0 && (nm === 'Emb' || nm === 'Wc');
  const adamOn = o.opt === 'adam' && !o.noUpdate;
  const kk = o.k || 1, adamSt = adamOn ? (o.optState || (o.optState = { m: {}, v: {} })) : null;
  const updNames = adamOn ? devNames.filter((nm) => !skipNoGrad(nm)) : [];
  const upd = updNames.map((nm) => {
    const p = getParam(P, nm), n = p.length;
    const m = adamSt.m[nm] || new Float32Array(n), v = adamSt.v[nm] || new Float32Array(n);
    const hp = up(p), hm = up(m), hv = up(v);
    const uni = new ArrayBuffer(32);
    new Uint32Array(uni, 0, 1)[0] = n;
    new Float32Array(uni, 4, 7).set([lr, 0.9, 0.999, 1e-8, 0, 1 - Math.pow(0.9, kk), 1 - Math.pow(0.999, kk)]);   // lr、b1、b2、eps、wd、c1、c2
    B.dispatchRaw(nn.WGSL_ADAMW, [hp.buf, grads[nm].buf, hm.buf, hv.buf], uni, Math.ceil(n / 64));
    return { nm: nm, n: n, hp: hp, hm: hm, hv: hv };
  });
  const readSpec = [[sq, N * pd], [pred, N * pd]].concat(devNames.map((nm) => [grads[nm], getLen(P, nm)]));
  if (hasCond) readSpec.push([dCv, d]);
  const base = readSpec.length;
  upd.forEach((u) => { readSpec.push([u.hp, u.n], [u.hm, u.n], [u.hv, u.n]); });
  const got = await B.read(readSpec);
  let s = 0; for (let i = 0; i < N * pd; i++) s += got[0][i];
  const loss = s / (N * pd);
  const out = { loss: loss, pred: got[1], grads: {} };
  devNames.forEach((nm, k) => { out.grads[nm] = got[2 + k]; });
  if (hasCond) { const gE = new Float32Array(256 * d); if (tok.length) { const dcv = got[2 + devNames.length]; for (const tk of tok) for (let j = 0; j < d; j++) gE[tk * d + j] += dcv[j] / tok.length; } out.grads.Emb = gE; }
  upd.forEach((u, i) => { const j = base + 3 * i; setParam(P, u.nm, got[j]); adamSt.m[u.nm] = got[j + 1]; adamSt.v[u.nm] = got[j + 2]; });
  // 其餘參數在主機端更新：嵌入表（Adam 或 SGD）；SGD 的全部參數也在這裡（最小版）
  if (!o.noUpdate) {
    names.forEach((nm) => {
      if (skipNoGrad(nm) || updNames.includes(nm)) return;
      const p = getParam(P, nm), g = out.grads[nm];
      if (!adamSt) { for (let i = 0; i < p.length; i++) p[i] -= lr * g[i]; }
      else {
        const m = adamSt.m[nm] || (adamSt.m[nm] = new Float32Array(p.length)), v = adamSt.v[nm] || (adamSt.v[nm] = new Float32Array(p.length));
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

// ---- 檢查點（與 python/diffusion_ckpt.py 同格式：ckpt.json＋params.f32／opt_m.f32／opt_v.f32，fa-f32 容器，sha256）----
// 格式、校驗、張量容器都用 core/checkpoint_core.js；指紋（設定雜湊）與 python 的 fingerprint() 逐位相同，兩個後端才能互讀。
const CK = (typeof module === 'object' && module.exports) ? require('../core/checkpoint_core.js') : (typeof self !== 'undefined' ? self : globalThis).FaCheckpointCore;

// 與 python json.dumps(obj, sort_keys=True, ensure_ascii=False) 同樣的輸出（逗號後空一格、冒號後空一格、鍵排序）
function pyDump(v) {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'number') return String(v);
  if (typeof v === 'string') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(pyDump).join(', ') + ']';
  return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ': ' + pyDump(v[k])).join(', ') + '}';
}
const sha256Str = (s) => CK.sha256(new TextEncoder().encode(s));

// 設定指紋：欄位與預設值同 python/diffusion_cpu.py 的 diffusion_ckpt.fingerprint（不含總步數；cos 排程時含）
function fingerprintOf(job, cfg) {
  const src = job.src || {}, f = {};
  Object.keys(cfg).forEach((k) => { f['cfg.' + k] = cfg[k]; });
  f.T = job.T === undefined ? 100 : parseInt(job.T, 10);
  f.sched = job.sched === undefined ? null : job.sched;
  f.pred = cfg.pred === undefined ? null : cfg.pred;
  f.lr = job.lr === undefined ? null : job.lr;
  f.opt = job.opt === undefined ? 'sgd' : job.opt;
  f.batch = job.batch === undefined ? 1 : parseInt(job.batch, 10);
  f.dtype = job.dtype === undefined ? null : job.dtype;
  f.src = {};
  ['H', 'W', 'C', 'patch', 'T', 'textCond', 'drop', 'schedule'].forEach((k) => { f.src[k] = src[k] === undefined ? null : src[k]; });
  if (src.schedule === 'cos' || job.sched === 'cos') f.total_steps = parseInt(src.steps || 0, 10);
  return { fields: f, hash: sha256Str(pyDump(f)) };
}

// 打包：o = { P（主機端參數）, optState（{m,v}，可沒有）, optKind, lr, cfg, job, step, cursor（{k, rs, lines, prefix_bytes, prefix_sha}）, lossTail }
function packCkpt(o) {
  const names = paramNames(o.cfg).slice().sort();
  const zeros = (nm) => new Float32Array(getParam(o.P, nm).length);
  const pick = (store, nm) => (store && store[nm]) ? store[nm] : zeros(nm);
  const tens = (fn) => names.map((nm) => ({ name: nm, data: fn(nm) }));
  const files = {
    'params.f32': CK.encodeTensors(tens((nm) => getParam(o.P, nm))),
    'opt_m.f32': CK.encodeTensors(tens((nm) => pick(o.optState && o.optState.m, nm))),
    'opt_v.f32': CK.encodeTensors(tens((nm) => pick(o.optState && o.optState.v, nm))),
  };
  const sha = {};
  Object.keys(files).forEach((fn) => { sha[fn] = CK.sha256(files[fn]); });
  const fp = fingerprintOf(o.job, o.cfg);
  const lines = Math.max(1, o.cursor.lines | 0);
  const ckpt = {
    format: 'fa-ckpt', version: 1, kind: 'diffusion', step: o.step, epoch: Math.floor((o.cursor.k | 0) / lines), dtype: 'float32',
    cursor: o.cursor, rng: { algo: 'lcg', rs: o.cursor.rs >>> 0 },
    optimizer: { kind: o.optKind || 'sgd', lr: o.lr, step: o.step }, data_sha256: o.cursor.prefix_sha,
    compat: fp.fields, produced_by: { backend: 'cudaweb-device', script: 'training/dit_device.js' },
    loss_tail: (o.lossTail || []).slice(-50), eval_check: null, missing_files: [],
    fingerprint: fp.hash, names: names, sha256: sha,
  };
  return { ckpt: ckpt, files: files };
}

// 讀出：格式、sha256、設定指紋任一不符就拒絕（訊息列出不同的欄位）。回傳 { P, optState, step, cursor, lossTail }。
// 舊版（只有 fingerprint_fields、沒有 compat）補成現在的欄位；與 python/diffusion_ckpt.py 的 migrate_legacy 規則相同
function migrateLegacy(ck) {
  if (ck.compat !== undefined) return ck;
  const cur = ck.cursor || {}, compat = ck.fingerprint_fields || {};
  ck.compat = compat;
  if (ck.data_sha256 === undefined) ck.data_sha256 = cur.prefix_sha === undefined ? null : cur.prefix_sha;
  if (ck.optimizer === undefined) ck.optimizer = { kind: compat.opt === undefined ? 'sgd' : compat.opt, lr: compat.lr === undefined ? null : compat.lr, step: ck.step };
  if (ck.produced_by === undefined) ck.produced_by = { backend: 'legacy' };
  if (ck.loss_tail === undefined) ck.loss_tail = [];
  if (ck.eval_check === undefined) ck.eval_check = null;
  if (ck.missing_files === undefined) ck.missing_files = [];
  return ck;
}

function loadCkpt(bundle, o) {
  const ck = migrateLegacy(bundle.ckpt);
  const v = CK.validateCkptJson(ck);
  if (!v.ok) throw new Error('檢查點格式不合：' + v.errors.join('；'));
  const sums = CK.verifyChecksums(bundle);
  if (!sums.ok) throw new Error('檢查點拒絕載入：' + sums.bad.join('、'));
  const fp = fingerprintOf(o.job, o.cfg);
  if (ck.fingerprint !== fp.hash) {
    const old = ck.compat || ck.fingerprint_fields || {};
    const diff = Object.keys(Object.assign({}, old, fp.fields)).filter((k) => pyDump(old[k]) !== pyDump(fp.fields[k])).sort();
    throw new Error('設定雜湊不符，拒絕續訓（不同的欄位：' + diff.join('、') + '）');
  }
  const P = {}, optState = { m: {}, v: {} };
  const pm = CK.decodeTensors(bundle.files['params.f32']), mm = CK.decodeTensors(bundle.files['opt_m.f32']), vv = CK.decodeTensors(bundle.files['opt_v.f32']);
  const byName = (arr) => { const out = {}; arr.forEach((t) => { out[t.name] = t.data; }); return out; };
  const pb = byName(pm), mb = byName(mm), vb = byName(vv);
  ck.names.forEach((nm) => {
    const m = /^b(\d+)\.(.+)$/.exec(nm);
    if (m) { P['b' + m[1]] = P['b' + m[1]] || {}; P['b' + m[1]][m[2]] = Float32Array.from(pb[nm]); }
    else P[nm] = Float32Array.from(pb[nm]);
    optState.m[nm] = Float32Array.from(mb[nm]); optState.v[nm] = Float32Array.from(vb[nm]);
  });
  return { P: P, optState: optState, step: ck.step, cursor: ck.cursor, lossTail: ck.loss_tail || [] };
}

return { ditStepDevice, ditSampleDevice, hostParams, paramNames, sinus, fingerprintOf, pyDump, packCkpt, loadCkpt };
});
