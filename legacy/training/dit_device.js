// 【舊實作，非移植，不作為對外主張，預設不用】本檔是自設計的最小 DiT（RMSNorm、SwiGLU、時間向量加到每個 token），不是 diffusers 的移植。
// 對外說明與產品路徑請改用移植版（js-gpgpu ops/pixart_cpu.js、ops/pixart_load.js，來源：diffusers v0.35.2 PixArtTransformer2DModel，Apache-2.0）。
// 保留原因：現有測試與頁面仍引用本檔，待移植版接上整步訓練後再搬到 legacy/。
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

// 顯示卡常駐狀態：參數、Adam 的 m、v 各一組裝置緩衝區，跨步保留在顯示卡上，不在每步重新上傳。只有存檢查點、取樣、比對時才用 residentToHost 回讀。
const GPU_USAGE = { COPY_SRC: 0x4, COPY_DST: 0x8, STORAGE: 0x80 };
function residentCreate(device, nn, cfg, P, optState) {
  const st = { device: device, nn: nn, cfg: cfg, names: paramNames(cfg), p: {}, m: {}, v: {} };
  const mk = (arr) => {
    const f = Float32Array.from(arr);
    const buf = device.createBuffer({ size: Math.max(16, f.byteLength), usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC | GPU_USAGE.COPY_DST });
    device.queue.writeBuffer(buf, 0, f);
    return { buf: buf, n: f.length };
  };
  st.names.forEach((nm) => {
    const p = getParam(P, nm);
    st.p[nm] = mk(p);
    st.m[nm] = mk(optState && optState.m && optState.m[nm] ? optState.m[nm] : new Float32Array(p.length));
    st.v[nm] = mk(optState && optState.v && optState.v[nm] ? optState.v[nm] : new Float32Array(p.length));
  });
  return st;
}
// 回讀（唯一的顯示卡→主機同步點）：把常駐的 p、m、v 寫回主機的 P 與 optState（同一次提交）
async function residentToHost(st, P, optState) {
  const B = st.nn.createBatch(st.device);
  const specs = [];
  st.names.forEach((nm) => { specs.push([st.p[nm], st.p[nm].n], [st.m[nm], st.m[nm].n], [st.v[nm], st.v[nm].n]); });
  const got = await B.read(specs);
  optState.m = optState.m || {}; optState.v = optState.v || {};
  st.names.forEach((nm, i) => { setParam(P, nm, got[3 * i]); optState.m[nm] = got[3 * i + 1]; optState.v[nm] = got[3 * i + 2]; });
  return { P: P, optState: optState };
}

// 一步（整步在同一個批次：前向、損失、反向、Adam，最後一次回讀）。
// o.state（residentCreate 產生）：參數與 Adam 狀態留在顯示卡，本步原地更新，不回讀；只有 o.wantGrads 或 noUpdate 時才回讀梯度。
// 沒有 o.state（舊呼叫方式，例如對拍與取樣）：本步臨時建立常駐狀態、更新後回讀寫回 P 與 o.optState（與舊版同樣的結果，但狀態每步來回）。
// opt＝'sgd' 時仍在主機端更新（只有 Adam 有常駐版本）。
async function ditStepDevice(o) {
  const { nn, device, cfg, P, xt, eps, t, lr, extend } = o;
  const st = o.state || null;
  if (o.opt === 'sgd' && st) throw new Error('常駐狀態只支援 Adam');
  const N = (cfg.H / cfg.patch) * (cfg.W / cfg.patch), pd = cfg.patch * cfg.patch * (cfg.C || 1), d = cfg.d, Fd = cfg.F, H = cfg.heads, hd = d / H;
  const B = nn.createBatch(device);
  const X = extend(B, 1);
  const up = (a) => B.upload(Float32Array.from(a));
  const pr = (nm) => (st ? { buf: st.p[nm].buf, n: st.p[nm].n } : up(getParam(P, nm)));
  const hWpe = pr('Wpe'), hPos = pr('pos'), hWt = pr('Wt'), hGf = pr('gf'), hWout = pr('Wout');
  const hXt = up(xt), hEps = up(eps), hS = up(sinus(t, d));
  const hOnesD = up(new Array(d).fill(1)), hOnesN = up(new Array(N).fill(1));
  // 時間向量：C＝s·Wt（1×d），再廣播到 N×d：Cb＝1ᵀ·C（N×1 · 1×d）
  let C = B.matmul(hS, hWt, 1, d, d);
  // 文字條件：詞元權重列 w（每個位元組一格，值＝出現次數／詞元數；空條件全零）。條件向量＝w·Emb；嵌入表的梯度＝w 的行 · dCv。都在裝置上做，沒有主機端散回。
  const tok = o.tok || [], hasCond = !!cfg.textCond;
  let hWrow = null, hWc = null, hCv = null;
  if (hasCond) {
    const wrow = new Float32Array(256);
    for (const tk of tok) wrow[tk] += 1 / tok.length;
    hWrow = up(wrow);
    hCv = B.matmul(hWrow, pr('Emb'), 1, 256, d);
    hWc = pr('Wc');
    C = B.axpy(C, B.matmul(hCv, hWc, 1, d, d), 1);
  }
  const Cb = B.matmul(hOnesN, C, N, 1, d);
  let h = B.axpy(B.matmul(hXt, hWpe, N, pd, d), hPos, 1);
  h = B.axpy(h, Cb, 1);
  const h0 = h;
  const blocks = [];
  for (let l = 0; l < cfg.L; l++) {
    const b = {}; const bp = (k) => pr('b' + l + '.' + k);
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
  if (hasCond) {
    grads.Wc = B.matmul(hCv, dC, d, 1, d, { transA: true });            // Wc 的梯度
    const dCv = B.matmul(dC, hWc, 1, d, d, { transB: true });            // 條件向量的梯度（1×d）
    grads.Emb = B.matmul(hWrow, dCv, 256, 1, d);                         // 嵌入表的梯度：第 v 列＝(出現次數／詞元數)·dCv
  }
  const names = paramNames(cfg);
  // 空條件（沒有詞元）時，嵌入表與條件投影沒有進入計算圖：參照實作（python/diffusion_cpu.py 的 adam_step）對梯度為 None 的參數直接跳過，
  // 不做動量衰減；這裡同樣跳過，否則 Adam 的 m、v 會在空條件那步被衰減，之後的步數就對不上。
  const skipNoGrad = (nm) => hasCond && tok.length === 0 && (nm === 'Emb' || nm === 'Wc');
  const adamDev = o.opt === 'adam' && !o.noUpdate;
  const sgdHost = o.opt !== 'adam' && !o.noUpdate;
  const wantGrads = !!(o.noUpdate || sgdHost || o.wantGrads);
  let tmp = null;
  if (adamDev) {
    const S = st || (tmp = residentCreate(device, nn, cfg, P, o.optState || (o.optState = { m: {}, v: {} })));
    const kk = o.k || 1;
    names.forEach((nm) => {
      if (skipNoGrad(nm)) return;
      const p = S.p[nm], m = S.m[nm], v = S.v[nm];
      // AdamW 核心（nn.WGSL_ADAMW，權重衰減為 0）：參數、m、v 原地更新
      const ub = new ArrayBuffer(32);
      new Uint32Array(ub, 0, 1)[0] = p.n;
      new Float32Array(ub, 4, 7).set([lr, 0.9, 0.999, 1e-8, 0, 1 - Math.pow(0.9, kk), 1 - Math.pow(0.999, kk)]);
      B.dispatchRaw(nn.WGSL_ADAMW, [p.buf, grads[nm].buf, m.buf, v.buf], ub, Math.ceil(p.n / 64));
    });
  }
  // 讀回：損失（平方誤差總和／(N·pd)）、ε̂；需要時再加梯度（對拍、SGD）
  const readSpec = [[sq, N * pd], [pred, N * pd]];
  if (wantGrads) names.forEach((nm) => readSpec.push([grads[nm], getLen(P, nm)]));
  const got = await B.read(readSpec);
  let s = 0; for (let i = 0; i < N * pd; i++) s += got[0][i];
  const loss = s / (N * pd);
  const out = { loss: loss, pred: got[1], grads: {} };
  if (wantGrads) names.forEach((nm, k) => { out.grads[nm] = got[2 + k]; });
  if (sgdHost) {
    names.forEach((nm) => {
      if (skipNoGrad(nm)) return;
      const p = getParam(P, nm), g = out.grads[nm];
      for (let i = 0; i < p.length; i++) p[i] -= lr * g[i];
      setParam(P, nm, p);
    });
  }
  if (tmp) await residentToHost(tmp, P, o.optState);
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

return { ditStepDevice, residentCreate, residentToHost, ditSampleDevice, hostParams, paramNames, sinus, fingerprintOf, pyDump, packCkpt, loadCkpt };
});
