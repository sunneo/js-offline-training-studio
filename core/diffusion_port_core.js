(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('js-gpgpu/ops/pixart_cpu.js'), require('js-gpgpu/ops/pixart_grad.js'), require('js-gpgpu/ops/pixart_load.js'), require('js-gpgpu/ops/pixart_train.js'), require('js-gpgpu/ops/pixart_init.js'), require('./checkpoint_core.js'), (function () { try { return require('js-gpgpu/ops/pixart_gpu_fast.js'); } catch (e) { return null; } })());
  else root.FaDiffusionPortCore = factory(root.FaPixartCpu, root.FaPixartGrad, root.FaPixartLoad, root.FaPixartTrain, root.FaPixartInit, root.FaCheckpointCore, root.FaPixartGpuFast || null);
})(typeof self !== 'undefined' ? self : this, function (PX, GR, LD, TR, INIT, CK, PG) {
'use strict';
// 擴散模型（圖片生成）的產品路徑：移植自 diffusers v0.35.2（Apache-2.0）的 PixArtTransformer2DModel、DDPMScheduler、DDIMScheduler、EMAModel、AdamW 訓練迴圈。
// 模型本體與排程都在 js-gpgpu 的 ops/pixart_*.js（逐位對拍 diffusers，見 js-gpgpu CHANGELOG）；本檔只做「產品接線」：
//   設定 → 模型、訓練迴圈（照 diffusers 官方訓練範例的結構：取批次、加噪、預測目標、MSE、AdamW、梯度裁剪、EMA）、DDIM 取樣（含無分類器引導）、
//   檢查點 v2（diffusers state_dict 鍵名）。
// 與 diffusers 的偏離（逐項列出，同步寫在 js-gpgpu CHANGELOG 的偏離清單）：
//   1. 文字詞元用位元組（UTF-8，最多 24 個）加一張 256×D 的嵌入表，取代 T5／CLIP 文字編碼器；之後可換文字編碼器（只需換 text_emb 與 caption_channels）。
//   2. 空 caption 用可學習的 null 嵌入（text_null_emb，長度 1 的序列）；PixArt 原作用文字編碼器對空字串的輸出。
//   3. 初始化：結構與分布與 diffusers 一致（js-gpgpu ops/pixart_init.js），但亂數不是 torch 的，所以不位元相同。
//   4. 這裡的 T 預設 100（資料少、步數少），DDPMScheduler 的 beta_schedule＝linear、beta_start 1e-4、beta_end 0.02，其餘照 diffusers。
//   5. 批次內每個樣本各自前向（文字長度可不同，不需要 encoder_attention_mask）；損失為整批元素平均（等同 F.mse_loss）。
//   6. 預設引擎是 CPU（Float64，JS）；WebGPU 版（f32，js-gpgpu pixart_gpu_fast）是預設關的實驗選項，失敗永久退回 CPU。
const MAXTOK = 24, VOCAB = 256;
const SOURCE = 'diffusers v0.35.2 PixArtTransformer2DModel';

// ---- 設定與模型 ----
function metaOf(cfg) {
  const D = cfg.d, C = cfg.C || 1;
  if (!(D > 0) || D % cfg.heads) throw new Error('d 必須能被 heads 整除');
  return { D: D, heads: cfg.heads, hd: D / cfg.heads, L: cfg.L, C: C, P: cfg.patch, N: (cfg.H / cfg.patch) * (cfg.W / cfg.patch), vocab: VOCAB };
}
function initModel(cfg, seed) {
  const m = metaOf(cfg);
  if (cfg.H !== cfg.W) throw new Error('PixArt 移植版目前只支援方形影像（H＝W）');
  const r = INIT.initPixart(m, cfg.H, seed);
  return { W: LD.loadPixart(r.sd, Object.assign({}, m, { pos: r.pos })), meta: m, pos: r.pos };
}
function stateDict(W) { return LD.unloadPixart(W); }                  // { diffusers 鍵名: { shape, data } }
function loadStateDict(sd, cfg, pos) {
  const m = metaOf(cfg);
  return LD.loadPixart(sd, Object.assign({}, m, { pos: pos || INIT.pixartPos(m.D, cfg.H, m.P) }));
}

// ---- 影像與詞元 ----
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
function encodeText(text, maxLen) {
  const s = String(text == null ? '' : text); let b;
  if (typeof TextEncoder !== 'undefined') b = Array.from(new TextEncoder().encode(s)); else b = Array.from(Buffer.from(s, 'utf8'));
  return b.slice(0, maxLen == null ? MAXTOK : maxLen);
}
// 合成灰階圖樣（沒有圖片資料時的內建範例；由種子決定）：v(y,x)＝((7y + 13x + 31·seed) mod 255)/255 − 0.5
function synthGray(seed, H, W) {
  const out = new Float64Array(H * W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = ((7 * y + 13 * x + 31 * seed) % 255) / 255 - 0.5;
  return out;
}

// ---- 排程（DDPMScheduler linear）、預測目標與取樣換算 ----
function schedule(T) { return TR.ddpmAlphasCumprod(T, 1e-4, 0.02); }
function targetOf(pred, x0, noise, ab) {
  if (pred === 'sample') return x0;
  if (pred === 'v_prediction') { const a = Math.sqrt(ab), b = Math.sqrt(1 - ab), o = new Float64Array(x0.length); for (let i = 0; i < o.length; i++) o[i] = a * noise[i] - b * x0[i]; return o; }
  return noise;
}
// 模型輸出 → ε（DDIMScheduler.step 的換算）
function toEps(pred, out, xt, ab) {
  if (pred === 'epsilon' || !pred) return out;
  const a = Math.sqrt(ab), b = Math.sqrt(1 - ab), o = new Float64Array(out.length);
  if (pred === 'sample') for (let i = 0; i < o.length; i++) o[i] = (xt[i] - a * out[i]) / b;
  else for (let i = 0; i < o.length; i++) o[i] = a * out[i] + b * xt[i];   // v_prediction：ε＝√ᾱ·v + √(1−ᾱ)·x_t
  return o;
}

// ---- 訓練器（取批次、加噪、MSE、AdamW、裁剪、EMA；與 diffusers 官方訓練範例同結構） ----
// 每一步的隨機（取樣索引、時間步、雜訊、丟條件）只由 (seed, step) 決定：續訓與一次跑完逐位相同。
function stepRng(seed, step) { return INIT.rngOf(((seed >>> 0) * 1000003 + step) >>> 0); }
// o：{ cfg, seed, lr, batch, pred, imgs（HWC 陣列的陣列，-0.5 到 0.5）, caps（可省）, drop, steps, schedule('cos'|null), emaDecay, clip, wd }
function createTrainer(o) {
  const cfg = o.cfg, meta = metaOf(cfg), seed = o.seed == null ? 7 : o.seed;
  const T = cfg.T || 100, ab = schedule(T);
  const init = o.W ? { W: o.W } : initModel(cfg, seed);
  const W = init.W, G = TR.cloneStruct(W);
  G.blocks.forEach((b) => Object.keys(b).forEach((k) => b[k].fill(0)));
  const tr = {
    cfg: cfg, meta: meta, T: T, ab: ab, W: W, G: G, seed: seed, step: 0, lossTail: [],
    lr: o.lr == null ? 1e-4 : o.lr, batch: Math.max(1, o.batch || 1), pred: o.pred || 'epsilon', drop: o.drop == null ? 0.1 : o.drop,
    steps: o.steps || 1, sched: o.schedule || null, clip: o.clip == null ? 1.0 : o.clip, wd: o.wd == null ? 0.01 : o.wd,
    opt: TR.adamwInit(W), ema: TR.emaInit(W, { decay: o.emaDecay == null ? 0.999 : o.emaDecay }),
    imgs: (o.imgs || []).map((a) => Float64Array.from(a)), caps: o.caps || null,
  };
  if (!tr.imgs.length) throw new Error('沒有訓練影像');
  tr.x0 = tr.imgs.map((a) => patchifyC(a, cfg.H, cfg.W, cfg.patch, meta.C));
  tr.toks = tr.imgs.map((_, i) => (tr.caps && tr.caps[i] ? encodeText(tr.caps[i], MAXTOK) : []));
  return tr;
}
function lrAt(tr, step) { return tr.sched === 'cos' ? tr.lr * (0.02 + 0.98 * 0.5 * (1 + Math.cos(Math.PI * step / tr.steps))) : tr.lr; }
function gradNorm(G) { let s = 0; TR.leaves(G).forEach((a) => { for (let i = 0; i < a.length; i++) s += a[i] * a[i]; }); return Math.sqrt(s); }
function zeroGrad(G) { TR.leaves(G).forEach((a) => a.fill(0)); }
// 批次損失與梯度（累加進 G）：items＝[{ xt, tgt, tok, t }]（xt、tgt 為 N×pd 的 patch 排列）；損失＝整批元素平均的 MSE（F.mse_loss），回傳損失
function accumulate(W, G, items) {
  const B = items.length; let loss = 0;
  for (const it of items) {
    const f = PX.forward(W, it.xt, it.tok, it.t), n = f.eps.length, dEps = new Float64Array(n); let s = 0;
    for (let i = 0; i < n; i++) { const d = f.eps[i] - it.tgt[i]; s += d * d; dEps[i] = 2 * d / (n * B); }
    loss += s / n / B;
    GR.backward(W, f.cache, dEps, G);
  }
  return loss;
}
// 這一步的批次（只由 seed 與步數決定）
function makeItems(tr) {
  const rng = stepRng(tr.seed, tr.step), n = tr.meta.N * tr.meta.P * tr.meta.P * tr.meta.C, items = [];
  for (let b = 0; b < tr.batch; b++) {
    const idx = Math.min(tr.x0.length - 1, Math.floor(rng.uniform(0, 1) * tr.x0.length));
    const t = Math.min(tr.T - 1, Math.floor(rng.uniform(0, 1) * tr.T));
    const noise = new Float64Array(n); for (let i = 0; i < n; i++) noise[i] = rng.normal();
    const dropped = rng.uniform(0, 1) < tr.drop;
    const x0 = tr.x0[idx];
    items.push({ xt: TR.ddpmAddNoise(x0, noise, tr.ab[t]), tgt: targetOf(tr.pred, x0, noise, tr.ab[t]), tok: dropped ? [] : tr.toks[idx], t: t });
  }
  return items;
}
// 一個訓練步（CPU 移植版）；回傳 { step, loss, gradNorm, lr }
function trainStep(tr) {
  const items = makeItems(tr);
  zeroGrad(tr.G);
  const loss = accumulate(tr.W, tr.G, items);
  const gn = gradNorm(tr.G);
  if (tr.clip > 0 && gn > tr.clip) { const sc = tr.clip / (gn + 1e-6); TR.leaves(tr.G).forEach((a) => { for (let i = 0; i < a.length; i++) a[i] *= sc; }); }
  const lr = lrAt(tr, tr.step);
  TR.adamwStep(tr.W, tr.G, tr.opt, { lr: lr, wd: tr.wd });
  TR.emaStep(tr.ema, tr.W);
  tr.step += 1; tr.lossTail.push(loss); if (tr.lossTail.length > 50) tr.lossTail.shift();
  return { step: tr.step, loss: loss, gradNorm: gn, lr: lr };
}

// 一個訓練步（GPU 移植版，WebGPU f32；js-gpgpu ops/pixart_gpu_fast.js：整步一次提交、狀態常駐 GPU）：gpu＝{ dev }。
// 狀態常駐 GPU：開始時上傳 tr（Float64 → f32），之後主機端的 tr.W、tr.opt、tr.ema 是「上次 sync 時」的值；每 10 步自動 sync 一次（存檔、取樣前也要 gpuSync）。
// GPU 失敗時 gpuRestore 把主機狀態與步數計數退回上次 sync 的快照（之後在 CPU 移植版重跑那幾步；每步隨機只由 seed 與步數決定，所以可重現）。
function snapOf(tr) { return { step: tr.step, optT: tr.opt.t, emaStep: tr.ema.optimizationStep, curDecay: tr.ema.curDecay, lossTail: tr.lossTail.slice() }; }
async function trainStepGpu(tr, gpu) {
  if (!PG) throw new Error('這個環境沒有載入 GPU 移植版模組（pixart_gpu_fast）');
  if (!gpu.stepper) { gpu.stepper = PG.createStepper(gpu.dev, tr, {}); gpu.snap = snapOf(tr); gpu.since = 0; }
  const items = makeItems(tr), lr = lrAt(tr, tr.step);
  const r = await PG.trainStep(gpu.stepper, tr, items, { lr: lr });
  tr.step += 1; tr.lossTail.push(r.loss); if (tr.lossTail.length > 50) tr.lossTail.shift();
  gpu.since += 1; gpu.dirty = true;
  if (gpu.since >= 10) await gpuSync(tr, gpu);
  return { step: tr.step, loss: r.loss, gradNorm: r.gradNorm, lr: lr };
}
async function gpuSync(tr, gpu) { if (gpu && gpu.stepper && gpu.dirty) { await gpu.stepper.sync(); gpu.snap = snapOf(tr); gpu.since = 0; gpu.dirty = false; } }
// 退回：主機狀態是上次 sync 的值，步數與計數退回快照；回傳退回到的步數
function gpuRestore(tr, gpu) {
  const sn = gpu && gpu.snap; if (!sn) return tr.step;
  tr.step = sn.step; tr.opt.t = sn.optT; tr.ema.optimizationStep = sn.emaStep; tr.ema.curDecay = sn.curDecay; tr.lossTail = sn.lossTail.slice();
  try { gpu.stepper.destroy(); } catch (e) { /* 裝置可能已失效 */ }
  gpu.stepper = null; gpu.dirty = false; return tr.step;
}
function gpuAvailable() { return !!PG; }

// ---- DDIM 取樣（η＝0）与無分類器引導：ε̂＝ε_空 ＋ w·(ε_條件 − ε_空) ----
// prompts：每個提示一串位元組詞元（[]＝空 caption）；沒有 prompts 就是一組空 caption。回傳 { groups:[{tokens, images}], finite, k, n, guidance, H, W, C }
function sample(W, cfg, o) {
  const meta = metaOf(cfg), T = cfg.T || 100, ab = schedule(T), pred = o.pred || 'epsilon';
  const k = o.steps || 10, n = o.n || 1, w = o.guidance == null ? 1 : o.guidance, pd = meta.P * meta.P * meta.C, size = meta.N * pd;
  const ts = TR.ddimTimesteps(T, k);
  const prompts = o.prompts && o.prompts.length ? o.prompts : [[]];
  const groups = []; let finite = true;
  for (const tok of prompts) {
    const images = [];
    for (let i = 0; i < n; i++) {
      const rng = INIT.rngOf(((o.seed == null ? 3 : o.seed) + i) >>> 0);
      let x = new Float64Array(size); for (let j = 0; j < size; j++) x[j] = rng.normal();
      for (const t of ts) {
        // 引導照 diffusers 管線的慣例：混合模型輸出，再交給排程（DDIM step 內才換算成 ε）
        let e = PX.forward(W, x, tok, t).eps;
        if (tok.length && w !== 1) {
          const eu = PX.forward(W, x, [], t).eps;
          const m = new Float64Array(size); for (let j = 0; j < size; j++) m[j] = eu[j] + w * (e[j] - eu[j]); e = m;
        }
        x = TR.ddimStep(x, toEps(pred, e, x, ab[t]), t, k, ab, T);
      }
      for (let j = 0; j < size; j++) if (!Number.isFinite(x[j])) { finite = false; break; }
      images.push(Array.from(unpatchifyC(x, cfg.H, cfg.W, meta.patch || cfg.patch, meta.C), (v) => Math.round(v * 10000) / 10000));
    }
    groups.push({ tokens: tok, images: images });
  }
  return { groups: groups, images: groups[0].images, finite: finite, k: k, n: n, guidance: w, H: cfg.H, W: cfg.W, C: meta.C };
}

// ---- 檢查點 v2（kind＝diffusion，model.state_dict＝diffusers 鍵名） ----
// 版本 2（v1 是自設計舊模型的檢查點：舊檔可讀，但不能續訓到移植版，見 legacy/）。
// 張量檔：params.f32（模型）、opt_m.f32、opt_v.f32（AdamW 一階與二階矩，鍵名同模型）、ema.f32（EMA 權重）。
const CKPT_VERSION = 2, CKPT_KIND = 'diffusion', CKPT_TENSORS = ['params.f32', 'opt_m.f32', 'opt_v.f32', 'ema.f32'];
function canon(v) {
  if (Array.isArray(v)) return '[' + v.map(canon).join(',') + ']';
  if (v && typeof v === 'object') return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + canon(v[k])).join(',') + '}';
  return JSON.stringify(v === undefined ? null : v);
}
// 指紋欄位：不符就拒絕續訓。不含總步數（續訓要能加步數），除非排程是 cos（lr 依總步數）。
function fingerprintFields(job) {
  const c = job.cfg, f = {
    family: 'PixArtTransformer2DModel', source: SOURCE, ckpt_version: CKPT_VERSION,
    H: c.H, W: c.W, C: c.C || 1, patch: c.patch, d: c.d, heads: c.heads, L: c.L, T: c.T || 100, maxtok: MAXTOK, vocab: VOCAB,
    pred: job.pred || 'epsilon', beta_schedule: 'linear', beta_start: 1e-4, beta_end: 0.02,
    lr: job.lr, opt: 'adamw', wd: job.wd == null ? 0.01 : job.wd, batch: job.batch || 1, ema: job.emaDecay == null ? 0.999 : job.emaDecay,
    clip: job.clip == null ? 1 : job.clip, drop: job.drop == null ? 0.1 : job.drop, seed: job.seed == null ? 7 : job.seed, schedule: job.schedule || 'none', dtype: job.dtype || 'float64',
  };
  if (job.schedule === 'cos') f.total_steps = job.steps;
  return f;
}
// sha256：Node 下用 crypto；瀏覽器（嵌入的伺服器核心）沒有 Node crypto，由呼叫端用 setSha 接上純 JS 版（asset_core 的 sha256Hex）
let shaImpl = null;
function setSha(fn) { shaImpl = fn; }
const u8 = (x) => (typeof x === 'string' ? new TextEncoder().encode(x) : x);
const sha = (x) => (shaImpl ? shaImpl(u8(x)) : CK.sha256(x));
function fingerprintHash(fields) { return sha(canon(fields)); }
function namedTensors(W) { const sd = stateDict(W); return Object.keys(sd).map((n) => ({ name: n, shape: sd[n].shape, data: sd[n].data })); }
function optNamed(tr, which) {   // 把優化器的 m 或 v（葉陣列順序）借 W 的結構轉成鍵名
  const clone = TR.cloneStruct(tr.W), ls = TR.leaves(clone), src = tr.opt[which];
  ls.forEach((a, i) => a.set(src[i]));
  return namedTensors(clone);
}
// 打包：回傳 { ckpt, files }（檔案為 Buffer／Uint8Array，由呼叫端存放）
function packCkpt(tr, fields, dataSha, producedBy) {
  const files = {
    'params.f32': CK.encodeTensors(namedTensors(tr.W)), 'opt_m.f32': CK.encodeTensors(optNamed(tr, 'm')), 'opt_v.f32': CK.encodeTensors(optNamed(tr, 'v')),
    'ema.f32': CK.encodeTensors(namedTensors(tr.ema.shadow)),
  };
  // 精確副檔（只有本行程的移植版寫與讀）：權重、AdamW 一階與二階矩、EMA 的 Float64 原值，讓 JS 內的續訓與不中斷逐位相同；f32 檔仍供 python 與其他後端互通
  const leavesOf = (W) => TR.leaves(W), parts = [leavesOf(tr.W)].concat([tr.opt.m, tr.opt.v], [leavesOf(tr.ema.shadow)]);
  let total = 0; parts.forEach((g) => g.forEach((a) => { total += a.length; }));
  const ex = new Float64Array(total); let o = 0; parts.forEach((g) => g.forEach((a) => { ex.set(a, o); o += a.length; }));
  files['exact.f64'] = new Uint8Array(ex.buffer.slice(0));
  const shaMap = {}; Object.keys(files).forEach((f) => { shaMap[f] = sha(files[f]); });
  const names = namedTensors(tr.W).map((t) => t.name).sort();
  const ckpt = {
    format: CK.FORMAT, version: CKPT_VERSION, kind: CKPT_KIND, step: tr.step, epoch: 0, dtype: 'float32',
    model: { family: 'PixArtTransformer2DModel', source: SOURCE, state_dict: 'diffusers-keys', text: 'byte-tokens-256+null' },
    cursor: { k: tr.step, lines: tr.imgs.length, prefix_sha: dataSha || null }, rng: { algo: 'step-seeded', seed: tr.seed },
    optimizer: { kind: 'adamw', lr: tr.lr, step: tr.opt.t }, data_sha256: dataSha || null, compat: fields, fingerprint: fingerprintHash(fields),
    produced_by: producedBy || { backend: 'js-port', script: 'core/diffusion_port_core.js' },
    loss_tail: tr.lossTail.slice(-50), eval_check: null, missing_files: [], names: names, sha256: shaMap, exact: { file: 'exact.f64', n: total, order: 'W,opt_m,opt_v,ema (leaf order)' },
  };
  return { ckpt: ckpt, files: files };
}
function checkCkptV2(ckpt, fields) {
  if (!ckpt || ckpt.format !== CK.FORMAT) return { ok: false, error: '不是 fa-ckpt 檢查點' };
  if (ckpt.kind !== CKPT_KIND) return { ok: false, error: '不是擴散檢查點（kind＝' + ckpt.kind + '）' };
  if (ckpt.version !== CKPT_VERSION) return { ok: false, legacy: ckpt.version === 1, error: ckpt.version === 1 ? '這是舊的自設計擴散模型（版本 1）的檢查點：可讀，但不能續訓到 diffusers 移植版；請從頭訓練或另存為新作業' : '不認得的檢查點版本 ' + ckpt.version };
  if (fields && ckpt.fingerprint !== fingerprintHash(fields)) {
    const old = ckpt.compat || {}, diff = Object.keys(Object.assign({}, old, fields)).filter((k) => canon(old[k]) !== canon(fields[k]));
    return { ok: false, error: '設定雜湊不符，拒絕續訓（不同的欄位：' + diff.join('、') + '）。請改以新工作 fork，不要硬接。' };
  }
  return { ok: true };
}
// 還原：bundle＝{ ckpt, files }；驗證 sha256；回傳 { W, opt, emaW }（W 與 opt、ema 填回 tr 用 restoreInto）
function restoreInto(tr, bundle, fields) {
  const ck = bundle.ckpt, chk = checkCkptV2(ck, fields);
  if (!chk.ok) throw new Error(chk.error);
  const toSd = (buf) => { const o = {}; CK.decodeTensors(buf).forEach((t) => { o[t.name] = { shape: t.shape, data: t.data }; }); return o; };
  CKPT_TENSORS.forEach((f) => { if (!bundle.files[f]) throw new Error('檢查點缺檔：' + f); if (sha(bundle.files[f]) !== ck.sha256[f]) throw new Error('檢查點拒絕載入：' + f + '（sha256 不符，可能寫到一半或檔案損毀）'); });
  // 形狀：fa-f32 在檔內可能存成扁平（python 端），依模型的 diffusers 形狀補回
  const shapes = stateDict(tr.W), fix = (sd) => { Object.keys(sd).forEach((k) => { if (shapes[k]) sd[k].shape = shapes[k].shape; }); return sd; };
  const pos = tr.W.pos;
  const Wn = loadStateDict(fix(toSd(bundle.files['params.f32'])), tr.cfg, pos);
  Object.keys(Wn).forEach((k) => { if (k !== 'pos') tr.W[k] = Wn[k]; });
  tr.W.pos = pos;
  const mW = loadStateDict(fix(toSd(bundle.files['opt_m.f32'])), tr.cfg, pos), vW = loadStateDict(fix(toSd(bundle.files['opt_v.f32'])), tr.cfg, pos), eW = loadStateDict(fix(toSd(bundle.files['ema.f32'])), tr.cfg, pos);
  const lm = TR.leaves(mW), lv = TR.leaves(vW), le = TR.leaves(tr.ema.shadow);
  tr.opt.m = lm.map((a) => Float64Array.from(a)); tr.opt.v = lv.map((a) => Float64Array.from(a));
  TR.leaves(eW).forEach((a, i) => le[i].set(a));
  // 有精確副檔（本行程寫的）就用 Float64 原值覆蓋（逐位相同的續訓）
  if (ck.exact && bundle.files[ck.exact.file]) {
    const fb = bundle.files[ck.exact.file];
    if (sha(fb) !== ck.sha256[ck.exact.file]) throw new Error('檢查點拒絕載入：' + ck.exact.file + '（sha256 不符）');
    const ex = new Float64Array(fb.buffer.slice(fb.byteOffset, fb.byteOffset + fb.byteLength));
    let o = 0; const take = (a) => { a.set(ex.subarray(o, o + a.length)); o += a.length; };
    TR.leaves(tr.W).forEach(take); tr.opt.m.forEach(take); tr.opt.v.forEach(take); TR.leaves(tr.ema.shadow).forEach(take);
    if (o !== ck.exact.n) throw new Error('精確副檔長度不符');
  }
  tr.step = ck.step; tr.opt.t = ck.optimizer.step; tr.ema.optimizationStep = ck.step; tr.lossTail = (ck.loss_tail || []).slice();
  return tr;
}

return { MAXTOK, VOCAB, SOURCE, CKPT_VERSION, CKPT_KIND, CKPT_TENSORS, metaOf, initModel, stateDict, loadStateDict, patchifyC, unpatchifyC, encodeText, synthGray, schedule, targetOf, toEps, createTrainer, accumulate, zeroGrad, makeItems, trainStep, trainStepGpu, gpuSync, gpuRestore, gpuAvailable, lrAt, sample, canon, fingerprintFields, fingerprintHash, packCkpt, setSha, checkCkptV2, restoreInto, gradNorm };
});
