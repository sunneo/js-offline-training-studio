// gpu_fakes.js — 測試用的假 WebGPU 與假 WebGL2（只給 node 測試與離線 PoC 用，不進產品）。
// 假裝置依核心原始碼的 @kernel 標記，用 gpu_core.js 的 CPU 參考版與同一套演算法算結果，
// 所以它驗證的是：主機端的緩衝區配置、綁定順序、分派數量、降級與回報；不驗證 WGSL 或 GLSL 本身。
'use strict';
const core = require('js-gpgpu/core/gpu_core.js');
const NN = require('js-gpgpu/ops/nn_ops.js');
// O7 融合核心的參考版（延遲載入，避免循環依賴）
function FO() { return require('js-gpgpu/ops/fused_ops.js'); }

// 用途旗標（與真實 GPUBufferUsage 相同的數值）。假裝置會檢查，缺旗標就丟錯，行為與真實 WebGPU 的驗證錯誤一致。
const USE = { MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
const USE_NAME = { 0x1: 'MAP_READ', 0x4: 'COPY_SRC', 0x8: 'COPY_DST', 0x40: 'UNIFORM', 0x80: 'STORAGE' };
function needUse(buf, flag, what) {
  if (!((buf.usage || 0) & flag)) throw new Error('假裝置用途檢查失敗：' + what + ' 的緩衝區缺少 ' + USE_NAME[flag] + '（實際用途 ' + (buf.usage || 0) + '）');
}

// opts: { limits, features, isFallback, adapter: 'ok'|'null'|'throw', deviceError, kernelError }
function fakeNavigator(opts) {
  opts = opts || {};
  const limits = Object.assign({ maxStorageBufferBindingSize: 134217728, maxComputeWorkgroupStorageSize: 16384 }, opts.limits || {});
  let resolveLost = null;
  const lostPromise = new Promise((r) => { resolveLost = r; });
  const dev = {
    limits: limits,
    // 真實的 GPUDevice.features 是已開啟的功能；假裝置把 opts.features 當成「已開啟」（與 requestDevice 要求的 shader-f16 一致時才算有）
    features: new Set(opts.features || []),
    lost: lostPromise,
    __resolveLost: (info) => resolveLost(info),
    queue: {
      // 真實 WebGPU 接受 ArrayBuffer 與 TypedArray 兩種來源
      writeBuffer(buf, off, data) {
        needUse(buf, USE.COPY_DST, 'writeBuffer');
        const src = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(buf.data).set(src, off);
      },
      submit(cmds) { for (const ops of cmds) for (const op of ops) { if (op.copy) new Uint8Array(op.dst.data).set(new Uint8Array(op.src.data, op.so, op.n), op.dO); else runKernel(op); } }
    },
    createBuffer({ size, usage }) {
      const b = { size, usage, data: new ArrayBuffer(Math.max(4, size)), destroy() {}, unmap() {} };
      b.mapAsync = async () => { needUse(b, USE.MAP_READ, 'mapAsync'); };
      b.getMappedRange = () => b.data;
      return b;
    },
    createShaderModule({ code }) { return { code }; },
    createComputePipeline({ compute }) {
      const m = /@kernel\s+(\w+)/.exec(compute.module.code);
      // 非因果版本（B1）的核心沿用同名的 @kernel 標記，差別只在遮罩被拿掉：注意力核心的原始碼沒有因果遮罩的比較式就是非因果
      const nc = /@kernel\s+attn/.test(compute.module.code) && !/j <= i|i >= j/.test(compute.module.code);
      return { kernel: m ? m[1] : 'unknown', nc: nc, getBindGroupLayout() { return {}; } };
    },
    createBindGroup({ entries }) {
      // 綁定：儲存緩衝區要 STORAGE，uniform 要 UNIFORM（兩者都不是就是驗證錯誤）
      for (const e of entries) {
        const b = e.resource.buffer;
        if (!((b.usage || 0) & (USE.STORAGE | USE.UNIFORM))) throw new Error('假裝置用途檢查失敗：binding ' + e.binding + ' 的緩衝區缺少 STORAGE 或 UNIFORM（實際用途 ' + (b.usage || 0) + '）');
      }
      return { entries };
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          let pipe = null, bg = null;
          return {
            setPipeline(p) { pipe = p; },
            setBindGroup(i, g) { bg = g; },
            dispatchWorkgroups(x, y) { ops.push({ pipe, bg, x, y }); },
            end() {}
          };
        },
        // 複製要排進佇列、在 submit 時依序執行（真實 WebGPU 也是這樣）；否則讀回會拿到核心執行前的舊資料
        copyBufferToBuffer(src, so, dst, dO, n) {
          needUse(src, USE.COPY_SRC, 'copyBufferToBuffer 的來源');
          needUse(dst, USE.COPY_DST, 'copyBufferToBuffer 的目的');
          ops.push({ copy: true, src: src, so: so, dst: dst, dO: dO, n: n });
        },
        finish() { return ops; }
      };
    },
    pushErrorScope() {},
    popErrorScope: async () => null
  };
  const f32 = (buf, n) => new Float32Array(buf.data, 0, n);
  const u32 = (buf) => new Uint32Array(buf.data);
  function runKernel(op) {
    if (opts.kernelError && op.pipe.kernel === opts.kernelError) throw new Error('假核心錯誤');
    const e = op.bg.entries.map((x) => x.resource.buffer);
    const k = op.pipe.kernel;
    if (k === 'vector_add') {
      const n = u32(e[3])[0];
      f32(e[2], n).set(core.vectorAddRef(f32(e[0], n), f32(e[1], n)));
    } else if (k === 'matmul' || k === 'matmul_vec4' || k === 'matmul_r8' || k === 'matmul_vec4_ta' || k === 'matmul_vec4_tb' || k === 'matmul_vec4_tt') {
      // 參數：B, M, K, N, Bb, azp, bzp, p0（p0 的位元是轉置旗標）；單一批次，與核心的索引一致
      const p = u32(e[3]); const m = p[1], kk = p[2], n = p[3], fl = p[7];
      f32(e[2], m * n).set(core.matmulTRef(f32(e[0], m * kk), f32(e[1], kk * n), m, kk, n, fl));
    } else if (k === 'sumsq_multi') {
      // full_param_fused.js 的 wgslSumsqMulti：綁定 0..K-1 為 g_j、K 為 parts、K+1 為 uniform（ns[0..K)、base 在字 16、cnt 在字 17）
      // 每個工作群組一個張量，歸約順序與 WGSL（256 步進＋樹狀歸約）相同
      const K = e.length - 2, uw = u32(e[K + 1]), base = uw[16], cnt = uw[17];
      const parts = f32(e[K], base + cnt);
      for (let slot = 0; slot < cnt; slot++) {
        const n = uw[slot], inp = f32(e[slot], n), sh = new Array(256);
        for (let lid = 0; lid < 256; lid++) { let acc = 0; for (let i = lid; i < n; i += 256) acc = Math.fround(acc + Math.fround(inp[i] * inp[i])); sh[lid] = acc; }
        for (let st = 128; st > 0; st >>= 1) for (let lid = 0; lid < st; lid++) sh[lid] = Math.fround(sh[lid] + sh[lid + st]);
        parts[base + slot] = sh[0];
      }
    } else if (k === 'adamw_multi') {
      // full_param_fused.js 的 wgslAdamwMulti：綁定 4j..4j+3 為 p_j、g_j、m_j、v_j，4K 為 cf，4K+1 為 uniform
      // （ns[0..K) 在字 0、pre[0..K] 在字 16、cnt 在字 32、fl 從位元組 144 起）。每個工作群組 64 個元素，依前綴表找張量；元素式與 adamwAccumF32 相同
      const TF = require('../../training/train_fused.js');
      const K = (e.length - 2) / 4, cfv = f32(e[4 * K], 1)[0], uw = u32(e[4 * K + 1]), fl = Array.from(new Float32Array(e[4 * K + 1].data, 144, 10));
      const cnt = uw[32];
      for (let wg = 0; wg < op.x; wg++) {
        let slot = 0; for (let j = 1; j < cnt; j++) if (wg >= uw[16 + j]) slot = j;
        const base = uw[16 + slot], n = uw[slot];
        const i0 = (wg - base) * 64, i1 = Math.min(n, i0 + 64);
        if (i0 >= n) continue;
        const P = f32(e[4 * slot], n), G = f32(e[4 * slot + 1], n), M = f32(e[4 * slot + 2], n), V = f32(e[4 * slot + 3], n);
        const gs = new Float32Array(i1 - i0);
        for (let q = 0; q < i1 - i0; q++) gs[q] = Math.fround(G[i0 + q] * cfv);
        const r = TF.adamwAccumF32(P.slice(i0, i1), gs, 1, M.slice(i0, i1), V.slice(i0, i1), fl);
        P.set(r.p, i0); M.set(r.m, i0); V.set(r.v, i0);
      }
    } else if (k === 'sum') {
      const n = u32(e[2])[0], inp = f32(e[0], n), groups = op.x, out = f32(e[1], groups), stride = 256 * groups;
      for (let g = 0; g < groups; g++) {
        let acc = 0;
        for (let i = g * 256; i < n; i += stride) for (let j = 0; j < 256 && i + j < n; j++) acc = Math.fround(acc + inp[i + j]);
        out[g] = acc;
      }
    } else if (k === 'sum_dd') {
      // 與 WGSL 相同的結構：每個 workgroup 以步進取數（dd 累加），再做 256 寬的樹狀 dd 歸約
      const n = u32(e[4])[0], inH = f32(e[0], n), inL = f32(e[1], n), groups = op.x;
      const oh = f32(e[2], groups), ol = f32(e[3], groups), stride = 256 * groups;
      for (let g = 0; g < groups; g++) {
        const sh = new Array(256), sl = new Array(256);
        for (let lid = 0; lid < 256; lid++) {
          let h = 0, l = 0;
          for (let i = g * 256 + lid; i < n; i += stride) { const r = core.ddAdd(h, l, inH[i], inL[i]); h = r[0]; l = r[1]; }
          sh[lid] = h; sl[lid] = l;
        }
        for (let s = 128; s > 0; s >>= 1) {
          for (let lid = 0; lid < s; lid++) { const r = core.ddAdd(sh[lid], sl[lid], sh[lid + s], sl[lid + s]); sh[lid] = r[0]; sl[lid] = r[1]; }
        }
        oh[g] = sh[0]; ol[g] = sl[0];
      }
    } else if (k === 'scatter_add') {
      // 依序執行（CAS 迴圈在假裝置上等價於依序的 f32 加法）
      const n = u32(e[3])[0], idx = u32(e[0]), vals = f32(e[1], n), out = f32(e[2], u32(e[3])[1]);
      for (let i = 0; i < n; i++) out[idx[i]] = Math.fround(out[idx[i]] + vals[i]);
    } else if (k === 'rmsnorm') {
      // 綁定順序：0 x、1 g、2 y、3 uniform（rows u32、d u32、eps f32）
      const rows = u32(e[3])[0], d = u32(e[3])[1], eps = new Float32Array(e[3].data, 8, 1)[0];
      f32(e[2], rows * d).set(NN.rmsnormRef(f32(e[0], rows * d), f32(e[1], d), rows, d, eps));
    } else if (k === 'softmax') {
      // 綁定順序：0 x、1 y、2 uniform（rows u32、cols u32）
      const rows = u32(e[2])[0], cols = u32(e[2])[1];
      f32(e[1], rows * cols).set(NN.softmaxRef(f32(e[0], rows * cols), rows, cols));
    } else if (k === 'silu') {
      // 綁定順序：0 x、1 y、2 uniform（n u32）
      const n = u32(e[2])[0];
      f32(e[1], n).set(NN.siluRef(f32(e[0], n)));
    } else if (k === 'rope') {
      // 綁定順序：0 x、1 y、2 uniform（T、H、hd 皆為 u32，dir 為 f32 位於位元組 12）
      const T = u32(e[2])[0], H = u32(e[2])[1], hd = u32(e[2])[2], dir = new Float32Array(e[2].data, 12, 1)[0];
      f32(e[1], T * H * hd).set(NN.ropeRef(f32(e[0], T * H * hd), T, H, hd, dir));
    } else if (k === 'transpose_th') {
      // 綁定 0 src([T][H·hd])、1 dst([H][hd][T])、2 uniform（T、H、hd）
      const pu = u32(e[2]); const T = pu[0], H = pu[1], hd = pu[2], n = T * H * hd, d = H * hd;
      const src = f32(e[0], n), dst = f32(e[1], n);
      for (let o = 0; o < n; o++) { const t = Math.floor(o / d), r = o % d, h = Math.floor(r / hd), c = r % hd; dst[(h * hd + c) * T + t] = src[o]; }
    } else if (k === 'attn_fwd_kt') {
      // 綁定 0 q、1 kt([H][hd][T])、2 v、3 ao(寫)、4 pm(寫)、5 uniform：先還原成 [T][H·hd] 再用參考實作
      const TS = require('../../training/train_step_device.js');
      const T = u32(e[5])[0], H = u32(e[5])[1], hd = u32(e[5])[2], n = T * H * hd, d = H * hd;
      const kt = f32(e[1], n), kk = new Float32Array(n);
      for (let t = 0; t < T; t++) for (let r = 0; r < d; r++) { const h = Math.floor(r / hd), c = r % hd; kk[t * d + r] = kt[(h * hd + c) * T + t]; }
      const rr = TS.attnFwdRef(f32(e[0], n), kk, f32(e[2], n), T, H, hd, !op.pipe.nc);
      f32(e[3], n).set(rr.ao); f32(e[4], H * T * T).set(rr.pm);
    } else if (k === 'attn_fwd') {
      // O8 整步：綁定 0 q、1 k、2 v、3 ao(寫)、4 pm(寫，H·T·T)、5 uniform（T、H、hd 為 u32，sc 為 f32 位於位元組 12）
      const TS = require('../../training/train_step_device.js');
      const T = u32(e[5])[0], H = u32(e[5])[1], hd = u32(e[5])[2], n = T * H * hd;
      const r = TS.attnFwdRef(f32(e[0], n), f32(e[1], n), f32(e[2], n), T, H, hd, !op.pipe.nc);
      f32(e[3], n).set(r.ao); f32(e[4], H * T * T).set(r.pm);
    } else if (k === 'attn_bwd_kv' || k === 'attn_bwd_kv_dit' || k === 'attn_bwd_q') {
      // attn_bwd_kv_dit：同 kv，但 uniform 在綁定 8（dio 與 daoT 為讀取，參考實作內部重算 di，故忽略）
      // 綁定 kv：0 q、1 v、2 dao、3 pm、4 ao、5 dk(寫)、6 dv(寫)、7 uniform（與 WGSL 一致，沒有 k）；q：0 k、1 v、2 dao、3 pm、4 ao、5 dq(寫)、6 uniform
      const TS = require('../../training/train_step_device.js');
      const ui = k === 'attn_bwd_kv_dit' ? 8 : (k === 'attn_bwd_kv' ? 7 : 6), T = u32(e[ui])[0], H = u32(e[ui])[1], hd = u32(e[ui])[2], n = T * H * hd;
      if (k !== 'attn_bwd_q') {
        // dK、dV 不用 k（只有 dQ 用）；這裡把 q 放在 k 的位置，只取 dk、dv
        const r = TS.attnBwdRef(f32(e[2], n), f32(e[0], n), f32(e[0], n), f32(e[1], n), f32(e[3], H * T * T), T, H, hd, !op.pipe.nc);
        f32(e[5], n).set(r.dk); f32(e[6], n).set(r.dv);
      } else {
        const r = TS.attnBwdRef(f32(e[2], n), f32(e[0], n), f32(e[0], n), f32(e[1], n), f32(e[3], H * T * T), T, H, hd, !op.pipe.nc);
        f32(e[5], n).set(r.dq);
      }
    } else if (k === 'attn_bwd_q_vt') {
      // 綁定 0 k、1 vt([H][hd][T])、2 dao、3 pm、4 ao、5 dq(寫)、6 dio(寫，[H][T]，di＝Σ dao·ao)、7 uniform：先還原 v 成 [T][H·hd]，同 attn_bwd_q 的參考呼叫
      const TS = require('../../training/train_step_device.js');
      const T = u32(e[7])[0], H = u32(e[7])[1], hd = u32(e[7])[2], n = T * H * hd, d = H * hd;
      const vt = f32(e[1], n), vv = new Float32Array(n);
      for (let t = 0; t < T; t++) for (let r = 0; r < d; r++) { const h = Math.floor(r / hd), c = r % hd; vv[t * d + r] = vt[(h * hd + c) * T + t]; }
      const daoA = f32(e[2], n), aoA = f32(e[4], n), dioA = f32(e[6], H * T);
      for (let i = 0; i < T; i++) for (let h = 0; h < H; h++) { let s = 0; for (let u2 = 0; u2 < hd; u2++) s += daoA[i * d + h * hd + u2] * aoA[i * d + h * hd + u2]; dioA[h * T + i] = s; }
      const r = TS.attnBwdRef(daoA, f32(e[0], n), f32(e[0], n), vv, f32(e[3], H * T * T), T, H, hd, !op.pipe.nc);
      f32(e[5], n).set(r.dq);
    } else if (k === 'rms_bwd' || k === 'rms_bwd_par') {   // 平行版與逐列版綁定相同、數值同一個參考
      // 綁定 0 dy、1 x、2 g、3 dx(寫)、4 uniform（T、d 為 u32，eps 為 f32 位於位元組 8）
      const TS = require('../../training/train_step_device.js');
      const T = u32(e[4])[0], dd = u32(e[4])[1], eps = new Float32Array(e[4].data, 8, 1)[0];
      f32(e[3], T * dd).set(TS.rmsBwdRef(f32(e[0], T * dd), f32(e[1], T * dd), f32(e[2], dd), T, dd, eps));
    } else if (k === 'mlp_bwd') {
      // 綁定 0 da、1 g、2 u、3 dg(寫)、4 du(寫)、5 uniform（n 為 u32）
      const TS = require('../../training/train_step_device.js');
      const n = u32(e[5])[0], r = TS.mlpBwdRef(f32(e[0], n), f32(e[1], n), f32(e[2], n));
      f32(e[3], n).set(r.dg); f32(e[4], n).set(r.du);
    } else if (k === 'cast_f16') {
      // O8 整步 f16：綁定 0 src(f32 讀)、1 dst(array<f16> 寫，以 u16 位元儲存)、2 uniform（n 為 u32）
      const NN3 = require('js-gpgpu/ops/nn_ops.js');
      const n = u32(e[2])[0], src = f32(e[0], n), dst = new Uint16Array(e[1].data);
      for (let i = 0; i < n; i++) dst[i] = NN3.f32ToF16Bits(src[i]);
    } else if (k === 'axpy_batch' || k === 'mul_batch' || k === 'scal_batch') {
      // O8 批次逐元素：axpy 綁定 (xa, xb, yo, uniform{n,s})；mul 同；scal 綁定 (xa, yo, uniform)。全部 f32、與 WGSL 同一運算順序（一次乘、一次加）
      const n = u32(k === 'scal_batch' ? e[2] : e[3])[0];
      const s = new Float32Array((k === 'scal_batch' ? e[2] : e[3]).data, 4, 1)[0];
      if (k === 'axpy_batch') { const xa = f32(e[0], n), xb = f32(e[1], n), yo = f32(e[2], n); for (let i = 0; i < n; i++) yo[i] = Math.fround(xa[i] + Math.fround(s * xb[i])); }
      else if (k === 'mul_batch') { const xa = f32(e[0], n), xb = f32(e[1], n), yo = f32(e[2], n); for (let i = 0; i < n; i++) yo[i] = Math.fround(xa[i] * xb[i]); }
      else { const xa = f32(e[0], n), yo = f32(e[1], n); for (let i = 0; i < n; i++) yo[i] = Math.fround(s * xa[i]); }
    } else if (k === 'matmul_f16') {
      // O8 f16 矩陣乘：A、B 的儲存是 f16 位元（Uint16），解碼成 f32 後與 f32 參考版相同的累加（與真核心「f16 儲存、f32 累加」一致）
      const NN2 = require('js-gpgpu/ops/nn_ops.js');
      const p = u32(e[3]); const m = p[1], kk = p[2], n = p[3], fl = p[7];
      const ha = new Uint16Array(e[0].data), hb = new Uint16Array(e[1].data);
      const A = new Float32Array(m * kk), B = new Float32Array(kk * n);
      for (let i = 0; i < m * kk; i++) A[i] = NN2.f16ToF32(ha[i]);
      for (let i = 0; i < kk * n; i++) B[i] = NN2.f16ToF32(hb[i]);
      f32(e[2], m * n).set(core.matmulTRef(A, B, m, kk, n, fl));
    } else if (k === 'cross_entropy') {
      // O8：綁定 0 lg(讀)、1 tg(讀，u32)、2 dl(寫)、3 rows(寫)、4 uniform（T、V 為 u32，invT 為 f32 位於位元組 8）
      // 數值用 f64 參考版再捨入成 f32（不是逐運算模擬）：這裡驗證的是綁定、列數與回寫，不驗證 WGSL 的歸約順序
      const T = u32(e[4])[0], V = u32(e[4])[1], invT = new Float32Array(e[4].data, 8, 1)[0];
      const r = NN.crossEntropyRef(Float64Array.from(f32(e[0], T * V)), Array.from(u32(e[1]).subarray(0, T)), T, V, invT);
      f32(e[2], T * V).set(r.dl); f32(e[3], T).set(r.rows);
    } else if (k === 'adamw') {
      // 綁定順序：0 p(寫)、1 g、2 m(寫)、3 v(寫)、4 uniform（n u32、lr、b1、b2、eps、wd、c1、c2 皆 f32，從位元組 4 起）
      const n = u32(e[4])[0], fl = new Float32Array(e[4].data, 4, 7);
      const r = NN.adamwCore(f32(e[0], n), f32(e[1], n), f32(e[2], n), f32(e[3], n), fl[0], fl[1], fl[2], fl[3], fl[4], fl[5], fl[6]);
      f32(e[0], n).set(r.p); f32(e[2], n).set(r.m); f32(e[3], n).set(r.v);
    } else if (k === 'adamw_coef') {
      // 融合（full_param_step_device.js 的 WGSL_ADAMW_COEF）：綁定 0 p(寫)、1 g、2 m(寫)、3 v(寫)、4 cf(讀，單一元素)、5 uniform（n、K；fl 從位元組 8 起）
      // 與「scale_buf（g·cf）再 adamw_accum（K=1）」同一順序：先算 g·cf（f32），再交給 adamwAccumF32
      const TF = require('../../training/train_fused.js');
      const n = u32(e[5])[0], fl = new Float32Array(e[5].data, 8, 10);
      const cf = f32(e[4], 1)[0], gs = new Float32Array(n), gg = f32(e[1], n);
      for (let i = 0; i < n; i++) gs[i] = Math.fround(gg[i] * cf);
      const r = TF.adamwAccumF32(f32(e[0], n), gs, 1, f32(e[2], n), f32(e[3], n), Array.from(fl));
      f32(e[0], n).set(r.p); f32(e[2], n).set(r.m); f32(e[3], n).set(r.v);
    } else if (k === 'adamw_accum') {
      // O8：綁定 0 p(寫)、1 G(讀，K·n)、2 m(寫)、3 v(寫)、4 uniform（n、K 為 u32；lr,b1,omb1,b2,omb2,eps,wd,c1,c2,scale 為 f32，從位元組 8 起）
      // 逐運算 f32 模擬，與 WGSL 同一順序（見 train_fused.js 的 adamwAccumF32）
      const TF = require('../../training/train_fused.js');
      const n = u32(e[4])[0], K = u32(e[4])[1], fl = new Float32Array(e[4].data, 8, 10);
      const r = TF.adamwAccumF32(f32(e[0], n), f32(e[1], K * n), K, f32(e[2], n), f32(e[3], n), Array.from(fl));
      f32(e[0], n).set(r.p); f32(e[2], n).set(r.m); f32(e[3], n).set(r.v);
    } else if (k === 'axpy' || k === 'scal') {
      const n = u32(e[e.length - 1])[0];
      const alpha = new Float32Array(e[e.length - 1].data, 4, 1)[0];
      if (k === 'axpy') f32(e[1], n).set(core.axpyRef(alpha, f32(e[0], n), f32(e[1], n)));
      else f32(e[0], n).set(core.scalRef(alpha, f32(e[0], n)));
    } else if (k === 'mul') {
      const n = u32(e[3])[0];
      f32(e[2], n).set(core.mulRef(f32(e[0], n), f32(e[1], n)));
    } else if (k === 'matmulnbits_dec' || k === 'matmulnbits' || k === 'matmulnbits_pf') {
      // 與 matmulnbits_gpu.js 的 WGSL 相同的介面（A、B 的位元組、scales、y、P）；數值用參考版，只驗主機端流程
      const REF = require('js-gpgpu/ops/matmulnbits_ref.js');
      const pu = u32(e[4]); const M = pu[0], K = pu[1], N = pu[2];
      const nb = REF.nBlocksOf(K);
      const B = new Uint8Array(e[1].data, 0, N * nb * REF.BYTES);
      f32(e[3], M * N).set(REF.matmulNBitsRef(f32(e[0], M * K), M, K, B, f32(e[2], N * nb), N));
    } else if (k === 'attn_flash') {
      // 與 attn_gpu.js 的 WGSL_ATTN_FLASH 同一演算法（分塊線上 softmax）；只驗證主機端的綁定與 P 結構，數值另在真 Chrome 驗
      const AG = require('js-gpgpu/ops/attn_gpu.js');
      const pu = u32(e[4]); const S = pu[0], past = pu[1], H = pu[2], Hkv = pu[3], hd = pu[4];
      const scale = new Float32Array(e[4].data, 20, 1)[0];
      const n = (past + S) * Hkv * hd;
      const cache = { hd: hd, Hkv: Hkv, len: past + S, k: f32(e[1], n), v: f32(e[2], n) };
      f32(e[3], S * H * hd).set(AG.flashRef(f32(e[0], S * H * hd), S, past, cache, H, scale));
    } else if (k === 'qdyn_stats') {
      // O7 對照（nn_ops 的動態量化第一段）：綁定 0 x、1 st、2 uniform（n）
      const n = u32(e[2])[0];
      f32(e[1], 4).set(FO().quantStatsRef(f32(e[0], n)));
    } else if (k === 'qdyn') {
      // 綁定 0 x、1 st、2 q（i32）、3 uniform（n）
      const n = u32(e[3])[0];
      new Int32Array(e[2].data, 0, n).set(FO().qdynRef(f32(e[0], n), f32(e[1], 4)));
    } else if (k === 'rmsq_fused') {
      // 綁定 0 x、1 g、2 y、3 q（i32）、4 st、5 uniform（d u32，eps f32 位於位元組 4）
      const d = u32(e[5])[0], eps = new Float32Array(e[5].data, 4, 1)[0];
      const r = FO().rmsQuantFusedRef(f32(e[0], d), f32(e[1], d), d, eps);
      f32(e[2], d).set(r.y);
      new Int32Array(e[3].data, 0, d).set(r.q);
      f32(e[4], 4).set(r.st);
    } else if (k === 'fused_silu_mul') {
      // 綁定 0 gate、1 up、2 y、3 uniform（n u32）
      const n = u32(e[3])[0];
      f32(e[2], n).set(FO().siluMulRef(f32(e[0], n), f32(e[1], n)));
    } else if (k === 'copy') {
      // 綁定 0 x、1 y、2 uniform（n u32）
      const n = u32(e[2])[0];
      f32(e[1], n).set(f32(e[0], n));
    } else if (k === 'rope_qkv_fused') {
      // 綁定 0 q、1 k、2 v、3 qout、4 kout、5 vout、6 uniform（T、H、Hkv、hd 皆 u32）
      const pu = u32(e[6]); const T = pu[0], H = pu[1], Hkv = pu[2], hd = pu[3];
      const r = FO().ropeQkvRef(f32(e[0], T * H * hd), f32(e[1], T * Hkv * hd), f32(e[2], T * Hkv * hd), T, H, Hkv, hd);
      f32(e[3], T * H * hd).set(r.q);
      f32(e[4], T * Hkv * hd).set(r.k);
      f32(e[5], T * Hkv * hd).set(r.v);
    } else if (k === 'softmax_online') {
      // 綁定 0 x、1 y、2 uniform（rows、cols u32）
      const rows = u32(e[2])[0], cols = u32(e[2])[1];
      f32(e[1], rows * cols).set(FO().softmaxOnlineRef(f32(e[0], rows * cols), rows, cols));
    } else if (k === 'clip_coef') {
      // 綁定 0 tot(讀)、1 coef(寫)、2 uniform（maxn 為 f32，位元組 0）：coef[0] = min(1, maxn / (√tot[0] + 1e-6))
      const maxn = new Float32Array(e[2].data, 0, 1)[0];
      f32(e[1], 1)[0] = Math.min(1, maxn / (Math.sqrt(f32(e[0], 1)[0]) + 1e-6));
    } else if (k === 'sumsq_slot') {
      // 綁定 0 g(讀)、1 parts(寫)、2 uniform（n、slot 為 u32）：parts[slot] = Σ g²
      const pu = u32(e[2]); const n = pu[0], slot = pu[1];
      const g = f32(e[0], n); let s = 0; for (let i = 0; i < n; i++) s += g[i] * g[i];
      f32(e[1], slot + 1)[slot] = Math.fround(s);
    } else if (k === 'sumsq_total') {
      // 綁定 0 parts(讀)、1 tot(寫)、2 uniform（k 為 u32）：tot[0] = Σ parts[0..k)
      const kk = u32(e[2])[0]; const p = f32(e[0], kk); let s = 0; for (let i = 0; i < kk; i++) s += p[i];
      f32(e[1], 1)[0] = Math.fround(s);
    } else if (k === 'scale_buf') {
      // 綁定 0 g(讀)、1 c(讀，單一元素)、2 o(寫)、3 uniform（n 為 u32）：o[i] = g[i]·c[0]
      const n = u32(e[3])[0]; const g = f32(e[0], n), c = f32(e[1], 1)[0], o = f32(e[2], n);
      for (let i = 0; i < n; i++) o[i] = Math.fround(g[i] * c);
    } else if (k === 'emb_gather') {
      // 綁定 0 emb(讀)、1 ids(讀,u32)、2 o(寫)、3 uniform（T、d、V）：o[t,j] = emb[ids[t], j]
      const pu = u32(e[3]); const T = pu[0], d = pu[1], V = pu[2];
      const emb = f32(e[0], V * d), ids = u32(e[1]), o = f32(e[2], T * d);
      for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) o[t * d + j] = emb[ids[t] * d + j];
    } else if (k === 'emb_scatter') {
      // 綁定 0 dh(讀)、1 off(讀,u32)、2 pos(讀,u32)、3 g(寫)、4 uniform（T、d、V）：g[v,j] = Σ dh[pos[q],j]，q 在 off[v]..off[v+1]
      const pu = u32(e[4]); const T = pu[0], d = pu[1], V = pu[2];
      const dh = f32(e[0], T * d), off = u32(e[1]), pos = u32(e[2]), g = f32(e[3], V * d);
      for (let v = 0; v < V; v++) for (let j = 0; j < d; j++) {
        let s = 0; for (let q = off[v]; q < off[v + 1]; q++) s += dh[pos[q] * d + j];
        g[v * d + j] = Math.fround(s);
      }
    } else {
      throw new Error('假裝置不認得核心：' + k);
    }
  }
  const adapter = {
    features: new Set(opts.features || []),
    limits: limits,
    isFallbackAdapter: !!opts.isFallback,
    info: { vendor: 'fake' },
    requestDevice: async () => {
      if (opts.deviceError) throw new Error(opts.deviceError);
      return dev;
    }
  };
  const gpu = {
    requestAdapter: async () => {
      if (opts.adapter === 'throw') throw new Error('介面卡探測爆炸');
      if (opts.adapter === 'null') return null;
      return adapter;
    }
  };
  return { nav: { gpu: gpu }, dev: dev };
}

// 假的 WebGL2：只重現 gpu_core.js 的紋理配置、單元綁定、幀緩衝與讀回流程；片段著色器語意用 JS 重現（與 GLSL 同一公式）
function fakeGl(opts) {
  opts = opts || {};
  const maxTex = opts.maxTex || 4096;
  const gl = {
    units: {}, activeUnit: 0, bound: null, fbo: null, uniforms: {}, prog: null,
    getExtension(name) { if (name === 'EXT_color_buffer_float') return opts.noFloat ? null : {}; return null; },
    getParameter(p) { return p === 0x0D33 ? maxTex : 0; },
    createShader(t) { return { t: t, src: '', ok: true }; },
    shaderSource(s, src) { s.src = src; },
    compileShader(s) { s.ok = !/#FAILCOMPILE/.test(s.src); },
    getShaderParameter(s) { return s.ok; },
    getShaderInfoLog() { return 'fake shader log'; },
    createProgram() { return { shaders: [], kernel: null, ok: false }; },
    attachShader(p, s) { p.shaders.push(s); },
    linkProgram(p) {
      const fs = p.shaders.find((s) => s.t === 0x8B30);
      const m = /@kernel\s+(\w+)/.exec(fs.src);
      p.kernel = m ? m[1] : null;
      p.ok = !!p.kernel;
    },
    getProgramParameter(p) { return p.ok; },
    getProgramInfoLog() { return 'fake program log'; },
    createTexture() { return { w: 0, h: 0, data: null }; },
    bindTexture(target, tex) { gl.bound = tex; gl.units[gl.activeUnit] = tex; },
    texParameteri() {},
    texStorage2D(t, l, f, w, h) { gl.bound.w = w; gl.bound.h = h; gl.bound.data = new Float32Array(w * h * 4); },
    texSubImage2D(t, l, x, y, w, h, f, ty, px) { gl.bound.data.set(px.subarray(0, w * h * 4)); },
    createFramebuffer() { return { tex: null }; },
    bindFramebuffer(t, f) { gl.fbo = f; },
    framebufferTexture2D(t, a, tg, tex) { gl.fbo.tex = tex; },
    checkFramebufferStatus() { return 0x8CD5; },
    useProgram(p) { gl.prog = p; },
    getUniformLocation(p, name) { return name; },
    uniform1i(loc, v) { gl.uniforms[loc] = v; },
    uniform1f(loc, v) { gl.uniforms[loc] = Math.fround(v); },
    activeTexture(u) { gl.activeUnit = u - 0x84C0; },
    viewport() {},
    drawArrays() {
      if (opts.drawFail && gl.prog.kernel === opts.drawFail) throw new Error('假繪製錯誤');
      const out = gl.fbo.tex, ow = out.w, oh = out.h;
      const tex = (name) => gl.units[gl.uniforms[name]];
      const at = (t, x, y) => t.data[(y * t.w + x) * 4];
      out.data.fill(0);
      const k = gl.prog.kernel;
      for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
        let v = 0;
        if (k === 'vector_add') {
          const e = y * gl.uniforms.uW + x;
          v = e >= gl.uniforms.uN ? 0 : at(tex('uA'), x, y) + at(tex('uB'), x, y);
        } else if (k === 'matmul') {
          for (let t = 0; t < gl.uniforms.uK; t++) v = Math.fround(v + Math.fround(at(tex('uA'), t, y) * at(tex('uB'), x, t)));
        } else if (k === 'rmsnorm') {
          // 逐像素重現 FS_RMSNORM：fetch(i) 在紋理的 (i % W, floor(i / W))，與 GLSL 的索引一致
          const W = gl.uniforms.uW, rows = gl.uniforms.uRows, D = gl.uniforms.uD, eps = gl.uniforms.uEps;
          const X = tex('uX'), G = tex('uG'), idx = y * ow + x;
          if (idx < rows * D) {
            const row = Math.floor(idx / D), i = idx - row * D;
            const fx = (j) => at(X, j % W, Math.floor(j / W));
            let s = 0; for (let j = 0; j < D; j++) { const q = fx(row * D + j); s += q * q; }
            const inv = 1 / Math.sqrt(s / D + eps);
            v = fx(idx) * inv * at(G, i % W, Math.floor(i / W));
          }
        } else if (k === 'softmax') {
          // 逐像素重現 FS_SOFTMAX（fetch 與 GLSL 同一索引）
          const W = gl.uniforms.uW, rows = gl.uniforms.uRows, C = gl.uniforms.uCols, X = tex('uX');
          const idx = y * ow + x;
          if (idx < rows * C) {
            const row = Math.floor(idx / C);
            const fx = (j) => at(X, j % W, Math.floor(j / W));
            let mx = fx(row * C); for (let c = 1; c < C; c++) mx = Math.max(mx, fx(row * C + c));
            let s = 0; for (let c = 0; c < C; c++) s += Math.exp(fx(row * C + c) - mx);
            v = Math.exp(fx(idx) - mx) / s;
          }
        } else if (k === 'silu') {
          // 逐像素重現 FS_SILU
          const W = gl.uniforms.uW, N = gl.uniforms.uN, X = tex('uX'), idx = y * ow + x;
          if (idx < N) { const q = at(X, idx % W, Math.floor(idx / W)); v = q / (1 + Math.exp(-q)); }
        } else if (k === 'rope') {
          // 逐像素重現 FS_ROPE（與 GLSL 同一組索引：t、rem、r2、i、o）
          const W = gl.uniforms.uW, T = gl.uniforms.uT, H = gl.uniforms.uH, hd = gl.uniforms.uHd, dir = gl.uniforms.uDir, X = tex('uX');
          const d = H * hd, idx = y * ow + x;
          if (idx < T * d) {
            // rotate-half：r < hd/2 取配對 idx+hd/2，否則 idx−hd/2（與 nn_ops.FS_ROPE 同一組索引）
            const half = hd / 2, t = Math.floor(idx / d), rem = idx - t * d, r = rem % hd, i = r < half ? r : r - half;
            const partner = r < half ? idx + half : idx - half;
            const th = t * Math.pow(10000, -2 * i / hd), c = Math.cos(th), s = dir * Math.sin(th);
            const self = at(X, idx % W, Math.floor(idx / W)), other = at(X, partner % W, Math.floor(partner / W));
            v = (r < half) ? (self * c - other * s) : (self * c + other * s);
          }
        } else if (k === 'adamw_p' || k === 'adamw_m' || k === 'adamw_v') {
          // 逐像素重現 fsAdamw 的三個輸出（同一組公式）
          const W = gl.uniforms.uW, N = gl.uniforms.uN, idx = y * ow + x;
          if (idx < N) {
            const at2 = (t) => at(t, idx % W, Math.floor(idx / W));
            const p0 = at2(tex('uP')), g = at2(tex('uG')), m0 = at2(tex('uM')), v0 = at2(tex('uV'));
            const m2 = gl.uniforms.uB1 * m0 + (1 - gl.uniforms.uB1) * g;
            const v2 = gl.uniforms.uB2 * v0 + (1 - gl.uniforms.uB2) * g * g;
            if (k === 'adamw_p') v = p0 - gl.uniforms.uLr * gl.uniforms.uWd * p0 - gl.uniforms.uLr * (m2 / gl.uniforms.uC1) / (Math.sqrt(v2 / gl.uniforms.uC2) + gl.uniforms.uEps);
            else if (k === 'adamw_m') v = m2;
            else v = v2;
          }
        } else if (k === 'sum') {
          const W = gl.uniforms.uW, N = gl.uniforms.uN, j = y * gl.uniforms.uOW + x;
          if (j * 4 < N) for (let q = 0; q < 4; q++) { const e = j * 4 + q; if (e < N) v += at(tex('uA'), e % W, Math.floor(e / W)); }
        }
        out.data[(y * ow + x) * 4] = v;
      }
    },
    readPixels(x, y, w, h, f, ty, px) { px.set(gl.fbo.tex.data.subarray(0, w * h * 4)); },
    deleteTexture() {},
    deleteFramebuffer() {}
  };
  return gl;
}

module.exports = { fakeNavigator, fakeGl };
