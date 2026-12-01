'use strict';
// 初始化「結構與分布」對 diffusers 的 PixArtTransformer2DModel 一致（JS 無法位元相同重現 torch 亂數，所以用統計檢定）：
//   1. 張量名稱與形狀：與 python vendored 版（diffusers 0.35.2 原樣）的 named_parameters（加文字嵌入表與 null 嵌入）完全相同。
//   2. 每個張量的分布：對照理論分布（Linear／Conv：U(±1/√fan_in)；scale_shift_table：N(0,1/D)；文字嵌入：N(0,0.1²)）做 Kolmogorov–Smirnov 檢定（每張量 α≈1e-5（80 個張量的聯合 α≈1e-3），D_crit＝2.5/√n）；
//      同時對 python 版的統計量做同一個檢定（確認期望分布本身正確），並比對標準差與最大絕對值。
//   3. 沒有 adaLN 零初始化（diffusers 的 PixArt 類別沒有，原作倉庫才有）：所有 adaln 與 proj_out 權重非零。
//   4. 位置表：get_2d_sincos_pos_embed 的移植，對 oracle（python vendored）逐元素 1e-6 內一致。
// 產生器：tests/python/diffusion_port_oracle_gen.py（fixtures/diffusion_port/init_stats.json、oracle.json）。
const assert = require('assert');
const path = require('path');
const INIT = require('js-gpgpu/ops/pixart_init.js');
const fxDir = path.join(__dirname, '..', 'fixtures', 'diffusion_port');
const st = require(path.join(fxDir, 'init_stats.json'));
const oracle = require(path.join(fxDir, 'oracle.json'));

const c = st.cfg, D = c.heads * c.hd;
const meta = { D: D, heads: c.heads, hd: c.hd, L: c.L, C: c.C, P: c.P, N: (c.size / c.P) ** 2, vocab: c.vocab };
const { sd, pos } = INIT.initPixart(meta, c.size, 123);

function ksUniform(x, b) { const s = Float64Array.from(x).sort(); const n = s.length; let m = 0; for (let i = 0; i < n; i++) { const cdf = Math.min(1, Math.max(0, (s[i] + b) / (2 * b))); m = Math.max(m, (i + 1) / n - cdf, cdf - i / n); } return m; }
function erf(x) { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; }
function ksNormal(x, s) { const a = Float64Array.from(x).sort(); const n = a.length; let m = 0; for (let i = 0; i < n; i++) { const cdf = 0.5 * (1 + erf(a[i] / (s * Math.SQRT2))); m = Math.max(m, (i + 1) / n - cdf, cdf - i / n); } return m; }
const stdOf = (x) => { let m = 0; for (const v of x) m += v; m /= x.length; let s = 0; for (const v of x) s += (v - m) * (v - m); return Math.sqrt(s / (x.length - 1)); };

// 1. 名稱與形狀
const pyNames = Object.keys(st.stats).sort(), jsNames = Object.keys(sd).sort();
assert.deepStrictEqual(jsNames, pyNames, '張量名稱與 python vendored 版不同');
for (const n of pyNames) assert.deepStrictEqual(sd[n].shape, st.stats[n].shape, '形狀不同：' + n);
assert.strictEqual(sd['proj_out.weight'].shape[0], c.P * c.P * c.C);

// 2. 分布
let worstKs = 0, checked = 0;
for (const n of pyNames) {
  const p = st.stats[n], x = sd[n].data, nn = x.length, crit = 2.5 / Math.sqrt(nn);
  const ks = p.kind === 'lin' ? ksUniform(x, p.scale) : ksNormal(x, p.scale);
  assert.ok(ks < crit, 'JS 初始化的分布不符：' + n + ' KS ' + ks.toFixed(4) + ' ≥ ' + crit.toFixed(4));
  assert.ok(p.ks < crit, 'python 版自己的統計量不符理論分布（期望值有誤）：' + n + ' KS ' + p.ks.toFixed(4));
  const th = p.kind === 'lin' ? p.scale / Math.sqrt(3) : p.scale;     // 理論標準差
  const tol = 6 * th / Math.sqrt(2 * nn) * (nn < 100 ? 2 : 1) + 1e-9; // 樣本標準差的 6σ（小張量放寬一倍）
  assert.ok(Math.abs(stdOf(x) - th) < tol, '標準差：' + n + ' ' + stdOf(x) + ' vs ' + th);
  assert.ok(Math.abs(p.std - th) < tol, 'python 版標準差：' + n + ' ' + p.std + ' vs ' + th);
  if (p.kind === 'lin') { const mx = x.reduce((a, v) => Math.max(a, Math.abs(v)), 0); assert.ok(mx <= p.scale + 1e-12, '超出 ±1/√fan_in：' + n); }
  worstKs = Math.max(worstKs, ks); checked++;
}

// 3. 沒有零初始化
for (const n of pyNames) if (/adaln_single|proj_out|scale_shift_table/.test(n)) assert.ok(sd[n].data.some((v) => v !== 0), '不應全零：' + n);

// 4. 位置表（對 oracle：size 8、D 16、P 2）
const oc = oracle.cfg, op = INIT.pixartPos(oc.heads * oc.hd, oc.size, oc.P);
assert.strictEqual(op.length, oracle.pos.length);
let pe = 0; for (let i = 0; i < op.length; i++) pe = Math.max(pe, Math.abs(op[i] - oracle.pos[i]));
assert.ok(pe < 1e-6, '位置表與 diffusers 不一致：' + pe);
assert.strictEqual(pos.length, meta.N * D);

// 同一個種子重現、不同種子不同
const a = INIT.initPixart(meta, c.size, 5).sd, b = INIT.initPixart(meta, c.size, 5).sd, d2 = INIT.initPixart(meta, c.size, 6).sd;
assert.deepStrictEqual(a['proj_out.weight'].data, b['proj_out.weight'].data);
assert.notDeepStrictEqual(a['proj_out.weight'].data, d2['proj_out.weight'].data);
console.log('PixArt 移植版初始化：' + checked + ' 個張量的名稱、形狀與分布（KS，聯合 α≈1e-3）與 diffusers 0.35.2 一致；最大 KS ' + worstKs.toFixed(4) + '；位置表最大誤差 ' + pe.toExponential(2));
