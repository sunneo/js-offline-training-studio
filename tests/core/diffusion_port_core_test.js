'use strict';
// 擴散產品路徑（core/diffusion_port_core.js，移植自 diffusers v0.35.2 的 PixArt）：訓練迴圈、取樣、檢查點 v2、續訓一致。
const assert = require('assert');
const DP = require('../../core/diffusion_port_core.js');
const CK = require('../../core/checkpoint_core.js');

const cfg = { H: 8, W: 8, C: 1, patch: 2, d: 16, heads: 2, L: 2, T: 100 };
const imgs = [1, 2, 3, 4].map((s) => DP.synthGray(s, 8, 8)), caps = ['a', 'b', 'c', 'd'];
const mk = () => DP.createTrainer({ cfg: cfg, seed: 7, lr: 0.003, batch: 4, imgs: imgs, caps: caps, steps: 60, drop: 0.1 });

// 1. 訓練：損失下降、每步的隨機只由 (seed, step) 決定
const a = mk(), b = mk(); let first = null, last = null;
for (let i = 0; i < 60; i++) { const ra = DP.trainStep(a), rb = DP.trainStep(b); assert.strictEqual(ra.loss, rb.loss, '同種子應逐位相同'); if (i === 0) first = ra.loss; last = ra.loss; assert.ok(Number.isFinite(ra.loss)); }
assert.ok(last < first * 0.6, '損失應下降：' + first + ' → ' + last);

// 2. 取樣：有限、形狀正確、引導係數改變結果、空 caption 可取樣
const tok = DP.encodeText('a'); assert.deepStrictEqual(tok, [97]);
assert.strictEqual(DP.encodeText('x'.repeat(40)).length, DP.MAXTOK);
const s1 = DP.sample(a.ema.shadow, cfg, { steps: 10, n: 2, seed: 3, guidance: 1, prompts: [tok] });
const s3 = DP.sample(a.ema.shadow, cfg, { steps: 10, n: 2, seed: 3, guidance: 3, prompts: [tok] });
assert.ok(s1.finite && s3.finite); assert.strictEqual(s1.groups[0].images[0].length, 64);
assert.notDeepStrictEqual(s1.groups[0].images[0], s3.groups[0].images[0], '引導係數應改變結果');
const su = DP.sample(a.W, cfg, { steps: 5, n: 1, seed: 3 }); assert.ok(su.finite && su.groups.length === 1);

// 3. 檢查點 v2：打包 → 還原後再訓練一步，與沒中斷的訓練一致
const job = { cfg: cfg, lr: 0.003, batch: 4, steps: 60, seed: 7, drop: 0.1 }, fields = DP.fingerprintFields(job);
const mid = mk(); for (let i = 0; i < 20; i++) DP.trainStep(mid);
const pack = DP.packCkpt(mid, fields, 'sha-of-data');
assert.strictEqual(pack.ckpt.version, 2); assert.strictEqual(pack.ckpt.kind, 'diffusion'); assert.strictEqual(pack.ckpt.model.state_dict, 'diffusers-keys');
assert.ok(pack.ckpt.names.indexOf('transformer_blocks.0.attn1.to_q.weight') >= 0 && pack.ckpt.names.indexOf('text_null_emb') >= 0, '鍵名應為 diffusers state_dict');
const fresh = mk(); DP.restoreInto(fresh, pack, fields);
assert.strictEqual(fresh.step, 20);
const ref = mk(); for (let i = 0; i < 20; i++) DP.trainStep(ref);
for (let i = 0; i < 5; i++) { const rr = DP.trainStep(ref), rf = DP.trainStep(fresh); assert.strictEqual(rr.loss, rf.loss, '續訓與不中斷應逐位相同：' + rr.loss + ' vs ' + rf.loss); }

// 3b. 2＋1 對 3 步：權重、AdamW 狀態、EMA（含衰減步數計數）、損失逐位相同
const A3 = mk(); for (let i = 0; i < 3; i++) DP.trainStep(A3);
const B2 = mk(); for (let i = 0; i < 2; i++) DP.trainStep(B2);
const B3 = mk(); DP.restoreInto(B3, DP.packCkpt(B2, fields, null), fields); assert.strictEqual(B3.ema.optimizationStep, 2, 'EMA 步數計數要還原'); DP.trainStep(B3);
const bits = (t) => JSON.stringify([DP.stateDict(t.W), DP.stateDict(t.ema.shadow), t.opt.t, t.ema.optimizationStep, t.ema.curDecay, Array.from(t.opt.m, (a) => Array.from(a)), Array.from(t.opt.v, (a) => Array.from(a))]);
assert.strictEqual(bits(B3), bits(A3), '2＋1 與 3 步應逐位相同（權重、m、v、EMA、衰減計數）');
// 4. 指紋：設定不同就拒絕續訓，並列出不同的欄位；舊版（版本 1）可辨認但不能續訓
const other = DP.fingerprintFields(Object.assign({}, job, { lr: 0.01 }));
assert.throws(() => DP.restoreInto(mk(), pack, other), /設定雜湊不符.*lr/);
const v1 = Object.assign({}, pack.ckpt, { version: 1 }); const r1 = DP.checkCkptV2(v1, fields);
assert.ok(!r1.ok && r1.legacy && /不能續訓到 diffusers 移植版/.test(r1.error));
const bad = { ckpt: pack.ckpt, files: Object.assign({}, pack.files, { 'params.f32': Buffer.from(pack.files['params.f32']).fill(1, 100, 200) }) };
assert.throws(() => DP.restoreInto(mk(), bad, fields), /sha256/);
assert.strictEqual(DP.fingerprintHash(fields), DP.fingerprintHash(JSON.parse(JSON.stringify(fields))));
// 5. checkpoint_core 接受版本 2 的擴散檢查點
assert.ok(CK.validateCkptJson(pack.ckpt).ok, '通用驗證應接受擴散 v2：' + JSON.stringify(CK.validateCkptJson(pack.ckpt)));
console.log('擴散移植版產品路徑：訓練（' + first.toFixed(3) + ' → ' + last.toFixed(3) + '）、取樣、引導、檢查點 v2、續訓一致、指紋拒絕、舊版辨認 通過');
