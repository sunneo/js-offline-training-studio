'use strict';
// 舊格式（版本 1，自設計舊模型）的檢查點：舊載入器（legacy/training/dit_device.js）仍可讀；產品的新載入器（core/diffusion_port_core.js）辨認出來、
// 明確說「可讀、但不能續訓到 diffusers 移植版」，不默默當成新格式載入；通用驗證（checkpoint_core）對舊檔仍接受。
const assert = require('assert');
const CK = require('../../core/checkpoint_core.js');
const DP = require('../../core/diffusion_port_core.js');
const Old = require('../../legacy/training/dit_device.js');

const cfg = { H: 8, W: 8, C: 1, patch: 2, d: 16, F: 32, heads: 2, L: 1, T: 100 };
const P = { Wpe: new Float32Array(4 * 16).fill(0.1), pos: new Float32Array(16 * 16).fill(0.2), Wt: new Float32Array(256).fill(0.3), gf: new Float32Array(16).fill(1), Wout: new Float32Array(16 * 4).fill(0.4), b0: {} };
['g1', 'Wq', 'Wk', 'Wv', 'Wo', 'g2', 'Wg', 'Wu', 'Wd'].forEach((k) => { P.b0[k] = new Float32Array(k[0] === 'g' && k.length === 2 ? 16 : (k === 'Wg' || k === 'Wu' || k === 'Wd' ? 16 * 32 : 256)).fill(0.5); });
const job = { T: 100, lr: 0.01, opt: 'sgd', batch: 1, src: { H: 8, W: 8, C: 1, patch: 2, T: 100, textCond: false } };
const cursor = { k: 3, rs: 123, lines: 4, prefix_bytes: 10, prefix_sha: 'abc' };
const packed = Old.packCkpt({ P: P, cfg: cfg, job: job, optKind: 'sgd', lr: 0.01, step: 3, cursor: cursor, lossTail: [1, 0.9] });
assert.strictEqual(packed.ckpt.version, 1);
// 1. 舊載入器讀得出
const back = Old.loadCkpt(packed, { job: job, cfg: cfg });
assert.strictEqual(back.step, 3); assert.ok(back.P.Wpe[0] > 0.09);
// 2. 通用驗證仍接受舊檔
assert.ok(CK.validateCkptJson(packed.ckpt).ok, JSON.stringify(CK.validateCkptJson(packed.ckpt)));
// 3. 新載入器辨認並拒絕續訓，訊息說明原因
const chk = DP.checkCkptV2(packed.ckpt, DP.fingerprintFields({ cfg: cfg, lr: 0.01, steps: 3 }));
assert.ok(!chk.ok && chk.legacy === true && /舊的自設計擴散模型（版本 1）/.test(chk.error) && /不能續訓到 diffusers 移植版/.test(chk.error), JSON.stringify(chk));
const tr = DP.createTrainer({ cfg: cfg, seed: 1, lr: 0.01, batch: 1, imgs: [DP.synthGray(1, 8, 8)], steps: 3 });
assert.throws(() => DP.restoreInto(tr, packed, null), /不能續訓到 diffusers 移植版/);
console.log('舊檢查點（版本 1）：舊載入器可讀；新載入器辨認並拒絕續訓、訊息說明原因 通過');
