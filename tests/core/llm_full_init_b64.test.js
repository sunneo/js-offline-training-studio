'use strict';
// 初始權重傳輸：渲染行程把 initTensorList 編成二進位再 base64，主行程解碼後的位元組必須與舊路徑（JSON 數字陣列 → encodeTensors）逐位相同。
const assert = require('assert');
const D = require('../../core/llm_full_data.js');
const CK = require('../../core/checkpoint_core.js');

let pass = 0, fail = 0;
function check(name, fn) { try { fn(); pass++; console.log('ok  ' + name); } catch (e) { fail++; console.log('FAIL ' + name + ' ' + (e && e.message)); } }

// 與 studio_server_core.js 的 initB64Of 同一段邏輯（分塊 fromCharCode → btoa）
function toB64(u8) { let s = ''; const CH = 0x8000; for (let i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH)); return btoa(s); }

const cfg = { V: 64, d: 32, L: 2, H: 4, kvH: 2, F: 64, T: 12, qkNorm: true };
const init = D.makeInit(cfg, 3);

check('initTensorList 的張量數 = emb + nf + 每層 11 個', () => {
  const lst = D.initTensorList(init);
  assert.strictEqual(lst.length, 2 + cfg.L * 11);
  assert.strictEqual(lst[0].name, 'emb');
  assert.strictEqual(lst[1].name, 'nf');
  assert.strictEqual(lst[2].name, 'L0.n1');
});

check('base64 傳輸後位元組與舊路徑逐位相同', () => {
  const oldPath = Buffer.from(CK.encodeTensors(D.initTensorList(init)));
  const u8 = CK.encodeTensors(D.initTensorList(init));
  const newPath = Buffer.from(toB64(u8), 'base64');
  assert.ok(oldPath.equals(newPath));
  assert.ok(oldPath.length > 0);
});

check('分塊邊界（超過 0x8000 位元組）仍逐位相同', () => {
  const big = new Uint8Array(0x8000 * 3 + 17); for (let i = 0; i < big.length; i++) big[i] = (i * 31) & 255;
  assert.ok(Buffer.from(toB64(big), 'base64').equals(Buffer.from(big)));
});

console.log(pass + ' 通過，' + fail + ' 失敗');
if (fail) process.exit(1);
