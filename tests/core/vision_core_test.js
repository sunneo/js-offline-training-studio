'use strict';
// B3：core/vision_core.js 的單元測試（node）。影像與 patch 的逐值對拍在 python/vlm_route_cpu.py 那邊做（同一式子）；這裡檢查形狀、確定性、AdamW 的一步手算值。
const assert = require('assert');
const path = require('path');
const V = require(path.join(__dirname, '..', '..', 'core', 'vision_core.js'));
let n = 0, fail = 0;
function check(name, fn) { try { fn(); n++; console.log('通過：' + name); } catch (e) { fail++; console.log('失敗：' + name + '：' + (e && e.message)); } }

check('visionCfg：8×8×3、patch 4 → P=4、pd=48', () => {
  const v = V.visionCfg({ de: 12, d: 16 });
  assert.strictEqual(v.P, 4); assert.strictEqual(v.pd, 48); assert.strictEqual(v.de, 12);
});
check('visionCfg：邊長不是 patch 整數倍就拒絕', () => {
  assert.throws(() => V.visionCfg({ H: 10, patch: 4 }), /整數倍/);
});
check('synthImage：確定性（同種子同值），不同種子不同', () => {
  const a = V.synthImage(3, 8, 8, 3), b = V.synthImage(3, 8, 8, 3), c = V.synthImage(4, 8, 8, 3);
  assert.deepStrictEqual(Array.from(a), Array.from(b));
  assert.notDeepStrictEqual(Array.from(a), Array.from(c));
  assert.ok(a.every((x) => x >= -0.5 && x < 0.5));
});
check('patchify：長度 P·pd，第一個 patch 的第一個像素與影像一致', () => {
  const img = V.synthImage(1, 8, 8, 3);
  const p = V.patchify(img, 8, 8, 3, 4);
  assert.strictEqual(p.length, 4 * 48);
  assert.strictEqual(p[0], img[0]);
  // 第二個 patch 的起點對應影像 x＝4（列 0）
  assert.strictEqual(p[48], img[4 * 3]);
});
check('encInit：形狀正確、確定性', () => {
  const v = V.visionCfg({ de: 12, d: 16 });
  const e1 = V.encInit(77, v), e2 = V.encInit(77, v);
  assert.strictEqual(e1.Wp.length, 48 * 12); assert.strictEqual(e1.pos.length, 4 * 12); assert.strictEqual(e1.Wproj.length, 12 * 16);
  assert.deepStrictEqual(e1.Wp, e2.Wp);
});
check('adamwStep：第一步的手算值（m̂＝g，v̂＝g²，p ← p(1−lr·wd) − lr·g/(|g|+eps)）', () => {
  const p = [1.0], g = [0.5], m = [0], s = [0];
  V.adamwStep(p, g, m, s, 1, { lr: 0.1, wd: 0.01, b1: 0.9, b2: 0.999, eps: 1e-8 });
  const expect = 1.0 * (1 - 0.1 * 0.01) - 0.1 * (0.5 / (0.5 + 1e-8));
  assert.ok(Math.abs(p[0] - expect) < 1e-12, 'got ' + p[0] + ' expect ' + expect);
});
console.log(fail ? '失敗 ' + fail + ' 項' : '全部通過（' + n + ' 項）');
process.exit(fail ? 1 : 0);
