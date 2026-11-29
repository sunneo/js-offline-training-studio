'use strict';
// node renderer/src/studio/gated_dataset_core.test.js
const assert = require('assert');
const G = require('../../core/gated_dataset_core.js');

let pass = 0, fail = 0;
function check(name, fn) {
  try { fn(); pass++; console.log('ok   ' + name); }
  catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + ((e && e.message) || e)); }
}

check('403：明確回報條款未同意（gated），訊息含資料集名稱與該怎麼做', () => {
  const r = G.gatedError(403, 'nvidia/Nemotron-Post-Training-Dataset-v2');
  assert.strictEqual(r.ok, false);
  assert.strictEqual(r.code, 'gated');
  assert.strictEqual(r.status, 403);
  assert.ok(r.message.indexOf('nvidia/Nemotron-Post-Training-Dataset-v2') >= 0);
  assert.ok(/同意條款/.test(r.message));
});

check('401：回報需要登入，要求使用者自己提供權杖', () => {
  const r = G.gatedError(401, 'org/private');
  assert.strictEqual(r.code, 'auth_required');
  assert.ok(/存取權杖/.test(r.message));
});

check('其他狀態（200、404、500）不判為 gated，回 null', () => {
  assert.strictEqual(G.gatedError(200, 'x'), null);
  assert.strictEqual(G.gatedError(404, 'x'), null);
  assert.strictEqual(G.gatedError(500, 'x'), null);
});

check('沒給名稱也給明確訊息（不是 undefined）', () => {
  const r = G.gatedError(403);
  assert.ok(r.message.indexOf('未指定名稱') >= 0);
});

check('權杖：只接受使用者明確給的非空字串；空白、非字串一律沒有（不代填）', () => {
  assert.strictEqual(G.tokenForRequest(' hf_abc '), 'hf_abc');
  assert.strictEqual(G.tokenForRequest(''), null);
  assert.strictEqual(G.tokenForRequest('   '), null);
  assert.strictEqual(G.tokenForRequest(undefined), null);
  assert.strictEqual(G.tokenForRequest(null), null);
});

check('不讀環境變數找權杖：即使設了 HF_TOKEN，沒給權杖仍是 null', () => {
  process.env.HF_TOKEN = 'hf_env_should_not_be_used';
  try { assert.strictEqual(G.tokenForRequest(undefined), null); }
  finally { delete process.env.HF_TOKEN; }
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
