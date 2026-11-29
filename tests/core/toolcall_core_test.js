'use strict';
// toolcall 的資料格式、損失遮罩與評分器測試（純函式）。用法：node tests/core/toolcall_core_test.js
const assert = require('assert');
const path = require('path');
const TC = require(path.join(__dirname, '../../core/toolcall_core.js'));
const LFD = require(path.join(__dirname, '../../core/llm_full_data.js'));
let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e).slice(0, 400)); } };

const gold = (ex) => ({ name: ex.gold.name, arguments: ex.gold.arguments });
const callText = (name, args) => '<tool_call>' + JSON.stringify({ name: name, arguments: args }) + '</tool_call>';

check('評分：完全正確（名稱與參數都對）得 1／1／1', () => {
  const s = TC.scoreOne(callText('get_weather', { city: '台北' }), { name: 'get_weather', arguments: { city: '台北' } });
  assert.deepStrictEqual([s.formatOk, s.nameOk, s.paramsOk], [true, true, true]);
});
check('評分：多出來的參數不扣分；缺參數扣參數分', () => {
  const extra = TC.scoreOne(callText('get_weather', { city: '台北', unit: 'c' }), { name: 'get_weather', arguments: { city: '台北' } });
  assert.strictEqual(extra.paramsOk, true);
  const miss = TC.scoreOne(callText('get_weather', {}), { name: 'get_weather', arguments: { city: '台北' } });
  assert.deepStrictEqual([miss.formatOk, miss.nameOk, miss.paramsOk], [true, true, false]);
});
check('評分：名稱錯：參數分一併為否（不因參數對而給分）', () => {
  const s = TC.scoreOne(callText('add', { city: '台北' }), { name: 'get_weather', arguments: { city: '台北' } });
  assert.deepStrictEqual([s.formatOk, s.nameOk, s.paramsOk], [true, false, false]);
});
check('評分：數字與字串不相等（3 ≠ "3"）', () => {
  const s = TC.scoreOne(callText('add', { a: '3', b: 4 }), { name: 'add', arguments: { a: 3, b: 4 } });
  assert.strictEqual(s.paramsOk, false);
});
check('格式：沒有標籤、JSON 壞掉、name 不是字串、arguments 不是物件，都判格式錯', () => {
  assert.strictEqual(TC.parseCall('天氣是晴天').formatOk, false);
  assert.strictEqual(TC.parseCall('<tool_call>{name:bad}</tool_call>').formatOk, false);
  assert.strictEqual(TC.parseCall('<tool_call>{"name":1,"arguments":{}}</tool_call>').formatOk, false);
  assert.strictEqual(TC.parseCall('<tool_call>{"name":"x","arguments":[1]}</tool_call>').formatOk, false);
});
check('評量：標準答案的輸出 → 格式、名稱、參數都是 100%（評分器的上界）', () => {
  const r = TC.evaluate(TC.EVAL_SET.map((ex) => ({ text: callText(ex.gold.name, ex.gold.arguments), gold: gold(ex) })));
  assert.strictEqual(r.n, 6);
  assert.deepStrictEqual([r.formatRate, r.nameRate, r.paramRate], [1, 1, 1]);
});
check('評量：不呼叫工具的輸出 → 格式 0%（評分器的下界）', () => {
  const r = TC.evaluate(TC.EVAL_SET.map((ex) => ({ text: '我不知道', gold: gold(ex) })));
  assert.deepStrictEqual([r.formatRate, r.nameRate, r.paramRate], [0, 0, 0]);
});
check('評量：只有名稱對、參數全錯 → 名稱 100%、參數 0%', () => {
  const r = TC.evaluate(TC.EVAL_SET.map((ex) => ({ text: callText(ex.gold.name, {}), gold: gold(ex) })));
  assert.deepStrictEqual([r.formatRate, r.nameRate, r.paramRate], [1, 1, 0]);
});
check('資料格式：每筆的五段訊息順序正確（system、user、assistant 呼叫、tool、assistant 回答）', () => {
  const ex = TC.EVAL_SET[0];
  const rec = TC.makeRecord({ tools: TC.TOOLS, question: ex.question, call: ex.gold, result: '晴，25 度', answer: '台北目前晴，25 度。' });
  assert.deepStrictEqual(rec.messages.map((m) => m.role), ['system', 'user', 'assistant', 'tool', 'assistant']);
  assert.ok(rec.messages[2].content.indexOf('<tool_call>') === 0);
});
check('損失遮罩：沿用 segmentsOf，只計 assistant（呼叫與回答），不計 system、user、tool 結果', () => {
  const ex = TC.EVAL_SET[2];
  const rec = TC.makeRecord({ tools: TC.TOOLS, question: ex.question, call: ex.gold, result: '7', answer: '3 加 4 等於 7。' });
  const segs = LFD.segmentsOf(rec);
  const counted = segs.filter((s) => s.counted).map((s) => s.text);
  const uncounted = segs.filter((s) => !s.counted).map((s) => s.text);
  assert.ok(counted.some((t) => t.indexOf('<tool_call>') >= 0), '呼叫應計入');
  assert.ok(counted.some((t) => t.indexOf('3 加 4 等於 7') >= 0), '回答應計入');
  assert.ok(!counted.some((t) => t.indexOf('"7"') >= 0 || t === '7\n'), '工具結果不應計入');
  assert.ok(uncounted.some((t) => t.indexOf('3 加 4 是多少') >= 0), '使用者問題不計入');
});
check('資料可被 rowsFromJsonl 收下（不被跳過），且窗口內有計入位置', () => {
  const lines = TC.EVAL_SET.map((ex) => JSON.stringify(TC.makeRecord({ tools: TC.TOOLS, question: ex.question, call: ex.gold, result: 'r', answer: 'a' }))).join('\n') + '\n';
  const packed = LFD.rowsFromJsonl(lines, 256, 258);
  assert.strictEqual(packed.skipped, 0);
  assert.ok(packed.rows.length >= 1 && packed.masks.length === packed.rows.length);
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
