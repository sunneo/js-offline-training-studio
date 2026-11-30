'use strict';
// 資料側寫（core/data_profile.js）測試：每種資料形態的固定樣本、模糊與壞檔、行數估計、不猜（分辨不出就未知）。用法：node tests/core/data_profile_test.js
const assert = require('assert');
const path = require('path');
const D = require(path.join(__dirname, '../../core/data_profile.js'));

let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };
const jl = (rows) => rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
const txt = (s) => s;
const full = (name, text, extra) => Object.assign({ name: name, size: byteLen(text), headText: text }, extra || {});
function byteLen(s) { return Buffer.byteLength(s, 'utf8'); }

// 形態樣本（每一筆都是完整檔案，行數精確）
const CASES = [
  { name: '對話（jsonl，messages 含 role／content）', files: [full('chat.jsonl', jl([{ messages: [{ role: 'user', content: '你好' }, { role: 'assistant', content: '你好！' }] }, { messages: [{ role: 'user', content: '幾點' }, { role: 'assistant', content: '不知道' }] }]))], primary: 'conversation', ev: 'messages', conf: 'high' },
  { name: '對話（json 陣列）', files: [full('chat.json', JSON.stringify([{ messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }] }]))], primary: 'conversation', ev: 'messages', conf: 'high' },
  { name: '指示與回答（prompt／response）', files: [full('qa.jsonl', jl([{ prompt: '1+1?', response: '2' }, { prompt: '首都', response: '台北' }]))], primary: 'instruct', ev: 'prompt', conf: 'high' },
  { name: '指示與回答（instruction／output）', files: [full('ins.jsonl', jl([{ instruction: '翻譯', output: 'hello' }]))], primary: 'instruct', ev: 'instruction', conf: 'high' },
  { name: '問答（question／answer）', files: [full('qa2.jsonl', jl([{ question: '1+1?', answer: '2' }, { question: '首都', answer: '台北' }]))], primary: 'instruct', ev: 'question', conf: 'high' },
  { name: '偏好對（chosen／rejected）', files: [full('pref.jsonl', jl([{ prompt: 'p', chosen: 'good', rejected: 'bad' }, { prompt: 'q', chosen: 'g', rejected: 'b' }]))], primary: 'preference', ev: 'chosen', conf: 'high' },
  { name: '工具呼叫（tool_calls 欄位）', files: [full('tc.jsonl', jl([{ prompt: '天氣？', tool_calls: [{ name: 'get_weather' }], response: '晴' }]))], primary: 'toolcall', ev: 'tool_calls', conf: 'high' },
  { name: '工具呼叫（助理內容含 <tool_call> 標籤）', files: [full('tc2.jsonl', jl([{ messages: [{ role: 'user', content: '幾加幾' }, { role: 'assistant', content: '<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>' }] }]))], primary: 'toolcall', ev: '<tool_call>', conf: 'high' },
  { name: '思考加答案（內容含 <think>，對話仍是主形態）', files: [full('think.jsonl', jl([{ messages: [{ role: 'user', content: 'q' }, { role: 'assistant', content: '<think>先算</think>答' }] }, { messages: [{ role: 'user', content: 'q2' }, { role: 'assistant', content: '<think>想</think>答2' }] }]))], primary: 'conversation', ev: 'messages', conf: 'high', also: 'think' },
  { name: '思考加答案（純文字檔含 <think>）', files: [full('think.txt', '<think>想一下</think>答案是 A\n')], primary: 'think', ev: '<think>', conf: 'mid' },
  { name: '純文字語料（txt，沒有問答結構）', files: [full('corpus.txt', '今天天氣很好。\n我們去散步。\n')], primary: 'plain_text', ev: '文字檔', conf: 'mid' },
  { name: '圖加描述（圖片與同名文字檔）', files: [{ name: 'cat.png', size: 900, width: 64, height: 64 }, full('cat.txt', '一隻貓')], primary: 'captioned_image', ev: '同名文字檔', conf: 'high' },
  { name: '圖加描述（圖片無同名檔，但有檔名與描述的對照表）', files: [{ name: 'a.jpg', size: 800 }, { name: 'b.jpg', size: 800 }, full('map.jsonl', jl([{ file: 'a.jpg', text: '紅色' }, { file: 'b.jpg', text: '藍色' }]))], primary: 'captioned_image', ev: '對照表', conf: 'high' },
  { name: '圖加描述（部分圖有同名文字檔，只有中信心）', files: [{ name: 'a.png', size: 500 }, { name: 'b.png', size: 500 }, full('a.txt', '紅')], primary: 'captioned_image', ev: '1/2', conf: 'mid' },
  { name: '純圖片（無描述）', files: [{ name: 'x.png', size: 500, width: 8, height: 8 }, { name: 'y.png', size: 500, width: 8, height: 8 }], primary: 'image_only', ev: '沒有同名文字檔', conf: 'high' },
  { name: '空檔（jsonl 大小 0）', files: [full('empty.jsonl', '')], primary: 'unknown', ev: null, conf: null, note: '空檔' },
  { name: '非 UTF-8（無法解碼的字元）', files: [full('bad.txt', '今天��天氣\n')], primary: 'plain_text', ev: '文字檔', conf: 'mid', note: '標準文字編碼' },
  { name: '欄位不一致的 csv（prompt、response，有一列欄數不對）', files: [full('q.csv', 'prompt,response\n1+1,2\n只有一欄\n首都,台北\n')], primary: 'instruct', ev: 'prompt', conf: 'mid', note: '欄數與欄名不一致' },
  { name: 'csv 完整且整齊（prompt、response）', files: [full('ok.csv', 'prompt,response\n1+1,2\n首都,台北\n')], primary: 'instruct', ev: 'prompt', conf: 'high' },
  { name: 'jsonl 某行壞掉（仍看得出形態，但最多中信心）', files: [full('broken.jsonl', jl([{ prompt: 'a', response: 'b' }]) + '{壞掉的行\n' + jl([{ prompt: 'c', response: 'd' }]))], primary: 'instruct', ev: 'prompt', conf: 'mid', note: '格式無法解析' },
  { name: '片段截斷的 jsonl（行數為估計，信心最多中）', files: [{ name: 'big.jsonl', size: 100000, headText: jl([{ prompt: 'a', response: 'b' }, { prompt: 'c', response: 'd' }]) }], primary: 'instruct', ev: 'prompt', conf: 'mid', estimated: true },
  { name: '片段截斷的 json（只抓得到鍵名，低信心，分辨不出）', files: [{ name: 'big.json', size: 90000, headText: '{"messages": [{"role": "user", "conte' }], primary: 'unknown', ev: null, conf: null, shapeLow: 'conversation' },
  { name: '只有音訊（不分析，未知）', files: [{ name: 'a.wav', size: 1000 }], primary: 'unknown', ev: null, conf: null },
  { name: '看不出形態的 jsonl（只有無關欄位）', files: [full('misc.jsonl', jl([{ id: 1, score: 0.5 }, { id: 2, score: 0.7 }]))], primary: 'unknown', ev: null, conf: null },
  { name: '沒有檔案', files: [], primary: 'unknown', ev: null, conf: null, note: '沒有檔案' },
];

CASES.forEach((c) => {
  check('側寫：' + c.name, () => {
    const p = D.profileData(c.files);
    assert.strictEqual(p.primary, c.primary, '形態應為 ' + c.primary + '，實際 ' + p.primary + '（' + JSON.stringify(p.shapes) + '）');
    if (c.ev) {
      const top = p.shapes.find((s) => s.id === p.primary);
      assert.ok(top && top.evidence.join('|').indexOf(c.ev) >= 0, '證據應含 ' + c.ev + '，實際 ' + JSON.stringify(top && top.evidence));
    }
    if (c.conf) { const top = p.shapes.find((s) => s.id === p.primary); assert.strictEqual(top.confidence, c.conf, '信心應為 ' + c.conf + '，實際 ' + top.confidence); }
    if (c.also) assert.ok(p.shapes.some((s) => s.id === c.also), '應同時看見 ' + c.also);
    if (c.note) assert.ok(JSON.stringify(p.perFile.map((f) => f.notes)).indexOf(c.note) >= 0 || p.notes.join('|').indexOf(c.note) >= 0, '應有說明含「' + c.note + '」，實際 ' + JSON.stringify(p.perFile.map((f) => f.notes)));
    if (c.estimated) assert.strictEqual(p.perFile[0].linesEstimated, true, '截斷檔的行數應標為估計');
    if (c.shapeLow) { const s = p.shapes.find((x) => x.id === c.shapeLow); assert.ok(s && s.confidence === 'low', '應有低信心的線索 ' + c.shapeLow); }
  });
});

check('行數：整檔在片段裡時精確（三行，最後有換行）', () => {
  const p = D.profileData([full('a.jsonl', 'x\ny\nz\n')]);
  assert.strictEqual(p.perFile[0].lines, 3); assert.strictEqual(p.perFile[0].linesEstimated, false);
});
check('行數：沒有結尾換行也算最後一行', () => {
  const p = D.profileData([full('a.txt', 'x\ny')]);
  assert.strictEqual(p.perFile[0].lines, 2);
});
check('行數：片段截斷時用比例估計並標示', () => {
  const p = D.profileData([{ name: 'a.txt', size: 1000, headText: 'aa\nbb\n' }]);
  assert.strictEqual(p.perFile[0].linesEstimated, true);
  assert.ok(p.perFile[0].lines > 100, '應依比例估計（實際 ' + p.perFile[0].lines + '）');
});
check('種類統計：每種檔案各算一個，音訊與其他不分析', () => {
  const p = D.profileData([{ name: 'a.jsonl', size: 5, headText: '{}\n' }, { name: 'b.mp3', size: 9 }, { name: 'c.bin', size: 3 }, { name: 'd.png', size: 2 }]);
  assert.strictEqual(p.byKind.jsonl, 1); assert.strictEqual(p.byKind.audio, 1); assert.strictEqual(p.byKind.other, 1); assert.strictEqual(p.byKind.image, 1);
});
check('欄位型態：csv 數值與文字、空值分開', () => {
  const r = D.parseCsv({ head: 'name,score\nA,1\nB,2.5\nC,\n', hb: 0, size: 20, complete: true });
  assert.deepStrictEqual(r.fields.find((f) => f.name === 'score').types, ['empty', 'number']);
  assert.deepStrictEqual(r.fields.find((f) => f.name === 'name').types, ['string']);
});
check('csv 欄位：引號內的逗號不切開', () => {
  assert.deepStrictEqual(D.splitCsvLine('"a,b",c'), ['a,b', 'c']);
});
check('不猜：只有低信心線索時回報未知，但線索仍列出', () => {
  const p = D.profileData([{ name: 'big.json', size: 90000, headText: '{"prompt": "x", "response": "' }]);
  assert.strictEqual(p.primary, 'unknown');
  assert.ok(p.shapes.length >= 1 && p.shapes.every((s) => s.confidence === 'low'));
});
check('摘要：含形態、證據與其他線索，一句話', () => {
  const p = D.profileData([full('think.jsonl', jl([{ messages: [{ role: 'user', content: 'q' }, { role: 'assistant', content: '<think>a</think>b' }] }]))]);
  const s = D.summarize(p);
  assert.ok(/形態：對話/.test(s) && /證據：messages/.test(s) && /其他線索：/.test(s), s);
});

// 印出結果表（給報告用）：每個案例的形態、證據與信心
console.log('\n樣本辨識表（形態｜證據欄位｜信心）：');
CASES.forEach((c) => {
  const p = D.profileData(c.files);
  const top = p.shapes.find((s) => s.id === p.primary);
  console.log('  ' + c.name + ' ｜ ' + p.primaryLabel + ' ｜ ' + (top ? top.evidence.join('、') : '—') + ' ｜ ' + (top ? D.CONF_TEXT[top.confidence] : '—'));
});
console.log('\n' + (pass + fail) + ' 項：' + pass + ' 通過，' + fail + ' 失敗');
process.exit(fail ? 1 : 0);
