'use strict';
// 四步驟引導（主題 → 方向 → 資料 → 開始）核心測試：能力集合、組合格式、遮罩只計助理、範例資料、逐行檢查。用法：node tests/core/guided_flow_test.js
const assert = require('assert');
const path = require('path');
const G = require(path.join(__dirname, '../../core/guided_entry.js'));
const LFD = require(path.join(__dirname, '../../core/llm_full_data.js'));
let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };

// 把一筆資料打包後，還原「被計入損失」的文字
function countedText(rec, T) {
  const r = LFD.rowsFromJsonl(JSON.stringify(rec), T || 2000, 258);
  const out = [];
  r.rows.forEach((w, i) => { for (let t = 0; t < r.masks[i].length; t++) if (r.masks[i][t] === 1 && w[t + 1] < 256) out.push(w[t + 1]); });
  return Buffer.from(out).toString('utf8');
}

check('主題：語言模型、看圖說話可用；畫圖依伺服器回報的能力決定可不可用，沒回報就說明原因', () => {
  const by = (id) => G.TOPICS.find((t) => t.id === id);
  assert.strictEqual(by('lm').status, 'available');
  assert.strictEqual(by('vlm').status, 'available');
  assert.strictEqual(by('draw').needsCap, 'diffusion');
  const none = G.topicState(by('draw'), null);
  assert.strictEqual(none.available, false); assert.ok(/能力回報/.test(none.reason));
  assert.strictEqual(G.planGuided({ topic: 'draw' }).ok, false);
  const off = G.topicState(by('draw'), { diffusion: { cpuPy: false, jsPort: false, cudaweb: false } });
  assert.strictEqual(off.available, false); assert.ok(/^尚未提供/.test(off.reason));
  assert.strictEqual(G.topicState(by('draw'), { diffusion: { cpuPy: true, cudaweb: false } }).available, true);
  assert.strictEqual(G.topicState(by('draw'), { diffusion: { jsPort: true, cudaweb: false } }).available, true);
  assert.strictEqual(G.topicState(by('lm'), null).available, true);
});
check('畫圖的選擇結果：後端依能力（有 js-port 先 js-port；只有 cpu-py 就 cpu-py；WGSL 版未完成，不列 cudaweb），步數與張數夾在範圍內', () => {
  const both = G.planGuided({ topic: 'draw', caps: { diffusion: { cpuPy: true, jsPort: true, cudaweb: false } } });
  assert.strictEqual(both.ok, true); assert.strictEqual(both.format, 'diffusion'); assert.strictEqual(both.backend, 'js-port');
  assert.deepStrictEqual(both.backends, ['js-port', 'cpu-py']);
  assert.strictEqual(both.draw.steps, 1200); assert.strictEqual(both.draw.sampleK, 4);
  const pick = G.planGuided({ topic: 'draw', backend: 'cpu-py', steps: 9999, sampleK: 99, caps: { diffusion: { cpuPy: true, jsPort: true, cudaweb: false } } });
  assert.strictEqual(pick.backend, 'cpu-py'); assert.strictEqual(pick.draw.steps, 3000); assert.strictEqual(pick.draw.sampleK, 8);
  const cpu = G.planGuided({ topic: 'draw', backend: 'cudaweb', caps: { diffusion: { cpuPy: true, jsPort: false, cudaweb: false } } });
  assert.strictEqual(cpu.backend, 'cpu-py');
  assert.ok(cpu.notes.some((x) => /沒有描述就只能畫不依文字的圖/.test(x)));
  assert.strictEqual(cpu.draw.textCond, false);
  assert.strictEqual(G.planGuided({ topic: 'draw', caps: { diffusion: { cpuPy: true, jsPort: true, cudaweb: false, textCond: true } } }).draw.textCond, true);
  assert.ok(/畫圖/.test(G.summaryLine(both, { gpu: true })) && /處理器/.test(G.summaryLine(cpu, { gpu: false })));
});
check('能力是集合：空＝一般對話、各自一種、兩個都勾＝組合格式（與勾選順序無關）', () => {
  assert.strictEqual(G.formatFor('lm', []), 'chat');
  assert.strictEqual(G.formatFor('lm', ['think']), 'think_answer');
  assert.strictEqual(G.formatFor('lm', ['tool']), 'toolcall');
  assert.strictEqual(G.formatFor('lm', ['think', 'tool']), 'think_toolcall');
  assert.strictEqual(G.formatFor('lm', ['tool', 'think']), 'think_toolcall');
  assert.strictEqual(G.formatFor('vlm', ['think', 'tool']), 'vlm');
});
check('planGuided：預設基礎、可開始；偏好對比與獎勵誠實擋下並說明', () => {
  const p = G.planGuided({ topic: 'lm', abilities: ['think'] });
  assert.strictEqual(p.ok, true);
  assert.strictEqual(p.startBlocked, null);
  assert.deepStrictEqual(p.objectives, ['sft']);
  const d = G.planGuided({ topic: 'lm', methods: ['dpo'] });
  assert.ok(/還沒接上/.test(d.startBlocked));
  assert.strictEqual(G.planGuided({ topic: 'lm', methods: ['bogus'] }).ok, false);
});
check('專家混合是獨立的勾：routeWired 由核心帶出（目前 false，附誠實說明）；沒勾就沒有', () => {
  const m = G.planGuided({ topic: 'lm', moe: true });
  assert.strictEqual(m.routeWired, false);
  assert.ok(m.moe && m.moe.experts === 2);
  assert.ok(m.notes.some((x) => /不是專家混合/.test(x)));
  const n = G.planGuided({ topic: 'lm' });
  assert.strictEqual(n.moe, null);
  assert.strictEqual(n.routeWired, true);
});
check('專家混合依伺服器能力：只有 cpu-py 通 → 路由已接、後端改 cpu-py 並說明；兩者都沒有 → 未接', () => {
  const a = G.planGuided({ topic: 'lm', moe: true, caps: { moe: { cpuPy: true, cudaweb: false } } });
  assert.strictEqual(a.routeWired, true); assert.strictEqual(a.backend, 'cpu-py');
  assert.ok(a.notes.some((x) => /只有處理器/.test(x)));
  const b = G.planGuided({ topic: 'lm', moe: true, caps: { moe: { cpuPy: false, cudaweb: false } } });
  assert.strictEqual(b.routeWired, false); assert.strictEqual(b.backend, 'cudaweb');
  const c = G.planGuided({ topic: 'lm', moe: true, caps: { moe: { cpuPy: true, cudaweb: true } } });
  assert.strictEqual(c.backend, 'cudaweb');
  assert.ok(/處理器/.test(G.summaryLine(a, { gpu: true })));
});
check('看圖說話：說明合成影像與最小視覺編碼器，格式 vlm', () => {
  const p = G.planGuided({ topic: 'vlm' });
  assert.strictEqual(p.format, 'vlm');
  assert.ok(p.notes.some((x) => /最小視覺編碼器/.test(x) && /合成/.test(x)));
});
check('組合格式的一筆：順序為 系統→使用者→助理（思考＋呼叫）→工具結果→助理（最後回答）', () => {
  const r = G.buildRecord('think_toolcall', { question: '3 加 4？', think: '加法', call: { name: 'add', arguments: { a: 3, b: 4 } }, result: '7', answer: '等於 7。' });
  assert.strictEqual(r.ok, true);
  const roles = r.record.messages.map((m) => m.role);
  assert.deepStrictEqual(roles, ['system', 'user', 'assistant', 'tool', 'assistant']);
  assert.strictEqual(r.record.messages[2].content, '<think>加法</think><tool_call>{"name":"add","arguments":{"a":3,"b":4}}</tool_call>');
  assert.strictEqual(r.record.messages[4].content, '等於 7。');
});
check('同時勾兩個能力：遮罩只計助理自己寫的（思考、呼叫、最後回答），不計使用者提示、工具結果、工具清單', () => {
  const r = G.buildRecord('think_toolcall', { question: '使用者提示甲', think: '思考乙', call: { name: 'add', arguments: { a: 3, b: 4 } }, result: '工具結果丙', answer: '最後回答丁' });
  const txt = countedText(r.record);
  ['思考乙', '"name":"add"', '最後回答丁'].forEach((x) => assert.ok(txt.indexOf(x) >= 0, '應計入：' + x + ' 實際：' + txt));
  ['使用者提示甲', '工具結果丙', 'get_weather'].forEach((x) => assert.ok(txt.indexOf(x) < 0, '不應計入：' + x));
});
check('預覽段落與打包遮罩同規則：只有助理的內容 counted', () => {
  const r = G.buildRecord('think_toolcall', { question: '問', think: '想', call: { name: 'add', arguments: { a: 1, b: 2 } }, result: '3', answer: '答' }).record;
  const segs = G.previewSegments(r);
  const real = segs.filter((s) => s.counted).map((s) => s.text).join('|');
  assert.strictEqual(real, '<think>想</think><tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>|答');
  assert.ok(segs.filter((s) => !s.counted).every((s) => s.label || ['問', '3'].indexOf(s.text) >= 0 || /tools/.test(s.text)));
  const seg2 = LFD.segmentsOf(r).filter((s) => s.counted).map((s) => s.text.replace(/\n$/, '')).join('|');
  assert.strictEqual(real, seg2);
});
check('各格式的內建範例：每個主題各一組、都有資料、逐行檢查全部通過', () => {
  ['chat', 'think_answer', 'toolcall', 'think_toolcall', 'vlm'].forEach((f) => {
    const recs = G.sampleRecords(f); assert.ok(recs.length >= 5, f + ' 範例太少');
    const v = G.validateJsonl(G.toJsonl(recs), f);
    assert.strictEqual(v.errors.length, 0, f + '：' + JSON.stringify(v.errors)); assert.strictEqual(v.count, recs.length);
  });
});
check('內建範例能被訓練資料打包（每筆都至少有一個窗口、計損失位置存在）；看圖說話帶整數影像種子', () => {
  ['think_toolcall', 'vlm'].forEach((f) => {
    const r = LFD.rowsFromJsonl(G.toJsonl(G.sampleRecords(f)), 48, 258);
    assert.ok(r.rows.length >= 6 && r.skipped === 0, f);
    if (f === 'vlm') assert.ok(r.images.every((x) => Number.isInteger(x)));
  });
});
check('逐行檢查：壞 JSON、缺助理、缺思考標籤、缺工具結果、看圖缺種子，都指出第幾行', () => {
  const good = JSON.stringify(G.sampleRecords('think_toolcall')[0]);
  const t = [good, '{壞掉', JSON.stringify({ messages: [{ role: 'user', content: 'x' }] }), '', good].join('\n');
  const v = G.validateJsonl(t, 'think_toolcall');
  assert.strictEqual(v.count, 2);
  assert.deepStrictEqual(v.errors.map((e) => e.line), [2, 3]);
  const noThink = JSON.stringify(G.sampleRecords('toolcall')[0]);
  assert.strictEqual(G.validateJsonl(noThink, 'think_toolcall').errors[0].line, 1);
  const noTool = JSON.stringify(G.sampleRecords('think_toolcall')[0].messages.filter ? { messages: G.sampleRecords('think_toolcall')[0].messages.filter((m) => m.role !== 'tool') } : {});
  assert.ok(/工具結果/.test(G.validateJsonl(noTool, 'think_toolcall').errors[0].message));
  assert.ok(/image/.test(G.validateJsonl(JSON.stringify({ messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }] }), 'vlm').errors[0].message));
});
check('一筆一筆填：缺欄位指出缺什麼；看圖說話影像種子預設 0', () => {
  assert.ok(/問題/.test(G.buildRecord('chat', { answer: 'a' }).error));
  assert.ok(/思考/.test(G.buildRecord('think_answer', { question: 'q', answer: 'a' }).error));
  assert.ok(/JSON/.test(G.buildRecord('toolcall', { question: 'q', answer: 'a', call: '{壞', result: 'r' }).error));
  assert.strictEqual(G.buildRecord('vlm', { question: 'q', answer: 'a' }).record.image, 0);
});
check('摘要一行：標明這台是否有 GPU，沒量過不寫時間數字', () => {
  const p = G.planGuided({ topic: 'lm', abilities: ['think', 'tool'] });
  const s = G.summaryLine(p, { gpu: null });
  assert.ok(/語言模型/.test(s) && /步/.test(s) && /還沒確認/.test(s));
  assert.ok(!/\d+\s*(秒|分鐘|毫秒|ms)/.test(s));
  assert.ok(/偵測到 GPU/.test(G.summaryLine(p, { gpu: true })));
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
