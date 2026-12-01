'use strict';
// 引導入口核心（純函式）測試：樹、選擇結果、思考加答案格式。用法：node tests/core/guided_entry_test.js
const assert = require('assert');
const path = require('path');
const G = require(path.join(__dirname, '../../core/guided_entry.js'));

let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };

check('樹：三個頂層分支（LLM、VLM、Diffusion），LLM 底下有推理與 MoE／function call', () => {
  const ids = G.listNodes(G.TREE).map((n) => n.id);
  ['llm', 'llm.reason', 'llm.moe_tool', 'vlm', 'diffusion'].forEach((x) => assert.ok(ids.indexOf(x) >= 0, '缺 ' + x));
});
check('LLM → 推理、LLM → MoE 與 function call、VLM、Diffusion 都是 available；沒有可用的葉節點就必須說明缺什麼', () => {
  const leaves = G.listNodes(G.TREE).filter((n) => n.leaf);
  const avail = leaves.filter((n) => n.status === 'available').map((n) => n.id);
  assert.deepStrictEqual(avail, ['llm.reason', 'llm.moe_tool', 'vlm', 'diffusion']);
  leaves.filter((n) => n.status !== 'available').forEach((n) => assert.ok(n.missing && n.missing.indexOf('尚未提供') === 0, n.id + ' 沒有缺項說明'));
});
check('plan(diffusion)：走通，格式 diffusion，說明移植自 diffusers v0.35.2 的 PixArt、資料要圖配文字、沒有文字就不依文字（誠實）', () => {
  const p = G.plan('diffusion');
  assert.strictEqual(p.ok, true);
  assert.strictEqual(p.format, 'diffusion');
  assert.ok(/移植自 diffusers v0.35.2/.test(p.note) && /PixArt/.test(p.note) && !/自己的引擎|自寫/.test(p.note) && /輸入一句話/.test(p.note) && /沒有描述就只能畫不依文字的圖/.test(p.note) && !/還不能依文字畫/.test(p.note));
});
check('plan(llm.reason)：ok，預設格式 think_answer、後端 auto、目標 sft', () => {
  const p = G.plan('llm.reason');
  assert.strictEqual(p.ok, true);
  assert.strictEqual(p.format, 'think_answer');
  assert.strictEqual(p.backend, 'auto');
  assert.deepStrictEqual(p.objectives, ['sft']);
  assert.strictEqual(p.train.steps, 2);
});
check('plan 可指定目標（grpo、dpo）與後端；未知目標被濾掉；全部未知則報錯', () => {
  const p = G.plan('llm.reason', { objectives: ['dpo', 'grpo', 'bogus'], backend: 'cpu-py' });
  assert.deepStrictEqual(p.objectives, ['dpo', 'grpo']);
  assert.strictEqual(p.backend, 'cpu-py');
  const bad = G.plan('llm.reason', { objectives: ['bogus'] });
  assert.strictEqual(bad.ok, false);
});
check('plan(vlm)：走通，標明最小視覺編碼器與合成影像（誠實）', () => {
  const p = G.plan('vlm');
  assert.strictEqual(p.ok, true);
  assert.ok(/最小視覺編碼器/.test(p.note));
  assert.ok(/合成/.test(p.note));
});
check('plan(moe)：走通，格式為 toolcall，並標明 MoE 尚未接進訓練路由', () => {
  const p = G.plan('llm.moe_tool');
  assert.strictEqual(p.ok, true);
  assert.strictEqual(p.format, 'toolcall');
  assert.deepStrictEqual(p.moe, { experts: 2, k: 1, aux: 0.01 });
  assert.strictEqual(p.routeWired, false);
  assert.ok(/尚未接上訓練路由/.test(p.note));
});
check('plan：不存在的節點、非葉節點都回錯誤（不猜）', () => {
  assert.strictEqual(G.plan('nope').ok, false);
  assert.strictEqual(G.plan('llm').ok, false);
  assert.ok(/最後一層/.test(G.plan('llm').error));
});
check('思考加答案：格式化後可解析回同樣的 think 與 answer', () => {
  const s = G.formatThinkAnswer('先算 2+3，得 5。', '答案是 5');
  assert.strictEqual(s, '<think>先算 2+3，得 5。</think>答案是 5');
  assert.deepStrictEqual(G.parseThinkAnswer(s), { think: '先算 2+3，得 5。', answer: '答案是 5' });
});
check('思考為空字串仍保留標籤；缺標籤或標籤不在開頭就回 null（不猜）', () => {
  assert.deepStrictEqual(G.parseThinkAnswer(G.formatThinkAnswer('', '5')), { think: '', answer: '5' });
  assert.strictEqual(G.parseThinkAnswer('答案 5'), null);
  assert.strictEqual(G.parseThinkAnswer('前面 <think>x</think>5'), null);
});
check('思考內容可含換行與多段', () => {
  const s = G.formatThinkAnswer('第一步\n第二步', '答');
  assert.strictEqual(G.parseThinkAnswer(s).think, '第一步\n第二步');
});

check('思考加答案的資料列：打包後，助理內容（思考＋答案）全部計損失，使用者提示不計（沿用 SFT 遮罩）', () => {
  const LFD = require(path.join(__dirname, '../../core/llm_full_data.js'));
  const asst = G.formatThinkAnswer('想一下', '答案甲');
  const line = JSON.stringify({ messages: [{ role: 'user', content: '問題乙' }, { role: 'assistant', content: asst }] });
  const r = LFD.rowsFromJsonl(line, 80, 258);
  assert.strictEqual(r.rows.length, 1);
  const w = r.rows[0], mk = r.masks[0];
  // 把被計入的目標位元組還原成文字，應該正好是「<think>…</think>答案」加上換行與 EOS
  const counted = [];
  for (let t = 0; t < mk.length; t++) if (mk[t] === 1 && w[t + 1] < 256) counted.push(w[t + 1]);
  const text = Buffer.from(counted).toString('utf8');
  assert.ok(text.indexOf(asst) >= 0, '計入的文字應含整段助理內容：' + JSON.stringify(text));
  assert.ok(text.indexOf('問題乙') < 0, '使用者提示不應被計入');
});

console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
process.exitCode = fail ? 1 : 0;
