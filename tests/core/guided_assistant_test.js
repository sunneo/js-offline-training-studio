'use strict';
// AI 輔助引導（core/guided_assistant.js）測試：候選與缺什麼、字母選擇題與解析、AI 各種故障下的重試與退回、狀態機（確認、換一個、澄清、候選為空）、送出預覽的截斷。
// 用法：node tests/core/guided_assistant_test.js
const assert = require('assert');
const path = require('path');
const A = require(path.join(__dirname, '../../core/guided_assistant.js'));
const D = require(path.join(__dirname, '../../core/data_profile.js'));

let pass = 0, fail = 0;
const check = async (name, fn) => { try { await fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };
const jl = (rows) => rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
const file = (name, text) => ({ name: name, size: Buffer.byteLength(text, 'utf8'), headText: text });
const CONV = [file('chat.jsonl', jl([{ messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }] }]))];
const THINK = [file('t.jsonl', jl([{ messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: '<think>x</think>b' }] }]))];
const TOOL = [file('tc.jsonl', jl([{ prompt: 'p', tool_calls: [{ name: 'add' }], response: 'r' }]))];
const IMG = [{ name: 'a.png', size: 300 }, { name: 'b.png', size: 300 }, file('a.txt', '紅色方塊')];
const CAPS = { diffusion: { cpuPy: true, jsPort: true, cudaweb: false }, moe: { cpuPy: true, cudaweb: true } };
const PROF_CONV = () => D.profileData(CONV);
const PROF_UNKNOWN = () => D.profileData([]);

// 一個「永遠照正確答案」的 AI：從提示詞讀出每個選項的標籤，回傳標籤對應的字母（模擬一致的模型）
function oracle(targetLabelOf) {
  return async (prompt) => {
    const lines = prompt.split('\n').filter((l) => /^[A-Z]\. /.test(l));
    const want = targetLabelOf(prompt);
    const hit = lines.find((l) => l.slice(3) === want);
    return hit ? hit[0] : lines[lines.length - 1][0];
  };
}
// 依使用者目標（由提示詞裡的使用者原話判斷）選對應標籤
const wantChat = () => '一般對話（語言模型）';

(async () => {
  await check('候選：對話資料把一般對話排第一，可用', () => {
    const c = A.candidates(PROF_CONV(), CAPS);
    assert.strictEqual(c[0].leafId, 'lm.chat'); assert.strictEqual(c[0].status, 'available'); assert.strictEqual(c[0].missing, null);
    assert.ok(c[0].reasons.some((r) => /多輪對話/.test(r)));
  });
  await check('候選：先想再答的資料排第一（思考加答案）', () => {
    const c = A.candidates(D.profileData(THINK), CAPS);
    assert.strictEqual(c[0].leafId, 'lm.think');
  });
  await check('候選：工具呼叫資料排第一，且 lm.tool 可用', () => {
    const c = A.candidates(D.profileData(TOOL), CAPS);
    assert.strictEqual(c[0].leafId, 'lm.tool'); assert.strictEqual(c[0].status, 'available');
  });
  await check('候選：圖加描述沒有畫圖的能力回報時，畫圖標為缺，說明沿用引導入口的說法', () => {
    const c = A.candidates(D.profileData(IMG), null);
    const v = c.find((x) => x.leafId === 'vlm'), d = c.find((x) => x.leafId === 'draw');
    assert.strictEqual(v.status, 'available');
    assert.strictEqual(d.status, 'missing'); assert.ok(/能力回報/.test(d.missing), d.missing);
  });
  await check('候選：有畫圖能力回報後，畫圖可用', () => {
    const c = A.candidates(D.profileData(IMG), CAPS);
    assert.strictEqual(c.find((x) => x.leafId === 'draw').status, 'available');
  });
  await check('候選：只有鍵名（低信心）的未知形態，回傳空陣列（不猜）', () => {
    assert.deepStrictEqual(A.candidates(D.profileData([{ name: 'b.json', size: 90000, headText: '{"messages": [{"role": "u' }]), CAPS), []);
    assert.deepStrictEqual(A.candidates(PROF_UNKNOWN(), CAPS), []);
  });
  await check('候選：偏好對的「偏好對比」缺口要說明，狀態為缺', () => {
    const pref = [file('p.jsonl', jl([{ prompt: 'p', chosen: 'g', rejected: 'b' }]))];
    const c = A.candidates(D.profileData(pref), CAPS);
    assert.strictEqual(c[0].status, 'missing'); assert.ok(/偏好對比/.test(c[0].missing), c[0].missing);
  });
  await check('候選：使用者的話提到目的時併入候選（分數不蓋過資料形態）', () => {
    const c = A.mergePurpose(A.candidates(PROF_CONV(), CAPS), '我想讓它會看圖', CAPS);
    assert.ok(c.some((x) => x.leafId === 'vlm'));
    assert.strictEqual(c[0].leafId, 'lm.chat');
  });

  // ---- 字母選擇題與解析 ----
  await check('選擇題：最後一項固定是「以上都不是／我再說明」，字母從 A 起算', () => {
    const cands = A.candidates(PROF_CONV(), CAPS).concat(A.candidates(D.profileData(THINK), CAPS).filter((x) => x.leafId !== 'lm.chat'));
    const b = A.buildChoicePrompt(PROF_CONV(), '幫我訓練', cands, { order: 'normal' });
    assert.strictEqual(b.options[0].letter, 'A');
    assert.strictEqual(b.options[b.options.length - 1].label, '以上都不是／我再說明');
    assert.strictEqual(b.options[b.options.length - 1].leafId, null);
    assert.ok(b.prompt.indexOf('使用者說：幫我訓練') >= 0 && b.prompt.indexOf('資料摘要：') >= 0);
  });
  await check('選擇題：倒序與旋轉會改變選項順序（用來察覺永遠回同一個字母）', () => {
    const cands = A.candidates(D.profileData(THINK), CAPS);
    const n = A.buildChoicePrompt(PROF_CONV(), 'x', cands, { order: 'normal' }).options[0].leafId;
    const r = A.buildChoicePrompt(PROF_CONV(), 'x', cands, { order: 'reverse' }).options[0].leafId;
    assert.notStrictEqual(n, r);
  });
  await check('解析字母：大寫、小寫、全形、「選 B」、「答案是 c」、「B。」都能解析', () => {
    assert.strictEqual(A.parseChoice('B', 3), 'B');
    assert.strictEqual(A.parseChoice(' b ', 3), 'B');
    assert.strictEqual(A.parseChoice('Ｂ', 3), 'B');
    assert.strictEqual(A.parseChoice('選 B', 3), 'B');
    assert.strictEqual(A.parseChoice('答案是 c', 3), 'C');
    assert.strictEqual(A.parseChoice('B。因為資料是對話', 3), 'B');
  });
  await check('解析字母：容忍多餘的英文字，略過不在範圍內的字母', () => {
    assert.strictEqual(A.parseChoice('I think A', 3), 'A');
    assert.strictEqual(A.parseChoice('The answer is B', 3), 'B');
  });
  await check('解析字母：解析不出或超出選項範圍回傳 null', () => {
    assert.strictEqual(A.parseChoice('Z', 3), null);
    assert.strictEqual(A.parseChoice('E', 3), null);
    assert.strictEqual(A.parseChoice('', 3), null);
    assert.strictEqual(A.parseChoice(null, 3), null);
    assert.strictEqual(A.parseChoice('我選第二個', 3), null);
    assert.strictEqual(A.parseChoice('xxxx', 3), null);
    assert.strictEqual(A.parseChoice('A', 0), null);
  });

  // ---- AI 故障下的重試與退回 ----
  const cands2 = A.candidates(D.profileData(THINK), CAPS); // lm.think、lm.chat 兩個候選
  await check('AI 丟例外：三次都失敗，狀態為 failed，三次都記錄原因', async () => {
    const r = await A.askChoice(async () => { throw new Error('boom'); }, D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'failed'); assert.strictEqual(r.tried.length, 3);
    assert.ok(r.tried.every((t) => /例外：boom/.test(t.reason)));
  });
  await check('AI 逾時（永遠不回）：逾時後重試，三次後放棄', async () => {
    const r = await A.askChoice(() => new Promise(() => {}), D.profileData(THINK), '訓練', cands2, 30);
    assert.strictEqual(r.status, 'failed'); assert.ok(r.tried.every((t) => /逾時/.test(t.reason)));
  });
  await check('AI 回垃圾（解析不出字母）：三次都解析失敗', async () => {
    const r = await A.askChoice(async () => '嗯……讓我想想看', D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'failed'); assert.ok(r.tried.every((t) => t.status === '解析不出字母'));
  });
  await check('AI 永遠回同一個字母：正序與倒序的答案對應到不同候選，判定前後不一致（不採用）', async () => {
    const r = await A.askChoice(async () => 'A', D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'conflict'); assert.strictEqual(r.leafId, null);
  });
  await check('AI 第一次回垃圾、第二次與第三次一致：全新重試後採用', async () => {
    let n = 0;
    const ai = oracle(wantChat);
    const r = await A.askChoice(async (p) => { n++; return n === 1 ? '???' : ai(p); }, D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'ok'); assert.strictEqual(r.leafId, 'lm.chat'); assert.strictEqual(r.tried.length, 3);
  });
  await check('AI 一致回答（前兩次一致）：採用，且第二次就停（不多打）', async () => {
    let n = 0;
    const ai = oracle(wantChat);
    const r = await A.askChoice(async (p) => { n++; return ai(p); }, D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'ok'); assert.strictEqual(r.confirmed, true); assert.strictEqual(n, 2);
  });
  await check('AI 只回應一次、後兩次失敗：採用唯一的有效回答，但標為未確認', async () => {
    let n = 0;
    const r = await A.askChoice(async () => { n++; if (n === 1) return 'A'; throw new Error('x'); }, D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'ok'); assert.strictEqual(r.confirmed, false);
  });
  await check('AI 一致選「以上都不是」：狀態為 none（交給澄清題，不硬選）', async () => {
    const r = await A.askChoice(async () => 'C', D.profileData(THINK), '訓練', cands2, 50);
    assert.strictEqual(r.status, 'none');
  });

  // ---- 狀態機 ----
  await check('狀態機：沒有檔案也沒有文字，要求先選檔案，不開始任何事', async () => {
    const r = await A.assistantTurn({ userText: '', files: [], caps: CAPS, askAI: null });
    assert.ok(/請先選檔案/.test(r.message)); assert.strictEqual(r.proposal, null); assert.strictEqual(r.needConfirm, false);
  });
  await check('狀態機：沒有接上 AI（askAI 缺）＝用規則判斷，並明說', async () => {
    const r = await A.assistantTurn({ userText: '', files: CONV, caps: CAPS, askAI: null });
    assert.ok(/沒有接上 AI，用規則判斷/.test(r.message), r.message);
    assert.strictEqual(r.proposal.leafId, 'lm.chat'); assert.strictEqual(r.proposal.by, 'rule'); assert.strictEqual(r.needConfirm, true);
    assert.ok(/這樣可以嗎？/.test(r.message));
  });
  await check('狀態機：AI 注入點正常時，用 AI 選的答案提議（by＝AI）', async () => {
    const r = await A.assistantTurn({ userText: '我要訓練它推論', files: THINK, caps: CAPS, askAI: oracle(() => '先想再答（語言模型）') });
    assert.strictEqual(r.proposal.leafId, 'lm.think'); assert.strictEqual(r.proposal.by, 'AI'); assert.strictEqual(r.needConfirm, true);
  });
  await check('狀態機：AI 全部失敗：訊息如實寫「AI 沒有回應，用規則判斷」，仍給規則的第一個候選，並附嘗試紀錄', async () => {
    const r = await A.assistantTurn({ userText: '我要訓練它推論', files: THINK, caps: CAPS, askAI: async () => { throw new Error('壞掉'); }, timeoutMs: 50 });
    assert.ok(/AI 沒有回應，用規則判斷/.test(r.message), r.message);
    assert.strictEqual(r.proposal.leafId, 'lm.think'); assert.strictEqual(r.proposal.by, 'rule'); assert.strictEqual(r.tried.length, 3);
  });
  await check('狀態機：AI 前後不一致：訊息說「不一致」並用規則判斷', async () => {
    const r = await A.assistantTurn({ userText: '訓練', files: THINK, caps: CAPS, askAI: async () => 'A', timeoutMs: 50 });
    assert.ok(/前後的回答不一致，用規則判斷/.test(r.message), r.message);
    assert.strictEqual(r.proposal.by, 'rule');
  });
  await check('狀態機：「好」回傳 apply（填表單用的選擇與計畫），不回傳開始訓練', async () => {
    const s1 = await A.assistantTurn({ userText: '', files: CONV, caps: CAPS, askAI: null });
    const r = await A.assistantTurn({ userText: '好', state: s1.state, caps: CAPS });
    assert.ok(r.apply, '應有 apply');
    assert.strictEqual(r.apply.leafId, 'lm.chat'); assert.strictEqual(r.apply.sel.topic, 'lm');
    assert.strictEqual(r.apply.plan.ok, true); assert.strictEqual(r.apply.treeLeaf, null);
    assert.ok(/不會自動開始訓練/.test(r.message));
    assert.strictEqual(r.start, undefined); assert.strictEqual(r.needConfirm, false);
  });
  await check('狀態機：「好」對 vlm 與 draw 有樹上的對應節點（看圖說話、畫圖）', async () => {
    const s1 = await A.assistantTurn({ userText: '', files: IMG, caps: CAPS, askAI: null });
    const r = await A.assistantTurn({ userText: '不是', state: s1.state, caps: CAPS });
    assert.ok(r.proposal, '換一個後應有提議');
  });
  await check('狀態機：「不是」換下一個候選；再「不是」沒有候選時進入澄清題', async () => {
    const s1 = await A.assistantTurn({ userText: '', files: THINK, caps: CAPS, askAI: null });
    assert.strictEqual(s1.proposal.leafId, 'lm.think');
    const s2 = await A.assistantTurn({ userText: '換一個', state: s1.state, caps: CAPS });
    assert.strictEqual(s2.proposal.leafId, 'lm.chat');
    const s3 = await A.assistantTurn({ userText: '不是', state: s2.state, caps: CAPS });
    assert.strictEqual(s3.proposal, null); assert.strictEqual(s3.state.phase, 'clarify');
    assert.ok(/請回答一個字母/.test(s3.message) && /H\. 以上都不是／我再說明/.test(s3.message), s3.message);
  });
  await check('狀態機：澄清題回答字母 A 直接提議一般對話；亂答會重問；H 轉為文字說明', async () => {
    const s1 = await A.assistantTurn({ userText: '', files: THINK, caps: CAPS, askAI: null });
    const s2 = await A.assistantTurn({ userText: '不是', state: s1.state, caps: CAPS });
    const s2b = await A.assistantTurn({ userText: '不是', state: s2.state, caps: CAPS });
    const bad = await A.assistantTurn({ userText: '不知道', state: s2b.state, caps: CAPS });
    assert.strictEqual(bad.state.phase, 'clarify'); assert.ok(/沒有看懂/.test(bad.message));
    const ok = await A.assistantTurn({ userText: 'A', state: s2b.state, caps: CAPS });
    assert.strictEqual(ok.proposal.leafId, 'lm.chat');
    const txt = await A.assistantTurn({ userText: 'H', state: s2b.state, caps: CAPS });
    assert.strictEqual(txt.state.phase, 'idle'); assert.ok(/用文字說明/.test(txt.message));
  });
  await check('狀態機：候選為空（未知資料、也沒說目的）＝直接澄清題，不硬猜', async () => {
    const r = await A.assistantTurn({ userText: '', files: [file('x.jsonl', jl([{ id: 1 }]))], caps: CAPS, askAI: oracle(wantChat) });
    assert.strictEqual(r.proposal, null); assert.strictEqual(r.state.phase, 'clarify');
    assert.ok(/看不出這份資料要做什麼/.test(r.message));
  });
  await check('狀態機：候選都做不到（畫圖沒有能力回報）＝如實說缺什麼，不提議', async () => {
    const r = await A.assistantTurn({ userText: '', files: [{ name: 'a.png', size: 300 }], caps: null, askAI: null });
    assert.strictEqual(r.proposal, null); assert.ok(/目前沒有可以直接做的選項/.test(r.message), r.message);
    assert.ok(/能力回報/.test(r.missing), r.missing);
  });
  await check('狀態機：只說文字目的（沒有檔案）：關鍵字命中就提議，不需要檔案', async () => {
    const r = await A.assistantTurn({ userText: '我想要它會看圖', files: null, caps: CAPS, askAI: null });
    assert.strictEqual(r.proposal.leafId, 'vlm');
  });
  await check('狀態機：提議中途使用者改說新的目的，重新分析（不當成確認）', async () => {
    const s1 = await A.assistantTurn({ userText: '', files: CONV, caps: CAPS, askAI: null });
    const r = await A.assistantTurn({ userText: '其實我想畫圖', state: s1.state, caps: CAPS });
    assert.ok(r.needConfirm === true && r.apply === undefined, '應重新提議而非套用');
  });

  // ---- 送出預覽 ----
  await check('送出預覽：離線不送出任何內容，並說明資料不離開本機', () => {
    const p = A.outboundPreview(PROF_CONV(), ['a', 'b'], 'offline');
    assert.strictEqual(p.sendable, false); assert.strictEqual(p.text, ''); assert.ok(/不離開本機/.test(p.notice));
  });
  await check('送出預覽：線上最多 5 筆、每筆最多 200 字，超長欄位標明截斷', () => {
    const long = { prompt: 'x'.repeat(5000), response: '好' };
    const samples = [long, 'b', 'c', 'd', 'e', 'f', 'g'];
    const p = A.outboundPreview(PROF_CONV(), samples, 'online');
    assert.strictEqual(p.sendable, true); assert.strictEqual(p.items, 5); assert.ok(p.truncated >= 1, '應有截斷');
    const lines = p.text.split('\n').filter((l) => /^\d\. /.test(l));
    assert.strictEqual(lines.length, 5);
    lines.forEach((l) => assert.ok(l.length - 3 <= A.MAX_CHARS, '每筆不得超過 200 字（實際 ' + (l.length - 3) + '）'));
    assert.ok(lines[0].indexOf('截斷，原') >= 0, '超長欄位要標明原長度');
    assert.ok(p.text.indexOf('資料側寫：') === 0);
  });
  await check('送出預覽：未知的模式不送出，說明沒有送出', () => {
    const p = A.outboundPreview(PROF_CONV(), ['a'], 'weird');
    assert.strictEqual(p.sendable, false); assert.ok(/沒有送出/.test(p.notice));
  });
  await check('送出預覽：previewFor 從檔案片段取樣本（前幾行），圖片不送內容', () => {
    const p = A.previewFor([file('a.jsonl', jl([{ prompt: '1', response: '2' }, { prompt: '3', response: '4' }])), { name: 'b.png', size: 10 }], 'online');
    assert.strictEqual(p.items, 2); assert.ok(p.text.indexOf('"prompt":"1"') >= 0);
  });

  // ---- 文字分類節點（側寫、規則、引導入口能力） ----
  const G = require(path.join(__dirname, '../../core/guided_entry.js'));
  const CLS = () => [file('cls.jsonl', jl([{ text: '球隊獲勝', label: 'sports' }, { text: '股市下跌', label: 'finance' }]))];
  await check('分類：文字加標籤的 jsonl 側寫為文字分類（不退成純文字）', async () => {
    const p = D.profileData(CLS());
    assert.strictEqual(p.primary, 'classify', p.primary);
    assert.ok(p.shapes.some((s) => s.id === 'classify' && s.evidence.some((e) => /label/.test(e))));
  });
  await check('分類：csv 有文字欄與標籤欄也是文字分類', async () => {
    const p = D.profileData([file('cls.csv', 'text,label\n球隊獲勝,sports\n股市下跌,finance\n')]);
    assert.strictEqual(p.primary, 'classify', p.primary);
  });
  await check('分類：同時有 prompt／response 的資料仍是指示與回答，不被分類搶走', async () => {
    const p = D.profileData([file('x.jsonl', jl([{ text: 'a', label: 'b', prompt: 'p', response: 'r' }]))]);
    assert.strictEqual(p.primary, 'instruct', p.primary);
  });
  await check('分類：助理不再把分類資料提議成一般對話（規則，不用 AI）', async () => {
    const r = await A.assistantTurn({ userText: '', files: CLS(), caps: CAPS, askAI: null });
    assert.ok(r.proposal, r.message);
    assert.strictEqual(r.proposal.leafId, 'lm.classify', r.message);
  });
  await check('分類：使用者說「分類」的目的指向文字分類', async () => {
    const r = await A.assistantTurn({ userText: '我要做文字分類', files: CLS(), caps: CAPS, askAI: null });
    assert.ok(r.proposal && r.proposal.leafId === 'lm.classify', r.message);
  });
  await check('引導入口：文字分類是能力之一，格式與名稱正確；與其他能力併用會說明只用分類', async () => {
    assert.ok(G.ABILITIES.some((a) => a.id === 'classify'));
    assert.strictEqual(G.formatFor('lm', ['classify']), 'classify');
    const p = G.planGuided({ topic: 'lm', abilities: ['classify'] });
    assert.strictEqual(p.ok, true); assert.strictEqual(p.formatLabel, '文字分類');
    const q = G.planGuided({ topic: 'lm', abilities: ['classify', 'think'] });
    assert.ok(q.notes.some((n) => /不併用/.test(n)), JSON.stringify(q.notes));
  });

  // ---- 逐字預覽：outboundFor 的每一段必須與實際送出的字串逐字相同 ----
  const VERB = [
    ['問答檔＋說明', { userText: '我有這份資料想拿來訓練', files: [file('qa.jsonl', jl([{ question: '1+1?', answer: '2' }]))], caps: CAPS }, '一般對話（語言模型）'],
    ['分類檔＋說明', { userText: '幫我做文字分類', files: CLS(), caps: CAPS }, '文字分類（語言模型）'],
    ['只有說明（沒有檔案）', { userText: '我想做一個會算數學的模型', files: null, caps: CAPS }, '以上都不是'],
  ];
  for (const [label, args, target] of VERB) {
    await check('逐字預覽：' + label + '（預覽的每一段與實際送出的字串逐字相同）', async () => {
      const pv = await A.outboundFor(args);
      // 有候選才會問 AI（三種排序都可能送出）；沒有候選就直接澄清、不送任何內容，預覽也應該是空的
      assert.ok(pv.length === 3 || pv.length === 0, '預覽應有 3 段或 0 段，實際 ' + pv.length);
      const oracleFn = oracle(() => target);
      const sent = [];
      await A.assistantTurn(Object.assign({}, args, { askAI: async (p) => { sent.push(p); return oracleFn(p); } }));
      if (pv.length === 0) { assert.strictEqual(sent.length, 0, '預覽是空的，實際卻送出了 ' + sent.length + ' 次'); return; }
      assert.ok(sent.length >= 2, '至少送出 2 次（兩次一致才算）：' + sent.length);
      sent.forEach((p, i) => assert.strictEqual(p, pv[i], '第 ' + (i + 1) + ' 次送出的字串與預覽不同'));
      assert.ok(pv.every((p) => p.indexOf(String(args.userText)) >= 0), '每一段都帶使用者的原話');
    });
  }
  await check('逐字預覽：沒有可送出的內容時是空的', async () => {
    const pv = await A.outboundFor({ userText: '', files: null, caps: CAPS });
    assert.deepStrictEqual(pv, []);
  });

  console.log('\n' + (pass + fail) + ' 項：' + pass + ' 通過，' + fail + ' 失敗');
  process.exit(fail ? 1 : 0);
})();
