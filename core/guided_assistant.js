(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaGuideAssistant = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// AI 輔助引導（第一階段，純函式、沒有 DOM）：從資料側寫推出引導入口的候選，用封閉選擇題問 AI（注入點），失敗就全新重試，仍失敗就用規則判斷並明說。
// 只負責「提議」與「填好」，絕對不開始訓練。使用者回「好」才回傳 apply，由畫面把引導入口選到那個葉節點。
// 規則與 guided_entry.js 的 planGuided() 一致：缺什麼就如實說缺什麼，不假裝。

function DP() { return (typeof module === 'object' && module.exports) ? require('./data_profile.js') : (typeof self !== 'undefined' ? self : globalThis).FaDataProfile; }
function GE() { return (typeof module === 'object' && module.exports) ? require('./guided_entry.js') : (typeof self !== 'undefined' ? self : globalThis).FaGuidedEntry; }

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const MAX_TRIES = 3;
const ORDERS = ['normal', 'reverse', 'rotate']; // 三次嘗試的選項順序：正序、倒序、旋轉（用來察覺「永遠回同一個字母」）
const MAX_SAMPLES = 5, MAX_CHARS = 200, FIELD_CHARS = 120;
const CONF_MUL = { high: 1, mid: 0.8, low: 0.4 };
const CONF_TEXT = { high: '高信心', mid: '中信心', low: '低信心' };

// 葉節點（主題加能力）。sel 是 planGuided() 的輸入；訓練方式固定用「基礎」（目前唯一接上的方式）。
const LEAVES = [
  { id: 'lm.chat', label: '一般對話（語言模型）', sel: { topic: 'lm', abilities: [] } },
  { id: 'lm.think', label: '先想再答（語言模型）', sel: { topic: 'lm', abilities: ['think'] } },
  { id: 'lm.tool', label: '會用工具（語言模型）', sel: { topic: 'lm', abilities: ['tool'] } },
  { id: 'lm.think_tool', label: '先想再用工具再答（語言模型）', sel: { topic: 'lm', abilities: ['think', 'tool'] } },
  { id: 'lm.classify', label: '文字分類（語言模型）', sel: { topic: 'lm', abilities: ['classify'] } },
  { id: 'vlm', label: '看圖說話', sel: { topic: 'vlm', abilities: [] } },
  { id: 'draw', label: '畫圖', sel: { topic: 'draw', abilities: [] } },
];
const LEAF_BY_ID = {}; LEAVES.forEach((l, i) => { LEAF_BY_ID[l.id] = Object.assign({ order: i }, l); });
// 畫面的引導樹只認得這幾個葉節點；其餘組合只有 planGuided() 認得。
const TREE_OF = { 'lm.think': 'llm.reason', vlm: 'vlm', draw: 'diffusion' };

// 形態 → [葉節點, 分數, 理由, （可選）缺的條件]
const RULES = {
  conversation: [['lm.chat', 3, '資料是多輪對話（messages 含 role 與 content），適合一般對話訓練']],
  instruct: [['lm.chat', 3, '資料是一問一答（指示與回答），適合一般對話訓練']],
  preference: [['lm.chat', 2, '資料是偏好對（chosen 與 rejected）', '偏好對比的訓練路由尚未接上，目前只能用「基礎」照範例學']],
  // 格式標記比一般形態更具體，所以工具呼叫與思考標記的分數高於對話（4 對 3），不會被字母順序壓過
  toolcall: [['lm.tool', 4, '資料含工具呼叫，適合會用工具的訓練'], ['lm.think_tool', 2, '工具呼叫資料若也要先想再答，要同時選兩者']],
  think: [['lm.think', 4, '助理內容含思考標記，適合先想再答'], ['lm.chat', 1, '也可當一般對話，但不學思考格式']],
  captioned_image: [['vlm', 3, '資料是圖加描述，適合看圖說話'], ['draw', 2, '圖配文字可以用來訓練畫圖（最小版）']],
  // 文字加標籤是分類資料：不能再被提議成一般對話（先前會退到 plain_text → 一般對話）
  classify: [['lm.classify', 4, '資料是文字加類別標籤，適合文字分類訓練'], ['lm.chat', 1, '也可當一般對話，但不學分類的標籤']],
  plain_text: [['lm.chat', 2, '資料是一般文字，沒有問答結構，只能當一般語料，效果不保證']],
  image_only: [['draw', 2, '只有圖片沒有描述，只能畫不依文字的圖']],
};
// 使用者的話裡提到的目的（不用 AI）
const PURPOSE = [
  { re: /看圖|圖片裡|影像|圖說/, leaf: 'vlm', why: '看圖' },
  { re: /畫圖|畫出|文字生圖|圖片生成/, leaf: 'draw', why: '畫圖' },
  { re: /工具|函式|function|呼叫/i, leaf: 'lm.tool', why: '工具' },
  { re: /思考|先想|推理|推論/, leaf: 'lm.think', why: '先想再答' },
  { re: /分類|類別|標籤|歸類/, leaf: 'lm.classify', why: '分類' },
  { re: /對話|聊天|問答/, leaf: 'lm.chat', why: '對話' },
];
const AGREE = /^\s*(好|是|對|可以|確認|沒問題|ok|yes)/i;
const REJECT = /(不是|不對|不好|不行|不要|換|錯|否)/;

function availability(leaf, caps) {
  const p = GE().planGuided(Object.assign({}, leaf.sel, { methods: ['sft'], caps: caps || null }));
  if (p.ok) return { missing: null, formatLabel: p.formatLabel, flow: p.flow };
  return { missing: p.missing || p.error || '尚未提供', formatLabel: null, flow: null };
}
function candOf(leafId, score, reasons, gaps, caps) {
  const L = LEAF_BY_ID[leafId];
  const av = availability(L, caps);
  const missing = gaps.concat(av.missing ? [av.missing] : []);
  return { leafId: leafId, label: L.label, score: Math.round(score * 100) / 100, reasons: reasons, status: missing.length ? 'missing' : 'available', missing: missing.length ? missing.join('；') : null, sel: L.sel, formatLabel: av.formatLabel || null, flow: av.flow || null, order: L.order };
}

// 候選（依規則，不用 AI）：每個候選帶分數、理由、available／missing 旗標與缺的說明。依分數高到低，同分照葉節點順序。
// 形態是「未知」就回空陣列（不猜）。
function candidates(profile, caps) {
  const p = profile || {};
  const map = {};
  if (p.primary && p.primary !== 'unknown') {
    (p.shapes || []).forEach((s) => {
      const mul = CONF_MUL[s.confidence] || 0;
      (RULES[s.id] || []).forEach((r) => {
        const c = map[r[0]] || (map[r[0]] = { score: 0, reasons: [], gaps: [] });
        c.score = Math.max(c.score, r[1] * mul);
        c.reasons.push('「' + s.label + '」（' + CONF_TEXT[s.confidence] + '）：' + r[2]);
        if (r[3]) c.gaps.push(r[3]);
      });
    });
  }
  return Object.keys(map).map((id) => candOf(id, map[id].score, map[id].reasons, map[id].gaps, caps))
    .sort((a, b) => (b.score - a.score) || (a.order - b.order));
}
// 使用者的話提到的目的，併入候選（分數 1，不會蓋過資料的形態）
function mergePurpose(cands, userText, caps) {
  const t = String(userText || '');
  if (!t) return cands;
  const out = cands.slice();
  PURPOSE.forEach((k) => {
    if (!k.re.test(t)) return;
    const hit = out.find((c) => c.leafId === k.leaf);
    if (hit) { hit.score = Math.round((hit.score + 0.5) * 100) / 100; hit.reasons.push('使用者的話提到「' + k.why + '」'); }
    else { const c = candOf(k.leaf, 1, ['使用者的話提到「' + k.why + '」'], [], caps); out.push(c); }
  });
  return out.sort((a, b) => (b.score - a.score) || (a.order - b.order));
}

// 字母選擇題：選項＝候選（依 order 排序）加最後一項「以上都不是／我再說明」（leafId 為 null）
function buildChoicePrompt(profile, userText, cands, opts) {
  const order = (opts && opts.order) || 'normal';
  let list = cands.slice();
  if (order === 'reverse') list.reverse();
  else if (order === 'rotate' && list.length > 1) list = list.slice(1).concat(list.slice(0, 1));
  const options = list.map((c, i) => ({ letter: LETTERS[i], leafId: c.leafId, label: c.label }));
  options.push({ letter: LETTERS[list.length], leafId: null, label: '以上都不是／我再說明' });
  const summary = DP().summarize(profile || { byKind: {}, shapes: [], primary: 'unknown', primaryLabel: '未知' });
  const prompt = '資料摘要：' + summary + '\n使用者說：' + String(userText || '（沒有說明）') + '\n請選出最符合使用者目標的一項，只回答一個字母。\n' +
    options.map((o) => o.letter + '. ' + o.label).join('\n') + '\n答：';
  return { prompt: prompt, options: options, order: order };
}

// 從模型回覆解析字母（大小寫、全形都可以；可以有多餘文字，如「選 B」「答案是 b」「B。」）。解析不出或不在選項範圍內回傳 null。
function parseChoice(reply, n) {
  if (reply == null || !(n >= 1)) return null;
  const s = String(reply).replace(/[！-～]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xFEE0)).toUpperCase();
  const valid = LETTERS.slice(0, n);
  const pats = [/選\s*([A-Z])(?![A-Z])/, /(?:答案|答|選項|ANSWER)\s*[:：是為]?\s*\(?([A-Z])\)?(?![A-Z])/, /^\s*\(?([A-Z])\)?(?![A-Z])/];
  for (const re of pats) { const m = re.exec(s); if (m && valid.indexOf(m[1]) >= 0) return m[1]; }
  const all = /(?:^|[^A-Z])([A-Z])(?![A-Z])/g; let m;
  while ((m = all.exec(s))) if (valid.indexOf(m[1]) >= 0) return m[1];
  return null;
}

// 呼叫注入的 AI，逾時或丟例外都回傳失敗（不會卡住）
function askOnce(askAI, prompt, timeoutMs) {
  return new Promise((resolve) => {
    let done = false;
    const t = setTimeout(() => { if (!done) { done = true; resolve({ ok: false, reason: '逾時（' + timeoutMs + ' 毫秒內沒有回應）' }); } }, timeoutMs);
    Promise.resolve().then(() => askAI(prompt)).then((r) => {
      if (done) return; done = true; clearTimeout(t);
      resolve({ ok: true, text: r == null ? '' : String(r) });
    }, (e) => {
      if (done) return; done = true; clearTimeout(t);
      resolve({ ok: false, reason: '例外：' + (e && e.message ? e.message : String(e)) });
    });
  });
}
function clip(s, n) { const x = String(s == null ? '' : s); return x.length > n ? x.slice(0, n) + '…' : x; }

// 問 AI 選項。三次嘗試（正序、倒序、旋轉）；兩次以上且全部一致就採用。
// status：ok（採用 leafId）、none（AI 一致選「以上都不是」）、conflict（前後不一致）、failed（全部失敗）。
async function askChoice(askAI, profile, userText, cands, timeoutMs) {
  const tried = []; const valid = [];
  for (let i = 0; i < MAX_TRIES; i++) {
    const order = ORDERS[i];
    const built = buildChoicePrompt(profile, userText, cands, { order: order });
    const r = await askOnce(askAI, built.prompt, timeoutMs);
    const att = { attempt: i + 1, order: order };
    if (!r.ok) { tried.push(Object.assign(att, { status: '失敗', reason: r.reason })); continue; }
    const letter = parseChoice(r.text, built.options.length);
    if (!letter) { tried.push(Object.assign(att, { status: '解析不出字母', reply: clip(r.text, 40) })); continue; }
    const opt = built.options.find((o) => o.letter === letter);
    valid.push(opt.leafId);
    tried.push(Object.assign(att, { status: '成功', letter: letter, leafId: opt.leafId }));
    if (valid.length >= 2 && valid.every((v) => v === valid[0])) break;
  }
  if (!valid.length) return { status: 'failed', tried: tried, leafId: null };
  if (!valid.every((v) => v === valid[0])) return { status: 'conflict', tried: tried, leafId: null };
  if (valid[0] === null) return { status: 'none', tried: tried, leafId: null };
  return { status: 'ok', tried: tried, leafId: valid[0], confirmed: valid.length >= 2 };
}

const CLARIFY_ALL = LEAVES.map((l) => ({ leafId: l.id, label: l.label })).concat([{ leafId: null, label: '以上都不是／我再說明' }]);
function clarifyText(lead) { return lead + '\n' + CLARIFY_ALL.map((o, i) => LETTERS[i] + '. ' + o.label).join('\n') + '\n請回答一個字母。'; }
function clarifyState(profile, caps) { return { phase: 'clarify', profile: profile, caps: caps || null }; }
function idleState() { return { phase: 'idle' }; }

// 提議：回傳訊息、提議（葉節點與要填的選擇）、需要確認
function proposalResult(cand, lead, st, tried, by) {
  const fl = cand.formatLabel ? '（' + cand.formatLabel + '）' : '';
  return {
    message: lead + '，我幫你設成「' + cand.label + '」' + fl + '，這樣可以嗎？',
    proposal: { leafId: cand.leafId, by: by, options: { sel: cand.sel, formatLabel: cand.formatLabel, flow: cand.flow } },
    needConfirm: true, missing: null, tried: tried || [],
    state: { phase: 'propose', profile: st.profile, caps: st.caps || null, cands: st.cands, rejected: st.rejected || [], current: cand.leafId, by: by },
  };
}
function clarifyResult(lead, st, tried) {
  return { message: clarifyText(lead), proposal: null, needConfirm: false, missing: null, tried: tried || [], state: clarifyState(st.profile, st.caps) };
}
function applyResult(cand, st) {
  const treeLeaf = TREE_OF[cand.leafId] || null;
  return {
    message: '好，已把引導入口選成「' + cand.label + '」。接下來請選資料並按開始；助理不會自動開始訓練。',
    apply: { leafId: cand.leafId, sel: cand.sel, plan: GE().planGuided(Object.assign({}, cand.sel, { caps: st.caps || null })), treeLeaf: treeLeaf },
    proposal: null, needConfirm: false, missing: null, tried: [], state: idleState(),
  };
}

// 第一次分析（有檔案，或只有文字）
async function analyze(a, st, askAI, userText, timeoutMs) {
  const hasFiles = Array.isArray(a.files) && a.files.length > 0;
  if (!hasFiles && !(st && st.profile) && !userText) {
    return { message: '請先選檔案或資料夾，或直接說你要做什麼。', proposal: null, needConfirm: false, missing: null, tried: [], state: idleState() };
  }
  const profile = hasFiles ? DP().profileData(a.files) : (st && st.profile ? st.profile : DP().profileData([]));
  const caps = a.caps || (st && st.caps) || null;
  const cands = mergePurpose(candidates(profile, caps), userText, caps);
  const avail = cands.filter((c) => c.status === 'available');
  const st2 = { profile: profile, caps: caps, cands: cands, rejected: [] };
  if (!cands.length) return clarifyResult('我還看不出這份資料要做什麼（形態：未知）。請選一個最接近的目標：', st2, []);

  let pick = null, by = 'rule', note = null, tried = [];
  if (!askAI) note = '沒有接上 AI，用規則判斷';
  // 有 AI 且（候選多於一個，或使用者的話提供了目的）才問封閉題
  if (askAI && (cands.length > 1 || userText)) {
    const res = await askChoice(askAI, profile, userText, cands, timeoutMs);
    tried = res.tried;
    if (res.status === 'none') return clarifyResult('助理判斷你要的目標不在這幾個選項裡。', st2, tried);
    if (res.status === 'ok') {
      const c = cands.find((x) => x.leafId === res.leafId);
      if (c && c.status === 'available') { pick = c; by = 'AI'; }
      else note = c ? 'AI 選的「' + c.label + '」現在做不到（' + c.missing + '），改用規則判斷' : 'AI 選的選項對不上，改用規則判斷';
    } else if (res.status === 'conflict') note = 'AI 前後的回答不一致，用規則判斷';
    else note = 'AI 沒有回應，用規則判斷';
  }
  if (!pick) {
    if (!avail.length) {
      const why = cands.map((c) => '「' + c.label + '」：' + c.missing).join('；');
      return { message: (note ? note + '。' : '') + '目前沒有可以直接做的選項。' + why + '。請補上缺的條件，或說明其他目標。', proposal: null, needConfirm: false, missing: why, tried: tried, state: idleState() };
    }
    pick = avail[0]; by = 'rule';
  }
  const lead0 = profile.primary === 'unknown' ? '我看不太出這份資料的形態' : '看起來是「' + profile.primaryLabel + '」資料';
  const lead = (note ? note + '。' : '') + lead0;
  const st3 = Object.assign({}, st2, { cands: cands, rejected: [] });
  return proposalResult(pick, lead, st3, tried, by);
}

function onProposeReply(a, st, text, askAI, timeoutMs) {
  if (!text) return { message: '請按「確認」或「換一個」，或說明你要的目標。', proposal: null, needConfirm: true, missing: null, tried: [], state: st };
  if (REJECT.test(text)) {
    const rejected = (st.rejected || []).concat([st.current]);
    const nxt = (st.cands || []).find((c) => c.status === 'available' && rejected.indexOf(c.leafId) < 0);
    if (nxt) return proposalResult(nxt, '好，改用另一個', Object.assign({}, st, { rejected: rejected }), [], 'rule');
    return clarifyResult('沒有其他可以直接做的選項了。請選最接近的目標：', { profile: st.profile, caps: st.caps }, []);
  }
  if (AGREE.test(text)) {
    const cur = (st.cands || []).find((c) => c.leafId === st.current);
    if (!cur) return { message: '找不到剛才的提議，請重新說明。', proposal: null, needConfirm: false, missing: null, tried: [], state: idleState() };
    return applyResult(cur, st);
  }
  // 不是確認也不是拒絕：當成新的目的，重新分析（沿用已算好的側寫）
  return analyze({ files: null, caps: st.caps }, st, askAI, text, timeoutMs);
}

function onClarify(st, text, args) {
  const n = CLARIFY_ALL.length;
  const letter = parseChoice(text, n);
  if (!letter) return { message: clarifyText('沒有看懂你的選擇，請重選。'), proposal: null, needConfirm: false, missing: null, tried: [], state: st };
  const opt = CLARIFY_ALL[LETTERS.indexOf(letter)];
  if (opt.leafId === null) return { message: '請用文字說明你要的目標，例如「我要讓它會用計算機工具」。', proposal: null, needConfirm: false, missing: null, tried: [], state: idleState() };
  const av = availability(LEAF_BY_ID[opt.leafId], st.caps);
  if (av.missing) return { message: '「' + opt.label + '」現在做不到：' + av.missing + '。請選別的，或說明你要的目標。', proposal: null, needConfirm: false, missing: av.missing, tried: [], state: idleState() };
  const cand = candOf(opt.leafId, 1, ['使用者選了這一項'], [], st.caps);
  return proposalResult(cand, '好', { profile: st.profile, caps: st.caps, cands: [cand], rejected: [] }, [], 'user');
}

// 狀態機入口。args：{ userText, files, caps, askAI, state, timeoutMs }
// askAI：注入點（async (prompt) => 字串）；沒有就用規則判斷。回傳 { message, proposal, needConfirm, missing, tried, state, apply? }
async function assistantTurn(args) {
  const a = args || {};
  const userText = String(a.userText == null ? '' : a.userText).trim();
  const st = a.state || null;
  const askAI = typeof a.askAI === 'function' ? a.askAI : null;
  const timeoutMs = a.timeoutMs || 20000;
  const hasFiles = Array.isArray(a.files) && a.files.length > 0;
  if (st && st.phase === 'propose' && !hasFiles) return onProposeReply(a, st, userText, askAI, timeoutMs);
  if (st && st.phase === 'clarify' && !hasFiles) return onClarify(st, userText, a);
  return analyze(a, st, askAI, userText, timeoutMs);
}

// 逐字預覽：assistantTurn 在有 AI 時會依序送出的每一段提示（字串，逐字）。
// 做法：同一個 assistantTurn，但 askAI 只把提示記下來、不送出（回覆給空字串，之後的結果不用）。
// 提示只由輸入決定（資料摘要、使用者的話、選項與順序），所以這裡得到的字串就是實際送出的字串。
// 送出端要比對：第 i 次實際送出的字串必須等於這裡的第 i 段，否則取消送出。
async function outboundFor(args) {
  const sent = [];
  const rec = (p) => { sent.push(String(p)); return ''; };
  await assistantTurn(Object.assign({}, args || {}, { askAI: rec }));
  return sent;
}

// 送出預覽：online 時回傳「將送給線上 AI 的確切內容」（側寫加截短樣本），offline 時說明資料不離開本機
function clipTo(str, max) {
  const s = String(str);
  if (s.length <= max) return { text: s, cut: false };
  const mk = '…[截斷，原' + s.length + '字]';
  return { text: s.slice(0, Math.max(0, max - mk.length)) + mk, cut: true };
}
function sampleText(s) {
  let cut = false, obj = s;
  if (s && typeof s === 'object' && !Array.isArray(s)) {
    obj = {};
    Object.keys(s).forEach((k) => { const v = s[k]; if (typeof v === 'string') { const c = clipTo(v, FIELD_CHARS); cut = cut || c.cut; obj[k] = c.text; } else obj[k] = v; });
  }
  const raw = typeof obj === 'string' ? obj : JSON.stringify(obj);
  const c = clipTo(raw, MAX_CHARS);
  return { text: c.text, cut: cut || c.cut };
}
function outboundPreview(profile, samples, mode) {
  if (mode === 'offline') return { mode: 'offline', sendable: false, text: '', items: 0, truncated: 0, chars: 0, notice: '離線模式：資料不離開本機，不會送出任何內容給 AI。' };
  if (mode !== 'online') return { mode: mode, sendable: false, text: '', items: 0, truncated: 0, chars: 0, notice: '未知的模式：' + mode + '（沒有送出任何內容）' };
  const list = (Array.isArray(samples) ? samples : []).slice(0, MAX_SAMPLES);
  let truncated = 0;
  const lines = list.map((s, i) => { const r = sampleText(s); if (r.cut) truncated++; return (i + 1) + '. ' + r.text; });
  const text = ['資料側寫：' + DP().summarize(profile || { byKind: {}, shapes: [], primary: 'unknown', primaryLabel: '未知' }), '樣本（最多 ' + MAX_SAMPLES + ' 筆，每筆最多 ' + MAX_CHARS + ' 字）：'].concat(lines).join('\n');
  return { mode: 'online', sendable: true, text: text, items: list.length, truncated: truncated, chars: text.length, notice: '線上模式：下面的內容會送給線上 AI。請確認後勾選「同意送出」。' };
}
// 從檔案片段取樣本（每個文字檔的前幾行，共 MAX_SAMPLES 筆；圖片不送內容）並做預覽
function previewFor(files, mode) {
  const list = Array.isArray(files) ? files : [];
  const profile = DP().profileData(list);
  const samples = [];
  list.forEach((f) => {
    if (!f || !f.headText || samples.length >= MAX_SAMPLES) return;
    String(f.headText).split(/\r?\n/).filter((l) => l.trim()).forEach((l) => { if (samples.length < MAX_SAMPLES) samples.push(l); });
  });
  return outboundPreview(profile, samples, mode);
}

return { LEAVES, TREE_OF, RULES, candidates, mergePurpose, buildChoicePrompt, outboundFor, parseChoice, askChoice, assistantTurn, outboundPreview, previewFor, MAX_TRIES, MAX_SAMPLES, MAX_CHARS, CLARIFY_ALL };
});
