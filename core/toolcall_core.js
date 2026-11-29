(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaToolcall = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// function call（toolcall）的資料格式與評量（純函式）。
// 資料：每行一筆 {"messages":[…]}，順序：system（工具定義 JSON）→ user（問題）→ assistant（<tool_call>{"name","arguments"}</tool_call>）
//        → tool（工具結果）→ assistant（回答）。損失遮罩沿用 llm_full_data 的 segmentsOf：只計 assistant（呼叫與回答），不計 system、user、tool。
// 評量：每題一個 gold 呼叫；格式正確（有 <tool_call> 標籤、JSON 可解析、name 為字串、arguments 為物件）、名稱對、參數對（gold 的每個欄位都要相等，多出來的欄位不扣分）。
// 只量格式與參數正確率，不宣稱品質。

const TAG_RE = /<tool_call>([\s\S]*?)<\/tool_call>/;

function toolDefs(tools) { return JSON.stringify({ tools: tools }); }

// 一筆 function call 資料（messages 形式）；resultText 為工具回傳的字串，answer 為最後的自然語言回答。
function makeRecord(o) {
  const call = JSON.stringify({ name: o.call.name, arguments: o.call.arguments });
  return {
    messages: [
      { role: 'system', content: toolDefs(o.tools) },
      { role: 'user', content: o.question },
      { role: 'assistant', content: '<tool_call>' + call + '</tool_call>' },
      { role: 'tool', content: String(o.result) },
      { role: 'assistant', content: String(o.answer) },
    ],
  };
}

// 從模型輸出取出呼叫。回傳 { formatOk, call }：formatOk 要求有標籤、JSON 可解析、name 為字串、arguments 為物件。
function parseCall(text) {
  const m = TAG_RE.exec(String(text == null ? '' : text));
  if (!m) return { formatOk: false, call: null, reason: '沒有 <tool_call>…</tool_call> 標籤' };
  let obj;
  try { obj = JSON.parse(m[1]); } catch (e) { return { formatOk: false, call: null, reason: 'JSON 無法解析' }; }
  if (!obj || typeof obj.name !== 'string') return { formatOk: false, call: null, reason: 'name 不是字串' };
  if (!obj.arguments || typeof obj.arguments !== 'object' || Array.isArray(obj.arguments)) return { formatOk: false, call: null, reason: 'arguments 不是物件' };
  return { formatOk: true, call: obj, reason: null };
}

function sameValue(a, b) { return JSON.stringify(a) === JSON.stringify(b); }

// 單題評分：格式、名稱、參數（gold 的每個欄位都要在預測裡相等）
function scoreOne(text, gold) {
  const p = parseCall(text);
  if (!p.formatOk) return { formatOk: false, nameOk: false, paramsOk: false, reason: p.reason };
  const nameOk = p.call.name === gold.name;
  const paramsOk = nameOk && Object.keys(gold.arguments).every((k) => Object.prototype.hasOwnProperty.call(p.call.arguments, k) && sameValue(p.call.arguments[k], gold.arguments[k]));
  return { formatOk: true, nameOk: nameOk, paramsOk: paramsOk, reason: null };
}

// 評量集：cases 為 [{ text: 模型輸出, gold: {name, arguments} }]；回傳格式正確率、名稱正確率、參數正確率與每題結果。
function evaluate(cases) {
  const rows = cases.map((c, i) => Object.assign({ i: i }, scoreOne(c.text, c.gold)));
  const n = rows.length || 1;
  const rate = (k) => rows.filter((r) => r[k]).length / n;
  return { n: rows.length, formatRate: rate('formatOk'), nameRate: rate('nameOk'), paramRate: rate('paramsOk'), rows: rows };
}

// 內建小評量集（6 題，兩個工具）：gold 呼叫與標準答案的 messages 形式由 makeRecord 產生
const TOOLS = [
  { name: 'get_weather', description: '查城市天氣', parameters: { type: 'object', properties: { city: { type: 'string' }, unit: { type: 'string' } }, required: ['city'] } },
  { name: 'add', description: '兩數相加', parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] } },
];
const EVAL_SET = [
  { question: '台北現在天氣如何？', gold: { name: 'get_weather', arguments: { city: '台北' } } },
  { question: '高雄的天氣，用攝氏？', gold: { name: 'get_weather', arguments: { city: '高雄', unit: 'celsius' } } },
  { question: '3 加 4 是多少？', gold: { name: 'add', arguments: { a: 3, b: 4 } } },
  { question: '1.5 加上 2.25？', gold: { name: 'add', arguments: { a: 1.5, b: 2.25 } } },
  { question: '東京的天氣？', gold: { name: 'get_weather', arguments: { city: '東京' } } },
  { question: '10 加 20 等於？', gold: { name: 'add', arguments: { a: 10, b: 20 } } },
];

return { TOOLS, EVAL_SET, makeRecord, parseCall, scoreOne, evaluate, toolDefs };
});
