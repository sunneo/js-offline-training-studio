(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaDataProfile = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 資料側寫（純函式、沒有 DOM、沒有檔案系統）：輸入每個檔案的名稱、大小與前幾 KB 文字，輸出種類統計、行數估計、欄位與資料形態（每個形態附證據欄位與信心）。
// 只看得到傳進來的片段：整檔都在片段裡（headText 的位元組數 ≥ 檔案大小）才算精確行數與完整欄位；否則行數是估計、欄位只是片段的線索，信心最多到中。
// 分辨不出就回報「未知」，不猜。

const KIND_OF_EXT = { jsonl: 'jsonl', ndjson: 'jsonl', json: 'json', csv: 'csv', txt: 'txt', md: 'txt', png: 'image', jpg: 'image', jpeg: 'image', gif: 'image', webp: 'image', bmp: 'image', wav: 'audio', mp3: 'audio', flac: 'audio', ogg: 'audio', m4a: 'audio' };
const KIND_LABEL = { jsonl: 'jsonl', json: 'json', csv: 'csv', txt: '文字（txt）', image: '圖片', audio: '音訊', other: '其他' };
const SHAPE_LABEL = { conversation: '對話', instruct: '指示與回答', preference: '偏好對', toolcall: '工具呼叫', think: '思考加答案', classify: '文字分類（文字加標籤）', captioned_image: '圖加描述', plain_text: '純文字語料', image_only: '純圖片（無描述）', unknown: '未知' };
const PRIORITY = ['toolcall', 'preference', 'conversation', 'instruct', 'think', 'classify', 'captioned_image', 'plain_text', 'image_only'];
const CONF_RANK = { high: 3, mid: 2, low: 1 };
const CONF_TEXT = { high: '高信心', mid: '中信心', low: '低信心' };
const TEXT_KEYS = ['text', 'caption', 'description'];
const CLS_TEXT_KEYS = ['text', 'sentence'], CLS_LABEL_KEYS = ['label', 'category', 'class'];
const IMG_EXT = /\.(png|jpe?g|gif|webp|bmp)$/i;

function baseOf(name) { return String(name == null ? '' : name).replace(/\\/g, '/').split('/').pop(); }
function extOf(name) { const m = /\.([^.]+)$/.exec(baseOf(name)); return m ? m[1].toLowerCase() : ''; }
function stemOf(name) { return baseOf(name).replace(/\.[^.]*$/, ''); }
function kindOf(name) { return KIND_OF_EXT[extOf(name)] || 'other'; }
function byteLen(s) { return typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(s).length : unescape(encodeURIComponent(s)).length; }
function hasBadChars(s) { return /�|\u0000/.test(s); }
function deepHas(v, needle, depth) {
  if (depth < 0 || v == null) return false;
  if (typeof v === 'string') return v.indexOf(needle) >= 0;
  if (Array.isArray(v)) return v.some((x) => deepHas(x, needle, depth - 1));
  if (typeof v === 'object') return Object.keys(v).some((k) => deepHas(v[k], needle, depth - 1));
  return false;
}
function typeOf(v) {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  if (typeof v === 'object') return 'object';
  return typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string' ? typeof v : 'other';
}
function addFields(map, o) { Object.keys(o).forEach((k) => { if (!map[k]) map[k] = new Set(); map[k].add(typeOf(o[k])); }); }
function fieldList(map) { return Object.keys(map).map((k) => ({ name: k, types: [...map[k]].sort() })); }

// 片段資訊：head＝片段文字（沒有就是 null）、complete＝整檔都在片段裡
function headInfo(f) {
  const head = f.headText == null ? null : String(f.headText);
  const hb = head == null ? 0 : byteLen(head);
  const size = Number.isFinite(f.size) ? f.size : hb;
  return { head: head, hb: hb, size: size, complete: head != null && hb >= size };
}
function estimateLines(h) {
  if (h.head == null) return { lines: null, estimated: true };
  const nl = (h.head.match(/\n/g) || []).length;
  if (h.complete) return { lines: h.head === '' ? 0 : nl + (/\n$/.test(h.head) ? 0 : 1), estimated: false };
  return { lines: h.hb ? Math.round(nl / h.hb * h.size) : 0, estimated: true };
}

// jsonl：每行一筆物件。片段不完整時最後一行可能被截斷，略過不算。
function parseJsonl(h) {
  let lines = h.head.split(/\r?\n/);
  if (!h.complete) lines = lines.slice(0, -1);
  const records = [], bad = [], fields = {};
  let no = 0;
  lines.forEach((ln) => {
    no++;
    if (!ln.trim()) return;
    let o;
    try { o = JSON.parse(ln); } catch (e) { bad.push(no); return; }
    if (!o || typeof o !== 'object' || Array.isArray(o)) { bad.push(no); return; }
    records.push(o); addFields(fields, o);
  });
  return { records: records, badLines: bad, fields: fieldList(fields), partial: !h.complete };
}

// json：整個檔案是一個物件或一個陣列。片段不完整時只能從片段抓鍵名（低信心，當成只有鍵名的線索）。
function parseJson(h) {
  if (!h.complete) {
    const keys = []; const re = /"([A-Za-z_][\w-]*)"\s*:/g; let m;
    while ((m = re.exec(h.head)) && keys.length < 200) if (keys.indexOf(m[1]) < 0) keys.push(m[1]);
    return { records: [], badLines: [], fields: keys.map((k) => ({ name: k, types: [] })), keysOnly: keys, partial: true, notes: ['檔案比前幾 KB 大，只能從片段抓鍵名（低信心）'] };
  }
  let o;
  try { o = JSON.parse(h.head); } catch (e) { return { records: [], badLines: [], fields: [], partial: false, error: '格式無法解析（不是完整的 JSON）' }; }
  const arr = Array.isArray(o) ? o : [o];
  const records = arr.filter((x) => x && typeof x === 'object' && !Array.isArray(x));
  const fields = {}; records.forEach((r) => addFields(fields, r));
  return { records: records, badLines: [], fields: fieldList(fields), partial: false };
}

// csv：第一行是欄名。欄位型態看數值或空值，其餘為文字；欄數不對的列記為不整齊。
function splitCsvLine(ln) {
  const out = []; let cur = '', q = false;
  for (let i = 0; i < ln.length; i++) {
    const c = ln[i];
    if (q) { if (c === '"') { if (ln[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ',') { out.push(cur); cur = ''; }
    else cur += c;
  }
  out.push(cur);
  return out.map((s) => s.trim());
}
function parseCsv(h) {
  let lines = h.head.split(/\r?\n/).filter((l) => l.length);
  if (!h.complete) lines = lines.slice(0, -1);
  if (!lines.length) return { header: [], fields: [], rows: 0, ragged: 0, partial: !h.complete };
  const header = splitCsvLine(lines[0]);
  const body = lines.slice(1).map((l) => splitCsvLine(l));
  let ragged = 0;
  const cols = header.map(() => new Set());
  body.forEach((r) => {
    if (r.length !== header.length) { ragged++; return; }
    r.forEach((v, i) => { cols[i].add(v === '' ? 'empty' : /^-?\d+(\.\d+)?$/.test(v) ? 'number' : 'string'); });
  });
  return { header: header, fields: header.map((name, i) => ({ name: name, types: [...cols[i]].sort() })), rows: body.length, ragged: ragged, partial: !h.complete };
}

// 一筆物件的資料形態線索。ctx.hasImages：這批檔案裡有圖片（對照表才算配圖）。
function recordShapes(r, ctx) {
  const out = [];
  const msgs = Array.isArray(r.messages) ? r.messages : null;
  if (msgs && msgs.some((m) => m && typeof m === 'object' && 'role' in m && 'content' in m)) out.push({ shape: 'conversation', ev: ['messages（role、content）'] });
  if (typeof r.prompt === 'string' && typeof r.response === 'string') out.push({ shape: 'instruct', ev: ['prompt、response'] });
  else if (typeof r.instruction === 'string' && typeof r.output === 'string') out.push({ shape: 'instruct', ev: ['instruction、output'] });
  else if (typeof r.question === 'string' && typeof r.answer === 'string') out.push({ shape: 'instruct', ev: ['question、answer'] });
  if ('chosen' in r && 'rejected' in r) out.push({ shape: 'preference', ev: ['chosen、rejected'] });
  const tc = ['tool_calls', 'function_call', 'tools', 'functions'].filter((k) => k in r);
  if (tc.length || (msgs && msgs.some((m) => m && deepHas(m.content, '<tool_call>', 2)))) out.push({ shape: 'toolcall', ev: tc.length ? tc : ['<tool_call> 標籤'] });
  const thinkKeys = Object.keys(r).filter((k) => deepHas(r[k], '<think>', 3));
  if (thinkKeys.length) out.push({ shape: 'think', ev: thinkKeys.map((k) => k + '（含 <think> 標記）') });
  if ('image' in r) out.push({ shape: 'captioned_image', ev: ['image 欄位'] });
  else if (ctx.hasImages && ['file', 'image', 'name', 'path'].some((k) => typeof r[k] === 'string' && IMG_EXT.test(r[k])) && TEXT_KEYS.some((k) => typeof r[k] === 'string'))
    out.push({ shape: 'captioned_image', ev: ['file 與描述欄位（對照表配圖片檔）'] });
  // 文字加類別標籤（分類）：有文字欄與標籤欄，且前面沒有問答、對話、偏好、工具等更具體的形態
  if (!out.length && CLS_TEXT_KEYS.some((k) => typeof r[k] === 'string') && CLS_LABEL_KEYS.some((k) => r[k] != null && r[k] !== '')) out.push({ shape: 'classify', ev: ['文字欄與標籤欄（label／category／class）'] });
  if (!out.length && typeof r.text === 'string') out.push({ shape: 'plain_text', ev: ['text 欄位'] });
  return out;
}

// 只有欄名（片段不完整）時，用同樣的規則看鍵名：把每個鍵填成占位值再判斷。
function pseudoFromKeys(names) {
  const o = {};
  names.forEach((k) => { o[k] = k === 'messages' ? [{ role: '', content: '' }] : (k === 'tools' || k === 'functions') ? [] : ''; });
  return o;
}

// csv 欄名的形態線索（每個檔案算一次）
function csvShapes(header, ctx) {
  const H = new Set(header.map((x) => x.toLowerCase()));
  const has = (k) => H.has(k);
  const out = [];
  if (has('prompt') && has('response')) out.push({ shape: 'instruct', ev: ['prompt、response 欄'] });
  if (has('instruction') && has('output')) out.push({ shape: 'instruct', ev: ['instruction、output 欄'] });
  if (has('question') && has('answer')) out.push({ shape: 'instruct', ev: ['question、answer 欄'] });
  if (has('chosen') && has('rejected')) out.push({ shape: 'preference', ev: ['chosen、rejected 欄'] });
  if (has('tool_calls') || has('function_call')) out.push({ shape: 'toolcall', ev: ['tool_calls 或 function_call 欄'] });
  const textCol = TEXT_KEYS.some((k) => has(k));
  if (has('image') && textCol) out.push({ shape: 'captioned_image', ev: ['image 欄與描述欄'] });
  else if (ctx.hasImages && ['file', 'filename', 'image', 'name', 'path'].some((k) => has(k)) && textCol) out.push({ shape: 'captioned_image', ev: ['檔名欄與描述欄（對照表配圖片檔）'] });
  if (!out.length && CLS_TEXT_KEYS.some(has) && CLS_LABEL_KEYS.some(has)) out.push({ shape: 'classify', ev: ['文字欄與標籤欄（label／category／class）'] });
  if (!out.length && has('text')) out.push({ shape: 'plain_text', ev: ['text 欄'] });
  return out;
}

function confOf(n, total, capped) {
  if (!n || !total) return null;
  let c = n === total ? 'high' : (n * 2 >= total ? 'mid' : 'low');
  if (capped && c === 'high') c = 'mid';
  return c;
}

// 主函式：files＝[{ name, size, headText, width, height }]
function profileData(files) {
  const list = (Array.isArray(files) ? files : []).filter((f) => f && typeof f === 'object');
  const hasImages = list.some((f) => kindOf(f.name) === 'image');
  const imgs = list.filter((f) => kindOf(f.name) === 'image');
  const txtStems = new Set(list.filter((f) => kindOf(f.name) === 'txt').map((f) => stemOf(f.name)));
  const imgStems = new Set(imgs.map((f) => stemOf(f.name)));
  const byKind = {}; let totalBytes = 0;
  const perFile = [], records = [], keyOnly = [], csvUnits = [];
  let recPartial = false, badTotal = 0, lineTotal = 0, lineEst = false;
  const entries = [];

  list.forEach((f) => {
    const kind = kindOf(f.name), h = headInfo(f);
    byKind[kind] = (byKind[kind] || 0) + 1; totalBytes += h.size;
    const e = { name: baseOf(f.name), kind: kind, size: h.size, lines: null, linesEstimated: null, partial: false, fields: [], badLines: [], notes: [] };
    perFile.push(e);
    if (kind === 'image') { if (Number.isFinite(f.width)) e.width = f.width; if (Number.isFinite(f.height)) e.height = f.height; return; }
    if (kind === 'audio' || kind === 'other') { e.notes.push(kind === 'audio' ? '音訊：不分析內容' : '其他格式：不分析內容'); return; }
    if (h.head == null) { e.notes.push('沒有讀到內容（只有檔名與大小）'); return; }
    const ln = estimateLines(h); e.lines = ln.lines; e.linesEstimated = ln.estimated;
    lineTotal += ln.lines || 0; lineEst = lineEst || ln.estimated;
    if (h.size === 0) { e.notes.push('空檔'); return; }
    if (hasBadChars(h.head)) e.notes.push('可能不是標準文字編碼（有無法解碼的字元）');
    if (kind === 'txt' && imgStems.has(stemOf(f.name))) e.notes.push('與圖片同名：視為該圖的描述，不算語料');
    if (kind === 'txt') {
      if (imgStems.has(stemOf(f.name))) return;
      if (h.head.indexOf('<think>') >= 0) entries.push({ shape: 'think', ev: ['文字檔內含 <think> 標記'], conf: 'mid' });
      else entries.push({ shape: 'plain_text', ev: ['文字檔（沒有問答或對話結構）'], conf: 'mid' });
      return;
    }
    if (kind === 'jsonl') {
      const p = parseJsonl(h);
      e.fields = p.fields; e.badLines = p.badLines; e.partial = p.partial;
      if (p.badLines.length) e.notes.push('有 ' + p.badLines.length + ' 行格式無法解析，已略過（行號 ' + p.badLines.slice(0, 5).join('、') + '）');
      records.push.apply(records, p.records);
      recPartial = recPartial || p.partial; badTotal += p.badLines.length;
    } else if (kind === 'json') {
      const p = parseJson(h);
      e.fields = p.fields; e.partial = !!p.partial;
      (p.notes || []).forEach((x) => e.notes.push(x));
      if (p.error) { e.notes.push(p.error); e.partial = false; }
      if (p.keysOnly) keyOnly.push(p.keysOnly);
      else { records.push.apply(records, p.records); recPartial = recPartial || p.partial; }
    } else if (kind === 'csv') {
      const p = parseCsv(h);
      e.fields = p.fields; e.partial = p.partial;
      if (p.ragged) e.notes.push('有 ' + p.ragged + ' 列欄數與欄名不一致');
      csvUnits.push({ header: p.header, ragged: p.ragged, partial: p.partial });
    }
  });

  // 物件資料的形態：每筆算一次，再看有幾筆符合
  const hitsOf = {};
  const ctx = { hasImages: hasImages };
  records.forEach((r) => {
    const per = {};
    recordShapes(r, ctx).forEach((x) => { (per[x.shape] = per[x.shape] || new Set()); x.ev.forEach((v) => per[x.shape].add(v)); });
    Object.keys(per).forEach((s) => { const g = hitsOf[s] || (hitsOf[s] = { n: 0, ev: new Set() }); g.n++; per[s].forEach((v) => g.ev.add(v)); });
  });
  const capped = recPartial || badTotal > 0;
  Object.keys(hitsOf).forEach((s) => {
    const c = confOf(hitsOf[s].n, records.length, capped);
    if (c) entries.push({ shape: s, ev: [...hitsOf[s].ev], conf: c });
  });
  keyOnly.forEach((keys) => {
    const per = recordShapes(pseudoFromKeys(keys), ctx);
    per.forEach((x) => entries.push({ shape: x.shape, ev: x.ev.map((v) => v + '（只從片段的鍵名看出）'), conf: 'low' }));
  });
  csvUnits.forEach((u) => {
    if (!u.header.length) return;
    csvShapes(u.header, ctx).forEach((x) => entries.push({ shape: x.shape, ev: x.ev, conf: (!u.partial && !u.ragged) ? 'high' : 'mid' }));
  });

  // 圖片：同名文字檔的覆蓋率
  const withText = imgs.filter((f) => txtStems.has(stemOf(f.name))).length;
  if (imgs.length) {
    if (withText === imgs.length) entries.push({ shape: 'captioned_image', ev: ['同名文字檔（每張圖都有）'], conf: 'high' });
    else if (withText > 0) entries.push({ shape: 'captioned_image', ev: ['同名文字檔（' + withText + '/' + imgs.length + ' 張）'], conf: 'mid' });
    else if (!entries.some((x) => x.shape === 'captioned_image')) entries.push({ shape: 'image_only', ev: ['圖片沒有同名文字檔，也沒有描述欄位'], conf: 'high' });
  }

  // 合併同形態（取最高信心、證據union），再依信心與優先序排序
  const merged = {};
  entries.forEach((x) => {
    const g = merged[x.shape] || (merged[x.shape] = { shape: x.shape, ev: new Set(), conf: 'low' });
    x.ev.forEach((v) => g.ev.add(v));
    if (CONF_RANK[x.conf] > CONF_RANK[g.conf]) g.conf = x.conf;
  });
  const shapes = Object.keys(merged).map((k) => merged[k]).sort((a, b) => (CONF_RANK[b.conf] - CONF_RANK[a.conf]) || (PRIORITY.indexOf(a.shape) - PRIORITY.indexOf(b.shape)));
  const best = shapes.find((s) => CONF_RANK[s.conf] >= CONF_RANK.mid);
  const primary = best ? best.shape : 'unknown';
  const notes = [];
  if (recPartial) notes.push('只看了前幾 KB 的片段，行數與欄位是估計或不完整');
  if (badTotal) notes.push('有 ' + badTotal + ' 行格式無法解析（已略過）');
  if (!best && shapes.length) notes.push('只有低信心的線索，當成未知');
  if (!list.length) notes.push('沒有檔案');

  return {
    total: list.length, byKind: byKind, kindLabel: KIND_LABEL, totalBytes: totalBytes,
    lines: { total: lineTotal, estimated: lineEst },
    perFile: perFile,
    images: { count: imgs.length, withText: withText, withoutText: imgs.length - withText },
    shapes: shapes.map((s) => ({ id: s.shape, label: SHAPE_LABEL[s.shape], evidence: [...s.ev], confidence: s.conf })),
    primary: primary, primaryLabel: SHAPE_LABEL[primary], notes: notes,
  };
}

// 側寫的一段白話摘要（給助理提示詞與送出預覽用）
function summarize(p) {
  const kinds = Object.keys(p.byKind).map((k) => KIND_LABEL[k] + ' ' + p.byKind[k] + ' 個').join('、') || '沒有檔案';
  const top = p.shapes.find((s) => s.id === p.primary);
  const others = p.shapes.filter((s) => s.id !== p.primary).map((s) => s.label + '（' + CONF_TEXT[s.confidence] + '）');
  let out = '檔案：' + kinds + '；形態：' + p.primaryLabel;
  if (top && top.evidence.length) out += '（證據：' + top.evidence.join('、') + '）';
  if (others.length) out += '；其他線索：' + others.join('、');
  return out;
}

return { profileData, summarize, parseJsonl, parseJson, parseCsv, splitCsvLine, recordShapes, SHAPE_LABEL, KIND_LABEL, CONF_TEXT, kindOf, headInfo, estimateLines };
});
