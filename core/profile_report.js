(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaProfileReport = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 資料側寫報告（全部由程式計算，不靠 AI）。輸入是檔案物件：{ name, size, text?, sampled?, w?, h? }
//   text：檔案內容（大檔可以只給前段，此時 sampled:true，報告會標明是抽樣）；圖片給 w、h；音檔只看檔名與同名逐字稿。
// 壞資料不崩潰：每一行的問題都記下行號（最多列 20 行，計數則是全部）。個資只計數與列行號，不輸出內容。

const TEXT_KIND = { jsonl: 'jsonl', json: 'json', csv: 'csv', tsv: 'tsv', txt: 'txt', md: 'txt' };
const CODE_LANG = { py: 'Python', js: 'JavaScript', ts: 'TypeScript', c: 'C', h: 'C', cpp: 'C++', java: 'Java', go: 'Go', rs: 'Rust', rb: 'Ruby', sh: 'Shell', html: 'HTML', css: 'CSS' };
const IMG_RE = /\.(png|jpe?g|gif|webp|bmp)$/i, AUD_RE = /\.(wav|mp3|ogg|flac|m4a)$/i;
const LABEL_KEYS = ['label', 'category', 'class'];
const MAX_LIST = 20;

function baseOf(n) { return String(n == null ? '' : n).replace(/\\/g, '/').split('/').pop(); }
function extOf(n) { const m = /\.([^.\/]+)$/.exec(baseOf(n)); return m ? m[1].toLowerCase() : ''; }
function stemOf(n) { return baseOf(n).replace(/\.[^.]*$/, ''); }

function kindOf(name) {
    const e = extOf(name);
    if (TEXT_KIND[e]) return TEXT_KIND[e];
    if (CODE_LANG[e]) return 'code';
    if (IMG_RE.test(baseOf(name))) return 'image';
    if (AUD_RE.test(baseOf(name))) return 'audio';
    return 'other';
}

// 一行 csv／tsv（csv 處理引號，tsv 直接用 tab）
function splitRow(line, sep) {
    if (sep === '\t') return line.split('\t');
    const out = []; let cur = '', q = false;
    for (let i = 0; i < line.length; i++) {
        const c = line[i];
        if (q) { if (c === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
        else if (c === '"') q = true;
        else if (c === ',') { out.push(cur); cur = ''; }
        else cur += c;
    }
    out.push(cur); return out;
}

function pct(n, d) { return d ? Math.round((n / d) * 1000) / 10 : 0; }
function quantiles(arr) {
    if (!arr.length) return { min: 0, p50: 0, p90: 0, max: 0 };
    const s = arr.slice().sort((a, b) => a - b);
    const at = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
    return { min: s[0], p50: at(0.5), p90: at(0.9), max: s[s.length - 1] };
}

// 把一筆紀錄的「主要文字」取出來：字串欄位依序接起來（messages 取 content）
function mainText(obj) {
    if (typeof obj === 'string') return obj;
    if (!obj || typeof obj !== 'object') return '';
    const parts = [];
    for (const k of Object.keys(obj)) {
        const v = obj[k];
        if (typeof v === 'string') parts.push(v);
        else if (Array.isArray(v) && k === 'messages') v.forEach((m) => { if (m && typeof m.content === 'string') parts.push(m.content); });
    }
    return parts.join('\n');
}

function parseTextFile(f, kind, report) {
    const recs = [], bad = [], text = String(f.text == null ? '' : f.text);
    let empty = 0; const emptyLines = [];
    if (kind === 'json') {
        let o; try { o = JSON.parse(text); } catch (e) { bad.push({ line: 1, reason: 'JSON 解析失敗（整個檔案）' }); return { recs, bad, empty, emptyLines }; }
        const arr = Array.isArray(o) ? o : [o];
        arr.forEach((r, i) => recs.push({ line: i + 1, obj: r, src: f.name }));
        return { recs, bad, empty, emptyLines };
    }
    const lines = text.split('\n');
    if (lines.length && lines[lines.length - 1] === '') lines.pop();
    if (kind === 'csv' || kind === 'tsv') {
        const sep = kind === 'tsv' ? '\t' : ',';
        if (!lines.length) return { recs, bad, empty, emptyLines };
        const header = splitRow(lines[0].replace(/\r$/, ''), sep).map((h) => h.trim());
        report.headerOf[f.name] = header;
        lines.slice(1).forEach((raw, i) => {
            const ln = i + 2, line = raw.replace(/\r$/, '');
            if (!line.trim()) { empty++; if (emptyLines.length < MAX_LIST) emptyLines.push(ln); return; }
            const cols = splitRow(line, sep);
            if (cols.length !== header.length) { bad.push({ line: ln, reason: '欄數不符（應有 ' + header.length + ' 欄，實際 ' + cols.length + ' 欄）' }); return; }
            const obj = {}; header.forEach((h, j) => { obj[h] = cols[j]; });
            recs.push({ line: ln, obj: obj, src: f.name });
        });
        return { recs, bad, empty, emptyLines };
    }
    lines.forEach((raw, i) => {
        const ln = i + 1, line = raw.replace(/\r$/, '');
        if (!line.trim()) { empty++; if (emptyLines.length < MAX_LIST) emptyLines.push(ln); return; }
        if (kind === 'jsonl') {
            let o; try { o = JSON.parse(line); } catch (e) { bad.push({ line: ln, reason: 'JSON 解析失敗' }); return; }
            if (!o || typeof o !== 'object' || Array.isArray(o)) { bad.push({ line: ln, reason: '不是 JSON 物件' }); return; }
            recs.push({ line: ln, obj: o, src: f.name });
        } else { // txt
            recs.push({ line: ln, obj: { text: line }, src: f.name });
        }
    });
    return { recs, bad, empty, emptyLines };
}

function langOf(s) {
    let cjk = 0, latin = 0;
    for (const ch of s) {
        const c = ch.codePointAt(0);
        if ((c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf)) cjk++;
        else if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) latin++;
    }
    const letters = cjk + latin;
    if (!letters) return { guess: 'unknown', cjk: 0, latin: 0 };
    const cr = cjk / letters;
    return { guess: cr >= 0.3 ? 'zh' : (cr <= 0.05 ? 'en' : 'mixed'), cjk: cjk, latin: latin };
}

// 個資：只計數與列行號，不輸出內容
const PII = [
    { k: 'email', re: /[\w.+-]+@[\w-]+\.[\w.]+/g, label: '電子郵件' },
    { k: 'mobile', re: /09\d{8}/g, label: '手機號碼' },
    { k: 'twid', re: /\b[A-Z][12]\d{8}\b/g, label: '身分證字號格式' },
    { k: 'card', re: /\b\d{13,16}\b/g, label: '疑似卡號（13 到 16 位數字）' },
];

// UTF-8 位元組數（估算用）
function utf8Len(s) { let n = 0; for (const ch of s) { const c = ch.codePointAt(0); n += c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; } return n; }
// 抽樣的檔案：宣告大小 ÷ 已讀到的位元組數；沒有抽樣就是 1
function sampleScale(inputs) { let decl = 0, read = 0; inputs.forEach((e) => { if (e.sampled && e.readBytes) { decl += e.size; read += e.readBytes; } }); return read ? decl / read : 1; }

// 主要報告：files 是檔案物件陣列；opts 可給 { epochs, tokensPerSec }（估計用的假設，預設值寫在報告裡）
function build(files, opts) {
    const o = opts || {};
    const epochs = o.epochs || 3, tps = o.tokensPerSec || 300; // 粗估的假設：訓練 3 輪，每秒處理 300 個詞元（CPU 級，依機器而定）
    const report = { inputs: [], kinds: {}, issues: [], suggestions: [], headerOf: {}, notes: [] };
    const recs = []; const textInputs = [];
    const images = [], audios = [], codes = [];
    let sampledAny = false;
    for (const f of (files || [])) {
        const kind = kindOf(f.name);
        report.kinds[kind] = (report.kinds[kind] || 0) + 1;
        const entry = { name: f.name, kind: kind, size: f.size || 0, sampled: !!f.sampled, lines: 0, records: 0, bad: [], empty: 0, readBytes: f.sampled ? utf8Len(String(f.text || '')) : 0 };
        if (f.sampled) { sampledAny = true; }
        if (kind === 'jsonl' || kind === 'json' || kind === 'csv' || kind === 'tsv' || kind === 'txt') {
            const p = parseTextFile(f, kind, report);
            entry.records = p.recs.length; entry.bad = p.bad; entry.empty = p.empty; entry.emptyLines = p.emptyLines;
            entry.lines = String(f.text || '').split('\n').length;
            p.recs.forEach((r) => recs.push(r)); textInputs.push(f.name);
            if (!f.text && f.size === 0) entry.note = '空檔';
        } else if (kind === 'code') {
            const n = String(f.text || '').split('\n').length;
            codes.push({ name: f.name, lang: CODE_LANG[extOf(f.name)], lines: n }); entry.lines = n;
        } else if (kind === 'image') {
            images.push({ name: f.name, w: f.w || f.width || 0, h: f.h || f.height || 0, size: f.size || 0 });
        } else if (kind === 'audio') {
            audios.push({ name: f.name, size: f.size || 0 });
        }
        report.inputs.push(entry);
    }

    // 紀錄層的統計
    const N = recs.length;
    const texts = recs.map((r) => mainText(r.obj));
    const lens = texts.map((t) => t.length);
    const emptyRec = texts.filter((t) => !t.trim()).length;
    const seen = {}; let dup = 0; const dupLines = [];
    recs.forEach((r, i) => { const key = r.src + ' ' + texts[i]; if (seen[key] !== undefined) { dup++; if (dupLines.length < MAX_LIST) dupLines.push(r.src + ' 第 ' + r.line + ' 行'); } else seen[key] = r.line; });
    const fieldMap = {}; const keySets = new Set();
    recs.forEach((r) => { const ks = Object.keys(r.obj).sort().join('|'); keySets.add(ks); Object.keys(r.obj).forEach((k) => { const f = fieldMap[k] || (fieldMap[k] = { name: k, types: new Set(), nulls: 0, n: 0 }); const v = r.obj[k]; f.n++; f.types.add(v === null ? 'null' : Array.isArray(v) ? 'list' : typeof v); if (v === null || v === '') f.nulls++; }); });
    const fields = Object.keys(fieldMap).map((k) => { const f = fieldMap[k]; return { name: k, types: Array.from(f.types).sort(), nullRatio: pct(f.nulls, N), presentRatio: pct(f.n, N) }; });
    const lang = langOf(texts.join(''));
    let cjkChars = lang.cjk, otherChars = 0; texts.forEach((t) => { otherChars += t.length; }); otherChars = Math.max(0, otherChars - cjkChars);

    // 標籤
    const bySrc = {}; recs.forEach((r) => { (bySrc[r.src] = bySrc[r.src] || []).push(r); });
    let primary = null; Object.keys(bySrc).forEach((src) => { const rs = bySrc[src]; const hasLab = LABEL_KEYS.some((k) => rs.filter((r) => r.obj[k] !== undefined).length >= rs.length * 0.8); if (hasLab && (!primary || rs.length > bySrc[primary].length)) primary = src; });
    const labelRecs = primary ? bySrc[primary] : [];
    let labelField = null; for (const k of LABEL_KEYS) { if (primary && labelRecs.filter((r) => r.obj[k] !== undefined).length >= labelRecs.length * 0.8) { labelField = k; break; } }
    let labels = null;
    if (labelField) {
        const dist = {}; labelRecs.forEach((r) => { const v = r.obj[labelField]; const key = v == null || v === '' ? '（空）' : String(v); dist[key] = (dist[key] || 0) + 1; });
        const counts = Object.keys(dist).map((k) => ({ value: k, count: dist[k], ratio: pct(dist[k], labelRecs.length) })).sort((a, b) => b.count - a.count);
        const mx = counts[0] ? counts[0].count : 0, mn = counts.length ? counts[counts.length - 1].count : 0;
        labels = { field: labelField, file: primary, classes: counts, imbalance: counts.length >= 2 && mn > 0 ? Math.round((mx / mn) * 10) / 10 : (counts.length >= 2 ? Infinity : 0) };
    }

    // 圖像與說明檔的配對
    let captionMap = {};
    const capFiles = textInputs.filter((n) => /caption|說明|desc/i.test(baseOf(n)) || /\.(jsonl|csv|tsv)$/i.test(n));
    recs.forEach((r) => { const fn = r.obj.file || r.obj.name || r.obj.image || r.obj.filename; const cap = r.obj.caption || r.obj.description || r.obj.text; if (fn && cap && capFiles.indexOf(r.src) >= 0) captionMap[baseOf(String(fn))] = true; });
    const txtSidecar = {}; textInputs.forEach((n) => { if (/\.txt$/i.test(n)) txtSidecar[stemOf(n)] = true; });
    const imgReport = images.length ? (function () {
        const paired = images.filter((im) => captionMap[baseOf(im.name)] || txtSidecar[stemOf(im.name)]);
        const unpaired = images.filter((im) => paired.indexOf(im) < 0).map((im) => im.name).slice(0, MAX_LIST);
        const sides = images.map((im) => Math.max(im.w, im.h)).filter((x) => x > 0);
        const buckets = { '≤64': 0, '65–256': 0, '257–1024': 0, '>1024': 0 };
        sides.forEach((s) => { if (s <= 64) buckets['≤64']++; else if (s <= 256) buckets['65–256']++; else if (s <= 1024) buckets['257–1024']++; else buckets['>1024']++; });
        const orphanCaps = recs.filter((r) => { const fn = r.obj.file || r.obj.name || r.obj.image; return fn && (r.obj.caption || r.obj.description) && !images.some((im) => baseOf(im.name) === baseOf(String(fn))); }).length;
        return { count: images.length, paired: paired.length, pairedRatio: pct(paired.length, images.length), unpaired: unpaired, sideQuantiles: quantiles(sides), buckets: buckets, orphanCaptions: orphanCaps, sizeKnown: sides.length === images.length };
    })() : null;
    const audioReport = audios.length ? (function () {
        const paired = audios.filter((a) => txtSidecar[stemOf(a.name)] || captionMap[baseOf(a.name)]);
        return { count: audios.length, paired: paired.length, pairedRatio: pct(paired.length, audios.length), note: '音檔只做配對（逐字稿與檔名），內容不分析' };
    })() : null;

    // 個資（計數＋行號）
    const pii = {};
    PII.forEach((p) => { pii[p.k] = { label: p.label, count: 0, lines: [] }; });
    recs.forEach((r, i) => { PII.forEach((p) => { const m = texts[i].match(p.re); if (m) { pii[p.k].count += m.length; if (pii[p.k].lines.length < MAX_LIST) pii[p.k].lines.push(r.line); } }); });
    const piiHits = PII.map((p) => pii[p.k]).filter((x) => x.count > 0);

    // 問題清單與建議
    const badTotal = report.inputs.reduce((s, e) => s + e.bad.length, 0);
    const emptyTotal = report.inputs.reduce((s, e) => s + (e.empty || 0), 0);
    const add = (sev, text, action) => { report.issues.push({ severity: sev, text: text }); if (action) report.suggestions.push(action); };
    if (report.inputs.some((e) => e.size === 0)) add('警告', '有空檔（0 位元組）', '移除空檔');
    if (badTotal) {
        const lines = report.inputs.flatMap((e) => e.bad.map((b) => e.name + ' 第 ' + b.line + ' 行：' + b.reason)).slice(0, MAX_LIST);
        add('錯誤', '壞行 ' + badTotal + ' 行（' + lines.join('；') + '）', '刪除或修正壞行（列出的行號）');
    }
    if (emptyTotal) add('提示', '空白行 ' + emptyTotal + ' 行', '去除空白行');
    if (dup) add('警告', '重複紀錄 ' + dup + ' 筆（' + pct(dup, N) + '%；重複的位置：' + dupLines.join('、') + '）', '去除重複紀錄');
    if (emptyRec) add('警告', '主要文字是空的紀錄 ' + emptyRec + ' 筆', '移除空的紀錄');
    if (N > 0 && N < 50) add('警告', '紀錄太少（' + N + ' 筆）', '至少補到 200 筆再訓練，否則模型只會背下來');
    if (labels && labels.classes.length >= 2 && labels.imbalance >= 5) add('警告', '標籤不平衡：最多的類別是最少的 ' + labels.imbalance + ' 倍', '補少數類別的資料，或對少數類別過採樣');
    if (labels && labels.classes.length === 1) add('錯誤', '只有一種標籤（' + labels.classes[0].value + '），分類無從學起', '補上其他類別的資料');
    if (piiHits.length) add('警告', '可能含個資：' + piiHits.map((x) => x.label + ' ' + x.count + ' 處（第 ' + x.lines.join('、') + ' 行）').join('；'), '訓練前移除或遮蔽個資');
    if (keySets.size > 1 && recs.length) add('提示', '欄位結構不一致（' + keySets.size + ' 種欄位組合）', '統一欄位名稱');
    if (images.length && imgReport && imgReport.pairedRatio < 100) add('警告', '圖像說明配對率 ' + imgReport.pairedRatio + '%（沒有說明的圖 ' + (imgReport.count - imgReport.paired) + ' 張）', '補上說明檔或刪除沒有說明的圖');
    if (imgReport && imgReport.orphanCaptions) add('警告', '說明檔有 ' + imgReport.orphanCaptions + ' 筆找不到對應的圖', '修正說明檔裡的檔名或補上圖片');
    if (sampledAny) report.notes.push('大檔只讀了前段（抽樣）：數字是抽樣結果，不是整檔統計。');
    const hasLicense = (files || []).some((f) => /^(license|licence|copying)/i.test(baseOf(f.name)));
    if (N || images.length) { if (!hasLicense) add('提示', '資料夾裡沒有授權檔（LICENSE）：授權不明', '確認資料的授權後再訓練'); }

    // 預估：粗估，只給量級（詞元數用字元數換算；訓練時間假設見 epochs、tokensPerSec）
    const totalChars = lens.reduce((s, x) => s + x, 0);
    const scale = sampleScale(report.inputs); // 抽樣的檔案：依宣告大小換算成整檔的量
    const tokens = Math.round((cjkChars * 1.0 + Math.max(0, totalChars - cjkChars) / 4) * scale);
    const minutes = tokens ? Math.round((tokens * epochs / tps) / 60 * 10) / 10 : 0;
    report.records = { count: N, length: quantiles(lens), emptyRatio: pct(emptyRec, N), dupCount: dup, dupRatio: pct(dup, N), fields: fields, keySets: keySets.size };
    report.labels = labels;
    report.language = lang;
    report.images = imgReport;
    report.audio = audioReport;
    report.code = codes.length ? { count: codes.length, langs: codes.reduce((m, c) => { m[c.lang] = (m[c.lang] || 0) + 1; return m; }, {}), lines: codes.reduce((s, c) => s + c.lines, 0) } : null;
    report.pii = piiHits;
    report.estimate = { tokens: tokens, epochs: epochs, tokensPerSec: tps, minutes: minutes, note: '粗估：詞元數 ≈ 中文字數 + 其他字元 ÷ 4；時間 ≈ 詞元 × 輪數 ÷ 每秒處理量（假設 ' + tps + '）。實際時間依機器而定，只看量級。' };
    report.sampled = sampledAny;
    return report;
}

// 給人看的摘要（每行一句）
function render(r) {
    const L = [];
    L.push('檔案 ' + r.inputs.length + ' 個：' + Object.keys(r.kinds).map((k) => k + ' ' + r.kinds[k]).join('、'));
    if (r.records.count) {
        const q = r.records.length;
        L.push('紀錄 ' + r.records.count + ' 筆；主要文字長度 中位數 ' + q.p50 + ' 字，90% 分位 ' + q.p90 + ' 字，最長 ' + q.max + ' 字');
        L.push('空值 ' + r.records.emptyRatio + '%，重複 ' + r.records.dupRatio + '%，欄位 ' + r.records.fields.map((f) => f.name + '(' + f.types.join('/') + ')').join('、'));
    }
    if (r.labels) L.push('標籤欄「' + r.labels.field + '」：' + r.labels.classes.map((c) => c.value + ' ' + c.count + ' 筆（' + c.ratio + '%）').join('、') + '；最多對最少 ' + (isFinite(r.labels.imbalance) ? r.labels.imbalance + ' 倍' : '無法計算'));
    if (r.language && r.language.guess !== 'unknown') L.push('語言：' + ({ zh: '中文為主', en: '英文為主', mixed: '中英混合' })[r.language.guess]);
    if (r.images) L.push('圖片 ' + r.images.count + ' 張，說明配對 ' + r.images.pairedRatio + '%，尺寸分布 ' + Object.keys(r.images.buckets).map((k) => k + ' 像素：' + r.images.buckets[k] + ' 張').join('、') + '（最長邊中位數 ' + r.images.sideQuantiles.p50 + ' 像素）');
    if (r.audio) L.push('音檔 ' + r.audio.count + ' 個，逐字稿配對 ' + r.audio.pairedRatio + '%（只配對，不分析內容）');
    if (r.code) L.push('程式碼 ' + r.code.count + ' 個（' + Object.keys(r.code.langs).map((k) => k + ' ' + r.code.langs[k]).join('、') + '），共 ' + r.code.lines + ' 行');
    L.push('問題 ' + r.issues.length + ' 項' + (r.issues.length ? '：' : '。'));
    r.issues.forEach((x) => L.push('  [' + x.severity + '] ' + x.text));
    if (r.suggestions.length) { L.push('建議的清理動作：'); r.suggestions.forEach((s) => L.push('  · ' + s)); }
    L.push('預估訓練（' + r.estimate.note + '）：約 ' + r.estimate.tokens + ' 個詞元，約 ' + r.estimate.minutes + ' 分鐘量級');
    r.notes.forEach((n) => L.push('註：' + n));
    return L;
}

return { kindOf, splitRow, build, render, mainText, langOf, PII };
});
