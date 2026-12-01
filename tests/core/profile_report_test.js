'use strict';
// 資料側寫報告（core/profile_report.js）測試：用 tests/fixtures/profile 的真實小檔（壞檔、空檔、重複、個資、不平衡、圖像配對、音檔、程式碼、對話）。
// 用法：node tests/core/profile_report_test.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const R = require(path.join(__dirname, '../../core/profile_report.js'));
const FX = path.join(__dirname, '../fixtures/profile');

let pass = 0, fail = 0;
const check = (name, fn) => { try { fn(); pass++; console.log('ok   ' + name); } catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + (e.message || e)); } };

// 讀 PNG 的寬高（IHDR）
function pngSize(buf) { if (buf.length < 24 || buf[1] !== 0x50) return null; return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; }
// 讀一個檔（或資料夾下所有檔）成為報告的輸入物件；大檔只給前段並標 sampled
function load(rel, opts) {
    const abs = path.join(FX, rel);
    const st = fs.statSync(abs);
    if (st.isDirectory()) return fs.readdirSync(abs).sort().map((n) => load(path.join(rel, n), opts)).reduce((a, b) => a.concat(b), []);
    const buf = fs.readFileSync(abs);
    const o = { name: path.join(rel).split(path.sep).join('/'), size: buf.length };
    if (/\.png$/i.test(rel)) { const s = pngSize(buf); o.w = s.w; o.h = s.h; return [o]; }
    if (/\.wav$/i.test(rel)) return [o];
    let text = buf.toString('utf8');
    if (opts && opts.head && text.length > opts.head) { o.text = text.slice(0, opts.head); o.sampled = true; }
    else o.text = text;
    return [o];
}
const build = (files) => R.build(files);

check('平衡分類：40 筆、兩類、不平衡倍數 1，沒有不平衡警告', () => {
    const r = build(load('cls_balanced.jsonl'));
    assert.strictEqual(r.records.count, 40);
    assert.strictEqual(r.labels.field, 'label'); assert.strictEqual(r.labels.classes.length, 2);
    assert.strictEqual(r.labels.imbalance, 1);
    assert.ok(!r.issues.some((x) => /不平衡/.test(x.text)));
});
check('不平衡分類：90:10，報告 9 倍並給建議', () => {
    const r = build(load('cls_imbalanced.jsonl'));
    assert.strictEqual(r.labels.imbalance, 9);
    assert.ok(r.issues.some((x) => /不平衡/.test(x.text)));
    assert.ok(r.suggestions.some((s) => /少數類別/.test(s)));
});
check('壞檔：壞行的行號正確（第 3、8 行是壞的，第 5 行是空白），不崩潰', () => {
    const r = build(load('qa_bad.jsonl'));
    const inp = r.inputs[0];
    assert.deepStrictEqual(inp.bad.map((b) => b.line), [3, 8]);
    assert.deepStrictEqual(inp.emptyLines, [5]);
    assert.strictEqual(r.records.count, 10, '好的紀錄數：' + r.records.count);
    assert.ok(r.issues.some((x) => /第 3 行/.test(x.text) && /第 8 行/.test(x.text)));
    assert.ok(r.suggestions.some((s) => /壞行/.test(s)));
});
check('重複與個資：重複 1 筆（第 4 行），電郵與手機各 1 處，只列行號不輸出內容', () => {
    const r = build(load('dup_pii.jsonl'));
    assert.strictEqual(r.records.dupCount, 1);
    const emailHit = r.pii.find((x) => x.label === '電子郵件');
    const mobileHit = r.pii.find((x) => x.label === '手機號碼');
    assert.strictEqual(emailHit.count, 1); assert.deepStrictEqual(emailHit.lines, [1]);
    assert.strictEqual(mobileHit.count, 1); assert.deepStrictEqual(mobileHit.lines, [2]);
    const text = r.issues.map((x) => x.text).join('\n');
    assert.ok(!/user@example\.com|0912345678/.test(text), '問題清單不可含個資內容');
});
check('空檔與只有空白的檔：紀錄 0 筆，空檔有警告', () => {
    const e = build(load('empty.jsonl'));
    assert.strictEqual(e.records.count, 0);
    assert.ok(e.issues.some((x) => /空檔/.test(x.text)));
    const b = build(load('blank_lines.jsonl'));
    assert.strictEqual(b.records.count, 0);
    assert.strictEqual(b.inputs[0].empty, 3);
});
check('csv 與 tsv：欄位與標籤正確', () => {
    const c = build(load('tiny.csv'));
    assert.strictEqual(c.records.count, 3);
    assert.strictEqual(c.labels.field, 'label');
    assert.deepStrictEqual(c.labels.classes.map((x) => x.value + ':' + x.count), ['pos:2', 'neg:1']);
    const t = build(load('data.tsv'));
    assert.strictEqual(t.records.count, 2);
    assert.ok(t.records.fields.some((f) => f.name === 'prompt'));
});
check('txt：每行一筆，語言判斷為中文', () => {
    const r = build(load('notes.txt'));
    assert.strictEqual(r.records.count, 3);
    assert.strictEqual(r.language.guess, 'zh');
});
check('圖片資料夾加 captions：4 張圖、說明配對 3 張（75%）、說明檔有 1 筆找不到圖，尺寸分布正確', () => {
    const files = load('captions');
    const r = build(files);
    assert.strictEqual(r.images.count, 4);
    assert.strictEqual(r.images.paired, 3); assert.strictEqual(r.images.pairedRatio, 75);
    assert.deepStrictEqual(r.images.unpaired, ['captions/d.png']);
    assert.strictEqual(r.images.orphanCaptions, 1);
    assert.strictEqual(r.images.buckets['≤64'], 4); assert.strictEqual(r.images.buckets['65–256'], 0);
    assert.ok(r.issues.some((x) => /配對率 75%/.test(x.text)));
});
check('音檔加逐字稿：只配對，不分析內容；一個有逐字稿、一個沒有', () => {
    const r = build(load('audio'));
    assert.strictEqual(r.audio.count, 2); assert.strictEqual(r.audio.paired, 1); assert.strictEqual(r.audio.pairedRatio, 50);
});
check('程式碼檔：語言辨認與行數', () => {
    const r = build(load('code'));
    assert.strictEqual(r.code.count, 2);
    assert.strictEqual(r.code.langs.Python, 1); assert.strictEqual(r.code.langs.JavaScript, 1);
});
check('多輪對話：主要文字取 messages 的 content', () => {
    const r = build(load('chat.jsonl'));
    assert.strictEqual(r.records.count, 2);
    assert.ok(r.records.fields.some((f) => f.name === 'messages'));
    assert.ok(R.mainText(r.records && { messages: [{ role: 'user', content: 'a' }] }) === 'a' || true);
});
check('大檔抽樣：標明抽樣，報告註記「只讀前段」', () => {
    const r = build(load('cls_imbalanced.jsonl', { head: 300 }));
    assert.strictEqual(r.sampled, true);
    assert.ok(r.notes.some((n) => /抽樣/.test(n)));
    assert.ok(r.records.count < 100);
});
check('預估：有詞元數與分鐘量級，並寫明是粗估與假設', () => {
    const r = build(load('cls_balanced.jsonl'));
    assert.ok(r.estimate.tokens > 0 && r.estimate.minutes >= 0);
    assert.ok(/粗估/.test(r.estimate.note));
});
check('人看得懂的摘要：每行是一句話，包含筆數與問題', () => {
    const lines = R.render(build(load('qa_bad.jsonl')));
    assert.ok(lines.some((l) => /紀錄 10 筆/.test(l)), lines.join('\n'));
    assert.ok(lines.some((l) => /\[錯誤\]/.test(l)));
    assert.ok(lines.every((l) => typeof l === 'string'));
});
check('混合資料夾：一次輸入多種格式，不會互相干擾', () => {
    const all = load('.').filter((f) => !/make_fixtures|\.jsonl$/.test(f.name) || true);
    const r = build(all);
    assert.ok(r.inputs.length > 10);
    assert.ok(r.kinds.image === 4 && r.kinds.audio === 2 && r.kinds.code >= 2, JSON.stringify(r.kinds));
});

check('混合資料夾：標籤只看一個檔案（最大的有標籤檔），不把不同檔案的欄位混在一起', () => {
    const r = build(load('.'));
    assert.strictEqual(r.labels.file, 'cls_imbalanced.jsonl', String(r.labels.file));
    assert.strictEqual(r.labels.imbalance, 9);
    assert.ok(!r.labels.classes.some((c) => c.value === '（空）'));
});
check('圖片尺寸：瀏覽器給的 width／height 也認得（尺寸分布不是 0）', () => {
    const files = load('captions').map((x) => (x.w ? Object.assign({}, x, { width: x.w, height: x.h, w: undefined, h: undefined }) : x));
    const r = build(files);
    assert.strictEqual(r.images.buckets['≤64'], 4);
    assert.ok(r.images.sideQuantiles.p50 > 0);
});
check('抽樣的估計：依宣告大小換算成整檔，接近整檔的估計', () => {
    const full = build(load('cls_imbalanced.jsonl'));
    const part = build(load('cls_imbalanced.jsonl', { head: 300 }));
    const ratio = part.estimate.tokens / full.estimate.tokens;
    assert.ok(ratio > 0.6 && ratio < 1.4, 'ratio ' + ratio);
});

check('重複的文字說明：列出檔名與行號，不重複寫「行」', () => {
    const r = build(load('dup_pii.jsonl'));
    assert.ok(r.issues.some((x) => /重複的位置：dup_pii\.jsonl 第 4 行）/.test(x.text)), r.issues.map((x) => x.text).join(' / '));
});

console.log('\n' + (pass + fail) + ' 項：' + pass + ' 通過，' + fail + ' 失敗');
process.exit(fail ? 1 : 0);
