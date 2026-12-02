'use strict';
// 圖片＋文字資料：表頭解析、pairs.jsonl、範本說明、驗證器、摘要上限、訓練輸入轉接、資料夾讀取。
const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const D = require('../../core/image_text_dataset.js');
const IO = require('../../core/image_text_io.js');

const tests = [];
const t = (name, fn) => tests.push({ name, fn });

// ---- 測試用的最小表頭（只需前幾十個位元組）----
const be32 = (n) => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
function png(w, h) { return new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, ...be32(w), ...be32(h), 8, 2, 0, 0, 0, 0, 0, 0, 0, 0]); }
function jpeg(w, h) { return new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 11, 8, (h >> 8) & 255, h & 255, (w >> 8) & 255, w & 255, 3, 0, 0, 0, 0, 0, 0]); }
function gif(w, h) { return new Uint8Array([0x47, 0x49, 0x46, 0x38, 0x39, 0x61, w & 255, w >> 8, h & 255, h >> 8, 0, 0, 0]); }
function bmp(w, h) { const b = new Uint8Array(30); b[0] = 0x42; b[1] = 0x4d; [b[18], b[19], b[20], b[21]] = [w & 255, w >> 8, 0, 0]; [b[22], b[23], b[24], b[25]] = [h & 255, h >> 8, 0, 0]; return b; }
function webpX(w, h) { const b = new Uint8Array(30); b.set([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58], 0); const wm = w - 1, hm = h - 1; [b[24], b[25], b[26]] = [wm & 255, (wm >> 8) & 255, (wm >> 16) & 255]; [b[27], b[28], b[29]] = [hm & 255, (hm >> 8) & 255, (hm >> 16) & 255]; return b; }
function webpVP8(w, h) { const b = new Uint8Array(30); b.set([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20], 0); b.set([0x9d, 0x01, 0x2a], 23); [b[26], b[27]] = [w & 255, w >> 8]; [b[28], b[29]] = [h & 255, h >> 8]; return b; }
// 讓不同的檔有不同的 sha256（表頭不變）
function uniq(bytes, n) { return new Uint8Array([...bytes, 0xaa, n & 255, (n >> 8) & 255]); }
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
function E(image, bytes, extra) { return Object.assign({ image: image, text: 'a photo of a flower', exists: true, bytes: bytes, sha256: sha(bytes) }, extra || {}); }
function tmpdir() { return fs.mkdtempSync(path.join(os.tmpdir(), 'imgtxt-')); }

t('表頭：PNG／JPEG／GIF／BMP／WEBP（VP8X、VP8）尺寸正確', () => {
  assert.deepStrictEqual(D.parseHeader(png(640, 480)), { format: 'png', w: 640, h: 480 });
  assert.deepStrictEqual(D.parseHeader(jpeg(500, 375)), { format: 'jpeg', w: 500, h: 375 });
  assert.deepStrictEqual(D.parseHeader(gif(300, 200)), { format: 'gif', w: 300, h: 200 });
  assert.deepStrictEqual(D.parseHeader(bmp(120, 90)), { format: 'bmp', w: 120, h: 90 });
  assert.deepStrictEqual(D.parseHeader(webpX(1000, 700)), { format: 'webp', w: 1000, h: 700 });
  assert.deepStrictEqual(D.parseHeader(webpVP8(256, 128)), { format: 'webp', w: 256, h: 128 });
});

t('表頭：垃圾、太短、截斷、零尺寸都回傳 null（不拋出）', () => {
  assert.strictEqual(D.parseHeader(new Uint8Array([1, 2, 3])), null);
  assert.strictEqual(D.parseHeader(null), null);
  assert.strictEqual(D.parseHeader(png(10, 10).subarray(0, 12)), null);
  assert.strictEqual(D.parseHeader(jpeg(10, 10).subarray(0, 10)), null);
  assert.strictEqual(D.parseHeader(png(0, 10)), null);
  assert.strictEqual(D.parseHeader(new Uint8Array(40)), null);
});

t('pairs.jsonl：壞 JSON 與缺 image 的行列為問題，好行保留（含數字 label）', () => {
  const text = '{"image":"a.jpg","text":"x"}\nnot json\n{"text":"no image"}\n\n{"image":"b.jpg","label":5}\n';
  const r = D.parseManifest(text);
  assert.strictEqual(r.rows.length, 2);
  assert.deepStrictEqual(r.problems.map((p) => p.code), ['manifest_bad_json', 'manifest_bad_row']);
  assert.strictEqual(r.problems[0].file, 'pairs.jsonl:2');
  assert.strictEqual(r.rows[1].label, '5');
});

t('說明：text 缺且有 label 才用範本；空字串保持空；都沒有就是空', () => {
  const tpl = 'a photo of a {label}';
  assert.strictEqual(D.captionFor({ text: null, label: 'roses' }, tpl), 'a photo of a roses');
  assert.strictEqual(D.captionFor({ text: '', label: 'roses' }, tpl), '');
  assert.strictEqual(D.captionFor({ text: null, label: null }, tpl), '');
  assert.strictEqual(D.captionFor({ text: null, label: 'roses' }, null), '');
});

t('驗證：乾淨資料全數通過，計數與 okEntries 正確', () => {
  const r = D.validate([E('a.png', uniq(png(64, 64), 1)), E('b.jpg', uniq(jpeg(64, 48), 2)), E('c.png', uniq(png(40, 40), 3), { split: 'tune' })]);
  assert.strictEqual(r.problems.length, 0);
  assert.strictEqual(r.valid, 3);
  assert.deepStrictEqual(r.counts, { train: 2, tune: 1, final: 0, other: 0 });
  assert.strictEqual(r.okEntries[0].caption, 'a photo of a flower');
});

t('驗證：缺檔（image_missing）與跑到資料夾外（image_outside_folder）', () => {
  const r = D.validate([{ image: 'gone.jpg', text: 'x', exists: false, bytes: null }, { image: '../up.png', text: 'x', outside: true, exists: false, bytes: null }]);
  assert.deepStrictEqual(r.problems.map((p) => p.code), ['image_missing', 'image_outside_folder']);
  assert.strictEqual(r.problems[0].file, 'gone.jpg');
});

t('驗證：無法解碼（image_undecodable，含讀取失敗）', () => {
  const r = D.validate([E('junk.jpg', new Uint8Array(100).fill(7)), { image: 'locked.png', text: 'x', exists: true, bytes: null, readError: 'EACCES' }]);
  assert.deepStrictEqual(r.problems.map((p) => p.code), ['image_undecodable', 'image_undecodable']);
  assert.ok(r.problems[1].detail.indexOf('EACCES') >= 0);
});

t('驗證：尺寸過小（最短邊 < 32）與過大（最長邊 > 4096）', () => {
  const r = D.validate([E('tiny.png', uniq(png(16, 16), 1)), E('huge.png', uniq(png(5000, 64), 2))]);
  assert.deepStrictEqual(r.problems.map((p) => p.code), ['image_too_small', 'image_too_large']);
});

t('驗證：說明空白（text_empty）與過長（text_too_long，上限可設）', () => {
  const r = D.validate([E('a.png', uniq(png(64, 64), 1), { text: '   ' }), E('b.png', uniq(png(64, 64), 2), { text: '一二三四五六七八九十十一' })], { maxTextChars: 10 });
  assert.deepStrictEqual(r.problems.map((p) => p.code), ['text_empty', 'text_too_long']);
  assert.ok(r.problems[1].detail.indexOf('12 字') >= 0);
});

t('驗證：重複影像（sha256 相同）只標後面那一張', () => {
  const same = uniq(png(64, 64), 9);
  const r = D.validate([E('one.png', same), E('two.png', same)]);
  assert.deepStrictEqual(r.problems.map((p) => [p.code, p.file]), [['duplicate_image', 'two.png']]);
  assert.strictEqual(r.valid, 1);
});

t('驗證：split 不認得（bad_split）', () => {
  const r = D.validate([E('a.png', uniq(png(64, 64), 1), { split: 'dev' })]);
  assert.strictEqual(r.problems[0].code, 'bad_split');
  assert.strictEqual(r.counts.other, 1);
});

t('驗證：留出組與 train 相同影像（split_leak），train 那張仍保留', () => {
  const same = uniq(png(64, 64), 5);
  const r = D.validate([E('train.png', same), E('tune.png', same, { split: 'tune' }), E('x.png', uniq(png(64, 64), 6), { split: 'train' }), E('y.png', uniq(png(64, 64), 7), { split: 'train' })]);
  assert.deepStrictEqual(r.problems.map((p) => [p.code, p.file]), [['split_leak', 'tune.png']]);
  assert.ok(r.okEntries.some((e) => e.image === 'train.png'));
});

t('驗證：train 比例過低（split_ratio）', () => {
  const r = D.validate([E('a.png', uniq(png(64, 64), 1), { split: 'train' }), E('b.png', uniq(png(64, 64), 2), { split: 'tune' }), E('c.png', uniq(png(64, 64), 3), { split: 'final' })]);
  assert.ok(r.problems.some((p) => p.code === 'split_ratio'));
});

t('驗證：不拋出例外（null、數字、缺欄位的列）', () => {
  const r = D.validate([null, 5, { image: 3 }, {}]);
  assert.ok(r.total === 4 && r.valid === 0 && r.problems.length >= 4);
  assert.doesNotThrow(() => D.validate(null));
});

t('摘要：超過 40 筆問題時只列 5 筆，註明還有幾筆，且不超過 2000 字', () => {
  const entries = [];
  for (let i = 0; i < 40; i++) entries.push({ image: 'missing_' + i + '.jpg', text: '', exists: false, bytes: null });
  const s = D.summarize(D.validate(entries));
  assert.ok(D.cpLen(s) <= 2000);
  assert.strictEqual(s.split('\n- [').length - 1, 5);
  assert.ok(/…還有 75 筆（未列出）/.test(s), s);   // 40 筆 × 2 種問題 = 80，列出 5 筆，其餘 75
});

t('摘要：檔名極長時仍不超過 2000 字（截斷並註明）', () => {
  const long = 'x'.repeat(190);
  const entries = [];
  for (let i = 0; i < 60; i++) entries.push({ image: long + i, text: '', exists: false, bytes: null });
  const s = D.summarize(D.validate(entries), { lineChars: 1000, summaryMaxProblems: 60 });
  assert.ok(D.cpLen(s) <= 2000, 'len ' + D.cpLen(s));
});

t('摘要：沒有問題時只回一行', () => {
  const s = D.summarize(D.validate([E('a.png', uniq(png(64, 64), 1))]));
  assert.strictEqual(s, '資料驗證：共 1 筆（train 1 / tune 0 / final 0），可用 1 筆；未解碼驗證（未要求像素解碼，只做表頭檢查），沒有問題。');
});

t('摘要：Python 跳過時明寫「未解碼驗證」與原因；PIL 通過時寫已完整解碼', () => {
  const skipped = D.summarize(D.validate([E('a.png', uniq(png(64, 64), 1))], { pixelStatus: 'skipped', pixelReason: '找不到 Python' }));
  assert.ok(skipped.indexOf('未解碼驗證（找不到 Python，只做表頭檢查）') >= 0, skipped);
  const pil = D.summarize(D.validate([E('a.png', uniq(png(64, 64), 1))], { pixelStatus: 'pil' }));
  assert.ok(pil.indexOf('像素已用 PIL 完整解碼檢查') >= 0 && pil.indexOf('未解碼') < 0, pil);
});

t('像素：PIL 解碼失敗（image_decode_failed）；解碼後尺寸與表頭不符（image_dims_mismatch）；PIL 結果優先於表頭', () => {
  const bad = D.validate([E('cut.jpg', uniq(jpeg(64, 64), 1), { pixel: { ok: false, error: 'OSError: truncated' } })], { pixelStatus: 'pil' });
  assert.deepStrictEqual(bad.problems.map((p) => p.code), ['image_decode_failed']);
  const mism = D.validate([E('m.png', uniq(png(64, 64), 2), { pixel: { ok: true, w: 48, h: 64 } })], { pixelStatus: 'pil' });
  assert.deepStrictEqual(mism.problems.map((p) => p.code), ['image_dims_mismatch']);
  // 表頭看不懂但 PIL 能解：不算無法解碼
  const pilOk = D.validate([E('odd.bin', new Uint8Array(200).fill(3), { pixel: { ok: true, w: 64, h: 64 } })], { pixelStatus: 'pil' });
  assert.strictEqual(pilOk.problems.length, 0);
});

t('像素：decodeFromPixel 還原 RGB；缺資料回傳 null', () => {
  const rgb = Buffer.from([255, 0, 0, 0, 255, 0]);
  const px = D.decodeFromPixel({ pixel: { ok: true, w: 2, h: 1, rgb_b64: rgb.toString('base64') } });
  assert.deepStrictEqual([px.w, px.h, px.channels], [2, 1, 3]);
  assert.deepStrictEqual(Array.from(px.data), [255, 0, 0, 0, 255, 0]);
  assert.strictEqual(D.decodeFromPixel({ pixel: { ok: true, w: 2, h: 1 } }), null);
  assert.strictEqual(D.decodeFromPixel({}), null);
});

t('轉接：最近鄰縮放、值域 −0.5..0.5、留出組分桶、解碼失敗略過', () => {
  // 2×2 的紅（255,0,0,255）與黑；目標 2×2 → 每格取自己
  const red = { w: 2, h: 2, channels: 4, data: new Uint8Array([255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255]) };
  const black = { w: 2, h: 2, channels: 3, data: new Uint8Array(12) };
  const ok = [
    { image: 'r.png', caption: 'red', split: 'train' },
    { image: 'k.png', caption: 'black', split: 'tune' },
    { image: 'bad.png', caption: 'bad', split: 'train' },
  ];
  const decode = (e) => (e.image === 'r.png' ? red : e.image === 'k.png' ? black : null);
  const out = D.toTrainSet(ok, { H: 2, W: 2, decode: decode });
  assert.strictEqual(out.train.imgs.length, 1);
  assert.strictEqual(out.train.caps[0], 'red');
  assert.strictEqual(out.train.imgs[0].length, 12);
  assert.strictEqual(out.train.imgs[0][0], 0.5);
  assert.strictEqual(out.train.imgs[0][1], -0.5);
  assert.strictEqual(out.tune.files[0], 'k.png');
  assert.deepStrictEqual(out.skipped, [{ file: 'bad.png', reason: '像素解碼失敗' }]);
  assert.strictEqual(D.toTrainSet(ok, { decode: 'not a function' }).error, '缺少 decode 函式');
  // 沒給 decode 時預設取 PIL 的 RGB；這三列都沒有 pixel 資料，全部略過
  const dflt = D.toTrainSet(ok, { H: 2, W: 2 });
  assert.strictEqual(dflt.train.imgs.length, 0);
  assert.strictEqual(dflt.skipped.length, 3);
});

t('轉接：縮放取樣點與 image_prep_core 的最近鄰一致（4×4 → 2×2 取 (0,0),(0,2),(2,0),(2,2)）', () => {
  const data = new Uint8Array(4 * 4 * 3);
  for (let i = 0; i < 16; i++) data[i * 3] = i * 10;   // 紅通道＝像素編號×10
  const out = D.toTrainSet([{ image: 'g.png', caption: 'g', split: 'train' }], { H: 2, W: 2, decode: () => ({ w: 4, h: 4, channels: 3, data: data }) });
  const picked = [0, 2, 8, 10].map((k) => k * 10 / 255 - 0.5);
  picked.forEach((v, j) => assert.ok(Math.abs(out.train.imgs[0][j * 3] - v) < 1e-12, 'pixel ' + j));
});

t('資料夾：pairs.jsonl 模式（含範本、壞列、跑出資料夾）', () => {
  const dir = tmpdir();
  try {
    fs.writeFileSync(path.join(dir, 'a.png'), uniq(png(64, 64), 1));
    fs.writeFileSync(path.join(dir, 'b.jpg'), uniq(jpeg(64, 64), 2));
    fs.writeFileSync(path.join(dir, 'pairs.jsonl'), [
      '{"image":"a.png","text":"red rose"}',
      '{"image":"b.jpg","label":"roses","split":"tune"}',
      '{"image":"../escape.png","text":"x"}',
      'oops',
    ].join('\n'));
    const r = IO.loadFolder(dir, { template: 'a photo of a {label}' });
    assert.strictEqual(r.valid, 2);
    assert.deepStrictEqual(r.okEntries.map((e) => e.caption), ['red rose', 'a photo of a roses']);
    assert.deepStrictEqual(r.byCode, { manifest_bad_json: 1, image_outside_folder: 1 });
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

t('資料夾：同檔名 .txt 模式（沒有 .txt 的算 text_empty，重複檔抓出）', () => {
  const dir = tmpdir();
  try {
    fs.writeFileSync(path.join(dir, 'a.png'), uniq(png(64, 64), 1));
    fs.writeFileSync(path.join(dir, 'a.txt'), '  一朵紅玫瑰\n');
    fs.writeFileSync(path.join(dir, 'b.png'), uniq(png(64, 64), 2));
    fs.writeFileSync(path.join(dir, 'c.png'), uniq(png(64, 64), 2));
    fs.writeFileSync(path.join(dir, 'c.txt'), '描述');
    const r = IO.loadFolder(dir);
    assert.deepStrictEqual(r.byCode, { text_empty: 1, duplicate_image: 1 });
    assert.strictEqual(r.okEntries[0].caption, '一朵紅玫瑰');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

t('資料夾：不存在的資料夾回傳 folder_missing（不拋出）', () => {
  const r = IO.loadFolder(path.join(os.tmpdir(), 'no-such-dir-' + Date.now()));
  assert.deepStrictEqual(r.byCode, { folder_missing: 1 });
  assert.strictEqual(r.valid, 0);
});

t('像素（資料夾）：指定的 Python 不存在 → pixelCheck＝skipped，摘要寫未解碼驗證，不拋出', () => {
  const dir = tmpdir();
  try {
    fs.writeFileSync(path.join(dir, 'a.png'), uniq(png(64, 64), 1));
    const r = IO.loadFolder(dir, { pixelCheck: { python: path.join(dir, 'no-such-python.exe'), pixels: false } });
    assert.strictEqual(r.pixelCheck, 'skipped');
    assert.ok(r.pixelReason.indexOf('找不到 Python') >= 0);
    assert.ok(D.summarize(r).indexOf('未解碼驗證') >= 0);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

// 真 PIL 測試：只有設定 FA_PYTHON（指向有 PIL 的 python）才跑；否則列為 SKIP，不計入通過數
const PY = process.env.FA_PYTHON;
if (!PY) console.log('SKIP 像素（真 PIL）：未設定 FA_PYTHON（不計入通過數）');
if (PY) t('像素（真 PIL）：完整解碼通過、截斷的 jpg 抓出 image_decode_failed、RGB 還原長度正確', () => {
  const { spawnSync } = require('child_process');
  const dir = tmpdir();
  try {
    const mk = spawnSync(PY, ['-c', 'import sys\nfrom PIL import Image\nd=sys.argv[1]\nImage.new("RGB",(64,48),(255,0,0)).save(d+"/ok.png")\nImage.new("RGB",(64,64),(0,255,0)).save(d+"/full.jpg",quality=90)\n', dir], { encoding: 'utf8' });
    assert.strictEqual(mk.status, 0, mk.stderr);
    const full = fs.readFileSync(path.join(dir, 'full.jpg'));
    fs.writeFileSync(path.join(dir, 'cut.jpg'), full.subarray(0, Math.floor(full.length / 2)));
    fs.writeFileSync(path.join(dir, 'pairs.jsonl'), ['ok.png', 'full.jpg', 'cut.jpg'].map((f, i) => JSON.stringify({ image: f, text: 'x' + i })).join('\n'));
    const r = IO.loadFolder(dir, { pixelCheck: { python: PY, pixels: true } });
    assert.strictEqual(r.pixelCheck, 'pil');
    assert.deepStrictEqual(r.byCode, { image_decode_failed: 1 }, JSON.stringify(r.problems));
    assert.deepStrictEqual(r.okEntries.map((e) => e.image).sort(), ['full.jpg', 'ok.png']);
    const px = D.decodeFromPixel(r.okEntries.find((e) => e.image === 'ok.png'));
    assert.deepStrictEqual([px.w, px.h], [64, 48]);
    assert.strictEqual(px.data.length, 64 * 48 * 3);
    assert.strictEqual(px.data[0], 255);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

let pass = 0;
const fails = [];
for (const x of tests) {
  try { x.fn(); pass++; console.log('PASS ' + x.name); }
  catch (e) { fails.push(x.name); console.log('FAIL ' + x.name + ' — ' + (e && e.message)); }
}
console.log('\n' + pass + '/' + tests.length + ' 通過');
process.exit(fails.length ? 1 : 0);
