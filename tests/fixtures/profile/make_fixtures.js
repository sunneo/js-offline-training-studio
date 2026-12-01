'use strict';
// 產生側寫測資（小量、可提交）：node tests/fixtures/profile/make_fixtures.js
// 內容是合成的（不含真人資料）。PNG 是最小的單色圖，尺寸各不同。
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const dir = __dirname;
const w = (rel, text) => { const p = path.join(dir, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, text, 'utf8'); };
const jl = (rows) => rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
const crc = (buf) => { let c, t = []; for (let n = 0; n < 256; n++) { c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } let x = 0xffffffff; for (const b of buf) x = t[(x ^ b) & 0xff] ^ (x >>> 8); return (x ^ 0xffffffff) >>> 0; };
const chunk = (type, data) => { const len = Buffer.alloc(4); len.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([len, td, c]); };
function png(wd, ht, rgb) { const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]); const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(wd, 0); ihdr.writeUInt32BE(ht, 4); ihdr[8] = 8; ihdr[9] = 2; const raw = []; for (let y = 0; y < ht; y++) { raw.push(0); for (let x = 0; x < wd; x++) raw.push(rgb[0], rgb[1], rgb[2]); } return Buffer.concat([sig, chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(Buffer.from(raw))), chunk('IEND', Buffer.alloc(0))]); }

// 1) 文字分類：平衡（40 筆，2 類）與不平衡（90:10）
const cats = { sports: ['球隊今晚以三比一獲勝', '選手打破大會紀錄', '主角投進關鍵三分球', '比賽延長賽定勝負'], finance: ['央行宣布升息半碼', '股市週一收跌', '外資連續三日買超', '房貸利率小幅調高'] };
const bal = []; for (let i = 0; i < 40; i++) { const k = i % 2 ? 'sports' : 'finance'; bal.push({ text: cats[k][i % 4] + '（第' + i + '則）', label: k }); }
w('cls_balanced.jsonl', jl(bal));
const imb = []; for (let i = 0; i < 100; i++) imb.push({ text: (i < 90 ? cats.sports : cats.finance)[i % 4] + '第' + i + '則', label: i < 90 ? 'sports' : 'finance' });
w('cls_imbalanced.jsonl', jl(imb));
// 2) 問答壞檔：第 3、7 行壞掉，第 5 行空白
const qa = []; for (let i = 0; i < 12; i++) qa.push({ question: '問題' + i + '：水在幾度沸騰？', answer: '100 度' });
const qaLines = qa.map((r) => JSON.stringify(r)); qaLines[2] = '{"question": "壞掉的行'; qaLines[6] = 'not json at all'; qaLines.splice(4, 0, '');
w('qa_bad.jsonl', qaLines.join('\n') + '\n');
// 3) 重複與個資：重複 2 筆、含電郵與手機號碼（只做計數，不輸出內容）
w('dup_pii.jsonl', jl([{ text: '請寄到 user@example.com', label: 'a' }, { text: '聯絡 0912345678', label: 'b' }, { text: '一般句子', label: 'a' }, { text: '一般句子', label: 'a' }, { text: '一般句子二', label: 'b' }]));
// 4) 空檔與只有空白
w('empty.jsonl', '');
w('blank_lines.jsonl', '\n\n\n');
// 5) csv／tsv／txt
w('tiny.csv', 'text,label\n好的服務,pos\n很差的體驗,neg\n還可以,pos\n');
w('data.tsv', 'prompt\tresponse\n1+1\t2\n首都\t台北\n');
w('notes.txt', '這是一段一般文字。\n第二行內容。\n第三行內容。\n');
// 6) 圖像：圖片資料夾加 captions（3 張有說明、1 張沒有；另有一則說明找不到圖）
png(32, 32, [200, 30, 30]); w('captions/a.png', ''); fs.writeFileSync(path.join(dir, 'captions/a.png'), png(32, 32, [200, 30, 30]));
fs.writeFileSync(path.join(dir, 'captions/b.png'), png(64, 48, [30, 200, 30]));
fs.writeFileSync(path.join(dir, 'captions/c.png'), png(40, 40, [30, 30, 200]));
fs.writeFileSync(path.join(dir, 'captions/d.png'), png(16, 16, [90, 90, 90]));
w('captions/captions.jsonl', jl([{ file: 'a.png', caption: '紅色的方塊' }, { file: 'b.png', caption: '綠色的長方形' }, { file: 'c.png', caption: '藍色的正方形' }, { file: 'zz.png', caption: '找不到的圖' }]));
// 7) 音檔加逐字稿（音檔只配對，不分析內容；內容是 44 位元組的假 WAV 標頭）
fs.writeFileSync(path.join(dir, 'audio/clip1.wav'), Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(40)]));
w('audio/clip1.txt', '今天天氣很好。\n');
fs.writeFileSync(path.join(dir, 'audio/clip2.wav'), Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(40)]));
// 8) 程式碼檔
w('code/sample.py', 'def add(a, b):\n    return a + b\n\nprint(add(1, 2))\n');
w('code/util.js', 'function twice(x) { return x * 2; }\nmodule.exports = { twice };\n');
// 9) 對話（多輪）
w('chat.jsonl', jl([{ messages: [{ role: 'user', content: '你好' }, { role: 'assistant', content: '您好，有什麼可以幫忙？' }] }, { messages: [{ role: 'user', content: '天氣如何' }, { role: 'assistant', content: '今天晴。' }] }]));
console.log('fixtures written to ' + dir);
