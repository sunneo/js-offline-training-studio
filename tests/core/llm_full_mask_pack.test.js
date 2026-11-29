'use strict';
// 資料打包的損失遮罩（llm_full_data.js）：messages 只計助理回覆，text 全計；攤平的位元組與 flattenRow 相同。
// 用法：node tests/core/llm_full_mask_pack.test.js
const path = require('path');
const D = require(path.join(__dirname, '../../core/llm_full_data.js'));

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const T = 64, V = 258;
const row = (o) => JSON.stringify(o);

// 1. messages：user 與 system 不計，assistant 內容與換行計入，role 標籤不計，EOS 計入
{
  const line = row({ messages: [{ role: 'user', content: '問' }, { role: 'assistant', content: '答A' }] });
  const r = D.rowsFromJsonl(line, T, V);
  check('messages 一列產生 1 個窗口', r.rows.length === 1 && r.masks.length === 1, r);
  const w = r.rows[0], mk = r.masks[0];
  const txt = D.flattenRow(JSON.parse(line));
  const bytes = D.utf8Bytes(txt);
  // 目標位置 t 對應 w[t+1]；w[1..] 依序是位元組 0.. 再接 EOS
  const pos = (byteIdx) => byteIdx + 1;   // w 的索引（BOS 在 0）
  const userStart = txt.indexOf('user: ');
  const asstContent = txt.indexOf('答A');
  const asstNl = txt.indexOf('答A') + '答A'.length;   // 助理內容後的換行（UTF-8 1 byte）
  // 把字元索引換成位元組索引
  const byteIdxOf = (charIdx) => D.utf8Bytes(txt.slice(0, charIdx)).length;
  const counted = (byteIdx) => mk[pos(byteIdx) - 1] === 1;   // 目標位置 t＝w 索引 t+1，所以 mk 索引＝w 索引 − 1
  check('user 的 role 標籤不計', !counted(byteIdxOf(userStart)) && !counted(byteIdxOf(userStart) + 3), { mk });
  check('user 內容不計', !counted(byteIdxOf(txt.indexOf('問'))));
  check('assistant 的 role 標籤不計', !counted(byteIdxOf(txt.indexOf('assistant: '))));
  check('assistant 內容計入', counted(byteIdxOf(asstContent)) && counted(byteIdxOf(asstContent) + 2));
  check('assistant 後的換行計入', counted(byteIdxOf(asstNl)));
  const eosT = bytes.length;   // EOS 在 w 的索引 bytes.length+1，目標索引 bytes.length
  check('EOS 計入', mk[eosT] === 1, { eosT, mk: mk.slice(eosT - 2, eosT + 2) });
  check('window 的 token 與 flattenRow 位元組一致', w[0] === D.BOS && w.slice(1, 1 + bytes.length).every((x, i) => x === bytes[i]) && w[1 + bytes.length] === D.EOS);
}

// 2. text：全部計入（除了 BOS，它不是目標）
{
  const r = D.rowsFromJsonl(row({ text: 'abc' }), T, V);
  const mk = r.masks[0];
  check('text 的所有目標位置都計入（含補位，與舊行為相同）', mk.every((x) => x === 1), mk.slice(0, 8));
}

// 3. messages 沒有助理內容：略過（沒有可學的位置）
{
  const r = D.rowsFromJsonl(row({ messages: [{ role: 'user', content: '只有問題' }] }), T, V);
  check('沒有助理內容的 messages 列被略過', r.rows.length === 0 && r.skipped === 1, r);
}

// 4. 提示換掉、助理回覆不變：遮罩與計入的目標位元組都不變（資料層的等價性）
{
  const a = D.rowsFromJsonl(row({ messages: [{ role: 'user', content: '甲甲甲' }, { role: 'assistant', content: '回覆' }] }), T, V);
  // 位元組長度要相同（都是 9 bytes），遮罩的位置才可比
  const b = D.rowsFromJsonl(row({ messages: [{ role: 'user', content: '乙乙乙' }, { role: 'assistant', content: '回覆' }] }), T, V);
  const countedTargets = (r) => { const out = []; r.rows[0].forEach((x, k) => { if (k > 0 && r.masks[0][k - 1] === 1) out.push(x); }); return out; };
  check('提示換掉：遮罩不變', JSON.stringify(a.masks) === JSON.stringify(b.masks));
  check('提示換掉：計入的目標詞元不變', JSON.stringify(countedTargets(a)) === JSON.stringify(countedTargets(b)), { a: countedTargets(a), b: countedTargets(b) });
}

// 5. 窗口跨界：長資料切成多個窗口，每個窗口的遮罩與 token 對齊，且至少一個計入位置
{
  const long = '答'.repeat(40);
  const r = D.rowsFromJsonl(row({ messages: [{ role: 'user', content: 'Q'.repeat(30) }, { role: 'assistant', content: long }] }), 16, V);
  check('多窗口：每列長 T+1、遮罩長 T、每列至少一個計入', r.rows.every((w) => w.length === 17) && r.masks.every((m) => m.length === 16 && m.some((x) => x === 1)), { n: r.rows.length });
}

console.log('\n' + ok + ' passed, ' + bad + ' failed');
if (bad) process.exit(1);
