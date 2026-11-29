'use strict';
// llm 面板的協作勾選：從檢視器範本取出 coopNoteText（單行函式）實際執行；核對狀態文字與 cudaweb 不可用的原因；
// 並核對面板的開始按鈕會把 coop 欄位送出、開面板時會讀偏好。
// 用法：node renderer/src/studio/llm_panel_coop.test.js
const fs = require('fs');
const path = require('path');
let ok = 0, bad = 0;
const check = (n, c, d) => { if (c) { ok++; console.log('ok   ' + n); } else { bad++; console.log('FAIL ' + n + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const tpl = fs.readFileSync(path.join(__dirname, '../../viewer/studio-viewer.template.html'), 'utf8');
const start = tpl.indexOf('function coopNoteText(');
check('範本含 coopNoteText', start >= 0);
const end = tpl.indexOf('\n', start);
const coopNoteText = new Function(tpl.slice(start, end) + '\nreturn coopNoteText;')();

const off = coopNoteText({ enabled: false }, { ok: true, reason: '' });
check('預設關：狀態寫已關閉並指向協作面板', /已關閉/.test(off) && /協作面板/.test(off), off);
check('偏好未設定（undefined）也視為關閉', /已關閉/.test(coopNoteText(undefined, { ok: true, reason: '' })));
check('偏好開啟且 cudaweb 可用：寫已開啟、沒有原因', /已開啟/.test(coopNoteText({ enabled: true }, { ok: true, reason: '' })) && !/不可用/.test(coopNoteText({ enabled: true }, { ok: true, reason: '' })));
const blocked = coopNoteText({ enabled: false }, { ok: false, reason: 'cudaweb 不可用：這個環境沒有 WebGPU 裝置' });
check('cudaweb 不可用：狀態附具體原因（409 的來源）', /cudaweb 不可用：這個環境沒有 WebGPU 裝置/.test(blocked), blocked);
check('原因為空時仍有明確文字', /原因未知/.test(coopNoteText({ enabled: false }, { ok: false })));

// 面板接線：開始按鈕送出 coop（開關與批次），開面板時讀 /api/hetero/coop 並帶入勾選
check('開始按鈕送出 coop:{enabled:cb.checked,batch:4}', /coop:\{enabled:cb\.checked,batch:4\}/.test(tpl));
check('面板開啟時讀 /api/hetero/coop 並更新勾選與狀態', /api\('GET','\/api\/hetero\/coop'\)\.then\([\s\S]*?cb\.checked=!!\(x\.prefs&&x\.prefs\.enabled\)/.test(tpl));
check('勾選列出現在後端列之後', tpl.indexOf("text:' 協作（cudaweb＋cpu-py；預設關）'") > tpl.indexOf("text:'後端'"));
check('協作勾選預設關（沒有偏好時 checked=false）', /var cb=h\('input',\{type:'checkbox'\}\)/.test(tpl) && !/cb\.checked=true/.test(tpl));

console.log('\n' + ok + ' 通過，' + bad + ' 失敗');
if (bad) process.exit(1);
