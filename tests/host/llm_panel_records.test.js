'use strict';
// 全參數面板的每步損失與毫秒顯示：從檢視器範本取出 recText（單行函式）實際執行，核對格式與空值處理。
// 用法：node renderer/src/studio/llm_panel_records.test.js
const fs = require('fs');
const path = require('path');
let ok = 0, bad = 0;
const check = (n, c, d) => { if (c) { ok++; console.log('ok   ' + n); } else { bad++; console.log('FAIL ' + n + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const tpl = fs.readFileSync(path.join(__dirname, '../../viewer/studio-viewer.template.html'), 'utf8');
const start = tpl.indexOf('function recText(rs){');
check('範本含 recText', start >= 0);
const end = tpl.indexOf('\n', start);
const fnSrc = tpl.slice(start, end);
const recText = new Function(fnSrc + '\nreturn recText;')();

check('沒有紀錄回傳空字串', recText([]) === '' && recText(undefined) === '');
check('每步一行：步號、損失（4 位小數）、毫秒（1 位小數）',
  recText([{ step: 1, loss: 5.123456, ms: 12.34 }, { step: 2, loss: 4.5, ms: 11.96 }]) === '第 1 步：損失 5.1235，12.3 ms\n第 2 步：損失 4.5000，12.0 ms',
  recText([{ step: 1, loss: 5.123456, ms: 12.34 }, { step: 2, loss: 4.5, ms: 11.96 }]));
check('缺少損失或毫秒時顯示破折號', recText([{ step: 3 }]) === '第 3 步：損失 —，— ms', recText([{ step: 3 }]));
check('範本的面板把紀錄接到狀態文字後', /recText\(s\.records\|\|\[\]\)/.test(tpl));

console.log('\n' + ok + ' 通過，' + bad + ' 失敗');
if (bad) process.exit(1);
