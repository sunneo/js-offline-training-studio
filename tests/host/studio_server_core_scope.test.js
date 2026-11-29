'use strict';
// 回歸：studio_server_core.js 外層宣告的模組常數（A、F、…、VCo、VRn、VEd）必須全部傳進 factory 並出現在參數表，
// 否則路由內用到時會「X is not defined」（2026-11-30 VLM 畫面實機：VCo is not defined；節點測試沒走到該分支而沒發現）。
const fs = require('fs'), path = require('path');
const src = fs.readFileSync(path.join(__dirname, '..', '..', 'host', 'studio_server_core.js'), 'utf8');
const head = src.slice(src.indexOf('(function (root, factory) {'), src.indexOf('})(typeof self'));
const declared = [...head.matchAll(/^\s*const (\w+) = \(typeof module/gm)].map((m) => m[1]);
const call = /module\.exports = factory\(([^)]*)\)/.exec(head)[1].split(',').map((x) => x.trim());
const params = /\}\)\(typeof self[^\n]*function \(([^)]*)\)/.exec(src)[1].split(',').map((x) => x.trim());
let bad = 0;
for (const n of declared) { if (!call.includes(n)) { console.log('FAIL 外層宣告但沒傳進 factory：' + n); bad++; } if (!params.includes(n) && !['A','F','T','Lay','Ing','Cln','Reg','Ev','Sy','ST','Te','Si','PPl','PLv','PAd','PRt','PLm','LXp','DEd','MEv','EGr','LFA','HCP','CKC','CovM','TypesM','LFC','HR','HCW'].includes(n)) { console.log('FAIL 參數表缺：' + n); bad++; } }
for (const n of ['VCo', 'VRn', 'VEd']) { if (!call.includes(n) || !params.includes(n)) { console.log('FAIL ' + n + ' 沒接進 factory'); bad++; } }
if (call.length !== params.length) { console.log('FAIL 傳入 ' + call.length + ' 個、參數表 ' + params.length + ' 個'); bad++; }
console.log(bad ? bad + ' 項失敗' : 'ok：外層宣告 ' + declared.length + ' 個，factory 參數 ' + params.length + ' 個，一致');
process.exit(bad ? 1 : 0);
