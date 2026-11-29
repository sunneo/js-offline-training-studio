'use strict';
// 測試執行器：依序執行 tests/**/*.test.js 與 *_test.js（可選參數：只跑某個子目錄）。
// 判定：子行程結束碼 0 即通過。輸出每檔 PASS／FAIL 與總數。
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const root = path.join(__dirname);
const only = process.argv[2] || '';
const files = [];
(function walk(dir) {
  for (const n of fs.readdirSync(dir).sort()) {
    const p = path.join(dir, n);
    if (fs.statSync(p).isDirectory()) walk(p);
    else if (/(\.test\.js|_test\.js)$/.test(n)) files.push(p);
  }
})(root);

let pass = 0, fail = 0;
for (const f of files) {
  const rel = path.relative(root, f).split(path.sep).join('/');
  if (only && !rel.startsWith(only + '/')) continue;
  const r = spawnSync(process.execPath, [f], { cwd: path.dirname(f), encoding: 'utf8', timeout: 600000 });
  if (r.status === 0) { pass++; console.log('PASS ' + rel); }
  else { fail++; console.log('FAIL ' + rel + ' (exit ' + r.status + ')'); }
}
console.log('\n' + (pass + fail) + ' 檔：' + pass + ' 通過，' + fail + ' 失敗');
process.exit(fail ? 1 : 0);
