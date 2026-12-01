'use strict';
// 找一個有 torch 的 Python（全域 Python 不得 pip install；本機用隔離環境）：FA_TEST_PYTHON，其次 tw_stock_db/ai-temp/diffusers-env，最後 PATH 上的 python。找不到回傳 null（測試略過並說明）。
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
function find() {
  const cands = [process.env.FA_TEST_PYTHON, path.resolve(__dirname, '..', '..', '..', 'tw_stock_db', 'ai-temp', 'diffusers-env', 'Scripts', 'python.exe'), 'python'].filter(Boolean);
  for (const c of cands) {
    if (c !== 'python' && !fs.existsSync(c)) continue;
    const r = cp.spawnSync(c, ['-c', 'import torch'], { encoding: 'utf8' });
    if (r.status === 0) return c;
  }
  return null;
}
module.exports = { find };
