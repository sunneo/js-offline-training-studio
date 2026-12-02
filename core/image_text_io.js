(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaImageTextIO = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 圖片＋文字資料夾的讀取層（Node 專用）：讀 pairs.jsonl；沒有時改用「同檔名 .txt」的資料夾。
// 不拋出未捕捉例外：任何錯誤都變成結構化問題。驗證本身在 core/image_text_dataset.js。
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const D = require('./image_text_dataset.js');

const IMG_EXT = /\.(png|jpe?g|gif|bmp|webp)$/i;

// 讀一個資料夾，回傳 D.validate 的結果（再加上 root）
function loadFolder(dir, options) {
  const o = Object.assign({}, options || {});
  const pre = [];
  let result;
  try {
    const root = path.resolve(String(dir == null ? '' : dir));
    if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) {
      return Object.assign(D.validate([], Object.assign({}, o, { preProblems: [{ code: 'folder_missing', file: String(dir), detail: '資料夾不存在' }] })), { root: root });
    }
    const manifestPath = path.join(root, 'pairs.jsonl');
    let rows;
    if (fs.existsSync(manifestPath)) {
      const parsed = D.parseManifest(fs.readFileSync(manifestPath, 'utf8'));
      parsed.problems.forEach((p) => pre.push(p));
      rows = parsed.rows;
    } else {
      rows = fs.readdirSync(root).sort().filter((n) => IMG_EXT.test(n)).map((n) => {
        const txt = path.join(root, n.replace(/\.[^.]+$/, '.txt'));
        let text = null;
        try { if (fs.existsSync(txt)) text = fs.readFileSync(txt, 'utf8'); } catch (e) { text = null; }
        return { image: n, text: text == null ? '' : text, label: null, split: null, where: n };
      });
    }
    const entries = rows.map((r) => {
      const full = path.resolve(root, r.image);
      const rel = path.relative(root, full);
      const outside = rel.startsWith('..') || path.isAbsolute(rel);
      const base = { image: r.image, text: r.text, label: r.label, split: r.split };
      if (outside) return Object.assign(base, { outside: true, exists: false, bytes: null });
      let exists = false;
      try { exists = fs.existsSync(full) && fs.statSync(full).isFile(); } catch (e) { exists = false; }
      if (!exists) return Object.assign(base, { exists: false, bytes: null });
      try {
        const bytes = new Uint8Array(fs.readFileSync(full));
        return Object.assign(base, { exists: true, bytes: bytes, sha256: crypto.createHash('sha256').update(bytes).digest('hex') });
      } catch (e) {
        return Object.assign(base, { exists: true, bytes: null, readError: e && e.code ? e.code : String(e && e.message || e) });
      }
    });
    result = D.validate(entries, Object.assign({}, o, { preProblems: pre }));
    result.root = root;
    return result;
  } catch (e) {
    return D.validate([], Object.assign({}, o, { preProblems: pre.concat([{ code: 'folder_error', file: String(dir), detail: String(e && e.message || e).slice(0, 200) }]) }));
  }
}

return { loadFolder: loadFolder };
});
