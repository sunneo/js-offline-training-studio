(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaImageTextIO = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 圖片＋文字資料夾的讀取層（Node 專用）：讀 pairs.jsonl；沒有時改用「同檔名 .txt」的資料夾。
// 不拋出未捕捉例外：任何錯誤都變成結構化問題。驗證本身在 core/image_text_dataset.js。
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const os = require('os');
const { execFileSync } = require('child_process');
const D = require('./image_text_dataset.js');

const IMG_EXT = /\.(png|jpe?g|gif|bmp|webp)$/i;
const DECODE_SCRIPT = path.join(__dirname, '..', 'python', 'image_text_decode.py');

// 像素解碼（PIL，經 python/image_text_decode.py，批次一次呼叫）。
// cfg 沒給 → 'off'（摘要會寫「未解碼驗證」）；給了但 Python 不存在或執行失敗 → 'skipped'（附原因）；成功 → 'pil'。
// 解碼結果掛在 entry.pixel；cfg.pixels＝true 時同時帶回整張 RGB（rgb_b64），給訓練轉接用。
function runPixelCheck(entries, root, cfg) {
  if (!cfg) return { status: 'off', reason: '' };
  const py = cfg.python;
  if (!py) return { status: 'skipped', reason: '未指定 Python' };
  if (!fs.existsSync(py)) return { status: 'skipped', reason: '找不到 Python：' + py };
  const idx = [];
  entries.forEach((e, i) => { if (e.exists && e.bytes && !e.outside) idx.push(i); });
  if (!idx.length) return { status: 'pil', reason: '' };
  try {
    const out = execFileSync(py, [DECODE_SCRIPT], { windowsHide: true,
      input: JSON.stringify({ files: idx.map((i) => path.join(root, entries[i].image)), pixels: !!cfg.pixels }),
      cwd: os.tmpdir(), maxBuffer: 512 * 1024 * 1024, timeout: 600000, encoding: 'utf8',
    });
    const res = JSON.parse(out);
    if (!Array.isArray(res) || res.length !== idx.length) throw new Error('回傳筆數不符');
    idx.forEach((ei, k) => { entries[ei].pixel = res[k]; });
    return { status: 'pil', reason: '' };
  } catch (e) {
    return { status: 'skipped', reason: 'Python 執行失敗：' + String(e && e.message || e).split('\n')[0].slice(0, 120) };
  }
}

// 讀一個資料夾，回傳 D.validate 的結果（再加上 root）
// options.pixelCheck＝{ python: 'python.exe 路徑', pixels: true|false }；不給就不做像素解碼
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
    const px = runPixelCheck(entries, root, o.pixelCheck);
    result = D.validate(entries, Object.assign({}, o, { preProblems: pre, pixelStatus: px.status, pixelReason: px.reason }));
    result.root = root;
    return result;
  } catch (e) {
    return D.validate([], Object.assign({}, o, { preProblems: pre.concat([{ code: 'folder_error', file: String(dir), detail: String(e && e.message || e).slice(0, 200) }]) }));
  }
}

return { loadFolder: loadFolder };
});
