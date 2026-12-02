(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaImageText = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 圖片＋文字監督資料：解析 pairs.jsonl、從範本產生說明、表頭驗證（純函式，不讀檔、不解碼像素）、
// 有字數上限的摘要（之後要回饋給 AI 對話用）、轉成擴散訓練的輸入（imgs＝每張 H·W·3 的平鋪陣列，值域 −0.5..0.5；caps＝說明文字）。
// 檔案讀取在 core/image_text_io.js；像素解碼由呼叫端注入 decode（瀏覽器可用 createImageBitmap，Node 沒有內建解碼器）。

const SPLITS = ['train', 'tune', 'final'];
const HOLDOUT = ['tune', 'final'];
const DEFAULTS = {
  maxTextChars: 300,        // 說明字數上限（Unicode 字元）
  minSide: 32,              // 最短邊下限（像素）
  maxSide: 4096,            // 最長邊上限（像素）
  minTrainFraction: 0.6,    // train 至少占的比例
  template: null,           // 只有類別時的範本，例如 "a photo of a {label}"
  summaryChars: 2000,       // 摘要上限（字元）
  summaryMaxProblems: 5,    // 摘要最多列幾筆問題
  lineChars: 120,           // 摘要每行的檔名／說明截斷長度
};

function cpLen(s) { return Array.from(String(s)).length; }
function clip(s, n) { const a = Array.from(String(s == null ? '' : s)); return a.length > n ? a.slice(0, n - 1).join('') + '…' : a.join(''); }
function prob(code, file, detail) { return { code: code, file: String(file == null ? '' : file), detail: clip(detail, 200) }; }

// ---- 表頭解析（只看前幾十個位元組；不保證像素能完整解碼） ----
function u16be(b, p) { return (b[p] << 8) | b[p + 1]; }
function u32be(b, p) { return ((b[p] << 24) | (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3]) >>> 0; }
function u16le(b, p) { return b[p] | (b[p + 1] << 8); }
function u24le(b, p) { return b[p] | (b[p + 1] << 8) | (b[p + 2] << 16); }
function u32le(b, p) { return (b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)) >>> 0; }

// 回傳 { format, w, h }，無法辨識回傳 null
function parseHeader(bytes) {
  try {
    const b = bytes;
    if (!b || typeof b.length !== 'number' || b.length < 10) return null;
    const ascii = (p, s) => { for (let i = 0; i < s.length; i++) if (b[p + i] !== s.charCodeAt(i)) return false; return true; };
    const ok = (format, w, h) => (w > 0 && h > 0 ? { format: format, w: w, h: h } : null);
    if (b[0] === 0x89 && ascii(1, 'PNG') && b[4] === 0x0d && b[5] === 0x0a && b[6] === 0x1a && b[7] === 0x0a) {
      if (b.length < 24 || !ascii(12, 'IHDR')) return null;
      return ok('png', u32be(b, 16), u32be(b, 20));
    }
    if (b[0] === 0xff && b[1] === 0xd8) {
      let p = 2;
      while (p + 4 <= b.length) {
        if (b[p] !== 0xff) return null;
        const m = b[p + 1];
        if (m === 0xff) { p++; continue; }
        if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
          if (p + 9 > b.length) return null;
          return ok('jpeg', u16be(b, p + 7), u16be(b, p + 5));
        }
        if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) { p += 2; continue; }
        if (m === 0xd9 || m === 0xda) return null;
        const len = u16be(b, p + 2);
        if (len < 2) return null;
        p += 2 + len;
      }
      return null;
    }
    if (ascii(0, 'GIF87a') || ascii(0, 'GIF89a')) return ok('gif', u16le(b, 6), u16le(b, 8));
    if (ascii(0, 'BM') && b.length >= 26) {
      const h = (b[22] | (b[23] << 8) | (b[24] << 16) | (b[25] << 24));
      return ok('bmp', u32le(b, 18), Math.abs(h));
    }
    if (ascii(0, 'RIFF') && ascii(8, 'WEBP') && b.length >= 30) {
      if (ascii(12, 'VP8X')) return ok('webp', u24le(b, 24) + 1, u24le(b, 27) + 1);
      if (ascii(12, 'VP8L') && b[20] === 0x2f) { const bits = u32le(b, 21); return ok('webp', (bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1); }
      if (ascii(12, 'VP8 ') && b[23] === 0x9d && b[24] === 0x01 && b[25] === 0x2a) return ok('webp', u16le(b, 26) & 0x3fff, u16le(b, 28) & 0x3fff);
    }
    return null;
  } catch (e) { return null; }
}

// ---- pairs.jsonl：每行 {image, text?, label?, split?}；壞行列為問題，不中斷 ----
function parseManifest(text) {
  const rows = [], problems = [];
  String(text == null ? '' : text).split(/\r?\n/).forEach((ln, i) => {
    if (!ln.trim()) return;
    const where = 'pairs.jsonl:' + (i + 1);
    let o;
    try { o = JSON.parse(ln); } catch (e) { problems.push(prob('manifest_bad_json', where, '第 ' + (i + 1) + ' 行不是合法 JSON')); return; }
    if (!o || typeof o !== 'object' || Array.isArray(o) || typeof o.image !== 'string' || !o.image) {
      problems.push(prob('manifest_bad_row', where, '缺少 image 欄位（相對路徑）')); return;
    }
    rows.push({
      image: o.image,
      text: typeof o.text === 'string' ? o.text : (o.text == null ? null : undefined),
      label: o.label == null ? null : String(o.label),
      split: o.split == null ? null : String(o.split),
      where: where,
    });
  });
  return { rows: rows, problems: problems };
}

// 說明來源：有 text 用 text；text 缺（null）且有 label 才用範本；text 是空字串就保持空（會被判為 text_empty）
function captionFor(row, template) {
  if (typeof row.text === 'string') return row.text;
  if (row.label != null && typeof template === 'string' && template.indexOf('{label}') >= 0) return template.split('{label}').join(row.label);
  return '';
}

// ---- 驗證（純函式）----
// entries：[{image, split?, text?, label?, sha256?, exists, bytes（Uint8Array 或 null）, outside?, readError?}]
// 回傳 { total, valid, counts, problems, byCode, okEntries }；okEntries 是沒有任何問題的列（已附 caption）
function validate(entries, options) {
  const o = Object.assign({}, DEFAULTS, options || {});
  const list = Array.isArray(entries) ? entries : [];
  const problems = Array.isArray(o.preProblems) ? o.preProblems.slice() : [];
  const counts = { train: 0, tune: 0, final: 0, other: 0 };
  const seenSha = new Map();
  const trainSha = new Map();
  const okEntries = [];
  const pending = [];
  list.forEach((e, idx) => {
    try {
      const img = e && typeof e.image === 'string' ? e.image : '#' + (idx + 1);
      const own = [];
      const splitRaw = e && e.split != null && e.split !== '' ? String(e.split) : 'train';
      const split = SPLITS.indexOf(splitRaw) >= 0 ? splitRaw : 'other';
      if (split === 'other') own.push(prob('bad_split', img, 'split 必須是 train／tune／final，收到「' + splitRaw + '」'));
      counts[split]++;
      const caption = captionFor(e || {}, o.template).trim();
      if (!caption) own.push(prob('text_empty', img, '說明是空的'));
      else if (cpLen(caption) > o.maxTextChars) own.push(prob('text_too_long', img, '說明 ' + cpLen(caption) + ' 字，上限 ' + o.maxTextChars));
      if (e && e.outside) own.push(prob('image_outside_folder', img, '路徑跑到資料夾外'));
      else if (!e || !e.exists) own.push(prob('image_missing', img, '檔案不存在'));
      else if (!e.bytes) own.push(prob('image_undecodable', img, '讀取失敗：' + clip(e.readError || '未知', 80)));
      else {
        const hdr = parseHeader(e.bytes);
        const px = e.pixel || null;       // 有 PIL 結果時以它為準（完整解碼）；沒有才看表頭
        let dims = null;
        if (px) {
          if (px.ok === false) own.push(prob('image_decode_failed', img, 'PIL 完整解碼失敗：' + clip(px.error || '未知', 120)));
          else {
            dims = { w: px.w, h: px.h };
            if (hdr && (hdr.w !== px.w || hdr.h !== px.h)) own.push(prob('image_dims_mismatch', img, '表頭 ' + hdr.w + '×' + hdr.h + '，解碼後 ' + px.w + '×' + px.h));
          }
        } else if (!hdr) own.push(prob('image_undecodable', img, '表頭無法辨識（非支援格式或已損毀）'));
        else dims = hdr;
        if (dims) {
          const shortSide = Math.min(dims.w, dims.h), longSide = Math.max(dims.w, dims.h);
          if (shortSide < o.minSide) own.push(prob('image_too_small', img, dims.w + '×' + dims.h + '，最短邊需 ≥ ' + o.minSide));
          if (longSide > o.maxSide) own.push(prob('image_too_large', img, dims.w + '×' + dims.h + '，最長邊需 ≤ ' + o.maxSide));
        }
        // 重複只看影像本身：表頭或解碼有問題的影像不登記；train 與留出組之間的相同影像交給 split_leak
        const IMG_BAD = ['image_undecodable', 'image_decode_failed', 'image_too_small', 'image_too_large'];
        if (e.sha256 && !own.some((x) => IMG_BAD.indexOf(x.code) >= 0)) {
          const prior = seenSha.get(e.sha256);
          if (!prior) seenSha.set(e.sha256, { image: img, train: split === 'train' });
          else if (prior.train === (split === 'train')) own.push(prob('duplicate_image', img, prior.image === img ? '同一檔案被列了兩次' : '與 ' + prior.image + ' 相同（sha256）'));
        }
      }
      if (split === 'train' && e && e.exists && e.sha256 && !trainSha.has(e.sha256)) trainSha.set(e.sha256, img);
      pending.push({ e: e, img: img, split: split, caption: caption, own: own });
    } catch (err) {
      problems.push(prob('internal_error', '#' + (idx + 1), String(err && err.message || err)));
    }
  });
  // 留出組不得與 train 有相同影像（sha256）；此檢查要等 train 全部收完
  pending.forEach((p) => {
    if (HOLDOUT.indexOf(p.split) >= 0 && p.e && p.e.sha256 && trainSha.has(p.e.sha256)) {
      p.own.push(prob('split_leak', p.img, p.split + ' 與 train 的 ' + trainSha.get(p.e.sha256) + ' 相同（洩漏）'));
    }
  });
  pending.forEach((p) => {
    p.own.forEach((x) => problems.push(x));
    if (!p.own.length) okEntries.push(Object.assign({}, p.e, { caption: p.caption, split: p.split }));
  });
  const total = list.length;
  const pixelStatus = o.pixelStatus || 'off';
  if (total > 0 && counts.train / total < o.minTrainFraction) {
    problems.push(prob('split_ratio', '*', 'train 只占 ' + Math.round(100 * counts.train / total) + '%，低於 ' + Math.round(100 * o.minTrainFraction) + '%'));
  }
  const byCode = {};
  problems.forEach((x) => { byCode[x.code] = (byCode[x.code] || 0) + 1; });
  return { total: total, valid: okEntries.length, counts: counts, problems: problems, byCode: byCode, okEntries: okEntries,
    pixelCheck: pixelStatus, pixelReason: o.pixelReason || '' };
}

// 摘要裡「像素有沒有解碼」的說明：pil＝已完整解碼；其餘一律寫「未解碼驗證」，不靜默通過
function pixelNote(result) {
  if (result.pixelCheck === 'pil') return '；像素已用 PIL 完整解碼檢查';
  if (result.pixelCheck === 'skipped') return '；未解碼驗證（' + (result.pixelReason || '原因不明') + '，只做表頭檢查）';
  return '；未解碼驗證（未要求像素解碼，只做表頭檢查）';
}

// 訓練轉接的預設解碼：取 PIL 解出的 RGB（需要 pixelCheck.pixels＝true）
function decodeFromPixel(e) {
  const px = e && e.pixel;
  if (!px || px.ok === false || !px.rgb_b64 || !(px.w > 0) || !(px.h > 0)) return null;
  const data = Uint8Array.from(Buffer.from(px.rgb_b64, 'base64'));
  if (data.length !== px.w * px.h * 3) return null;
  return { w: px.w, h: px.h, channels: 3, data: data };
}

// ---- 摘要：給 AI 對話用，嚴格不超過 summaryChars 字元 ----
function fitTo(s, max) {
  const a = Array.from(s);
  if (a.length <= max) return s;
  const suffix = '…（已截斷）';
  return a.slice(0, max - cpLen(suffix)).join('') + suffix;
}
function summarize(result, options) {
  const o = Object.assign({}, DEFAULTS, options || {});
  const c = result.counts;
  const codes = Object.keys(result.byCode).sort().map((k) => k + ' ' + result.byCode[k]).join('、');
  let out = '資料驗證：共 ' + result.total + ' 筆（train ' + c.train + ' / tune ' + c.tune + ' / final ' + c.final +
    (c.other ? ' / 其他 ' + c.other : '') + '），可用 ' + result.valid + ' 筆' + pixelNote(result);
  if (!result.problems.length) return fitTo(out + '，沒有問題。', o.summaryChars);
  out += '。問題 ' + result.problems.length + ' 筆（' + codes + '）';
  const reserve = 40; // 保留給「還有 N 筆」那一行
  let shown = 0;
  for (const p of result.problems) {
    if (shown >= o.summaryMaxProblems) break;
    const ln = '\n- [' + p.code + '] ' + clip(p.file, o.lineChars) + '：' + clip(p.detail, o.lineChars);
    if (cpLen(out) + cpLen(ln) > o.summaryChars - reserve) break;
    out += ln; shown++;
  }
  const rest = result.problems.length - shown;
  if (rest > 0) out += '\n…還有 ' + rest + ' 筆（未列出）';
  return fitTo(out, o.summaryChars);
}

// ---- 轉成擴散訓練的輸入（對應 python/diffusion_port.py 的 createTrainer：imgs＝平鋪 H·W·3、caps＝說明）----
// decode(entry) 必須回傳 { w, h, data（Uint8Array，每像素 3 或 4 個通道）, channels }；解碼失敗回傳 null（該列會被略過）。
// 縮放：最近鄰，來源索引 floor(i·h/H)（與 image_prep_core 相同）；值 v/255 − 0.5。
function toTrainSet(okEntries, options) {
  const o = Object.assign({ H: 16, W: 16, decode: decodeFromPixel }, options || {});
  const out = { train: { imgs: [], caps: [], files: [] }, tune: { imgs: [], caps: [], files: [] }, final: { imgs: [], caps: [], files: [] }, skipped: [] };
  if (typeof o.decode !== 'function') return Object.assign(out, { error: '缺少 decode 函式' });
  (Array.isArray(okEntries) ? okEntries : []).forEach((e) => {
    const bucket = out[e.split];
    if (!bucket) { out.skipped.push({ file: e.image, reason: 'split 不認得' }); return; }
    let px = null;
    try { px = o.decode(e); } catch (err) { px = null; }
    if (!px || !(px.w > 0) || !(px.h > 0) || !px.data || (px.channels !== 3 && px.channels !== 4)) { out.skipped.push({ file: e.image, reason: '像素解碼失敗' }); return; }
    const img = new Float64Array(o.H * o.W * 3);
    for (let i = 0; i < o.H; i++) {
      const si = Math.floor(i * px.h / o.H);
      for (let j = 0; j < o.W; j++) {
        const sj = Math.floor(j * px.w / o.W);
        const base = (si * px.w + sj) * px.channels;
        for (let c = 0; c < 3; c++) img[(i * o.W + j) * 3 + c] = px.data[base + c] / 255 - 0.5;
      }
    }
    bucket.imgs.push(img);
    bucket.caps.push(e.caption);
    bucket.files.push(e.image);
  });
  return out;
}

return {
  SPLITS: SPLITS, DEFAULTS: DEFAULTS, parseHeader: parseHeader, parseManifest: parseManifest, captionFor: captionFor,
  validate: validate, summarize: summarize, toTrainSet: toTrainSet, decodeFromPixel: decodeFromPixel, cpLen: cpLen,
};
});
