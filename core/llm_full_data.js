(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaLlmFullData = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 「小型語言模型（全參數訓練）」的共用工作檔（llm_full）：兩條後端（cudaweb、cpu-py）讀同一份。
//   · 詞元：位元組級（UTF-8 位元組 0–255）＋ BOS=256、EOS=257；cfg.V 至少要 258。
//   · 資料列：每行一筆 {"messages":[{role,content}…]} 或 {"text":"…"}，攤平成文字後切成長度 T+1 的不重疊窗口；尾端不足以 EOS 補齊。
//   · 損失遮罩：messages 資料只計助理回覆（rowsFromJsonl 回傳與窗口同長的 masks，1＝計入）；text 資料全部計入。兩條後端吃同一份 masks。
// 純函式（不碰檔案系統；寫檔由呼叫端做）。檢查點與初始權重格式與 full_param_train.js／checkpoint_core.js 相同（fa-f32、fa-ckpt）。
const BOS = 256, EOS = 257;

function utf8Bytes(str) {
  if (typeof TextEncoder !== 'undefined') return Array.from(new TextEncoder().encode(str));
  return Array.from(Buffer.from(str, 'utf8'));
}

// 一筆原始資料 → 攤平文字
function flattenRow(obj) {
  if (obj && Array.isArray(obj.messages)) return obj.messages.map((m) => String(m.role || 'user') + ': ' + String(m.content == null ? '' : m.content) + '\n').join('');
  if (obj && typeof obj.text === 'string') return obj.text;
  return null;
}

// 一筆原始資料 → 段落（文字＋是否計損失）。messages：只有助理的內容（與結尾換行）計損失；role 標籤、使用者與系統內容不計（SFT）。
// text：全部計損失（一般語言模型）。攤平後的位元組與 flattenRow 完全相同。
function segmentsOf(obj) {
  if (obj && Array.isArray(obj.messages)) {
    const segs = [];
    obj.messages.forEach((m) => {
      const role = String(m.role || 'user');
      segs.push({ text: role + ': ', counted: false });
      segs.push({ text: String(m.content == null ? '' : m.content) + '\n', counted: role === 'assistant' });
    });
    return segs;
  }
  if (obj && typeof obj.text === 'string') return [{ text: obj.text, counted: true }];
  return null;
}

// 整段 jsonl 文字 → 詞元列（窗口長 T+1）與損失遮罩（每列長 T，對應目標位置 tokens[1..T]；1＝計入、0＝忽略）。
// 只保留至少有一個計入位置的窗口（全遮的窗口沒有可學的東西）。回傳 { rows, masks, skipped, lines }。
// skipped＝無法解析、沒有 messages／text、或沒有可計入的內容（messages 沒有助理回覆、text 為空）的行數。
function rowsFromJsonl(jsonlText, T, V) {
  if (V < 258) throw new Error('llm_full：cfg.V 至少要 258（256 個位元組＋BOS／EOS）');
  const rows = [], masks = [], images = []; let skipped = 0, lines = 0;
  String(jsonlText || '').split(/\r?\n/).forEach((ln) => {
    if (!ln.trim()) return;
    lines++;
    let obj = null; try { obj = JSON.parse(ln); } catch (e) { obj = null; }
    const segs = segmentsOf(obj);
    // VLM（B3）：一行可帶 "image": 整數種子（合成影像）；同一行的所有窗口共用這張影像。沒有 image 欄位 → null。
    const imgSeed = obj && Number.isInteger(obj.image) ? obj.image : null;
    if (!segs) { skipped++; return; }
    // 逐位元組展開：ids（含 BOS、EOS）與 cm（該位置作為目標時是否計入；BOS 不是目標，EOS 恆計入）
    const ids = [BOS], cm = [0];
    segs.forEach((sg) => { utf8Bytes(sg.text).forEach((x) => { ids.push(x); cm.push(sg.counted ? 1 : 0); }); });
    ids.push(EOS); cm.push(1);
    let body = 0; for (let k = 1; k < ids.length - 1; k++) body += cm[k];
    if (body === 0) { skipped++; return; }
    for (let i = 0; i < ids.length; i += T + 1) {
      const w = ids.slice(i, i + T + 1);
      while (w.length < T + 1) w.push(EOS);
      const mk = [];
      // 補位（EOS）位置維持計入（1），與舊行為相同；損失遮罩只決定真正的內容位置（提示＝0）
      for (let t = 0; t < T; t++) { const k = i + 1 + t; mk.push(k < ids.length ? cm[k] : 1); }
      if (!mk.some((x) => x === 1)) continue;
      rows.push(w); masks.push(mk); images.push(imgSeed);
    }
  });
  return { rows, masks, images, skipped, lines };
}

// 預先打包好的窗口（P2：預訓練讀取器產生）→ 檢查後原樣回傳。每列必須是長 T+1 的整數陣列，值在 [0, V)。
function validateRows(rows, T, V) {
  if (!Array.isArray(rows) || !rows.length) throw new Error('llm_full：rows 必須是非空陣列');
  rows.forEach((r, i) => {
    if (!Array.isArray(r) || r.length !== T + 1) throw new Error('llm_full：第 ' + i + ' 列長度應為 ' + (T + 1) + '（實際 ' + (Array.isArray(r) ? r.length : 'non-array') + '）');
    for (let k = 0; k < r.length; k++) {
      const x = r[k];
      if (!Number.isInteger(x) || x < 0 || x >= V) throw new Error('llm_full：第 ' + i + ' 列第 ' + k + ' 個詞元不合法（' + x + '，V=' + V + '）');
    }
  });
  return rows;
}

// 工作檔的 job.json 內容（不含檔案路徑以外的細節；路徑由 writeJob 填）
function makeJob(o) {
  const cfg = Object.assign({ V: 258, d: 32, L: 2, H: 4, kvH: 2, F: 64, T: 12, qkNorm: true }, o.cfg || {});
  if (cfg.qkNorm !== true) throw new Error('llm_full：目前只支援 qk-norm（與 llm_scratch 的密集區塊一致）');
  return {
    cfg, lr: Number(o.lr) || 0.001, wd: o.wd == null ? 0.01 : Number(o.wd), clip: o.clip == null ? 1.0 : Number(o.clip),
    steps: Number(o.steps) || 1, dtype: o.dtype === 'float64' ? 'float64' : 'float32', seed: o.seed == null ? 1 : o.seed,
  };
}

// 資料列的指紋（續訓相容欄位 data_sha256）：對 rows JSON 字串做 sha256（呼叫端注入雜湊函式）
function dataSha256(rows, sha256Fn) { return sha256Fn(JSON.stringify(rows)); }


// 共用初始權重（與後端無關）：mulberry32＋Box–Muller，權重 N(0, 0.02)，norm 增益為 1（與 llm_scratch 的初始化方向一致）。
// 由 JS 產生一次，寫成 fa-f32 檔（params.f32），cudaweb 與 cpu-py 都讀它，所以兩條路徑從同一組權重開始。
function rngOf(seed) {
  let a = seed >>> 0;
  return function () { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function makeInit(cfg, seed) {
  const r = rngOf(seed == null ? 1 : seed);
  const gauss = () => { let u = 0; while (u === 0) u = r(); const v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const n = (k) => Array.from({ length: k }, () => 0.02 * gauss());
  const ones = (k) => new Array(k).fill(1);
  const d = cfg.d, hd = d / cfg.H, kd = cfg.kvH * hd;
  const layers = [];
  for (let l = 0; l < cfg.L; l++) layers.push({ n1: ones(d), n2: ones(d), Wq: n(d * d), Wk: n(d * kd), Wv: n(d * kd), Wo: n(d * d), qn: ones(hd), kn: ones(hd), Wg: n(d * cfg.F), Wu: n(d * cfg.F), Wd: n(cfg.F * d) });
  return { emb: n(cfg.V * d), nf: ones(d), layers };
}
// 初始權重 → 張量清單（名稱、形狀、Float64 資料），順序與主行程寫入 params_init.f32 的順序一致。
// 渲染行程用它直接編成二進位檔（不經 JSON 數字陣列），主行程端只負責寫檔。
function initTensorList(init) {
  const lst = []; const pushT = (n, a) => lst.push({ name: n, shape: [a.length], data: Float64Array.from(a) });
  const I = init || {};
  pushT('emb', I.emb || []); pushT('nf', I.nf || []);
  (I.layers || []).forEach((Lw, l) => ['n1', 'n2', 'Wq', 'Wk', 'Wv', 'Wo', 'qn', 'kn', 'Wg', 'Wu', 'Wd'].concat(Lw.Wr ? ['Wr'] : []).forEach((k) => pushT('L' + l + '.' + k, Lw[k])));
  return lst;
}

// MoE 設定（B-A1）：專家數 E（2–8）、top-k（1–E）、aux 係數（≥0，有限）。不合法就拋錯（不猜）。
function validateMoe(m) {
  if (!m || typeof m !== 'object') throw new Error('llm_full：moe 設定必須是物件（experts、k、aux）');
  const E = Number(m.experts), K = Number(m.k), alpha = m.aux == null ? 0.01 : Number(m.aux);
  if (!Number.isInteger(E) || E < 2 || E > 8) throw new Error('llm_full：moe.experts 必須是 2 到 8 的整數（實際 ' + m.experts + '）');
  if (!Number.isInteger(K) || K < 1 || K > E) throw new Error('llm_full：moe.k 必須是 1 到 experts 的整數（實際 ' + m.k + '）');
  if (!Number.isFinite(alpha) || alpha < 0) throw new Error('llm_full：moe.aux 必須是 ≥ 0 的有限數（實際 ' + m.aux + '）');
  return { E: E, K: K, alpha: alpha };
}

// MoE 初始權重（B-A1）：沿用 makeInit 的密集部分；每層的 MLP 換成路由與 3D 專家權重（Wr [D×E]、Wg／Wu [E×D×F]、Wd [E×F×D]，列優先）。
// 亂數用另一個種子（seed+1000），正態 N(0, 0.02)，與 makeInit 同式。
function makeMoeInit(cfg, seed, moe) {
  const mo = validateMoe(moe);
  const base = makeInit(cfg, seed);
  const r = rngOf((seed == null ? 1 : seed) + 1000);
  const gauss = () => { let u = 0; while (u === 0) u = r(); const v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const n = (k) => Array.from({ length: k }, () => 0.02 * gauss());
  const D = cfg.d, Fd = cfg.F, E = mo.E;
  base.layers = base.layers.map((L) => { const o = Object.assign({}, L); delete o.Wg; delete o.Wu; delete o.Wd; o.Wr = n(D * E); o.Wg = n(E * D * Fd); o.Wu = n(E * D * Fd); o.Wd = n(E * Fd * D); return o; });
  return base;
}

return { makeInit, makeMoeInit, validateMoe, initTensorList, BOS, EOS, utf8Bytes, flattenRow, segmentsOf, rowsFromJsonl, makeJob, dataSha256, validateRows };
});
