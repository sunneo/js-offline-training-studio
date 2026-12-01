(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaGuidedEntry = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 引導入口（P3 骨架）：純函式、沒有 DOM。樹狀選擇：引導入口 → LLM → 推理／MoE 與 function call；引導入口 → VLM；引導入口 → Diffusion。
// 只有「LLM → 推理」可走通（status: 'available'）；其他節點回報「尚未提供」與缺什麼，不假裝。
// 選擇結果（plan）決定：資料格式、預設後端、訓練設定。畫面只負責顯示與呼叫 plan()。

const TREE = {
  id: 'root', label: '引導入口', children: [
    { id: 'llm', label: 'LLM', children: [
      { id: 'llm.reason', label: '推理（思考加答案、GRPO、DPO）', status: 'available' },
      { id: 'llm.moe_tool', label: 'MoE 與 function call', status: 'available', format: 'toolcall',
        moe: { experts: 2, k: 1, aux: 0.01 }, routeWired: false,
        note: 'MoE 尚未接上訓練路由：單層 MoE 的 cpu-py 與 cudaweb 裝置路徑已對拍（python/moe_cpu.py、training/moe_layer_device.js）；function call 資料與評量已提供（core/toolcall_core.js）。目前這條路的訓練是密集模型的 SFT，不是 MoE。' },
    ] },
    { id: 'vlm', label: 'VLM（視覺語言模型）', status: 'available',
      note: 'VLM＝最小視覺編碼器（patch 線性嵌入＋位置＋線性投影，無注意力）接上語言模型的前置嵌入；影像是合成的（由種子決定的圖樣），不是真實照片。資料每行可帶 "image" 種子；影像位置不計損失，只計助理回覆。只在手動選的 cudaweb 或 cpu-py 上跑；尚未有真實影像或注意力式編碼器。' },
    { id: 'diffusion', label: 'Diffusion（擴散模型）', status: 'available', format: 'diffusion',
      note: '畫圖＝擴散模型：引擎移植自 diffusers v0.35.2（Apache-2.0）的 PixArt 文字條件轉換器（PixArtTransformer2DModel）、DDPM／DDIM 排程、EMA 與官方訓練範例的迴圈；從雜訊一步一步去雜訊（DDIM）畫出圖。資料每張圖配一句描述時，訓練出來就能「輸入一句話、畫出圖」（文字用 UTF-8 位元組詞元，最多 24 個，經 caption 投影進交叉注意力；訓練時隨機丟掉一部分描述改用可學習的空嵌入，取樣用引導係數調整多聽話）；資料沒有描述就只能畫不依文字的圖。它很小，只學得會簡單的顏色與圖樣，不是一般的文字生圖。預設在處理器上跑（JS 移植版，或用 Python 呼叫 diffusers）；顯示卡的 WebGPU 移植版是預設關的實驗選項（要自己選；模型與批次大時才比處理器快，小設定只是持平）。JS 與 Python 兩邊都能存檢查點、續訓。與 diffusers 的偏離（文字詞元、空嵌入、初始化的亂數、T＝100）列在 js-gpgpu 的 CHANGELOG。' },
  ],
};

// 節點扁平化（深度優先），每個節點帶 path（從根到它的 id 陣列）
function listNodes(tree) {
  const out = [];
  (function walk(node, path) {
    const p = path.concat([node.id]);
    out.push({ id: node.id, label: node.label, status: node.status || (node.children ? 'group' : 'missing'), missing: node.missing || null, format: node.format || null, note: node.note || null, moe: node.moe || null, routeWired: node.routeWired === undefined ? null : node.routeWired, path: p, leaf: !node.children });
    (node.children || []).forEach((c) => walk(c, p));
  })(tree, []);
  return out;
}

function findNode(tree, id) {
  const hit = listNodes(tree).find((n) => n.id === id);
  return hit || null;
}

// 推理的預設：資料格式 think_answer（助理內容＝<think>…</think>＋答案，SFT 遮罩只計助理回覆）、後端 auto（cudaweb／cpu-py 自動選）、
// 訓練設定（S 規模的預設，使用者可改）。目標可複選：sft（基礎）、grpo、dpo。
const REASON_DEFAULTS = {
  format: 'think_answer',
  backend: 'auto',
  objectives: ['sft'],
  train: { steps: 2, lr: 0.001, wd: 0.01, clip: 1.0 },
};

// 選擇結果：ok＝這條路能走；node＝節點；missing＝尚未提供時的說明（誠實顯示）。
function plan(leafId, opts) {
  const tree = (opts && opts.tree) || TREE;
  const node = findNode(tree, leafId);
  if (!node) return { ok: false, node: null, error: '沒有這個節點：' + leafId };
  if (!node.leaf) return { ok: false, node: node, error: '請選到最後一層（' + node.label + ' 還有下一層）' };
  if (node.status !== 'available') return { ok: false, node: node, missing: node.missing || ('尚未提供：' + node.label) };
  const o = Object.assign({}, REASON_DEFAULTS, opts || {});
  const objectives = (o.objectives || ['sft']).filter((x) => ['sft', 'grpo', 'dpo'].indexOf(x) >= 0);
  if (!objectives.length) return { ok: false, node: node, error: '至少選一個目標（sft、grpo、dpo）' };
  return {
    ok: true, node: node,
    format: node.format || o.format, note: node.note || null, backend: o.backend, objectives: objectives,
    moe: node.moe ? Object.assign({}, node.moe) : null, routeWired: node.routeWired === false ? false : (node.moe ? false : true),
    train: Object.assign({}, REASON_DEFAULTS.train, o.train || {}),
  };
}

// 思考加答案：<think>…</think> 後接答案。think 可以是空字串（仍保留標籤）。
function formatThinkAnswer(think, answer) {
  const t = String(think == null ? '' : think), a = String(answer == null ? '' : answer);
  return '<think>' + t + '</think>' + a;
}

// 解析：必須以 <think>…</think> 開頭；答案＝標籤後的全部文字。格式不符回 null（不猜）。
function parseThinkAnswer(text) {
  const s = String(text == null ? '' : text);
  const m = /^<think>([\s\S]*?)<\/think>([\s\S]*)$/.exec(s);
  if (!m) return null;
  return { think: m[1], answer: m[2] };
}

// ===== 四步驟引導（主題 → 方向 → 資料 → 開始）：能力是集合，不是互斥葉節點 =====
// 工具呼叫的資料與評量在 toolcall_core.js；畫面內聯時它排在本檔之後，所以這裡執行時才取用。
function TC() { return (typeof module === 'object' && module.exports) ? require('./toolcall_core.js') : (typeof self !== 'undefined' ? self : globalThis).FaToolcall; }

const TOPICS = [
  { id: 'lm', label: '語言模型', desc: '對話、先想再答、呼叫工具', status: 'available' },
  { id: 'vlm', label: '看圖說話', desc: '影像加文字：合成影像加文字，用最小視覺編碼器（不是真實照片）', status: 'available' },
  { id: 'draw', label: '畫圖', desc: '輸入一句話畫出小圖（最小版：資料要圖配文字；沒有文字就只能畫不依文字的圖）', status: 'available', needsCap: 'diffusion', missing: '尚未提供：伺服器沒有回報擴散訓練路由。' },
];
const ABILITIES = [
  { id: 'think', label: '先想再答', desc: '先寫出思考過程，再給答案' },
  { id: 'tool', label: '會用工具', desc: '學會呼叫函式，再用工具結果回答' },
  { id: 'classify', label: '文字分類', desc: '輸入一段文字，輸出一個類別標籤（資料要有文字欄與標籤欄）；與其他能力不併用' },
];
const METHODS = [
  { id: 'sft', label: '基礎', desc: '照範例學（目前可開始）', wired: true },
  { id: 'dpo', label: '偏好對比', desc: '學「兩個答案哪個比較好」', wired: false },
  { id: 'grpo', label: '獎勵', desc: '依獎勵分數調整', wired: false },
];
const MOE_NOTE = '專家混合：訓練路由尚未接上，這次是一般的密集模型，不是專家混合。';
const MOE_CPU_NOTE = '專家混合目前只有處理器（cpu-py）能訓練，這次會用處理器跑，比顯示卡慢。';

// 依能力集合決定資料格式：chat＝一般對話、think_answer＝先想再答、toolcall＝會用工具、think_toolcall＝兩者合用、vlm＝看圖說話
function formatFor(topic, abilities) {
  if (topic === 'vlm') return 'vlm';
  if (topic === 'draw') return 'diffusion';
  const a = new Set(abilities || []);
  if (a.has('classify')) return 'classify';
  if (a.has('think') && a.has('tool')) return 'think_toolcall';
  if (a.has('tool')) return 'toolcall';
  if (a.has('think')) return 'think_answer';
  return 'chat';
}
const FORMAT_LABEL = { chat: '一般對話', think_answer: '先想再答', toolcall: '會用工具', think_toolcall: '先想再用工具再答', vlm: '看圖說話', diffusion: '畫圖', classify: '文字分類' };
const FORMAT_FLOW = {
  classify: '輸入文字 → 輸出類別標籤（資料：文字欄＋標籤欄；訓練走基礎的語言模型路由，不另加分類頭）',
  chat: '使用者問題 → 助理回答',
  think_answer: '使用者問題 → 思考 → 最後回答',
  toolcall: '使用者問題 → 呼叫工具 → 工具結果 → 最後回答',
  think_toolcall: '使用者問題 → 思考 → 呼叫工具 → 工具結果 → 最後回答',
  vlm: '影像（合成種子）加使用者問題 → 助理回答',
  diffusion: '雜訊 → 一步一步去雜訊（DDIM）→ 圖',
};

// 主題可不可用：有 needsCap 的主題看伺服器回報的能力（caps[needsCap] 的 cpuPy 或 cudaweb 為真）；沒回報就說明原因，不猜。
function topicState(t, caps) {
  if (!t.needsCap) return { available: t.status === 'available', reason: t.status === 'available' ? null : t.missing };
  const c = caps && caps[t.needsCap];
  if (!c) return { available: false, reason: '尚未取得伺服器的能力回報（這個版本的伺服器沒有' + t.label + '的訓練路由）。' };
  if (!c.cpuPy && !c.cudaweb && !c.jsPort && !c.jsGpu) return { available: false, reason: '尚未提供：伺服器回報' + t.label + '的訓練路由沒有任何後端接上。' };
  return { available: true, reason: null };
}
// 畫圖可用的後端（依能力）：js-port（JS 移植版，處理器）、cpu-py（Python 呼叫 diffusers，處理器）；cudaweb（顯示卡）只有伺服器回報可用才列（舊的 cudaweb 路徑不列；顯示卡請用 js-gpu）
function drawBackends(caps) { const c = (caps && caps.diffusion) || {}; const out = []; if (c.jsPort) out.push('js-port'); if (c.cpuPy) out.push('cpu-py'); if (c.jsGpu) out.push('js-gpu'); if (c.cudaweb) out.push('cudaweb'); return out; }
// 畫圖的內建小範例：8 張合成灰階圖樣（種子 1 到 8）。灰階公式與 core/diffusion_port_core.js 的 synthGray 相同（測試對拍），讓畫面不必另外載入擴散核心就能預覽。
function drawSampleSeeds() { return [1, 2, 3, 4, 5, 6, 7, 8]; }
function synthGray(seed, H, W) { const out = new Array(H * W); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = ((7 * y + 13 * x + 31 * seed) % 255) / 255 - 0.5; return out; }
// 畫圖的內建圖文範例：6 種純色各配一句描述（彩色 8×8×3，值 -0.5 到 0.5，通道相鄰）。真的資料，使用者不用準備就能看到「依文字畫」。
const DRAW_COLORS = [['紅色', [0.5, -0.5, -0.5]], ['藍色', [-0.5, -0.5, 0.5]], ['綠色', [-0.5, 0.5, -0.5]], ['黃色', [0.5, 0.5, -0.5]], ['白色', [0.5, 0.5, 0.5]], ['黑色', [-0.5, -0.5, -0.5]]];
function drawSamplePairs() {
  return DRAW_COLORS.map((c) => { const img = []; for (let i = 0; i < 64; i++) for (let k = 0; k < 3; k++) img.push(c[1][k]); return { text: c[0], image: img }; });
}
// ---- 形狀圖文範例（16×16 彩色）：形狀（圓形、方形、三角形）× 顏色（6 種）× 位置（左邊、中間、右邊），由程式畫出，不是檔案 ----
// 描述的寫法：「紅色圓形」（中間不寫位置）、「藍色方形在左邊」、「綠色三角形在右邊」。背景是黑色（-0.5），前景是純色，沒有邊緣平滑。
const SHAPE_COLORS = [['紅色', [0.5, -0.5, -0.5]], ['藍色', [-0.5, -0.5, 0.5]], ['綠色', [-0.5, 0.5, -0.5]], ['黃色', [0.5, 0.5, -0.5]], ['紫色', [0.5, -0.5, 0.5]], ['橘色', [0.5, 0.0, -0.5]]];
const SHAPE_KINDS = ['圓形', '方形', '三角形'], SHAPE_POS = [['左邊', 4], ['中間', 8], ['右邊', 12]];
// 留出的組合：訓練時不放，之後拿來測組合泛化。每個顏色、形狀、位置單獨都在別的組合裡出現過。
const SHAPE_HOLDOUT = [['藍色', '三角形', '中間'], ['綠色', '圓形', '右邊'], ['紅色', '方形', '左邊'], ['黃色', '三角形', '左邊'], ['紫色', '圓形', '中間'], ['橘色', '方形', '右邊']];
function shapeText(color, kind, pos) { return color + kind + (pos === '中間' ? '' : '在' + pos); }
// 前景遮罩（SIZE×SIZE，1＝前景）：形狀外接框 8×8，中心在 (cx, 8)
function shapeMask(kind, cx, SIZE) {
  const m = new Array(SIZE * SIZE).fill(0), cy = SIZE / 2;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const dx = x + 0.5 - cx, dy = y + 0.5 - cy; let on = false;
    if (kind === '圓形') on = dx * dx + dy * dy <= 4.1 * 4.1;
    else if (kind === '方形') on = Math.abs(dx) <= 3.6 && Math.abs(dy) <= 3.6;
    else on = dy >= -4 && dy <= 4 && Math.abs(dx) <= (dy + 4) / 2;
    m[y * SIZE + x] = on ? 1 : 0;
  }
  return m;
}
function shapeImage(color, kind, pos) {
  const SIZE = 16, col = SHAPE_COLORS.find((c) => c[0] === color)[1], cx = SHAPE_POS.find((p) => p[0] === pos)[1], m = shapeMask(kind, cx, SIZE), img = [];
  for (let i = 0; i < SIZE * SIZE; i++) for (let k = 0; k < 3; k++) img.push(m[i] ? col[k] : -0.5);
  return img;
}
// 全部組合（54 個）。留出分兩組：'tune'（調參用，只給調參看）與 'final'（最終測試用，設定凍結後只測一次）。兩組都不進訓練。
// drawShapePairs() 回訓練用的（42 個）；drawShapeHoldout(set) 回指定留出組（各 6 個）。
const SHAPE_HOLDOUT_FINAL = [['紫色', '三角形', '右邊'], ['橘色', '圓形', '左邊'], ['藍色', '方形', '中間'], ['綠色', '三角形', '左邊'], ['紅色', '圓形', '右邊'], ['黃色', '方形', '中間']];
function holdoutSetOf(color, kind, pos) {
  if (SHAPE_HOLDOUT.some((h) => h[0] === color && h[1] === kind && h[2] === pos)) return 'tune';
  if (SHAPE_HOLDOUT_FINAL.some((h) => h[0] === color && h[1] === kind && h[2] === pos)) return 'final';
  return null;
}
function allShapeCombos() { const out = []; SHAPE_COLORS.forEach((c) => SHAPE_KINDS.forEach((k) => SHAPE_POS.forEach((p) => { const set = holdoutSetOf(c[0], k, p[0]); out.push({ color: c[0], kind: k, pos: p[0], text: shapeText(c[0], k, p[0]), holdout: set }); }))); return out; }
function drawShapePairs() { return allShapeCombos().filter((c) => !c.holdout).map((c) => ({ text: c.text, image: shapeImage(c.color, c.kind, c.pos), color: c.color, kind: c.kind, pos: c.pos })); }
function drawShapeHoldout(set) { return allShapeCombos().filter((c) => c.holdout === (set || 'tune')); }
// 客觀量測一張取樣圖（img：SIZE×SIZE×3，通道相鄰，-0.5 到 0.5）。前景＝離背景（-0.5）夠遠的像素（最大通道值比背景高 0.25 以上，也就是亮度分量 ≥ 0.25）。
// 回傳：前景面積比、前景平均色（0 到 1）、外接框、外接框填滿率（方形約 1、圓形約 0.785、三角形約 0.5）、前景重心（0 到 1，左到右）。
function measureShapeImage(img, SIZE) {
  SIZE = SIZE || 16; let n = 0, sx = 0, sy = 0, r = 0, g = 0, b = 0, x0 = SIZE, x1 = -1, y0 = SIZE, y1 = -1;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 3, R = img[i] + 0.5, G = img[i + 1] + 0.5, B = img[i + 2] + 0.5;
    if (Math.max(R, G, B) >= 0.25) { n++; sx += x + 0.5; sy += y + 0.5; r += R; g += G; b += B; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  }
  if (!n) return { area: 0, rgb: [0, 0, 0], bbox: null, fill: 0, cx: null, cy: null };
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  return { area: n / (SIZE * SIZE), rgb: [r / n, g / n, b / n], bbox: [x0, y0, x1, y1], fill: n / (bw * bh), cx: sx / n / SIZE, cy: sy / n / SIZE };
}
// 判定一張圖是否符合描述（color、kind、pos 是描述的三個詞）。顏色：前景平均色離目標色（0.0 或 1.0 的三通道）最近，且距離 ≤ 0.35（歐氏距離）；
// 形狀：填滿率最接近的那一類（方形 1.0、圓形 0.785、三角形 0.5），且前景面積比 ≥ 0.1；位置：重心 x 落在對應區間（左 < 0.4、中 0.4 到 0.6、右 > 0.6）。
const SHAPE_FILL = { '方形': 1.0, '圓形': 0.785, '三角形': 0.5 };
function judgeShapeImage(img, color, kind, pos, SIZE) {
  const m = measureShapeImage(img, SIZE);
  if (!m.area) return { color: false, shape: false, pos: false, all: false, m: m };
  const tgt = SHAPE_COLORS.find((c) => c[0] === color)[1].map((v) => v + 0.5);
  const dist = (a) => Math.sqrt(a.reduce((s, v, i) => s + (v - tgt[i]) * (v - tgt[i]), 0));
  const colorOk = SHAPE_COLORS.every((c) => c[0] === color || Math.sqrt(m.rgb.reduce((s, v, i) => s + (v - (c[1][i] + 0.5)) * (v - (c[1][i] + 0.5)), 0)) > dist(m.rgb)) && dist(m.rgb) <= 0.35;
  const near = Object.keys(SHAPE_FILL).sort((a, b) => Math.abs(SHAPE_FILL[a] - m.fill) - Math.abs(SHAPE_FILL[b] - m.fill))[0];
  const shapeOk = near === kind && m.area >= 0.1;
  const posOk = pos === '左邊' ? m.cx < 0.4 : pos === '右邊' ? m.cx > 0.6 : (m.cx >= 0.4 && m.cx <= 0.6);
  return { color: colorOk, shape: shapeOk, pos: posOk, all: colorOk && shapeOk && posOk, m: m };
}
// 圖片與描述的配對。txtMap：{ 不含副檔名的檔名: 文字 }（同名文字檔，x.png 配 x.txt）；table：parseCaptionTable 的 map（單一 jsonl 或 csv 對照）。
// 優先順序：同名文字檔 → 對照表（完整檔名，再不含副檔名）。沒有描述的圖留空字串（訓練時當空條件）。
function baseOf(name) { const b = String(name).replace(/\\/g, '/').split('/').pop(); return b; }
function stemOf(name) { return baseOf(name).replace(/\.[^.]*$/, ''); }
function pairCaptions(imageNames, txtMap, table) {
  const caps = imageNames.map((n) => { const st = stemOf(n), b = baseOf(n); const v = (txtMap && txtMap[st] != null && String(txtMap[st]).trim()) || (table && (table[b] != null ? table[b] : table[st])) || ''; return String(v).trim(); });
  const withText = caps.filter((x) => x).length;
  return { captions: caps, withText: withText, without: caps.length - withText };
}
// 對照表：jsonl（每行 {file|image|name|path, text|caption|description}）、csv（每行「檔名,描述」，第一行若是 file,text 之類的欄名就略過）。
// 回傳 { map:{ 檔名: 描述, 不含副檔名的檔名: 描述 }, errors:[{ line, message }] }
function parseCaptionTable(text, filename) {
  const map = {}, errors = []; const isCsv = /\.csv$/i.test(String(filename || ''));
  String(text == null ? '' : text).split(/\r?\n/).forEach((ln, i) => {
    if (!ln.trim()) return;
    let file, cap;
    if (isCsv) {
      const k = ln.indexOf(','); if (k < 0) { errors.push({ line: i + 1, message: '要有逗號分隔檔名與描述' }); return; }
      file = ln.slice(0, k).trim().replace(/^"|"$/g, ''); cap = ln.slice(k + 1).trim().replace(/^"|"$/g, '');
      if (i === 0 && /^(file|filename|image|name|path|檔名)$/i.test(file)) return;
    } else {
      let o; try { o = JSON.parse(ln); } catch (e) { errors.push({ line: i + 1, message: '不是正確的 JSON' }); return; }
      file = o && (o.file || o.image || o.name || o.path); cap = o && (o.text != null ? o.text : (o.caption != null ? o.caption : o.description));
      if (typeof file !== 'string' || typeof cap !== 'string') { errors.push({ line: i + 1, message: '要有檔名（file、image、name、path 其一）與描述（text、caption、description 其一），都是字串' }); return; }
    }
    if (!file) { errors.push({ line: i + 1, message: '檔名是空的' }); return; }
    map[baseOf(file)] = cap; map[stemOf(file)] = map[stemOf(file)] != null ? map[stemOf(file)] : cap;
  });
  return { map: map, errors: errors };
}
// 選擇結果。sel：{ topic, abilities:[], moe:bool, methods:[], backend, train, caps }。
// caps 是伺服器回報的能力（GET /api/llmfull/capabilities 的 { moe:{ cpuPy, cudaweb } }）；沒有 caps 或旗標都沒開＝專家混合的訓練路由沒接，據實說明。
function planGuided(sel) {
  const s = sel || {};
  const topic = TOPICS.find((t) => t.id === s.topic);
  if (!topic) return { ok: false, error: '請先選一個主題' };
  const ts = topicState(topic, s.caps);
  if (!ts.available) return { ok: false, topic: topic, missing: ts.reason };
  const abilities = (s.abilities || []).filter((x) => ABILITIES.some((a) => a.id === x));
  const methodsIn = (s.methods && s.methods.length ? s.methods : ['sft']).filter((x) => METHODS.some((m) => m.id === x));
  if (!methodsIn.length) return { ok: false, topic: topic, error: '訓練方式請選基礎、偏好對比或獎勵其中之一' };
  const format = formatFor(topic.id, abilities);
  const classifyNote = abilities.indexOf('classify') >= 0 && abilities.length > 1 ? '文字分類與其他能力不併用：只用文字分類，其餘能力忽略' : null;
  const moeOn = topic.id === 'lm' && !!s.moe;
  const moe = moeOn ? { experts: 2, k: 1, aux: 0.01 } : null;
  const mc = s.caps && s.caps.moe;
  const moeCpu = !!(mc && mc.cpuPy), moeGpu = !!(mc && mc.cudaweb);
  const routeWired = moeOn ? (moeCpu || moeGpu) : true; // 依伺服器實況帶出，不寫死
  const notes = classifyNote ? [classifyNote] : [];
  if (topic.id === 'vlm') notes.push(findNode(TREE, 'vlm').note);
  if (moeOn && !routeWired) notes.push(MOE_NOTE);
  if (moeOn && routeWired && !moeGpu) notes.push(MOE_CPU_NOTE);
  const backend = moeOn && routeWired && !moeGpu ? 'cpu-py' : (s.backend || 'cudaweb');
  if (topic.id === 'draw') {
    const bks = drawBackends(s.caps), be = bks.indexOf(s.backend) >= 0 ? s.backend : bks[0];
    const steps = Math.max(1, Math.min(3000, parseInt(s.steps, 10) || 1200)), sampleK = Math.max(1, Math.min(8, parseInt(s.sampleK, 10) || 4));
    return { ok: true, topic: topic, abilities: [], format: 'diffusion', formatLabel: FORMAT_LABEL.diffusion, flow: FORMAT_FLOW.diffusion, objectives: ['sft'], unsupported: [], startBlocked: null,
      backend: be, backends: bks, moe: null, routeWired: true, notes: [findNode(TREE, 'diffusion').note], draw: { steps: steps, sampleK: sampleK, textCond: !!(s.caps && s.caps.diffusion && s.caps.diffusion.textCond), guidance: 3 }, train: Object.assign({}, REASON_DEFAULTS.train, { steps: steps }) };
  }
  const unsupported = methodsIn.filter((m) => !METHODS.find((x) => x.id === m).wired);
  return {
    ok: true, topic: topic, abilities: abilities, format: format, formatLabel: FORMAT_LABEL[format], flow: FORMAT_FLOW[format],
    objectives: methodsIn, unsupported: unsupported,
    startBlocked: unsupported.length ? '「' + unsupported.map((m) => METHODS.find((x) => x.id === m).label).join('、') + '」的訓練路由還沒接上，現在只能開始「基礎」。請改選基礎。' : null,
    backend: backend, moe: moe, routeWired: routeWired, notes: notes,
    train: Object.assign({}, REASON_DEFAULTS.train, s.train || {}),
  };
}

// 第四步的一行摘要。machine：{ gpu: true|false|null }，沒有量過就不寫時間數字
function summaryLine(p, machine) {
  if (!p || !p.ok) return '';
  const parts = [p.topic.label + (p.topic.id === 'lm' ? '（' + p.formatLabel + '）' : ''), '後端 ' + (p.backend === 'cudaweb' ? '顯示卡運算' : p.backend === 'cpu-py' ? '處理器（Python，diffusers）' : p.backend === 'js-port' ? '處理器（JS 移植版）' : p.backend === 'js-gpu' ? '顯示卡（WebGPU 移植版，實驗）' : p.backend), '訓練 ' + p.train.steps + ' 步'];
  const g = machine && machine.gpu;
  parts.push(g === true ? '這台偵測到 GPU' : g === false ? '這台沒有偵測到 GPU，會很慢或無法開始' : '這台是否有 GPU：還沒確認');
  return parts.join('；');
}

// ---- 內建範例（每個主題各一組；真的資料，第一次使用不用自己編）----
const SAMPLE_QA = [
  ['台灣最高的山是哪一座？', '玉山，標高約三千九百五十二公尺。', '題目問最高的山，台灣最高峰是玉山。'],
  ['一年有幾個月？', '一年有十二個月。', '這是常識，一年分成十二個月。'],
  ['水在攝氏幾度結冰？', '在一般氣壓下，水在攝氏零度結冰。', '水的冰點在一般氣壓下是零度。'],
  ['三乘以四等於多少？', '三乘以四等於十二。', '三個四相加：4+4+4=12。'],
  ['太陽從哪個方向升起？', '太陽從東方升起。', '地球自西向東自轉，所以看到太陽從東邊出來。'],
  ['一個星期有幾天？', '一個星期有七天。', '星期一到星期日，共七天。'],
];
const SAMPLE_TOOL = [
  { q: '台北現在天氣如何？', call: { name: 'get_weather', arguments: { city: '台北' } }, result: '台北：多雲，攝氏二十四度', a: '台北現在多雲，約二十四度。', t: '要知道即時天氣，需要查天氣的工具，城市是台北。' },
  { q: '高雄的天氣，用攝氏？', call: { name: 'get_weather', arguments: { city: '高雄', unit: 'celsius' } }, result: '高雄：晴，攝氏三十一度', a: '高雄現在天氣晴，攝氏三十一度。', t: '使用者指定攝氏，呼叫天氣工具並帶入單位。' },
  { q: '3 加 4 是多少？', call: { name: 'add', arguments: { a: 3, b: 4 } }, result: '7', a: '3 加 4 等於 7。', t: '這是加法，交給加法工具最準確。' },
  { q: '1.5 加上 2.25？', call: { name: 'add', arguments: { a: 1.5, b: 2.25 } }, result: '3.75', a: '1.5 加 2.25 等於 3.75。', t: '小數加法，用加法工具。' },
  { q: '東京的天氣？', call: { name: 'get_weather', arguments: { city: '東京' } }, result: '東京：小雨，攝氏十八度', a: '東京現在下小雨，約十八度。', t: '查天氣，城市是東京。' },
  { q: '10 加 20 等於？', call: { name: 'add', arguments: { a: 10, b: 20 } }, result: '30', a: '10 加 20 等於 30。', t: '加法，呼叫加法工具。' },
];
const SAMPLE_VLM = [
  ['這張圖是什麼顏色？', '紅色方塊。', 3], ['圖裡有幾個形狀？', '有兩個形狀。', 5], ['這張圖的亮度如何？', '偏亮。', 7],
  ['圖的主色是什麼？', '藍色。', 11], ['有看到圓形嗎？', '有一個圓形。', 13], ['這是什麼圖樣？', '條紋圖樣。', 17],
];

function msg(role, content) { return { role: role, content: content }; }
function thinkTag(t) { return '<think>' + t + '</think>'; }
function callTag(c) { return '<tool_call>' + JSON.stringify({ name: c.name, arguments: c.arguments }) + '</tool_call>'; }

// 一筆資料（物件）。f：{ question, think, call（物件或 JSON 字串）, result, answer, image }。
// 助理的訊息（思考、呼叫、最後回答）計損失；使用者問題、系統的工具清單、工具結果不計（沿用 llm_full_data 的遮罩）。
function buildRecord(format, f) {
  const q = String(f.question == null ? '' : f.question).trim(), a = String(f.answer == null ? '' : f.answer).trim();
  if (!q) return { ok: false, error: '請填問題' };
  if (!a) return { ok: false, error: '請填答案' };
  const needThink = format === 'think_answer' || format === 'think_toolcall';
  const needTool = format === 'toolcall' || format === 'think_toolcall';
  if (needThink && !String(f.think == null ? '' : f.think).trim()) return { ok: false, error: '請填思考過程' };
  let call = f.call;
  if (needTool) {
    if (typeof call === 'string') { try { call = JSON.parse(call); } catch (e) { return { ok: false, error: '工具呼叫不是正確的 JSON' }; } }
    if (!call || typeof call.name !== 'string' || !call.arguments || typeof call.arguments !== 'object' || Array.isArray(call.arguments)) return { ok: false, error: '工具呼叫要有名稱（name）與參數物件（arguments）' };
    if (f.result == null || String(f.result).trim() === '') return { ok: false, error: '請填工具結果' };
  }
  const thk = needThink ? thinkTag(String(f.think).trim()) : '';
  let rec;
  if (format === 'chat') rec = { messages: [msg('user', q), msg('assistant', a)] };
  else if (format === 'think_answer') rec = { messages: [msg('user', q), msg('assistant', thk + a)] };
  else if (format === 'toolcall' || format === 'think_toolcall') rec = { messages: [msg('system', TC().toolDefs(TC().TOOLS)), msg('user', q), msg('assistant', thk + callTag(call)), msg('tool', String(f.result)), msg('assistant', a)] };
  else if (format === 'vlm') { const img = Number.isInteger(f.image) ? f.image : parseInt(f.image, 10); rec = { messages: [msg('user', q), msg('assistant', a)], image: Number.isInteger(img) ? img : 0 }; }
  else return { ok: false, error: '未知的格式：' + format };
  return { ok: true, record: rec };
}

// 內建範例：回傳 jsonl 用的物件陣列
function sampleRecords(format) {
  if (format === 'vlm') return SAMPLE_VLM.map((v) => buildRecord('vlm', { question: v[0], answer: v[1], image: v[2] }).record);
  if (format === 'toolcall' || format === 'think_toolcall') return SAMPLE_TOOL.map((x) => buildRecord(format, { question: x.q, think: x.t, call: x.call, result: x.result, answer: x.a }).record);
  if (format === 'think_answer') return SAMPLE_QA.map((x) => buildRecord(format, { question: x[0], think: x[2], answer: x[1] }).record);
  return SAMPLE_QA.map((x) => buildRecord('chat', { question: x[0], answer: x[1] }).record);
}
function toJsonl(records) { return records.map((r) => JSON.stringify(r)).join('\n'); }

// 逐行檢查：回傳 { count, errors:[{ line（第幾行，從 1 算）, message }] }。空行不算；每筆都要符合所選格式。
function validateJsonl(text, format) {
  const errors = []; let count = 0;
  String(text == null ? '' : text).split(/\r?\n/).forEach((ln, i) => {
    if (!ln.trim()) return;
    const line = i + 1;
    let o; try { o = JSON.parse(ln); } catch (e) { errors.push({ line: line, message: '不是正確的 JSON' }); return; }
    const e = checkRecord(o, format); if (e) errors.push({ line: line, message: e }); else count++;
  });
  return { count: count, errors: errors };
}
function checkRecord(o, format) {
  if (!o || !Array.isArray(o.messages) || !o.messages.length) return '要有 messages 陣列';
  if (o.messages.some((m) => !m || typeof m.content !== 'string')) return '每則訊息都要有文字內容（content）';
  const roles = o.messages.map((m) => m.role);
  const asst = o.messages.filter((m) => m.role === 'assistant');
  if (!roles.includes('user') || !asst.length) return '至少要有一則使用者與一則助理的訊息';
  if (!asst.some((m) => m.content.trim())) return '助理的回答不能是空的';
  if (format === 'vlm' && !Number.isInteger(o.image)) return '看圖說話每筆要有整數的 image（影像種子）';
  if (format === 'think_answer' || format === 'think_toolcall') {
    if (!parseThinkAnswer(asst[0].content)) return '助理的第一則要以思考標籤開頭並有結尾標籤';
  }
  if (format === 'toolcall' || format === 'think_toolcall') {
    const withCall = asst.find((m) => /<tool_call>/.test(m.content));
    if (!withCall) return '缺少工具呼叫（助理訊息裡要有呼叫標籤）';
    const p = TC().parseCall(withCall.content);
    if (!p.formatOk) return '工具呼叫格式不對：' + p.reason;
    if (!roles.includes('tool')) return '缺少工具結果（角色 tool 的訊息）';
    const last = asst[asst.length - 1];
    if (last === withCall || !last.content.trim()) return '呼叫之後要有最後回答';
  }
  return null;
}

// 預覽：把一筆資料切成「文字、是否計損失」的段落（與 llm_full_data.segmentsOf 同一規則：只有助理的內容計損失），畫面用底線標出計損失的段
function previewSegments(rec) {
  const out = [];
  (rec.messages || []).forEach((m) => {
    const role = String(m.role || 'user');
    out.push({ text: ({ user: '使用者', assistant: '助理', tool: '工具結果', system: '系統（工具清單）' }[role] || role) + '：', counted: false, label: true });
    out.push({ text: String(m.content == null ? '' : m.content), counted: role === 'assistant' });
  });
  return out;
}

return { TREE, listNodes, findNode, plan, REASON_DEFAULTS, formatThinkAnswer, parseThinkAnswer, TOPICS, topicState, drawBackends, drawSampleSeeds, synthGray, drawSamplePairs, SHAPE_COLORS, SHAPE_KINDS, SHAPE_POS, SHAPE_HOLDOUT, shapeText, shapeMask, shapeImage, allShapeCombos, drawShapePairs, drawShapeHoldout, measureShapeImage, judgeShapeImage, pairCaptions, parseCaptionTable, ABILITIES, METHODS, MOE_NOTE, MOE_CPU_NOTE, FORMAT_LABEL, FORMAT_FLOW, formatFor, planGuided, summaryLine, buildRecord, sampleRecords, toJsonl, validateJsonl, previewSegments };
});
