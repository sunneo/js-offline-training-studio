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
    { id: 'vlm', label: 'VLM（視覺語言模型）', status: 'missing',
      missing: '尚未提供（P6 進行中）：已有影像前處理（core/image_prep_core.js，對 PyTorch 逐值對拍）與非因果注意力的 CPU 參考（training/train_step_device.js 的 causal 旗標）；尚未有：裝置端非因果注意力（GPU 核心仍是因果）、最小視覺編碼器、投影到語言模型維度、影像詞元與文字的混合序列、cpu-py 與 cudaweb 的 VLM 訓練路由。' },
    { id: 'diffusion', label: 'Diffusion（擴散模型）', status: 'missing',
      missing: '尚未提供：UNet／DiT 運算（卷積、正規化、時間嵌入）、雜訊排程、取樣迴圈（P7）。' },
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

return { TREE, listNodes, findNode, plan, REASON_DEFAULTS, formatThinkAnswer, parseThinkAnswer };
});
