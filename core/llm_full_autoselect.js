(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaLlmFullAutoselect = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// llm_full 的「自動」後端選擇（純函式核心，node 可測）：依同機、當前設定下的短暫試跑實測步時決定 cudaweb 或 cpu-py。
// 規則：
//  - 不寫死規模表、不外推：只用試跑實測的步時（各後端跑 TRIAL 步，去掉前 WARM 步（冷啟動），取中位數）。
//  - 快取：以（規模設定、GPU 指紋、程式版本）為鍵；條件變了才重量。
//  - 兩邊差距在 MARGIN（約 5%，cpu-py 自己的波動範圍）內時偏向 cudaweb，並在說明寫明。
//  - 試跑失敗（找不到 cudaweb、試跑丟錯）→ 該後端視為不可用，寫出具體原因；兩邊都不可用時退回 cpu-py。
//  - 只在「新訓練」開始時選；續訓沿用檢查點的後端（兩後端數值不逐位相同，中途換後端會破壞續訓的逐位一致）。
// TRIAL＝8、WARM＝3：實機（2026-11-29，S／M／L 各 5 次）發現 cudaweb 前 2–3 步仍在暖機（M 規模首步 112 ms、末步 24 ms），4 步的中位數會落在暖機區，造成同規模的選擇不一致。
const TRIAL = 8, WARM = 3, MARGIN = 0.05;

// 鍵：規模設定排序後的 JSON + GPU 指紋 + 程式版本。版本或 GPU 變了，快取就失效。
function makeKey(o) {
  const cfg = o && o.cfg ? o.cfg : {};
  const sorted = {}; Object.keys(cfg).sort().forEach((k) => { sorted[k] = cfg[k]; });
  return JSON.stringify({ cfg: sorted, gpu: String((o && o.gpu) || 'none'), version: String((o && o.version) || 'unknown') });
}

// 去掉前 warm 步（冷啟動）後取中位數；沒有樣本回傳 null。
function medianWarm(ms, warm) {
  const xs = (ms || []).filter((x) => typeof x === 'number' && isFinite(x)).slice(warm === undefined ? WARM : warm).sort((a, b) => a - b);
  if (!xs.length) return null;
  const m = Math.floor(xs.length / 2);
  return xs.length % 2 ? xs[m] : (xs[m - 1] + xs[m]) / 2;
}

// 試跑結果 → 決定。cw／cp：{ ok:boolean, ms:number|null, reason:string|null }
// 回傳 { backend, reason, cudawebMs, cpuPyMs, ratio }：ratio＝cudaweb ÷ cpu-py（兩邊都可用時）。
function decide(cw, cp, opts) {
  const margin = opts && typeof opts.margin === 'number' ? opts.margin : MARGIN;
  const cwOk = !!(cw && cw.ok && typeof cw.ms === 'number');
  const cpOk = !!(cp && cp.ok && typeof cp.ms === 'number');
  const base = { cudawebMs: cwOk ? cw.ms : null, cpuPyMs: cpOk ? cp.ms : null, ratio: null };
  if (cwOk && cpOk) {
    const ratio = cw.ms / cp.ms; base.ratio = ratio;
    // 波動判斷：兩邊去暖機後的樣本區間（四分位距）若重疊，差距落在量測雜訊內，不能用單一中位數的 5% 分勝負；偏向 cudaweb（穩定的預設）。
    const iq = (s) => { const x = (s || []).slice(WARM).filter((v) => typeof v === 'number' && isFinite(v)).sort((a, b) => a - b); if (x.length < 3) return null; const q = (p) => x[Math.min(x.length - 1, Math.floor(p * (x.length - 1)))]; return { lo: q(0.25), hi: q(0.75) }; };
    const a = iq(cw.samples), b = iq(cp.samples);
    if (a && b && a.lo <= b.hi && b.lo <= a.hi) {
      return Object.assign(base, { backend: 'cudaweb', reason: '兩邊的試跑波動區間重疊（cudaweb 四分位 ' + a.lo.toFixed(1) + '–' + a.hi.toFixed(1) + ' ms，cpu-py ' + b.lo.toFixed(1) + '–' + b.hi.toFixed(1) + ' ms），差距在量測雜訊內，偏向 cudaweb' });
    }
    const pct = Math.round(Math.abs(ratio - 1) * 1000) / 10;
    if (cw.ms <= cp.ms * (1 + margin)) {
      const why = cw.ms <= cp.ms
        ? 'cudaweb 實測較快（快約 ' + pct + '%）'
        : 'cudaweb 比 cpu-py 慢約 ' + pct + '%，落在 ' + Math.round(margin * 100) + '% 的 cpu-py 波動內，偏向 cudaweb';
      return Object.assign(base, { backend: 'cudaweb', reason: why });
    }
    return Object.assign(base, { backend: 'cpu-py', reason: 'cpu-py 實測較快（快約 ' + pct + '%，超過 ' + Math.round(margin * 100) + '% 的波動範圍）' });
  }
  if (cwOk) return Object.assign(base, { backend: 'cudaweb', reason: ((cp && cp.reason) || 'cpu-py 試跑不可用（原因未知）') + '；改用 cudaweb' });
  if (cpOk) return Object.assign(base, { backend: 'cpu-py', reason: ((cw && cw.reason) || 'cudaweb 試跑不可用（原因未知）') + '；改用 cpu-py' });
  return Object.assign(base, { backend: 'cpu-py', reason: '兩個後端的試跑都失敗，退回 cpu-py（cudaweb：' + ((cw && cw.reason) || '未知') + '；cpu-py：' + ((cp && cp.reason) || '未知') + '）' });
}

// 快取（記憶體內）：鍵 → { decision, at, trials }。ttl 不設（鍵已含版本與 GPU，條件變了自然失效）。
function createCache() {
  const m = new Map();
  return {
    get(key) { return m.has(key) ? m.get(key) : null; },
    set(key, v) { m.set(key, v); },
    clear() { m.clear(); },
    size() { return m.size; },
  };
}

return { TRIAL, WARM, MARGIN, makeKey, medianWarm, decide, createCache };
});
