(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaHeteroCoopPrefs = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 協作（cpu＋cudaweb 異質分工）開關的偏好：純函式（正規化、能否開啟、比例範圍）。預設關閉；標明實驗功能與已量結果。
const DEFAULTS = { enabled: false, mode: 'fixed', cudawebShare: 0.5 };
const MODES = ['fixed', 'auto'];
const SHARE_MIN = 0.1, SHARE_MAX = 0.9, SHARE_STEP = 0.05;
// 顯示用說明（已量結果；單輪、原因未明的離群步保留在說明裡）
const NOTE = '實驗功能。已量（單輪）：XL 整步 cudaweb 約快 27%；另有原因未明的離群步，尚未證實可穩定。預設關閉。';

// 正規化：型別不對、超出範圍就回預設或夾到範圍內；比例對齊 SHARE_STEP。
function normalize(raw) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const enabled = r.enabled === true;
  const mode = MODES.indexOf(r.mode) >= 0 ? r.mode : DEFAULTS.mode;
  let share = typeof r.cudawebShare === 'number' && isFinite(r.cudawebShare) ? r.cudawebShare : DEFAULTS.cudawebShare;
  share = Math.min(SHARE_MAX, Math.max(SHARE_MIN, share));
  share = Math.round(share / SHARE_STEP) * SHARE_STEP;
  share = Math.round(share * 100) / 100;
  return { enabled: enabled, mode: mode, cudawebShare: share };
}

// 能否開啟：需要 cudaweb 可用（WebGPU）；不可用時回傳具體原因，UI 停用開關並顯示原因。
function canEnable(cudaweb) {
  if (cudaweb && cudaweb.available) return { ok: true, reason: '' };
  return { ok: false, reason: 'cudaweb 不可用：' + ((cudaweb && cudaweb.reason) || '這個環境沒有 WebGPU 裝置') };
}

// 套用一筆設定變更：先正規化，若要開啟但 cudaweb 不可用，維持關閉並回傳原因。
function apply(current, patch, cudaweb) {
  const next = normalize(Object.assign({}, current || {}, patch || {}));
  if (next.enabled) {
    const c = canEnable(cudaweb);
    if (!c.ok) return { ok: false, prefs: normalize(current), reason: c.reason };
  }
  return { ok: true, prefs: next, reason: '' };
}

return { DEFAULTS, MODES, SHARE_MIN, SHARE_MAX, SHARE_STEP, NOTE, normalize, canEnable, apply };
});
