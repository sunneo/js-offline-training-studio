(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaGatedDataset = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// P2 工作項 8（gated 資料集）：遇到需要同意條款或登入的資料集，給明確錯誤，不靜默失敗，也不代填任何 token。
// 純函式：呼叫端給 HTTP 狀態與資料集名稱；這裡只判斷與組錯誤訊息。
//   · 403 → 條款未同意（gated）：訊息要求使用者到該資料集的網頁同意條款，之後再試。
//   · 401 → 需要登入：訊息要求使用者自己提供存取權杖；程式不會去找或代填。
//   · 其他錯誤狀態不在這裡判斷（回 null），由呼叫端照一般錯誤處理。
// 不讀環境變數、不讀設定檔找權杖：權杖只能是使用者在這次操作中明確提供的值（userToken），否則視為沒有。

const GATED = 'gated';
const AUTH = 'auth_required';

function gatedError(status, repo) {
  const name = String(repo || '（未指定名稱）');
  const s = Number(status);
  if (s === 403) {
    return {
      ok: false, code: GATED, status: s, repo: name,
      message: '資料集 ' + name + ' 需要先同意條款（gated，HTTP 403）。請用你自己的 Hugging Face 帳號到該資料集的網頁同意條款，之後再試。程式不會代你同意或代填權杖。',
    };
  }
  if (s === 401) {
    return {
      ok: false, code: AUTH, status: s, repo: name,
      message: '資料集 ' + name + ' 需要登入（HTTP 401）。請提供你自己的存取權杖後再試。程式不會去找或代填權杖。',
    };
  }
  return null;
}

// 使用權杖的規則：只接受這次操作中使用者明確給的字串；空值或非字串一律視為沒有（不退回環境變數）。
function tokenForRequest(userToken) {
  if (typeof userToken !== 'string') return null;
  const t = userToken.trim();
  return t.length ? t : null;
}

return { gatedError, tokenForRequest, GATED, AUTH };
});
