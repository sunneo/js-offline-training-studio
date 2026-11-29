'use strict';
// 協作開關偏好的純函式測試：正規化（預設、型別、範圍夾取、步進）、能否開啟（無 cudaweb 停用並寫原因）、套用變更。
// 用法：node renderer/src/studio/hetero_coop_prefs.test.js
const P = require('../../core/hetero_coop_prefs.js');
let ok = 0, bad = 0;
const check = (n, c, d) => { if (c) { ok++; console.log('ok   ' + n); } else { bad++; console.log('FAIL ' + n + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

check('預設：關閉、固定比例、0.5', JSON.stringify(P.normalize(undefined)) === JSON.stringify({ enabled: false, mode: 'fixed', cudawebShare: 0.5 }));
check('型別錯誤回預設', P.normalize({ enabled: 'yes', mode: 'x', cudawebShare: 'a' }).enabled === false && P.normalize({ mode: 'x' }).mode === 'fixed');
check('比例夾到 0.1–0.9', P.normalize({ cudawebShare: 2 }).cudawebShare === 0.9 && P.normalize({ cudawebShare: -1 }).cudawebShare === 0.1);
check('比例對齊 0.05 步進', P.normalize({ cudawebShare: 0.52 }).cudawebShare === 0.5 && P.normalize({ cudawebShare: 0.58 }).cudawebShare === 0.6);
check('模式只接受 fixed／auto', P.normalize({ mode: 'auto' }).mode === 'auto');
check('能否開啟：cudaweb 可用', P.canEnable({ available: true }).ok === true);
const no = P.canEnable({ available: false, reason: '沒有 WebGPU 裝置' });
check('能否開啟：cudaweb 不可用停用並寫原因', no.ok === false && /沒有 WebGPU 裝置/.test(no.reason), no);
check('能否開啟：沒有 cudaweb 資訊也停用', P.canEnable(undefined).ok === false);
let a = P.apply({ enabled: false }, { enabled: true }, { available: false, reason: 'x' });
check('套用開啟但 cudaweb 不可用：維持關閉並回傳原因', a.ok === false && a.prefs.enabled === false && /x/.test(a.reason), a);
a = P.apply({ enabled: false }, { enabled: true, cudawebShare: 0.7 }, { available: true });
check('套用開啟且可用：生效並保存比例', a.ok === true && a.prefs.enabled === true && a.prefs.cudawebShare === 0.7, a);
a = P.apply({ enabled: true, cudawebShare: 0.7 }, { enabled: false }, { available: false });
check('關閉不需要 cudaweb', a.ok === true && a.prefs.enabled === false, a);
check('說明標明實驗功能與已量結果', /實驗功能/.test(P.NOTE) && /27%/.test(P.NOTE) && /離群/.test(P.NOTE));

console.log('\n' + ok + ' 通過，' + bad + ' 失敗');
if (bad) process.exit(1);
