'use strict';
// llm_full 自動後端選擇的純函式測試：去冷啟動中位數、決策（偏向 cudaweb 的 5% 邊界、快取鍵）、試跑失敗的具體原因、兩邊都失敗退回 cpu-py。
// 用法：node renderer/src/studio/llm_full_autoselect.test.js
const A = require('../../core/llm_full_autoselect.js');
let ok = 0, bad = 0;
const check = (n, c, d) => { if (c) { ok++; console.log('ok   ' + n); } else { bad++; console.log('FAIL ' + n + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

// 中位數：去掉前 1 步（冷啟動）
check('medianWarm 去冷啟動', A.medianWarm([900, 100, 200, 300], 1) === 200, A.medianWarm([900, 100, 200, 300], 1));
check('medianWarm 偶數個取平均', A.medianWarm([0, 10, 20, 30, 40], 1) === 25, A.medianWarm([0, 10, 20, 30, 40], 1));
check("預設去掉前 WARM 步（暖機）", A.medianWarm([9, 9, 9, 1, 3, 5, 7, 9]) === 5 && A.WARM === 3 && A.TRIAL === 8, A.medianWarm([9, 9, 9, 1, 3, 5, 7, 9]));
check('medianWarm 沒有樣本為 null', A.medianWarm([5], 1) === null);
check('medianWarm 忽略非數字', A.medianWarm([0, 'x', 10, NaN, 30], 1) === 20, A.medianWarm([0, 'x', 10, NaN, 30], 1));

// 快取鍵：規模設定順序不影響；GPU 或版本變了鍵就變
const cfgA = { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 3, qkNorm: true };
const cfgB = { qkNorm: true, T: 3, F: 16, kvH: 1, H: 2, L: 1, d: 8, V: 258 };
check('快取鍵與欄位順序無關', A.makeKey({ cfg: cfgA, gpu: 'g', version: '1' }) === A.makeKey({ cfg: cfgB, gpu: 'g', version: '1' }));
check('快取鍵：GPU 變了就不同', A.makeKey({ cfg: cfgA, gpu: 'g1', version: '1' }) !== A.makeKey({ cfg: cfgA, gpu: 'g2', version: '1' }));
check('快取鍵：版本變了就不同', A.makeKey({ cfg: cfgA, gpu: 'g', version: '1' }) !== A.makeKey({ cfg: cfgA, gpu: 'g', version: '2' }));
check('快取鍵：規模變了就不同', A.makeKey({ cfg: cfgA, gpu: 'g', version: '1' }) !== A.makeKey({ cfg: Object.assign({}, cfgA, { T: 4 }), gpu: 'g', version: '1' }));

// 決策
const cw = (ms) => ({ ok: true, ms: ms, reason: null });
const cp = (ms) => ({ ok: true, ms: ms, reason: null });
let d = A.decide(cw(500), cp(600));
check('cudaweb 明顯快 → cudaweb', d.backend === 'cudaweb', d);
d = A.decide(cw(650), cp(600));
check('cpu-py 快超過 5% → cpu-py', d.backend === 'cpu-py', d);
check('cpu-py 理由寫出快多少', /cpu-py 實測較快/.test(d.reason), d);
d = A.decide(cw(620), cp(600));
check('慢 3.3%（在 5% 內）→ 偏向 cudaweb 並寫明', d.backend === 'cudaweb' && /偏向 cudaweb/.test(d.reason), d);
d = A.decide(cw(630), cp(600));
check('慢 5% 整（邊界）→ 偏向 cudaweb', d.backend === 'cudaweb', d);
d = A.decide(cw(631), cp(600));
check('慢超過 5%（631）→ cpu-py', d.backend === 'cpu-py', d);
check('決策回傳兩邊實測步時', d.cudawebMs === 631 && d.cpuPyMs === 600, d);

// 波動區間重疊：差距在量測雜訊內，偏向 cudaweb（XL 實機兩次量測 cpu-py 中位數 653 與 858 ms 的漂移）
const sWide = [1, 2, 3, 700, 1000, 650, 900, 690, 950];
d = A.decide({ ok: true, ms: 800, samples: [1300, 800, 806, 802, 804, 806, 799, 801] }, { ok: true, ms: 760, samples: sWide });
check("區間重疊 → cudaweb 並寫明雜訊", d.backend === "cudaweb" && /重疊/.test(d.reason), d);
d = A.decide({ ok: true, ms: 785, samples: [1310, 784, 784, 787, 785, 785, 784, 783] }, { ok: true, ms: 653, samples: [677, 658, 656, 653, 655, 657, 644, 637] });
check("區間不重疊且 cpu-py 較快 → cpu-py", d.backend === "cpu-py" && !/重疊/.test(d.reason), d);
d = A.decide({ ok: true, ms: 500, samples: [9, 500, 501, 499, 500, 500, 501, 500] }, { ok: true, ms: 600, samples: [9, 600, 601, 599, 600, 600, 601, 600] });
check("區間不重疊 cudaweb 較快 → cudaweb", d.backend === "cudaweb" && !/重疊/.test(d.reason), d);
// 試跑失敗：具體原因
d = A.decide({ ok: false, ms: null, reason: '找不到 WebGPU 裝置' }, cp(600));
check('cudaweb 失敗 → cpu-py 並寫原因', d.backend === 'cpu-py' && /找不到 WebGPU 裝置/.test(d.reason), d);
d = A.decide(cw(500), { ok: false, ms: null, reason: 'python 不存在' });
check('cpu-py 失敗 → cudaweb 並寫原因', d.backend === 'cudaweb' && /python 不存在/.test(d.reason), d);
d = A.decide({ ok: false, ms: null, reason: 'a' }, { ok: false, ms: null, reason: 'b' });
check('兩邊都失敗 → 退回 cpu-py 並列出兩個原因', d.backend === 'cpu-py' && /a/.test(d.reason) && /b/.test(d.reason), d);

// 快取容器
const c = A.createCache();
const k = A.makeKey({ cfg: cfgA, gpu: 'g', version: '1' });
check('快取初始為空', c.get(k) === null && c.size() === 0);
c.set(k, { backend: 'cudaweb' });
check('快取存取', c.get(k).backend === 'cudaweb' && c.size() === 1);
c.clear();
check('快取清空', c.size() === 0);

console.log('\n' + ok + ' 通過，' + bad + ' 失敗');
if (bad) process.exit(1);
