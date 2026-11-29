'use strict';
// 異質排程（hetero_step.js 的逾時、探測回線、分派紀錄）的純邏輯測試：假資源（可設延遲、可設失敗）。
// 用法：node renderer/src/studio/hetero_sched.test.js
// 涵蓋：慢的一邊逾時 → 序列在同一步改由快的一邊重算（結果＝整批平均）；慢的一邊之後回來、結果丟棄、再被分派；
//       離線的一邊到探測步時被探測，成功就回線；分派紀錄的索引與狀態正確；截止只由成功的完成決定（失敗很快回來不誤判）。
const R = require('../../core/hetero_resources.js');
const S = require('../../core/hetero_step.js');

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 400))); } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const LEN = { w: 6, b: 3 };
function gradOf(seqs, params) {
  const acc = { w: new Float64Array(LEN.w), b: new Float64Array(LEN.b) };
  for (const s of seqs) {
    for (let i = 0; i < LEN.w; i++) acc.w[i] += (Math.sin(s[0] * 0.7 + i) * 0.3 + params.w[i] * 0.2 + s[1] * 0.01) / seqs.length;
    for (let i = 0; i < LEN.b; i++) acc.b[i] += (Math.cos(s[1] * 0.3 + i) * 0.4 - params.b[i] * 0.1) / seqs.length;
  }
  return { grads: acc, loss: 1, n: seqs.length };
}
// 假資源：delay（毫秒）、failing（true 就丟錯）、可在測試中改
function fake(id, o) {
  const st = Object.assign({ delay: 0, failing: false, calls: 0 }, o || {});
  return { id, kind: 'cpu-py', rate: null, state: st, impl: { gradient: async ({ params, seqs }) => { st.calls += 1; if (st.failing) throw new Error('down'); await sleep(st.delay); return gradOf(seqs, params); } } };
}
function initParams() { return { w: Float64Array.from([0.1, -0.2, 0.3, 0.05, -0.4, 0.25]), b: Float64Array.from([0.02, -0.01, 0.07]) }; }
const SEQS = [[1, 2], [3, 4], [5, 6], [7, 8]];
const maxDiff = (a, b) => { let m = 0; for (const k of Object.keys(b)) for (let i = 0; i < b[k].length; i++) m = Math.max(m, Math.abs(a[k][i] - b[k][i])); return m; };

(async () => {
  // T1：已有穩態速率的一邊突然變慢 → 以它自己的速率為基準逾時，序列改由另一邊在同一步重算；結果＝整批平均
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 40 }), B = fake('B', { delay: 40 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0 });
    await coord.step(SEQS);            // 第 1 步：兩邊都完成，建立穩態速率
    B.state.delay = 500;               // 第 2 步：B 突然慢很多（它自己的基準是 2×約 40 ms）
    const p0 = coord.getParams();
    const r = await coord.step(SEQS);
    const bRec = r.dispatch.find((d) => d.id === 'B' && d.round === 1);
    check('T1 慢的一邊在第 1 輪被標為逾時（dispatch 有紀錄）', !!bRec && bRec.status === 'timeout', r.dispatch);
    check('T1 逾時的序列在同一步由 A 重算（有 redispatch 紀錄）', r.dispatch.some((d) => d.id === 'A' && d.kind === 'redispatch' && d.status === 'ok'), r.dispatch);
    check('T1 逾時不把 B 標為離線（慢不等於壞）', set.get('B').online === true, set.snapshot());
    // 整批平均對拍：梯度加權平均 ＝ 整批 gradOf（與 4 個序列全部在一起算相同）
    const ref = gradOf(SEQS, p0);
    check('T1 同一步的平均梯度 ＝ 整批平均（不丟不重算）', maxDiff(r.grads, ref.grads) < 1e-12, { diff: maxDiff(r.grads, ref.grads) });
    check('T1 步數、序列數正確（n=4、第 2 步）', r.n === 4 && r.t === 2, { n: r.n, t: r.t });
  }

  // T2：慢的一邊之後回來 → 結果被丟棄、資源恢復，下一步可再分派給它
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 0 }), B = fake('B', { delay: 120 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0 });
    await coord.step(SEQS);
    await sleep(200);   // 讓 B 的工作完成（結果丟棄）
    B.state.delay = 0;  // B 變快了
    const r2 = await coord.step(SEQS);
    check('T2 慢的一邊回來後，下一步又被分派（有 B 的 normal 或 redispatch 工作）', r2.dispatch.some((d) => d.id === 'B' && d.status === 'ok'), r2.dispatch);
    check('T2 下一步沒有逾時（B 已快，兩邊都完成）', !r2.dispatch.some((d) => d.status === 'timeout'), r2.dispatch);
  }

  // T3：離線的一邊到探測步時被探測，成功就回線
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 0 }), B = fake('B', { delay: 0, failing: true });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, probeEvery: 2, timeoutMult: 2 });
    const r1 = await coord.step(SEQS);   // 步 1：B 失敗 → 離線；不是探測步
    check('T3 步 1：B 失敗後離線', set.get('B').online === false, set.snapshot());
    check('T3 步 1 不做探測（不是探測步）', !r1.dispatch.some((d) => d.kind === 'probe'), r1.dispatch);
    B.state.failing = false;            // B 修好了
    const p2 = coord.getParams();
    const r2 = await coord.step(SEQS);   // 步 2：探測步
    check('T3 步 2（探測步）：B 被探測（probe 紀錄）', r2.dispatch.some((d) => d.id === 'B' && d.kind === 'probe'), r2.dispatch);
    check('T3 步 2：探測成功 → B 回線', set.get('B').online === true, set.snapshot());
    check('T3 步 2：探測的那個序列有計入（n=4、梯度＝整批平均）', r2.n === 4 && maxDiff(r2.grads, gradOf(SEQS, p2).grads) < 1e-12, { n: r2.n, diff: maxDiff(r2.grads, gradOf(SEQS, p2).grads) });
  }

  // T4：分派紀錄的索引與狀態
  {
    const set = R.createResourceSet();
    set.add(fake('A', { delay: 0 })); set.add(fake('B', { delay: 0 }));
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, probeEvery: 0 });
    const r = await coord.step(SEQS);
    const idx = r.dispatch.flatMap((d) => d.idx).sort((a, b) => a - b);
    check('T4 分派紀錄的序列索引恰好是 0..N-1（無丟失、無重複）', JSON.stringify(idx) === JSON.stringify([0, 1, 2, 3]), idx);
    check('T4 每個工作都有 ms 與 status', r.dispatch.every((d) => typeof d.status === 'string' && d.status !== 'running'), r.dispatch);
  }

  // T5：快的一邊失敗很快回來，不得把截止壓到 0（另一邊正常工作不被誤判逾時）
  {
    const set = R.createResourceSet();
    set.add(fake('A', { delay: 60 })); set.add(fake('B', { delay: 0, failing: true }));
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0 });
    const p5 = coord.getParams();
    const r = await coord.step(SEQS);
    check('T5 失敗很快回來時，A 的正常工作不被誤判逾時', !r.dispatch.some((d) => d.id === 'A' && d.status === 'timeout'), r.dispatch);
    check('T5 結果＝整批平均', maxDiff(r.grads, gradOf(SEQS, p5).grads) < 1e-12, { diff: maxDiff(r.grads, gradOf(SEQS, p5).grads) });
  }

  // T6：一側首步慢十倍（它還沒有穩態速率）不應被當成慢或離線：不逾時、不離線、結果正確
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 0 }), B = fake('B', { delay: 300 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0, warmupDeadlineMs: 5000 });
    const p6 = coord.getParams();
    const r = await coord.step(SEQS);
    check('T6 首步慢十倍的一側不逾時（沒有 timeout 紀錄）', !r.dispatch.some((d) => d.status === 'timeout'), r.dispatch);
    check('T6 首步慢十倍的一側不離線', set.get('B').online === true, set.snapshot());
    check('T6 結果＝整批平均（B 的工作確實計入）', maxDiff(r.grads, gradOf(SEQS, p6).grads) < 1e-12, { diff: maxDiff(r.grads, gradOf(SEQS, p6).grads) });
  }

  // T7：一側真的卡住（沒有穩態速率，只能靠獨立的寬基準）→ 仍會在基準內逾時，序列由另一邊重算
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 0 }), B = fake('B', { delay: 2000 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0, warmupDeadlineMs: 150 });
    const p7 = coord.getParams();
    const t0 = Date.now();
    const r = await coord.step(SEQS);
    const elapsed = Date.now() - t0;
    check('T7 真的卡住的一側在寬基準內逾時（有 timeout 紀錄）', r.dispatch.some((d) => d.id === 'B' && d.status === 'timeout'), r.dispatch);
    check('T7 逾時在基準附近發生（不等到卡住的一側回來）', elapsed < 1500, { elapsed: elapsed });
    check('T7 序列由 A 重算，結果＝整批平均', maxDiff(r.grads, gradOf(SEQS, p7).grads) < 1e-12, { diff: maxDiff(r.grads, gradOf(SEQS, p7).grads) });
  }

  // T8：穩態之後新加入的一側首步慢十倍，不被當成慢：不逾時
  {
    const set = R.createResourceSet();
    const A = fake('A', { delay: 20 }), B = fake('B', { delay: 20 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: 2, probeEvery: 0, warmupDeadlineMs: 5000 });
    await coord.step(SEQS);
    const C = fake('C', { delay: 200 });   // 新資源：沒有速率，首步 200 ms（A、B 穩態約 20 ms，十倍）
    set.add(C);
    const r = await coord.step(SEQS);
    check('T8 新加入、首步慢十倍的資源不逾時', !r.dispatch.some((d) => d.id === 'C' && d.status === 'timeout'), r.dispatch);
  }

  // T9（回歸，來自真實協作 traced run）：呼叫端把沒設的選項以 undefined 傳入（timeoutMult: undefined、probeEvery: undefined）。
  // 之前會把預設蓋成 undefined → 截止＝NaN → 第 2 步的工作幾乎立刻逾時、反覆重分派。現在 undefined 視為沒設：截止必須是有限數、探測保留預設。
  {
    globalThis.__coopTrace = [];
    const set = R.createResourceSet();
    const A = fake('A', { delay: 40 }), B = fake('B', { delay: 40 });
    set.add(A); set.add(B);
    const coord = S.createCoordinator({ resources: set, params: initParams(), lr: 1e-3, timeoutMult: undefined, probeEvery: undefined });
    await coord.step(SEQS);            // 第 1 步：兩邊穩態
    B.state.delay = 600;               // 第 2 步：B 慢到必須逾時（截止由 B 自己的速率算出，應為有限正數）
    globalThis.__coopTrace.length = 0;
    const r = await coord.step(SEQS);
    const dl = globalThis.__coopTrace.filter((e) => e.ev === 'deadline' && e.id === 'B');
    check('T9 B 的截止事件存在', dl.length > 0, globalThis.__coopTrace);
    check('T9 B 的截止值是有限正數（不是 NaN）', dl.length > 0 && dl.every((e) => Number.isFinite(Number(e.dl)) && Number(e.dl) > 0), dl);
    check('T9 B 慢所以逾時，A 不逾時（undefined 的 timeoutMult 視為沒設）', r.dispatch.some((d) => d.id === 'B' && d.status === 'timeout') && !r.dispatch.some((d) => d.id === 'A' && d.status === 'timeout'), r.dispatch);
    globalThis.__coopTrace = null;
  }

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  if (bad) process.exit(1);
})().catch((e) => { console.error('ERROR', e && e.stack); process.exit(1); });
