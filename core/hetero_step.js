(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaHeteroStep = factory(); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// 異質訓練的一步（資料並行，協調端）。純核心：資源的實作由呼叫端注入（impl.gradient）。
//
// 一步的流程（排程版，2026-11-29 依使用者指示：協作以排程處理忙、慢、離線，不以傳輸成本拒絕）：
//   1. 依目前份額（由即時速率算出）把 N 個序列切給各「空閒」的在線資源；全部同時提交。
//   2. 逾時（忙、慢）：第一個資源完成時量到它的牆鐘 w；其餘資源的截止時間＝第一個完成後 max(timeoutMult × w, 1 ms)。
//      截止仍未回來的資源：本步結果丟棄，它的序列重新分派給已完成的資源（同一步內完成），它仍忙（不再分派），
//      之後它自己回來時結果被丟棄、資源恢復空閒。截止時間只跟「同一步另一邊的實測時間」比，沒有寫死的毫秒數。
//   3. 探測回線：離線的資源每 probeEvery 步各分到 1 個序列；成功（有效梯度）就回線，失敗維持離線、序列重新分派。
//   4. 加權平均梯度（依序列數；合併順序固定為「最小原始序列索引」，同一份分派紀錄＝同樣的加總順序）。
//   5. 全域梯度範數裁剪（與 torch.nn.utils.clip_grad_norm_ 相同：coef = min(1, clip/(norm+1e-6))）。
//   6. 協調端統一做 AdamW（decoupled wd；與 torch.optim.AdamW 相同的順序與偏差修正）。
//   7. 下一步把更新後的參數分發給各資源（每次呼叫都帶上 params，各資源必須用它覆寫自己的權重）。
//   8. 比例自適應：每個資源的實測速率（序列數／毫秒，EMA）→ 目標份額 ∝ 速率 → 平滑、限步長、上下限。
//   9. 分派紀錄：每一步回傳 dispatch（每個工作：輪次、資源、種類 normal／probe／redispatch、序列的原始索引、狀態 ok／bad／error／timeout、毫秒）。
//      它是排程的診斷資料，也是續訓「逐位相同」的前提（同一份分派紀錄＝同樣的加總順序與同樣的序列歸屬）。
//
//   createCoordinator({ resources, params, lr, wd, clip, betas, eps, adapt, timeoutMult, probeEvery })
//     resources：hetero_resources.createResourceSet() 的結果
//     params：{ 名稱: Float64Array }（JS 佈局；初始權重）
//     adapt：{ alpha, maxStep, minShare, maxShare, beta }（缺省用 DEFAULT_ADAPT）
//     timeoutMult（缺省 2）、probeEvery（缺省 5）
//   coord.step(seqs) → Promise<{ loss, gradNorm, t, n, shares, timing, failures, dispatch, grads, phases }>
//   coord.getParams() → 目前參數（拷貝）；coord.shares() → 目前份額
//
//   adaptShares(prevShares, rates, opts) → 新份額（純函式，給測試用）

const HR = (typeof module === 'object' && module.exports) ? require('./hetero_resources.js') : (typeof self !== 'undefined' ? self : globalThis).FaHeteroResources;

const DEFAULT_ADAPT = { alpha: 0.3, maxStep: 0.1, minShare: 0.1, maxShare: 0.9, beta: 0.5 };
const DEFAULT_TIMEOUT_MULT = 2;
const DEFAULT_PROBE_EVERY = 5;
const MIN_DEADLINE_MS = 1;   // 只防止 0 ms 的量測；沒有其他寫死的毫秒門檻
// 還沒有穩態速率的資源（它從沒完成過工作，例如首步含預熱）用這個獨立的寬基準：不跟別的資源比，只防真的卡住。
const DEFAULT_WARMUP_DEADLINE_MS = 60000;

// 比例自適應（純函式）：目標份額 ∝ 速率；每步只走 alpha 的比例，單步位移不超過 maxStep，份額夾在 [minShare, maxShare]。
function adaptShares(prevShares, rates, opts) {
  const o = Object.assign({}, DEFAULT_ADAPT, opts || {});
  const ids = prevShares.map((s) => s.id);
  const rateSum = ids.reduce((a, id) => a + (rates[id] > 0 ? rates[id] : 0), 0);
  if (!(rateSum > 0)) return prevShares.map((s) => ({ id: s.id, share: s.share }));
  let next = prevShares.map((s) => {
    const target = rates[s.id] > 0 ? rates[s.id] / rateSum : s.share;
    let d = o.alpha * (target - s.share);
    if (d > o.maxStep) d = o.maxStep; else if (d < -o.maxStep) d = -o.maxStep;
    return { id: s.id, share: s.share + d };
  });
  // 夾上下限後重新正規化（幾輪即收斂；上下限與份額數不相容時以正規化為準）
  for (let round = 0; round < 6; round++) {
    next = next.map((s) => ({ id: s.id, share: Math.min(o.maxShare, Math.max(o.minShare, s.share)) }));
    const tot = next.reduce((a, s) => a + s.share, 0);
    next = next.map((s) => ({ id: s.id, share: s.share / tot }));
  }
  return next;
}

function createCoordinator(opts) {
  // 呼叫端常把沒設的選項以 undefined 傳進來（例如 timeoutMult: o.timeoutMult）；Object.assign 會把預設值蓋成 undefined，
  // 結果截止＝NaN（setTimeout(NaN) 幾乎立刻觸發）、探測被關掉。所以 undefined 一律視為「沒設」，保留預設。
  const definedOnly = (x) => { const out = {}; Object.keys(x || {}).forEach((k) => { if (x[k] !== undefined) out[k] = x[k]; }); return out; };
  const o = Object.assign({ lr: 1e-3, wd: 0, clip: 1.0, betas: [0.9, 0.999], eps: 1e-8, adapt: null, timeoutMult: DEFAULT_TIMEOUT_MULT, probeEvery: DEFAULT_PROBE_EVERY, warmupDeadlineMs: DEFAULT_WARMUP_DEADLINE_MS }, definedOnly(opts));
  const adapt = Object.assign({}, DEFAULT_ADAPT, o.adapt || {});
  const resources = o.resources;
  const names = Object.keys(o.params);
  const P = {}, M = {}, V = {};
  names.forEach((k) => { P[k] = Float64Array.from(o.params[k]); M[k] = new Float64Array(P[k].length); V[k] = new Float64Array(P[k].length); });
  let t = 0;
  const rates = {};           // 速率 EMA（序列數／毫秒，牆鐘）
  const fixedMs = {};         // 每次呼叫的固定成本 EMA（毫秒）：牆鐘減去資源自報的計算時間（傳輸、行程間通訊等，不隨序列數變）
  let shareMap = null;       // 目前份額（{id: share}）
  const inflight = new Map(); // id → { p }：仍在計算的工作（含逾時後尚未回來的；它們不再被分派）

  function initShares(live) {
    if (shareMap) {
      // 尚未量到份額的資源（例如逾時後回來、或探測回線）給最低份額，讓它拿到序列、量到速率，之後再由比例自適應調整
      const cur = live.map((e) => ({ id: e.id, share: shareMap[e.id] > 0 ? shareMap[e.id] : adapt.minShare }));
      if (cur.some((s) => s.share > 0)) return HR.normalizeShares(cur);
    }
    const fromRates = HR.sharesFromRates(live.map((e) => ({ id: e.id, rate: e.rate })));
    return fromRates || HR.normalizeShares(live.map((e) => ({ id: e.id, share: 1 })));
  }

  function snapshotParams() { const out = {}; names.forEach((k) => { out[k] = P[k]; }); return out; }

  function validateGrads(g) {
    if (!g || typeof g !== 'object') return '缺少梯度';
    for (const k of names) {
      const v = g[k];
      if (!v || typeof v.length !== 'number') return '缺少梯度 ' + k;
      if (v.length !== P[k].length) return '梯度 ' + k + ' 長度 ' + v.length + ' 與參數 ' + P[k].length + ' 不符';
    }
    return null;
  }

  // 啟動一個工作（資源、序列）。結果統一成 { id, ok, r | err, ms, job }；完成後把 inflight 清掉（逾時的也一樣，它回來時就只是丟棄）。
  function runJob(id, jobSeqs, rec) {
    const e = resources.get(id);
    const t0 = performance.now();
    // 診斷用（預設關）：globalThis.__coopTrace 若是陣列，記錄每個工作的開始／結束（含逾時後才回來的）與資源自己量的 computeMs
    const TR = (typeof globalThis !== 'undefined' && Array.isArray(globalThis.__coopTrace)) ? globalThis.__coopTrace : null;
    if (TR) TR.push({ ev: 'start', id, kind: rec.kind, n: jobSeqs.length, t: Date.now() });
    const p = Promise.resolve().then(() => e.impl.gradient({ params: snapshotParams(), seqs: jobSeqs }))
      .then((r) => ({ ok: true, r }), (err) => ({ ok: false, err }))
      .then((res) => {
        const ms = performance.now() - t0; inflight.delete(id);
        if (TR) TR.push({ ev: 'end', id, kind: rec.kind, ok: res.ok, ms: Math.round(ms * 10) / 10, computeMs: res.ok && res.r && typeof res.r.computeMs === 'number' ? Math.round(res.r.computeMs * 10) / 10 : null, rMs: res.ok && res.r ? String(res.r.ms) : null, t: Date.now(), timedOutBefore: rec.status === 'timeout' });
        return Object.assign(res, { id, jobSeqs, rec, ms });
      });
    inflight.set(id, { p });
    return p;
  }

  // replay：續訓時重放一步的分派紀錄（每個工作：資源 id、種類、序列的原始索引）。重放不做逾時、不做探測，
  // 資源必須在線；同一份紀錄＋同樣的後端＝同樣的序列歸屬與加總順序＝位元一致（見 llm_full_coop.js 的續訓規則）。
  async function replayStep(seqs, plan) {
    const N = seqs.length;
    const good = [];
    let lossAcc = 0, counted = 0;
    const timing = [], failures = [], dispatch = [];
    const tA0 = performance.now();
    for (const job of plan) {
      const e = resources.get(job.id);
      if (!e || !e.online) throw new Error('重放的資源 ' + job.id + ' 不在線（續訓需要與原分派相同的後端）');
      const jobSeqs = job.idx.map((i) => seqs[i]);
      const t0 = performance.now();
      const r = await e.impl.gradient({ params: snapshotParams(), seqs: jobSeqs });
      const ms = performance.now() - t0;
      const bad = r.n !== jobSeqs.length ? '回報序列數 ' + r.n + ' 與送出的 ' + jobSeqs.length + ' 不符' : validateGrads(r.grads);
      if (bad) throw new Error('重放失敗（' + job.id + '）：' + bad);
      good.push({ w: jobSeqs.length / N, grads: r.grads, minIdx: Math.min.apply(null, job.idx) });
      lossAcc += jobSeqs.length * r.loss; counted += jobSeqs.length;
      timing.push({ id: job.id, n: jobSeqs.length, ms: ms, internalMs: typeof r.ms === 'number' ? r.ms : null, probe: false });
      dispatch.push({ round: 1, id: job.id, kind: job.kind, idx: job.idx.slice(), status: 'ok', ms: ms });
    }
    if (counted !== N) throw new Error('重放的序列數 ' + counted + ' 與步的序列數 ' + N + ' 不符');
    return finishStep(N, good, lossAcc, timing, failures, dispatch, tA0, true);
  }

  async function step(seqs, opts) {
    if (!Array.isArray(seqs) || seqs.length === 0) throw new Error('一步至少要有 1 個序列');
    if (opts && Array.isArray(opts.replay)) return replayStep(seqs, opts.replay);
    const N = seqs.length;
    const stepNo = t + 1;
    const ph = { tSchedWall: 0, tAccum: 0, tNorm: 0, tAdamW: 0 };
    const tA0 = performance.now();
    const idxOf = new Map(); seqs.forEach((s, i) => { if (!idxOf.has(s)) idxOf.set(s, i); });
    const good = [];   // 本步成功的資源結果：{ w, grads, minIdx }
    let lossAcc = 0, counted = 0;
    const timing = [], failures = [], dispatch = [];
    let pending = seqs.slice();
    let rounds = 0;
    const maxRounds = resources.snapshot().length * 3 + 6;
    const probeNow = o.probeEvery > 0 && stepNo % o.probeEvery === 0;
    const seqIdx = (arr) => arr.map((s) => idxOf.get(s));
    const minIdxOf = (arr) => Math.min.apply(null, seqIdx(arr));

    while (pending.length > 0) {
      if (++rounds > maxRounds) throw new Error('重新分派超過上限（資源反覆失敗）');
      const free = resources.alive().filter((e) => !inflight.has(e.id));
      if (free.length === 0) {
        if (inflight.size === 0) throw new Error('沒有在線的訓練資源；這一步未完成（序列未丟失，可稍後重試）');
        // 所有在線資源都還忙（逾時尚未回來）：等任一個回來，再重排
        await Promise.race(Array.from(inflight.values()).map((x) => x.p));
        continue;
      }
      const cur = initShares(free);
      // 探測：離線且空閒的資源各拿 1 個序列（不佔份額）
      const jobs = [];
      // 探測只在這一步的第一輪做（同一步內失敗的資源不反覆探測，否則重排會卡住）
      if (probeNow && rounds === 1) {
        for (const s of resources.snapshot()) {
          if (s.online || inflight.has(s.id) || pending.length === 0) continue;
          const seq = pending.shift();
          jobs.push({ id: s.id, kind: 'probe', seqs: [seq] });
        }
      }
      const toSplit = pending; pending = [];
      if (toSplit.length > 0) {
        const haveAll = free.every((e) => e.rate > 0 || rates[e.id] > 0);
        const assign = (haveAll && free.length <= 3)
          ? HR.bestCounts(toSplit.length, free.map((e) => ({ id: e.id, rate: rates[e.id] > 0 ? rates[e.id] : e.rate })))
          : HR.splitCounts(toSplit.length, cur);
        let cursor = 0;
        for (const a of assign) {
          if (a.count <= 0) continue;
          jobs.push({ id: a.id, kind: rounds === 1 ? 'normal' : 'redispatch', seqs: toSplit.slice(cursor, cursor + a.count) });
          cursor += a.count;
        }
      }
      if (jobs.length === 0) continue;

      // 全部同時提交。每個工作各自的截止（不跨資源比較，也不等別人先完成）：
      //   有穩態速率的資源 ＝ timeoutMult × 它自己的預期牆鐘（序列數 ÷ 它自己的速率）；
      //   還沒有速率的資源 ＝ 獨立的寬基準 warmupDeadlineMs（首步含預熱不會被當成慢，真的卡住仍會在基準內逾時）。
      const recs = jobs.map((j) => ({ round: rounds, id: j.id, kind: j.kind, idx: seqIdx(j.seqs), status: 'running', ms: null }));
      const promises = jobs.map((j, k) => runJob(j.id, j.seqs, recs[k]));
      const done = new Map();   // 第 k 個工作 → 結果（逾時的不在這裡）
      const TR = (typeof globalThis !== 'undefined' && Array.isArray(globalThis.__coopTrace)) ? globalThis.__coopTrace : null;
      // 截止＝ timeoutMult ×（序列數 ÷ 速率 ＋ 固定成本）。固定成本是每次呼叫都付的部分，不隨序列數縮小；
      // 只按序列數比例縮放會讓小份額的工作被固定成本誤逾時。兩項都是比例，不寫死毫秒數。
      const deadlineOf = (j) => (rates[j.id] > 0)
        ? Math.max(o.timeoutMult * (j.seqs.length / rates[j.id] + (fixedMs[j.id] > 0 ? fixedMs[j.id] : 0)), MIN_DEADLINE_MS)
        : o.warmupDeadlineMs;
      await new Promise((resolve) => {
        let remaining = promises.length;
        const settled = new Array(promises.length).fill(false);
        const timers = new Array(promises.length).fill(null);
        const settle = (k) => {
          if (settled[k]) return false;
          settled[k] = true;
          clearTimeout(timers[k]);
          remaining -= 1;
          if (remaining === 0) resolve();
          return true;
        };
        promises.forEach((p, k) => {
          const dl = deadlineOf(jobs[k]);
          timers[k] = setTimeout(() => {
            if (TR) TR.push({ ev: 'deadline', id: jobs[k].id, kind: jobs[k].kind, n: jobs[k].seqs.length, rate: String(rates[jobs[k].id]), dl: String(dl), t: Date.now() });
            settle(k);
          }, dl);
          p.then((res) => { if (!settled[k]) { done.set(k, res); settle(k); } });
        });
      });

      // 逐一處理結果（依工作順序；加總順序另由 minIdx 決定，與完成先後無關）
      for (let k = 0; k < jobs.length; k++) {
        const j = jobs[k], rec = recs[k];
        if (!done.has(k)) {
          // 逾時：丟棄；序列重新分派；資源仍忙，之後自行回來
          rec.status = 'timeout';
          failures.push({ id: j.id, error: '逾時（同步另一邊已完成，超過 ' + o.timeoutMult + ' 倍截止）' });
          dispatch.push(rec);
          pending.push(...j.seqs);
          continue;
        }
        const x = done.get(k);
        rec.ms = x.ms;
        dispatch.push(rec);
        if (x.ok) {
          const bad = x.r.n !== j.seqs.length ? '回報序列數 ' + x.r.n + ' 與送出的 ' + j.seqs.length + ' 不符' : validateGrads(x.r.grads);
          if (bad) {
            rec.status = 'bad'; failures.push({ id: j.id, error: bad });
            resources.markOffline(j.id, bad);
            pending.push(...j.seqs);
            continue;
          }
          rec.status = 'ok';
          if (j.kind === 'probe') resources.markOnline(j.id);
          good.push({ w: j.seqs.length / N, grads: x.r.grads, minIdx: minIdxOf(j.seqs) });
          lossAcc += j.seqs.length * x.r.loss; counted += j.seqs.length;
          // 速率與截止都用調度器自己量的牆鐘（x.ms，含 IPC 與檔案傳輸）；資源自報的計算時間只用來估固定成本。
          timing.push({ id: j.id, n: j.seqs.length, ms: x.ms, internalMs: typeof x.r.ms === 'number' ? x.r.ms : null, probe: j.kind === 'probe' });
        } else {
          const msg = String(x.err && x.err.message ? x.err.message : x.err);
          rec.status = j.kind === 'probe' ? 'probe-failed' : 'error';
          failures.push({ id: j.id, error: msg });
          resources.markOffline(j.id, msg);
          pending.push(...j.seqs);
        }
      }
    }
    if (counted !== N) throw new Error('內部錯誤：計入序列 ' + counted + ' 與總數 ' + N + ' 不符');
    return finishStep(N, good, lossAcc, timing, failures, dispatch, tA0, false);
  }

  // 一步的後半（加權平均、裁剪、AdamW、比例自適應、回傳）：實時步與重放步共用。replay＝true 時不更新速率與份額。
  function finishStep(N, good, lossAcc, timing, failures, dispatch, tA0, replay) {
    const ph = { tSchedWall: 0, tAccum: 0, tNorm: 0, tAdamW: 0 };
    // 加權平均梯度（依序列數；每個序列權重相同）。加總順序＝最小原始序列索引，與完成先後無關。
    good.sort((a, b) => a.minIdx - b.minIdx);
    const tAc = performance.now();
    const acc = {}; let sq = 0;
    for (const k of names) {
      const len = P[k].length, a = new Float64Array(len), R0 = good.length;
      const gs = good.map((r) => r.grads[k]), ws = good.map((r) => r.w);
      if (R0 === 1) {
        const g0 = gs[0], w0 = ws[0];
        for (let i = 0; i < len; i++) { const sum = w0 * g0[i]; a[i] = sum; sq += sum * sum; }
      } else if (R0 === 2) {
        const g0 = gs[0], g1 = gs[1], w0 = ws[0], w1 = ws[1];
        for (let i = 0; i < len; i++) { const sum = w0 * g0[i] + w1 * g1[i]; a[i] = sum; sq += sum * sum; }
      } else {
        for (let i = 0; i < len; i++) {
          let sum = 0;
          for (let r = 0; r < R0; r++) sum += ws[r] * gs[r][i];
          a[i] = sum; sq += sum * sum;
        }
      }
      acc[k] = a;
    }
    ph.tAccum = performance.now() - tAc;
    ph.tNorm = 0;
    const tW = performance.now();
    const gradNorm = Math.sqrt(sq);
    const coef = (o.clip > 0 && gradNorm > 0) ? Math.min(1, o.clip / (gradNorm + 1e-6)) : 1;
    t += 1;
    const [b1, b2] = o.betas;
    const bc1 = 1 - Math.pow(b1, t), bc2 = 1 - Math.pow(b2, t);
    // AdamW（與 torch.optim.AdamW 相同順序）；常數先算好，迴圈內不再讀物件屬性
    const decay = 1 - o.lr * o.wd, stepSize = o.lr / bc1, invSqrtBc2 = 1 / Math.sqrt(bc2), eps = o.eps, c1 = 1 - b1, c2 = 1 - b2;
    for (const k of names) {
      const p = P[k], m = M[k], v = V[k], g = acc[k];
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * coef;
        const mi = b1 * m[i] + c1 * gi;
        const vi = b2 * v[i] + c2 * gi * gi;
        m[i] = mi; v[i] = vi;
        p[i] = p[i] * decay - stepSize * mi / (Math.sqrt(vi) * invSqrtBc2 + eps);
      }
    }

    ph.tAdamW = performance.now() - tW;
    ph.tTotal = performance.now() - tA0;

    // 速率與份額自適應（只用這一步實際有量到的資源；重放步不更新，讓重放不改變排程狀態）
    if (!replay) for (const tm of timing) {
      if (!(tm.ms > 0)) continue;
      const r = tm.n / tm.ms;
      rates[tm.id] = rates[tm.id] > 0 ? adapt.beta * rates[tm.id] + (1 - adapt.beta) * r : r;
      if (typeof tm.internalMs === 'number') {
        const over = Math.max(0, tm.ms - tm.internalMs);
        fixedMs[tm.id] = fixedMs[tm.id] > 0 ? adapt.beta * fixedMs[tm.id] + (1 - adapt.beta) * over : over;
      }
    }
    if (!replay && timing.length > 0) {
      const measured = timing.filter((tm) => tm.ms > 0).map((tm) => tm.id);
      const prev = Object.keys(shareMap || {}).map((id) => ({ id, share: shareMap[id] }));
      if (prev.length > 0) {
        const ratesNow = {}; measured.forEach((id) => { ratesNow[id] = rates[id]; });
        const next = adaptShares(prev, ratesNow, adapt);
        shareMap = {}; next.forEach((s) => { shareMap[s.id] = s.share; });
      } else {
        shareMap = {}; measured.forEach((id) => { shareMap[id] = 1 / measured.length; });
      }
    }

    return {
      loss: lossAcc / N,
      gradNorm,
      grads: acc,            // 平均後、裁剪前的梯度（供對拍；acc 在這一步之後不再被改動）
      phases: ph,            // 協調端各段時間（毫秒）：tAccum 梯度加權累加、tNorm 範數、tAdamW 更新、tTotal 整步（不含等資源）
      t,
      n: N,
      shares: Object.assign({}, shareMap || {}),
      timing,
      failures,
      dispatch,              // 本步的分派紀錄（見檔頭第 9 點）
    };
  }

  return {
    step,
    getParams() { const out = {}; names.forEach((k) => { out[k] = Float64Array.from(P[k]); }); return out; },
    shares() { return Object.assign({}, shareMap || {}); },
    rates() { return Object.assign({}, rates); },
    fixedCosts() { return Object.assign({}, fixedMs); },
    steps() { return t; },
    // 續訓用：優化器狀態（參數、M、V、步數）。回傳的陣列是拷貝。
    getState() { const o = { P: {}, M: {}, V: {}, t: t }; names.forEach((k) => { o.P[k] = Float64Array.from(P[k]); o.M[k] = Float64Array.from(M[k]); o.V[k] = Float64Array.from(V[k]); }); return o; },
    // 續訓用：載入狀態（名稱與長度必須與目前的參數一致；不一致就丟錯，不靜默覆寫）
    loadState(st) {
      if (!st || !st.P || !st.M || !st.V) throw new Error("loadState 需要 P、M、V");
      names.forEach((k) => { for (const part of ["P", "M", "V"]) { if (!st[part][k] || st[part][k].length !== P[k].length) throw new Error("loadState：" + part + "." + k + " 缺少或長度不符"); } });
      names.forEach((k) => { P[k].set(st.P[k]); M[k].set(st.M[k]); V[k].set(st.V[k]); });
      t = st.t; shareMap = null;
    },
  };
}

return { createCoordinator, adaptShares, DEFAULT_ADAPT };
});
