'use strict';
// node renderer/src/studio-lib/tests/host/voice_fit_host.test.js
// 聲音擬合宿主：假來源（mock synth／embed）跑完、存檢查點與結果；停止會在下一代前停下；沒有來源時明確失敗。
const { createVoiceFitHost } = require('../../host/voice_fit_host.js');
let fail = 0; const ok = (c, n, e) => { if (!c) fail++; console.log((c ? 'ok   ' : 'FAIL ') + n + (e === undefined ? '' : '  ' + JSON.stringify(e).slice(0, 160))); };
const MATN = 510 * 256;
const mk = (seed) => { const v = new Float32Array(MATN); let s = seed; for (let i = 0; i < MATN; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; v[i] = ((s % 1000) / 1000 - 0.5) * 0.1; } return v; };
const blocks = (m) => { const o = new Float32Array(8), n = m.length / 8; for (let b = 0; b < 8; b++) { let s = 0; for (let i = b * n; i < (b + 1) * n; i++) s += m[i]; o[b] = s / n; } return o; };
const norm = (v) => { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return Float32Array.from(v, (x) => x / s); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const saved = { ck: [], res: [] };
const env = {
  loadSource: async () => ({ names: ['af_a', 'af_b'], voices: [mk(1), mk(2)], userSamples: [new Float32Array(16000)], texts: ['你好'] }),
  synth: async (t, m) => blocks(m), embed: async (w) => norm(w),
  saveCheckpoint: async (name, s) => { saved.ck.push(s.gen); }, saveResult: async (name, r) => { saved.res.push(r.bestLoss); },
};
(async () => {
  const h = createVoiceFitHost(env);
  const pr = await h.probe(); ok(pr.available && pr.voices === 2 && pr.userSamples === 1, '探測：來源可用', pr);
  const s1 = await h.start({ name: 'vf-a', gens: 3, lambda: 4, seed: 3 }); ok(s1.ok, '開始擬合', s1);
  const dup = await h.start({ name: 'vf-b', gens: 3 }); ok(dup.ok === false, '已有工作在跑 → 拒絕第二個', dup);
  let st; for (let i = 0; i < 200; i++) { await sleep(50); st = h.status(s1.jobId); if (st.state !== 'running') break; }
  ok(st.state === 'done' && st.gen === 3 && st.history.length === 3, '跑完 3 代', { state: st.state, gen: st.gen });
  ok(saved.ck.length === 3 && saved.res.length === 1, '每代存檢查點、完成存結果', { ck: saved.ck, res: saved.res.length });
  ok(st.recipe && st.recipe.parts.length === 2, '配方帶出（兩個現有聲音的權重）');
  const noSrc = createVoiceFitHost(Object.assign({}, env, { loadSource: async () => { throw new Error('找不到錄音'); } }));
  const bad = await noSrc.start({ name: 'x' }); ok(bad.ok === false && /找不到錄音/.test(bad.error), '沒有來源 → 明確失敗', bad);
  // 停止：第一代跑到一半按停止，應在下一代前停下
  const h2 = createVoiceFitHost(Object.assign({}, env, { synth: async (t, m) => { await sleep(5); return blocks(m); } }));
  const s2 = await h2.start({ name: 'vf-c', gens: 50, lambda: 4 }); await sleep(120); h2.stop();
  for (let i = 0; i < 400; i++) { await sleep(50); if (h2.status(s2.jobId).state !== 'stopping' && h2.status(s2.jobId).state !== 'running') break; }
  const st2 = h2.status(s2.jobId); ok(st2.state === 'stopped' && st2.gen < 50, '按停止後在下一代前停下', { state: st2.state, gen: st2.gen });
  console.log(fail ? fail + ' 項失敗' : '全部通過'); process.exit(fail ? 1 : 0);
})().catch((e) => { console.log('FAIL 例外', e && e.stack); process.exit(1); });
