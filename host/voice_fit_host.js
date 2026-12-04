'use strict';
// 聲音擬合的宿主層（訓練工作室的任務類型 voicefit）：把 tts/voice_fit_core.js 的演化策略跑起來，管理工作、狀態、停止與檢查點。
// 依賴注入（不碰 DOM、不直接載入 Kokoro／ECAPA）：
//   synth(text, matrix) → Float32Array（16 kHz 單聲道；由桌面版或網頁版的 Kokoro 實作注入，matrix 是 510×256 語音包）
//   embed(wav) → Float32Array（ECAPA 192 維，已 L2 正規化）
//   loadSource() → { names: [代號], voices: [Float32Array(510*256)], userSamples: [Float32Array(16 kHz)], texts: [句子] }
//   saveCheckpoint(name, state) / loadCheckpoint(name) → state|null（呼叫端決定存哪裡：IndexedDB 或檔案）
//   saveResult(name, result) → 完成時寫入（matrix、recipe、loss 曲線）
//   fallbackLog() → 字串陣列（可選）：Kokoro／ECAPA 的 session 退路鏈（webnn→webgpu→wasm）每一步的原因，狀態回報時附上
// 注意：embed 與 synth 的 WebNN 處理器選擇由呼叫端決定（同 train_processor_core 的規則：不可用就退回 wasm 並說明）。
const FIT = require('../../tts/voice_fit_core.js');

function createVoiceFitHost(env) {
  let job = null, seq = 0;
  const pub = (j) => j ? { ok: true, jobId: j.id, name: j.name, state: j.state, gen: j.gen, gens: j.gens, best: j.best, history: j.history.slice(-50), error: j.error || null, recipe: j.recipe || null, fallback: (env.fallbackLog ? env.fallbackLog() : []) } : { ok: true, state: 'idle' };
  async function probe() {
    try { const s = await env.loadSource(); return { available: true, voices: s.names.length, userSamples: s.userSamples.length, texts: s.texts.length }; }
    catch (e) { return { available: false, reason: String((e && e.message) || e) }; }
  }
  async function start(p) {
    if (job && (job.state === 'running' || job.state === 'stopping')) return { ok: false, error: '已有一個聲音擬合在跑，請先停止' };
    const name = String((p && p.name) || ''); if (!name) return { ok: false, error: '請先填一個名稱' };
    let src; try { src = await env.loadSource(); } catch (e) { return { ok: false, error: '沒有可用的來源：' + String((e && e.message) || e) }; }
    const gens = Math.max(1, Math.floor(Number((p && p.gens) || 20)));
    const state = (p && p.resume && env.loadCheckpoint) ? await env.loadCheckpoint(name) : null;
    job = { id: 'vf' + (++seq), name, state: 'running', gen: state ? state.gen : 0, gens, best: null, history: state ? state.history.slice() : [], error: null, recipe: null };
    const j = job;
    FIT.fit({ voices: src.voices, names: src.names, texts: src.texts, userEmbs: await Promise.all(src.userSamples.map((w) => env.embed(w))),
      synth: env.synth, embed: env.embed, gens, lambda: Number((p && p.lambda) || 8), seed: Number((p && p.seed) || 7), sigma0: Number((p && p.sigma0) || 0.3), state: state || undefined,
      isStopped: () => j.state === 'stopping',
      onProgress: (rec) => { j.gen = rec.gen + 1; j.best = rec.best; j.history.push(rec); },
      onCheckpoint: async (s) => { if (env.saveCheckpoint) await env.saveCheckpoint(name, s); } })
      .then(async (r) => {
        if (!r.ok) { j.state = 'error'; j.error = r.error; return; }
        j.recipe = r.recipe; j.best = r.best.loss;
        if (env.saveResult && r.matrix) await env.saveResult(name, { matrix: r.matrix, recipe: r.recipe, history: r.history, bestLoss: r.best.loss });
        j.state = r.stopped ? 'stopped' : 'done';
      })
      .catch((e) => { j.state = 'error'; j.error = String((e && e.message) || e); });
    return { ok: true, jobId: j.id, name, gens };
  }
  function status(jobId) { if (!job || (jobId && jobId !== job.id)) return { ok: true, state: 'idle' }; return pub(job); }
  function stop() { if (job && job.state === 'running') job.state = 'stopping'; return { ok: true, state: job ? job.state : 'idle' }; }
  return { probe, start, status, stop };
}

module.exports = { createVoiceFitHost };
