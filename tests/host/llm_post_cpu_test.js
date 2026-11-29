'use strict';
// cpu-py 後訓練（python/llm_post_cpu.py）對拍：
//  (1) DPO 第 1 步的損失與 pc、pr（策略）、rc、rr（參考）＝ JS 的 CPU 前向（full_param_train.js）＋ posttrain_losses.js，容許 1e-5（f32 對 f64）。
//  (2) DPO 跑 2 步：損失有限、第 2 步用更新後的參數（損失與第 1 步不同）。
//  (3) GRPO 跑 2 步：取樣、獎勵、優勢、策略梯度的流程走通（獎勵與優勢照輸出檢查）。
// 需要 Python 與 torch（FA_TEST_PYTHON，預設 python）。用法：node tests/host/llm_post_cpu_test.js
const fs = require('fs'), os = require('os'), path = require('path');
const cp = require('child_process');
const T = require('../../core/full_param_train.js');
const LFD = require('../../core/llm_full_data.js');
const CK = require('../../core/checkpoint_core.js');
const P = require('../../core/posttrain_losses.js');

const PY = process.env.FA_TEST_PYTHON || 'python';
const HERE = path.join(__dirname, '..', '..');
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-post-'));
let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const cfg = { V: 258, d: 16, L: 1, H: 2, kvH: 1, F: 32, T: 12, qkNorm: true };
const init = LFD.makeInit(cfg, 7);
const initPath = path.join(dir, 'params_init.f32');
fs.writeFileSync(initPath, CK.encodeTensors(LFD.initTensorList(init)));
const bytesToIds = (s) => [LFD.BOS].concat(LFD.utf8Bytes(s));
const pairs = [
  { prompt: bytesToIds('問'), chosen: [...LFD.utf8Bytes('好'), LFD.EOS], rejected: [...LFD.utf8Bytes('壞'), LFD.EOS] },
  { prompt: bytesToIds('算'), chosen: [...LFD.utf8Bytes('對'), LFD.EOS], rejected: [...LFD.utf8Bytes('錯'), LFD.EOS] },
];
const pairsPath = path.join(dir, 'pairs.json'); fs.writeFileSync(pairsPath, JSON.stringify(pairs));
const prompts = [{ prompt: bytesToIds('1+2='), answer: '3' }];
const promptsPath = path.join(dir, 'prompts.json'); fs.writeFileSync(promptsPath, JSON.stringify(prompts));
const base = { cfg, lr: 0.01, wd: 0.01, clip: 1.0, dtype: 'float32', seed: 3, init_file: initPath };

function runPy(job, tag) {
  const jp = path.join(dir, 'job_' + tag + '.json'); fs.writeFileSync(jp, JSON.stringify(job));
  const r = cp.spawnSync(PY, [path.join(HERE, 'python', 'llm_post_cpu.py'), '--job', jp], { encoding: 'utf8', timeout: 240000, windowsHide: true });
  if (r.status !== 0) throw new Error('python 失敗：' + (r.error ? r.error.message : (r.stderr || '').slice(-600)));
  return r.stdout.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));
}

// JS 的 CPU 前向取得 logits：logits ＝ nf.y · embᵀ（與 LM 頭共用嵌入）
function logitsOf(m, tokens) {
  return T.forward(m, tokens, T.cpuBackend()).then((f) => {
    const { T: Tn } = f.cache; const d = cfg.d, V = cfg.V;
    const y = f.cache.nf.y, emb = m.emb;
    const out = new Float64Array(Tn * V);
    for (let t = 0; t < Tn; t++) for (let j = 0; j < V; j++) { let z = 0; for (let i = 0; i < d; i++) z += y[t * d + i] * emb[j * d + i]; out[t * V + j] = z; }
    return out;
  });
}
async function seqLogPJs(m, seq, respFrom) {
  // T 個位置（輸入 seq[0..n-1)，目標 seq[1..n)）；forward 要求長度 ≤ cfg.T+1
  const lg = await logitsOf(m, seq);
  const tgt = seq.slice(1), mask = tgt.map((_, t) => (t + 1 >= respFrom ? 1 : 0));
  return P.seqLogProb(lg, tgt, mask, tgt.length, cfg.V).sum;
}

(async () => {
  let lines;
  try { lines = runPy(Object.assign({}, base, { objective: 'dpo', beta: 0.5, steps: 2, pairs_file: pairsPath }), 'dpo'); }
  catch (e) { console.log('FAIL 執行 DPO：' + e.message); process.exit(1); }
  const steps = lines.filter((x) => x.step !== undefined);
  check('DPO 跑 2 步，每步有有限損失', steps.length === 2 && steps.every((s) => Number.isFinite(s.loss)), steps.map((s) => s.loss));

  // JS 對照：第 1 步（同一參數、同一對）
  const m = T.fromInit(cfg, init);
  const pr0 = pairs[0], Pn = pr0.prompt.length;
  const pcJs = await seqLogPJs(m, pr0.prompt.concat(pr0.chosen), Pn);
  const prJs = await seqLogPJs(m, pr0.prompt.concat(pr0.rejected), Pn);
  const rcJs = pcJs;  // 參考模型＝同一份初始權重（第 1 步尚未更新）
  const rrJs = prJs;
  const dJs = P.dpoLoss([{ pc: pcJs, pr: prJs, rc: rcJs, rr: rrJs }], 0.5);
  const s1 = steps[0];
  check('DPO 第 1 步：策略 log 機率 pc 與 JS 相同（容許 1e-5）', Math.abs(s1.pc - pcJs) < 1e-5, { py: s1.pc, js: pcJs });
  check('DPO 第 1 步：策略 log 機率 pr 與 JS 相同（容許 1e-5）', Math.abs(s1.pr - prJs) < 1e-5, { py: s1.pr, js: prJs });
  check('DPO 第 1 步：損失與 JS 相同（容許 1e-5）', Math.abs(s1.loss - dJs.loss) < 1e-5, { py: s1.loss, js: dJs.loss });
  check('DPO 第 2 步用更新後的參數：損失與第 1 步不同', Math.abs(steps[1].loss - steps[0].loss) > 1e-9, steps.map((s) => s.loss));

  let g;
  try { g = runPy(Object.assign({}, base, { objective: 'grpo', group: 4, max_new: 4, steps: 2, prompts_file: promptsPath }), 'grpo'); }
  catch (e) { console.log('FAIL 執行 GRPO：' + e.message); process.exit(1); }
  const gs = g.filter((x) => x.step !== undefined);
  check('GRPO 跑 2 步：每步有取樣獎勵（G=4）與優勢（長度 4）', gs.length === 2 && gs.every((s) => s.rewards.length === 4 && s.adv.length === 4), gs);
  check('GRPO：損失有限', gs.every((s) => Number.isFinite(s.loss)), gs.map((s) => s.loss));
  // 獎勵全 0 時優勢全 0（退化情況照實記錄，不宣稱學到東西）
  const degenerate = gs.every((s) => s.rewards.every((x) => x === 0));
  console.log('     GRPO 獎勵：' + JSON.stringify(gs.map((s) => s.rewards)) + (degenerate ? '（全 0：隨機小模型沒有答對，這次只驗證流程）' : ''));

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  process.exit(bad ? 1 : 0);
})().catch((e) => { console.log('FAIL ' + (e.stack || e)); process.exit(1); });
