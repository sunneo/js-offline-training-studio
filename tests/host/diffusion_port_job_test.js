'use strict';
// cpu-py 後端（python/diffusion_port_job.py，呼叫 vendored diffusers 0.35.2）：訓練、取樣、檢查點 v2 與 JS 互通、續訓與一次跑完一致、指紋拒絕、舊版辨認。
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const assert = require('assert');
const ROOT = path.resolve(__dirname, '..', '..');
const DP = require(path.join(ROOT, 'core', 'diffusion_port_core.js'));
const CK = require(path.join(ROOT, 'core', 'checkpoint_core.js'));
const PY = require('../support/py_torch.js').find();
if (!PY) { console.log('略過：找不到有 torch 的 Python（設 FA_TEST_PYTHON，或建立 tw_stock_db/ai-temp/diffusers-env）'); process.exit(0); }

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dport_job_'));
const cfg = { H: 8, W: 8, C: 3, patch: 2, d: 16, heads: 2, L: 1, T: 100 };
let sd = 9; const rnd = () => { sd = (sd * 1103515245 + 12345) & 0x7fffffff; return sd / 0x7fffffff - 0.5; };
const data = path.join(tmp, 'data.jsonl');
fs.writeFileSync(data, Array.from({ length: 4 }, (_, i) => JSON.stringify({ img: Array.from({ length: 192 }, () => Math.round(rnd() * 1e4) / 1e4), cap: i % 2 ? '互通 ' + i : '' })).join('\n') + '\n');
const base = { cfg: cfg, lr: 0.003, batch: 3, pred: 'epsilon', drop: 0.2, steps: 6, seed: 7, schedule: null, dtype: 'float32' };
const fields = DP.fingerprintFields(base);
function run(job, name) {
  const jf = path.join(tmp, name + '.json');
  fs.writeFileSync(jf, JSON.stringify(job));
  const r = cp.spawnSync(PY, [path.join(ROOT, 'python', 'diffusion_port_job.py'), '--job', jf], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8' }), maxBuffer: 1 << 28 });
  const ev = (r.stdout || '').split('\n').filter(Boolean).map((l) => { try { return JSON.parse(l); } catch (e) { return null; } }).filter(Boolean);
  return { status: r.status, stderr: r.stderr || '', ev: ev };
}
const mkJob = (extra) => Object.assign({}, base, { src: { dataJsonl: data }, fingerprint: DP.fingerprintHash(fields), fingerprint_fields: fields }, extra);

// 1. 一次跑完 6 步：存 3 步的固定檢查點，最後取樣並送回權重
const ck1 = path.join(tmp, 'ck1');
const r1 = run(mkJob({ ckpt_dir: ck1, ckpt_at: [3], sample: { k: 5, n: 2, seed: 3, guidance: 2, prompts: [[97, 98]] }, emit_weights: true }), 'full');
assert.strictEqual(r1.status, 0, r1.stderr.slice(-500));
const steps1 = r1.ev.filter((e) => e.step !== undefined && !e.event);
assert.strictEqual(steps1.length, 6);
assert.ok(steps1.every((e) => Number.isFinite(e.loss)), '損失有限');
const smp = r1.ev.find((e) => e.event === 'sample'); assert.ok(smp && smp.finite && smp.groups[0].images.length === 2 && smp.groups[0].images[0].length === 192, '取樣');
const wt = r1.ev.find((e) => e.event === 'weights');
assert.ok(wt && wt.ema['transformer_blocks.0.attn1.to_q.weight'] && wt.raw['text_null_emb'], '權重為 diffusers 鍵名');

// 2. JS 讀 python 寫的 v2 檢查點：格式驗證、sha256、鍵名、還原、再訓練一步有限
const dir3 = path.join(ck1, 'fix_00000003');
const ckJson = JSON.parse(fs.readFileSync(path.join(dir3, 'ckpt.json'), 'utf8'));
const files = {}; DP.CKPT_TENSORS.forEach((f) => { files[f] = fs.readFileSync(path.join(dir3, f)); });
assert.ok(CK.validateCkptJson(ckJson).ok, JSON.stringify(CK.validateCkptJson(ckJson)));
assert.ok(CK.verifyChecksums({ ckpt: ckJson, files: files }).ok);
assert.strictEqual(ckJson.version, 2); assert.strictEqual(ckJson.model.state_dict, 'diffusers-keys'); assert.strictEqual(ckJson.produced_by.backend, 'cpu-py');
const dec = CK.decodeTensors(files['params.f32']);
assert.deepStrictEqual(dec.map((t) => t.name), ckJson.names);
const trJs = DP.createTrainer({ cfg: cfg, seed: 7, lr: base.lr, batch: 3, imgs: fs.readFileSync(data, 'utf8').trim().split('\n').map((l) => JSON.parse(l).img), steps: 6 });
DP.restoreInto(trJs, { ckpt: ckJson, files: files }, fields);
assert.strictEqual(trJs.step, 3);
assert.ok(Number.isFinite(DP.trainStep(trJs).loss), 'JS 載入 python 的檢查點後可續訓');
// 反向：JS 寫的檢查點，python 要能續訓（下面第 4 點）。
// 3. 從 3 步續訓 3 步（同一份資料與設定），與一次跑完的第 4 到 6 步損失一致
const r2 = run(Object.assign(mkJob({ ckpt_dir: path.join(tmp, 'ck2'), resume: { dir: dir3, more: 3 } }), { fingerprint: undefined, fingerprint_fields: undefined, fingerprint_canon: DP.canon(fields) }), 'resume');
assert.strictEqual(r2.status, 0, r2.stderr.slice(-500));
const steps2 = r2.ev.filter((e) => e.step !== undefined && !e.event);
assert.deepStrictEqual(steps2.map((e) => e.step), [4, 5, 6]);
for (let i = 0; i < 3; i++) assert.ok(Math.abs(steps2[i].loss - steps1[3 + i].loss) <= 1e-4 * Math.max(1, steps1[3 + i].loss), '續訓第 ' + (4 + i) + ' 步 ' + steps2[i].loss + ' vs ' + steps1[3 + i].loss);
// 4. JS 寫的檢查點交給 python 續訓
const packed = DP.packCkpt(trJs, fields, null);
const jdir = path.join(tmp, 'jsck', 'fix_00000004'); fs.mkdirSync(jdir, { recursive: true });
const ckj = Object.assign({}, packed.ckpt); const bytes = fs.statSync(data).size;
ckj.cursor = { k: 4, lines: 4, prefix_bytes: bytes, prefix_sha: require('crypto').createHash('sha256').update(fs.readFileSync(data)).digest('hex') };
fs.writeFileSync(path.join(jdir, 'ckpt.json'), JSON.stringify(ckj)); DP.CKPT_TENSORS.forEach((f) => fs.writeFileSync(path.join(jdir, f), packed.files[f]));
const r3 = run(mkJob({ resume: { dir: jdir, more: 1 } }), 'jsresume');
assert.strictEqual(r3.status, 0, r3.stderr.slice(-500)); assert.ok(r3.ev.some((e) => e.event === 'resume' && e.step === 4));
// 5. 指紋不符與舊版：拒絕並說明
const fieldsB = DP.fingerprintFields(Object.assign({}, base, { lr: 0.01 }));
const r4 = run(Object.assign(mkJob({ resume: { dir: dir3, more: 1 } }), { fingerprint: DP.fingerprintHash(fieldsB), fingerprint_fields: fieldsB }), 'mismatch');
assert.notStrictEqual(r4.status, 0); assert.ok(/設定雜湊不符.*lr/.test(r4.stderr), r4.stderr.slice(-300));
const v1dir = path.join(tmp, 'v1', 'fin_00000001'); fs.mkdirSync(v1dir, { recursive: true });
fs.writeFileSync(path.join(v1dir, 'ckpt.json'), JSON.stringify({ format: 'fa-ckpt', version: 1, kind: 'diffusion', step: 1, cursor: {}, rng: {}, optimizer: {}, compat: {}, produced_by: {} }));
const r5 = run(mkJob({ resume: { dir: v1dir, more: 1 } }), 'v1');
assert.notStrictEqual(r5.status, 0); assert.ok(/不能續訓到 diffusers 移植版/.test(r5.stderr), r5.stderr.slice(-300));
fs.rmSync(tmp, { recursive: true, force: true });
console.log('cpu-py（vendored diffusers 0.35.2）：訓練、取樣、檢查點 v2 與 JS 互通（雙向）、續訓一致、指紋拒絕、舊版辨認 通過（python：' + path.basename(path.dirname(path.dirname(PY))) + '）');
