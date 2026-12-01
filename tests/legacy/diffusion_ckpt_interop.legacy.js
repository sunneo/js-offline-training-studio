'use strict';
// 擴散檢查點互通測試：python（diffusion_ckpt.py）寫的檢查點，core/checkpoint_core.js 必須能校驗、解碼，
// 且把解出的張量重新用 JS 的 encodeTensors 編碼，位元組要與 python 寫的完全相同（兩個後端才能互讀）。
// 最小模型（d16 L1）、3 步、4 筆資料；執行 python 子行程。
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const ROOT = path.resolve(__dirname, '..', '..');
const CK = require(path.join(ROOT, 'core', 'checkpoint_core.js'));
const DCo = require(path.join(ROOT, 'legacy', 'core', 'diffusion_core.js'));

let pass = 0, fail = 0;
const check = (name, cond, extra) => { if (cond) { pass++; console.log('通過：' + name); } else { fail++; console.log('失敗：' + name, extra === undefined ? '' : JSON.stringify(extra).slice(0, 300)); } };

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'dck_interop_'));
const CFG = { H: 16, W: 16, C: 3, patch: 2, d: 16, F: 32, heads: 2, L: 1, T: 100, textCond: true, pred: 'x0' };
const init = DCo.ditInit(CFG, 7);

// 4 筆資料（jsonl，每行 {img, cap}）
const data = path.join(tmp, 'data.jsonl');
let seed = 9; const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff - 0.5; };
fs.writeFileSync(data, Array.from({ length: 4 }, (_, i) => JSON.stringify({ img: Array.from({ length: 768 }, () => Math.round(rnd() * 1e4) / 1e4), cap: '互通 ' + i })).join('\n') + '\n');

const ckptDir = path.join(tmp, 'ck');
const job = { cfg: CFG, lr: 0.01, opt: 'adam', items: [], init, dtype: 'float32', T: 100, batch: 1, ckpt_dir: ckptDir,
  src: { H: 16, W: 16, C: 3, patch: 2, T: 100, dataJsonl: data, seeds: null, textCond: true, drop: 0.15, steps: 3, schedule: null, lr: 0.01 } };
const jf = path.join(tmp, 'job.json');
fs.writeFileSync(jf, JSON.stringify(job));
const r = cp.spawnSync('python', [path.join(ROOT, 'legacy', 'python', 'diffusion_cpu.py'), '--job', jf], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8' }), maxBuffer: 1 << 26 });
check('python 子行程成功', r.status === 0, (r.stderr || '').slice(-300));

const finDir = path.join(ckptDir, 'fin_00000003');
const readFile = (f) => fs.readFileSync(path.join(finDir, f));
const ckJson = JSON.parse(fs.readFileSync(path.join(finDir, 'ckpt.json'), 'utf8'));
const files = {};
['params.f32', 'opt_m.f32', 'opt_v.f32'].forEach((f) => { files[f] = readFile(f); });
const bundle = { ckpt: ckJson, files };

const v = CK.validateCkptJson(ckJson);
check('ckpt.json 通過 checkpoint_core 的格式校驗（含 rng.algo=lcg）', v.ok, v.errors);
const sums = CK.verifyChecksums(bundle);
check('三個張量檔的 sha256 與 ckpt.json 相符', sums.ok, sums.bad);
const dec = CK.decodeTensors(files['params.f32']);
check('params.f32 解碼出的張量名與 ckpt.names 一致', JSON.stringify(dec.map((t) => t.name)) === JSON.stringify(ckJson.names));
check('解出的權重全部有限', dec.every((t) => Array.from(t.data).every((x) => Number.isFinite(x))));
const re = Buffer.from(CK.encodeTensors(dec.map((t) => ({ name: t.name, data: t.data, shape: t.shape }))));
// 表頭 JSON 的空白不同（python 的 json.dumps 會在逗號、冒號後加空白，JS 不加），所以只比表頭之後的張量資料區段
const payload = (b) => b.subarray(4 + b.readUInt32LE(0));
check('JS 重新編碼的張量資料區段與 python 寫的位元組完全相同（表頭空白不同不影響）', Buffer.compare(payload(re), payload(files['params.f32'])) === 0, { jsLen: re.length, pyLen: files['params.f32'].length });
check('游標與亂數快照可讀（rng.algo=lcg、rs 為整數、cursor.k=3）', ckJson.rng.algo === 'lcg' && Number.isInteger(ckJson.rng.rs) && ckJson.cursor.k === 3, { rng: ckJson.rng, k: ckJson.cursor.k });
check('compat 欄位含超參數與預測目標（cfg.pred=x0）', ckJson.compat['cfg.pred'] === 'x0' && ckJson.produced_by.backend === 'cpu-py');

// 竄改一個位元組：JS 的校驗必須抓到
const tampered = Buffer.from(files['opt_m.f32']); tampered[tampered.length - 1] ^= 0x01;
const bad = CK.verifyChecksums({ ckpt: ckJson, files: Object.assign({}, files, { 'opt_m.f32': tampered }) });
check('竄改 opt_m.f32 一個位元組後，校驗抓到該檔', !bad.ok && bad.bad.some((x) => /opt_m\.f32/.test(x)), bad);

fs.rmSync(tmp, { recursive: true, force: true });
console.log('\n' + (fail === 0 ? '全部通過' : '有失敗') + '（' + pass + ' 項通過，' + fail + ' 項失敗）');
if (fail) process.exit(1);
