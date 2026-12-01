'use strict';
// 顯示卡端（training/dit_device.js）檢查點的存、讀、續訓測試，以及跨後端（python 與 JS）互讀。
// 裝置用 tests/support/gpu_fakes.js 的假裝置（WGSL 由 CPU 參考執行，與 diffusion_cond_parity_test 相同）。
// 測項：
//   A 續訓等價：裝置端 2 步＋存檔＋讀回＋第 3 步 ＝ 不中斷 3 步（參數逐位相同、第 3 步損失相同）
//   B 拒絕：學習率不符時讀回拒絕並說明
//   C 跨後端：python（diffusion_ckpt.py）寫的檢查點 JS 能校驗與讀出；JS 寫的檢查點 python 能讀出，設定指紋逐位相同
const fs = require('fs'), os = require('os'), path = require('path'), cp = require('child_process');
const ROOT = path.resolve(__dirname, '..', '..');
const DCo = require(path.join(ROOT, 'legacy', 'core', 'diffusion_core.js'));
const CK = require(path.join(ROOT, 'core', 'checkpoint_core.js'));
const DDv = require(path.join(ROOT, 'legacy', 'training', 'dit_device.js'));
const NN = require('js-gpgpu/ops/nn_ops.js');
const FPS = require(path.join(ROOT, 'training', 'full_param_step_device.js'));
const { fakeNavigator } = require(path.join(ROOT, 'tests', 'support', 'gpu_fakes.js'));

let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) { ok++; console.log('通過：' + n); } else { bad.push(n); console.log('失敗：' + n, x === undefined ? '' : JSON.stringify(x).slice(0, 300)); } };

const CFG = { H: 8, W: 8, C: 3, patch: 2, d: 16, F: 32, heads: 2, L: 2, T: 100, textCond: true, pred: 'x0' };
const N_IMG = 4;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-ddck-'));

// 4 張 8×8×3 圖與描述，寫成 jsonl（python 的資料來源；JS 的 trainItemGen 用同樣的數值）
const imgs = [];
for (let i = 0; i < N_IMG; i++) { const a = []; for (let j = 0; j < 8 * 8 * 3; j++) a.push(Math.round(((j * 37 + i * 101) % 100) / 100 * 1e4 - 5000) / 1e4 / 10); imgs.push(a); }
const caps = ['紅色', '藍色', '', '綠色'];
const dataPath = path.join(tmp, 'data.jsonl');
fs.writeFileSync(dataPath, imgs.map((im, i) => JSON.stringify({ img: im, cap: caps[i] })).join('\n') + '\n');
const dataBytes = fs.readFileSync(dataPath);
const prefixSha = CK.sha256(dataBytes);

const init = DCo.ditInit(CFG, 7);
const JOB = { cfg: CFG, lr: 0.01, opt: 'adam', items: [], init: init, dtype: 'float32', T: 100, batch: 1,
  src: { H: 8, W: 8, C: 3, patch: 2, T: 100, dataJsonl: dataPath, seeds: null, textCond: true, drop: 0.15, steps: 3, schedule: null, lr: 0.01 } };
const genOpts = { H: 8, W: 8, C: 3, patch: 2, T: 100, imgs: imgs, caps: caps, seeds: null, textCond: true, drop: 0.15, steps: 3, schedule: null, lr: 0.01 };

const nav = fakeNavigator({}).nav;
(async () => {
  const g = await NN.getDevice(nav);
  check('假裝置可用', !!(g && g.dev), g && g.reason);
  if (!(g && g.dev)) { finish(); return; }

  // 單步（與 diffusion_cond_parity_test 同樣的呼叫方式）
  const stepOnce = async (P, it, optState, k) => DDv.ditStepDevice({ nn: NN, device: g.dev, cfg: CFG, P, xt: it.xt, eps: it.eps, t: it.t, lr: 0.01, extend: FPS.extend, tok: it.tok || [], opt: 'adam', optState, k });

  // A：不中斷 3 步
  const genA = DCo.trainItemGen(genOpts);
  const PA = DDv.hostParams(init, CFG), optA = { m: {}, v: {} };
  let lossA3 = null;
  for (let k = 1; k <= 3; k++) { const r = await stepOnce(PA, genA.next(), optA, k); if (k === 3) lossA3 = r.loss; }

  // A：2 步 → 存檔 → 讀回 → 第 3 步
  const genB = DCo.trainItemGen(genOpts);
  const PB = DDv.hostParams(init, CFG), optB = { m: {}, v: {} };
  for (let k = 1; k <= 2; k++) await stepOnce(PB, genB.next(), optB, k);
  const cursor = Object.assign(genB.state(), { lines: N_IMG, prefix_bytes: dataBytes.length, prefix_sha: prefixSha });
  const bundle = DDv.packCkpt({ P: PB, optState: optB, optKind: 'adam', lr: 0.01, cfg: CFG, job: JOB, step: 2, cursor: cursor, lossTail: [] });
  const ckDir = path.join(tmp, 'device-ck');
  fs.mkdirSync(ckDir, { recursive: true });
  Object.keys(bundle.files).forEach((fn) => fs.writeFileSync(path.join(ckDir, fn), Buffer.from(bundle.files[fn])));
  fs.writeFileSync(path.join(ckDir, 'ckpt.json'), JSON.stringify(bundle.ckpt, null, 1));
  const back = DDv.loadCkpt({ ckpt: JSON.parse(fs.readFileSync(path.join(ckDir, 'ckpt.json'), 'utf8')), files: Object.fromEntries(Object.keys(bundle.files).map((fn) => [fn, fs.readFileSync(path.join(ckDir, fn))])) }, { cfg: CFG, job: JOB });
  check('讀回檢查點：步數與游標正確（step=2，k=2）', back.step === 2 && back.cursor.k === 2, { step: back.step, k: back.cursor && back.cursor.k });
  const genC = DCo.trainItemGen(genOpts); genC.restore(back.cursor);
  const r3 = await stepOnce(back.P, genC.next(), back.optState, 3);
  let maxDiff = 0;
  const getP = (P, nm) => { const m = /^b(\d+)\.(.+)$/.exec(nm); return m ? P['b' + m[1]][m[2]] : P[nm]; };
  for (const nm of DDv.paramNames(CFG)) { const x = getP(PA, nm), y = getP(back.P, nm); for (let i = 0; i < x.length; i++) maxDiff = Math.max(maxDiff, Math.abs(x[i] - y[i])); }
  check('A 續訓等價：2 步＋存檔＋讀回＋第 3 步的參數，與不中斷 3 步逐位相同', maxDiff === 0, { maxDiff });
  check('A 續訓等價：第 3 步損失相同', r3.loss === lossA3, { resumed: r3.loss, straight: lossA3 });
  // R：顯示卡常駐狀態（參數、m、v 跨步保留在裝置上）。
  //   R1：常駐 3 步、回讀後，與上面舊路徑的 3 步（主機狀態）逐位相同（參數、m、v、第 3 步損失）
  //   R2：常駐 2 步 → 回讀 → 存檔 → 讀回 → 常駐重建 → 第 3 步，與不中斷的常駐 3 步逐位相同
  const stepRes = async (st, P, it, k) => DDv.ditStepDevice({ nn: NN, device: g.dev, cfg: CFG, P, xt: it.xt, eps: it.eps, t: it.t, lr: 0.01, extend: FPS.extend, tok: it.tok || [], opt: 'adam', state: st, k });
  const sameArr = (x, y) => x.length === y.length && x.every((v, i) => v === y[i]);
  const sameState = (P1, o1, P2, o2) => DDv.paramNames(CFG).every((nm) => sameArr(getP(P1, nm), getP(P2, nm)) && sameArr(o1.m[nm], o2.m[nm]) && sameArr(o1.v[nm], o2.v[nm]));
  {
    const genR = DCo.trainItemGen(genOpts);
    const PR0 = DDv.hostParams(init, CFG);
    const stR = DDv.residentCreate(g.dev, NN, CFG, PR0, { m: {}, v: {} });
    let lossR3 = null;
    for (let k = 1; k <= 3; k++) { const r = await stepRes(stR, PR0, genR.next(), k); if (k === 3) lossR3 = r.loss; }
    const hostR = { P: DDv.hostParams(init, CFG), optState: { m: {}, v: {} } };
    await DDv.residentToHost(stR, hostR.P, hostR.optState);
    check('R1 常駐 3 步的參數、m、v 與舊路徑 3 步逐位相同', sameState(hostR.P, hostR.optState, PA, optA), null);
    check('R1 常駐第 3 步損失與舊路徑相同', lossR3 === lossA3, { resident: lossR3, legacy: lossA3 });

    const genS = DCo.trainItemGen(genOpts);
    const P2 = DDv.hostParams(init, CFG), o2 = { m: {}, v: {} };
    const st2 = DDv.residentCreate(g.dev, NN, CFG, P2, o2);
    for (let k = 1; k <= 2; k++) await stepRes(st2, P2, genS.next(), k);
    await DDv.residentToHost(st2, P2, o2);
    const cursorS = Object.assign(genS.state(), { lines: N_IMG, prefix_bytes: dataBytes.length, prefix_sha: prefixSha });
    const bundleS = DDv.packCkpt({ P: P2, optState: o2, optKind: 'adam', lr: 0.01, cfg: CFG, job: JOB, step: 2, cursor: cursorS, lossTail: [] });
    const backS = DDv.loadCkpt({ ckpt: JSON.parse(JSON.stringify(bundleS.ckpt)), files: bundleS.files }, { cfg: CFG, job: JOB });
    const genT = DCo.trainItemGen(genOpts); genT.restore(backS.cursor);
    const stT = DDv.residentCreate(g.dev, NN, CFG, backS.P, backS.optState);
    const r3s = await stepRes(stT, backS.P, genT.next(), 3);
    await DDv.residentToHost(stT, backS.P, backS.optState);
    check('R2 常駐：2 步＋存檔＋讀回＋常駐第 3 步的參數、m、v 與不中斷常駐 3 步逐位相同', sameState(backS.P, backS.optState, hostR.P, hostR.optState), null);
    check('R2 常駐：續訓第 3 步損失與不中斷相同', r3s.loss === lossR3, { resumed: r3s.loss, straight: lossR3 });
  }


  // B：學習率不符，拒絕並說明
  let rejected = null;
  try { DDv.loadCkpt({ ckpt: JSON.parse(fs.readFileSync(path.join(ckDir, 'ckpt.json'), 'utf8')), files: Object.fromEntries(Object.keys(bundle.files).map((fn) => [fn, fs.readFileSync(path.join(ckDir, fn))])) }, { cfg: CFG, job: Object.assign({}, JOB, { lr: 0.02 }) }); } catch (e) { rejected = String(e.message || e); }
  check('B 拒絕：學習率不符時讀回失敗，訊息列出 lr', rejected !== null && /lr/.test(rejected), rejected);

  // D：舊版檢查點（只有 fingerprint_fields、沒有 compat 等新欄位）仍能讀出，參數與新格式逐位相同
  const newJson = JSON.parse(fs.readFileSync(path.join(ckDir, 'ckpt.json'), 'utf8'));
  const legacyJson = { format: newJson.format, version: newJson.version, kind: newJson.kind, step: newJson.step, epoch: newJson.epoch, dtype: newJson.dtype,
    cursor: newJson.cursor, rng: newJson.rng, fingerprint: newJson.fingerprint, fingerprint_fields: newJson.compat, names: newJson.names, sha256: newJson.sha256 };
  const legacyFiles = Object.fromEntries(Object.keys(bundle.files).map((fn) => [fn, fs.readFileSync(path.join(ckDir, fn))]));
  const legacy = DDv.loadCkpt({ ckpt: legacyJson, files: legacyFiles }, { cfg: CFG, job: JOB });
  const fresh = DDv.loadCkpt({ ckpt: newJson, files: legacyFiles }, { cfg: CFG, job: JOB });   // 另外讀一份新格式（back.P 已被第 3 步原地更新，不能拿來比）
  let legacyDiff = 0;
  for (const nm of DDv.paramNames(CFG)) { const x = getP(fresh.P, nm), y = getP(legacy.P, nm); for (let i = 0; i < x.length; i++) legacyDiff = Math.max(legacyDiff, Math.abs(x[i] - y[i])); }
  check('D 舊檔相容：只有 fingerprint_fields 的舊檢查點讀出，參數與新格式逐位相同', legacyDiff === 0 && legacy.step === 2, { legacyDiff, step: legacy.step });

  // C1：python 寫的檢查點，JS 能校驗與讀出，並與 python 寫的參數位元組相同
  const pyDir = path.join(tmp, 'py-run');
  const pyJob = Object.assign({}, JOB, { ckpt_dir: pyDir });
  const pyJobPath = path.join(tmp, 'py-job.json');
  fs.writeFileSync(pyJobPath, JSON.stringify(pyJob));
  const pyRun = cp.spawnSync('python', [path.join(ROOT, 'legacy', 'python', 'diffusion_cpu.py'), '--job', pyJobPath], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8' }), maxBuffer: 1 << 26 });
  check('C 準備：python 跑 3 步並存檔成功', pyRun.status === 0, (pyRun.stderr || '').slice(-300));
  const finDir = path.join(pyDir, 'fin_00000003');
  const pyBundle = { ckpt: JSON.parse(fs.readFileSync(path.join(finDir, 'ckpt.json'), 'utf8')), files: {} };
  ['params.f32', 'opt_m.f32', 'opt_v.f32'].forEach((fn) => { pyBundle.files[fn] = fs.readFileSync(path.join(finDir, fn)); });
  const pyLoaded = DDv.loadCkpt(pyBundle, { cfg: CFG, job: JOB });
  check('C1 JS 讀 python 的檢查點：指紋相同、校驗通過、步數為 3', pyLoaded.step === 3, pyLoaded.step);
  const reP = CK.encodeTensors(DDv.paramNames(CFG).slice().sort().map((nm) => ({ name: nm, data: getP(pyLoaded.P, nm) })));
  const payload = (b) => Buffer.from(b).subarray(4 + Buffer.from(b).readUInt32LE(0));
  check('C1 讀出的參數與 python 寫的張量資料區段位元相同', Buffer.compare(payload(reP), payload(pyBundle.files['params.f32'])) === 0);

  // C2：JS 寫的檢查點，python 能讀出（指紋要與 python 的 fingerprint 相同）
  const jsDir = path.join(tmp, 'js-written');
  fs.mkdirSync(jsDir, { recursive: true });
  const jsBundle = DDv.packCkpt({ P: PA, optState: optA, optKind: 'adam', lr: 0.01, cfg: CFG, job: JOB, step: 3, cursor: Object.assign(genA.state(), { lines: N_IMG, prefix_bytes: dataBytes.length, prefix_sha: prefixSha }), lossTail: [] });
  Object.keys(jsBundle.files).forEach((fn) => fs.writeFileSync(path.join(jsDir, fn), Buffer.from(jsBundle.files[fn])));
  fs.writeFileSync(path.join(jsDir, 'ckpt.json'), JSON.stringify(jsBundle.ckpt, null, 1));
  fs.writeFileSync(path.join(tmp, 'job-for-py.json'), JSON.stringify(JOB));
  const pyRead = cp.spawnSync('python', ['-c', [
    'import sys, json; sys.path.insert(0, sys.argv[1]); import diffusion_ckpt as D',
    'job = json.load(open(sys.argv[2], encoding="utf-8")); cfg = job["cfg"]',
    'fh, ff = D.fingerprint(job, cfg)',
    'ck, pp, pm, pv = D.load_ckpt(sys.argv[3], fh, ff)',
    'print(json.dumps({"step": ck["step"], "n": len(pp), "fingerprint_match": fh == ck["fingerprint"]}))',
  ].join('\n'), path.join(ROOT, 'python'), path.join(tmp, 'job-for-py.json'), jsDir], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8' }) });
  let pyInfo = null; try { pyInfo = JSON.parse((pyRead.stdout || '').trim().split('\n').pop()); } catch (e) { pyInfo = { err: (pyRead.stderr || '').slice(-300) }; }
  check('C2 python 讀 JS 的檢查點：指紋逐位相同、步數 3、參數張量數與 JS 相同', !!pyInfo && pyInfo.fingerprint_match === true && pyInfo.step === 3 && pyInfo.n === DDv.paramNames(CFG).length, pyInfo);

  finish();
})().catch((e) => { console.log('例外：' + (e && e.stack || e)); bad.push('例外'); finish(); });

function finish() {
  try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (e) { /* 清理失敗不影響結果 */ }
  console.log('\n' + (bad.length === 0 ? '全部通過' : '有失敗') + '（' + ok + ' 項通過，' + bad.length + ' 項失敗）');
  process.exit(bad.length ? 1 : 0);
}
