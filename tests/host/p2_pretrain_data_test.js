'use strict';
// node renderer/src/studio/p2_pretrain_data_test.js
// P2 預訓練資料入口：串流分片 → 文件 → 詞元（HF tokenizers 的 id，來自 p2_m1_expected.json）→ 打包（窗口長 T+1、文件間 EOS）→ 批次 → 讀取位置可續訓。
// 只用小分片（p2_m1_shard.jsonl，19 列），不用大型資料集；datasets 套件本機未安裝，因此 S1 只對到 HF tokenizers 的 id，不是 datasets 本身。
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const BPE = require('../../core/bpe_bytelevel.js');
const LD = require('../../core/llm_full_data.js');
const P = require('../../core/p2_pretrain_data.js');

const FIX = path.join(__dirname, '../../fixtures');
const shardBytes = new Uint8Array(fs.readFileSync(path.join(FIX, 'p2_m1_shard.jsonl')));
const tokJson = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_m1_tokenizer.json'), 'utf8'));
const expected = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_m1_expected.json'), 'utf8')).rows;
const tok = BPE.load(tokJson);
const EOS = Object.keys(tokJson.model.vocab).length;  // 320：超出 HF 詞表的最小 id，當文件分隔

// 把一段位元組依換行切成 n 個分片（每片都以換行結尾，行不被切斷）
function splitShards(bytes, n) {
  const lines = Buffer.from(bytes).toString('utf8').split('\n').filter((x) => x.length);
  const groups = Array.from({ length: n }, () => []);
  lines.forEach((ln, i) => groups[i % n].push(ln));
  return groups.map((g) => Buffer.from(g.join('\n') + '\n', 'utf8'));
}
function memShard(name, buf, maxRead) {
  const u8 = new Uint8Array(buf);
  const s = { name, size: u8.length, maxSeen: 0, read: async (off, len) => { if (len > s.maxSeen) s.maxSeen = len; return u8.subarray(off, off + len); } };
  return s;
}
const textOf = (obj) => LD.flattenRow(obj);
const encodeDoc = (text) => BPE.encode(tok, text);
function readerOpts(shards, extra) {
  return Object.assign({ shards, T: 7, eos: EOS, encodeDoc, textOf, seed: 3, epochs: 1, chunkSize: 4096 }, extra || {});
}
async function allBatches(reader, B) {
  const out = [];
  for (;;) { const r = await reader.nextBatch(B); if (!r) break; out.push(r.rows); }
  return out;
}

let pass = 0, fail = 0;
async function check(name, fn) {
  try { await fn(); pass++; console.log('ok   ' + name); }
  catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + ((e && e.message) || e)); }
}

(async () => {
  // HF 真值的參考流：每列 HF 的詞元後面接 EOS，整條接起來
  const refStream = [];
  expected.forEach((row) => { row.ids.forEach((x) => refStream.push(x)); refStream.push(EOS); });

  await check('S1（HF tokenizers 的 id）：單分片、單 epoch，窗口接起來＝HF 真值流的前 k×(T+1) 個詞元，逐位一致', async () => {
    const T = 7, W = T + 1, B = 3;
    const r = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T }));
    const batches = await allBatches(r, B);
    const flat = [].concat(...batches.map((rows) => [].concat(...rows)));
    const full = Math.floor(refStream.length / W) * W;
    assert.ok(full > 0);
    // 最後一個不足 B 窗的批次會丟掉，所以 flat 可能比 full 短；但必須是前綴
    assert.ok(flat.length <= full && flat.length > full - B * W, '長度不對：' + flat.length + ' vs ' + full);
    assert.deepStrictEqual(flat, refStream.slice(0, flat.length), '窗口序列與 HF 真值流不同');
    // 文件邊界：每個 EOS 之後的詞元，正好是下一列 HF 詞元的第一個（隨機切點不影響）
    batches.forEach((rows) => rows.forEach((w) => assert.strictEqual(w.length, W)));
  });

  await check('打包真值（datasets.Dataset.map(group_texts)，HF 詞元）：窗口 62 個與參考逐位一致', async () => {
    const ref = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_pack_expected_datasets.json'), 'utf8'));
    assert.strictEqual(ref.T, 12); assert.strictEqual(ref.eos, EOS);
    const r = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 12 }));
    const got = [];
    for (;;) { const b = await r.nextBatch(1); if (!b) break; got.push(b.rows[0]); }
    assert.strictEqual(got.length, ref.windows.length);
    assert.deepStrictEqual(got, ref.windows);
  });

  await check('datasets（真的套件，5.2.0）：等價重現（p2_pack_expected.json）與 datasets 的整批輸出逐位相同', () => {
    const eq = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_pack_expected.json'), 'utf8')).windows;
    const ds = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_pack_expected_datasets.json'), 'utf8')).windows;
    assert.deepStrictEqual(eq, ds);
  });

  await check('datasets 逐批打包（batch_size=4）會少窗口（每批丟自己的尾端）：讀取器不照做，採整條串流（記錄行為差異）', async () => {
    const ds4 = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_pack_expected_datasets_bs4.json'), 'utf8'));
    const ds = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_pack_expected_datasets.json'), 'utf8'));
    assert.strictEqual(ds4.windows.length, 60);
    assert.ok(ds4.windows.length < ds.windows.length, 'datasets 逐批應該少窗口');
    const r = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 12 }));
    let n = 0;
    for (;;) { const b = await r.nextBatch(1); if (!b) break; n++; }
    assert.strictEqual(n, ds.windows.length, '讀取器應與整條串流（62）相同，不應照 datasets 逐批丟尾端');
  });

  await check('分段大小 7、64、65536 產生的窗口完全相同（切行與分段無關）', async () => {
    const res = [];
    for (const cs of [7, 64, 65536]) {
      const r = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { chunkSize: cs }));
      res.push(await allBatches(r, 4));
    }
    assert.deepStrictEqual(res[0], res[1]);
    assert.deepStrictEqual(res[1], res[2]);
    assert.ok(res[0].length > 0);
  });

  await check('多分片：分片順序由 seed 與 epoch 決定（可重現）；不同 seed 的排列不同', () => {
    assert.deepStrictEqual(P.epochOrder(5, 7, 0), P.epochOrder(5, 7, 0));
    assert.notDeepStrictEqual(P.epochOrder(5, 7, 0), P.epochOrder(5, 7, 1));
    assert.notDeepStrictEqual(P.epochOrder(5, 7, 0), P.epochOrder(5, 8, 0));
    assert.deepStrictEqual(P.epochOrder(5, 7, 0).slice().sort(), [0, 1, 2, 3, 4]);
  });

  await check('多分片：兩次建立的讀取器輸出逐位相同；內容是所有文件的重排（詞元總數＝單分片的總數）', async () => {
    const parts = splitShards(shardBytes, 3).map((b, i) => memShard('p' + i, b));
    const a = await allBatches(P.createPretrainReader(readerOpts(parts, { epochs: 1 })), 2);
    const b = await allBatches(P.createPretrainReader(readerOpts(parts, { epochs: 1 })), 2);
    assert.deepStrictEqual(a, b);
    const single = await allBatches(P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { epochs: 1 })), 1);
    const sumA = a.length * 2, sumS = single.length;
    assert.ok(Math.abs(sumA - sumS) <= 2, '視窗數差太多：' + sumA + ' vs ' + sumS);
  });

  await check('續訓（S3）：在任一批次之後存 state（經 JSON），新讀取器接續，串起來與不停的版本逐位相同（含 epoch 切換與文件中間）', async () => {
    const parts = splitShards(shardBytes, 3).map((b, i) => memShard('p' + i, b));
    const opts = readerOpts(parts, { epochs: 2, T: 5 });
    const base = await allBatches(P.createPretrainReader(opts), 3);
    assert.ok(base.length >= 6, '批次太少（' + base.length + '），測不到續訓');
    for (let cut = 1; cut < base.length; cut++) {
      const r1 = P.createPretrainReader(opts);
      const first = [];
      let stt = null;
      for (let i = 0; i < cut; i++) { const x = await r1.nextBatch(3); first.push(x.rows); stt = JSON.parse(JSON.stringify(x.state)); }
      const r2 = P.createPretrainReader(Object.assign({}, opts, { state: stt }));
      const rest = await allBatches(r2, 3);
      assert.deepStrictEqual(first.concat(rest), base, '在第 ' + cut + ' 批之後續訓，與不停的版本不同');
    }
  });

  await check('續訓：在分片的最後一行之後存 state，續訓不重複、不遺漏', async () => {
    const parts = [memShard('x', shardBytes)];
    const opts = readerOpts(parts, { epochs: 1, T: 4 });
    const base = await allBatches(P.createPretrainReader(opts), 2);
    const r1 = P.createPretrainReader(opts);
    const cut = Math.max(1, base.length - 1);
    const first = []; let stt = null;
    for (let i = 0; i < cut; i++) { const x = await r1.nextBatch(2); first.push(x.rows); stt = JSON.parse(JSON.stringify(x.state)); }
    const rest = await allBatches(P.createPretrainReader(Object.assign({}, opts, { state: stt })), 2);
    assert.deepStrictEqual(first.concat(rest), base);
  });

  await check('讀取位置與分片、T、seed、eos 不符時拒絕（不能拿別的資料接續）', async () => {
    const r1 = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 7 }));
    const x = await r1.nextBatch(2);
    const stt = JSON.parse(JSON.stringify(x.state));
    assert.throws(() => P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 8, state: stt })), /不符/);
    assert.throws(() => P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 7, seed: 4, state: stt })), /不符/);
    const cut = shardBytes.slice(0, shardBytes.length - 3);
    assert.throws(() => P.createPretrainReader(readerOpts([memShard('a', cut)], { T: 7, state: stt })), /不符/);
  });

  await check('峰值讀取量有上限（S2 的代理量：單次讀取不超過 chunkSize；真 RSS 未量）', async () => {
    const s = memShard('a', shardBytes);
    const r = P.createPretrainReader(readerOpts([s], { chunkSize: 16 }));
    await allBatches(r, 4);
    assert.ok(s.maxSeen <= 16, '單次讀取 ' + s.maxSeen + ' 位元組，超過 16');
  });

  await check('無效 JSON 與沒有文字的行被略過並計數，不中斷', async () => {
    const txt = Buffer.from('{"text":"甲乙"}\nnot json\n{"foo":1}\n{"text":"丙"}\n', 'utf8');
    const r = P.createPretrainReader(readerOpts([memShard('b', txt)], { T: 2, epochs: 1 }));
    const batches = await allBatches(r, 1);
    const st = r.state();
    assert.strictEqual(st.skipped, 2);
    assert.ok(batches.length >= 1);
  });

  await check('空分片或沒有可用文字：明確報錯，不無限迴圈', async () => {
    const r = P.createPretrainReader(readerOpts([memShard('e', Buffer.from('{"foo":1}\n', 'utf8'))], { epochs: 2 }));
    let msg = '';
    try { await allBatches(r, 1); } catch (e) { msg = e.message; }
    assert.ok(/沒有產出任何窗口/.test(msg), '未拋出明確錯誤：' + msg);
  });

  await check('批次：不足一整批的尾端被丟棄（回 null），不補齊；窗口長度都是 T+1', async () => {
    const r = P.createPretrainReader(readerOpts([memShard('a', shardBytes)], { T: 7 }));
    let last = null;
    for (;;) { const x = await r.nextBatch(5); if (!x) break; last = x; assert.strictEqual(x.rows.length, 5); x.rows.forEach((w) => assert.strictEqual(w.length, 8)); }
    assert.strictEqual(await r.nextBatch(5), null);
    assert.ok(last);
  });

  await check('splitXY：輸入是窗口的前 T 個，目標是右移一格（無遮罩，每個位置都計損失）', () => {
    const { x, y } = P.splitXY([[1, 2, 3, 4], [5, 6, 7, 8]], 3);
    assert.deepStrictEqual(x, [[1, 2, 3], [5, 6, 7]]);
    assert.deepStrictEqual(y, [[2, 3, 4], [6, 7, 8]]);
  });

  await check('單行超過上限：明確報錯（不靜默吃記憶體）', async () => {
    const long = Buffer.from('{"text":"' + 'x'.repeat(200) + '"}\n', 'utf8');
    const r = P.createPretrainReader(readerOpts([memShard('long', long)], { maxLineBytes: 50 }));
    let msg = '';
    try { await allBatches(r, 1); } catch (e) { msg = e.message; }
    assert.ok(/單行超過/.test(msg), '未拋出單行上限錯誤：' + msg);
  });

  await check('route 收的窗口檢查：長度、整數、範圍都要對（llm_full_data.validateRows）', () => {
    const LDm = require('../../core/llm_full_data.js');
    assert.deepStrictEqual(LDm.validateRows([[1, 2, 3]], 2, 10), [[1, 2, 3]]);
    assert.throws(() => LDm.validateRows([[1, 2]], 2, 10), /長度/);
    assert.throws(() => LDm.validateRows([[1, 2, 10]], 2, 10), /不合法/);
    assert.throws(() => LDm.validateRows([[1, 2.5, 3]], 2, 10), /不合法/);
    assert.throws(() => LDm.validateRows([], 2, 10), /非空/);
  });

  console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
  process.exitCode = fail ? 1 : 0;
})();
