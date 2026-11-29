'use strict';
// P2 S2：中文長文件（每篇數千字）的 BPE 與打包，逐 id 對 HF tokenizers（fixtures/p2_zh_expected.json，由 make_p2_zh_fixture.py 產生）。
// 涵蓋：超長文件跨窗口、篇末 EOS 插入、尾端不足一窗丟棄、分段大小不影響結果。
// 用法：node tests/host/p2_zh_pack_test.js
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const BPE = require('../../core/bpe_bytelevel.js');
const LD = require('../../core/llm_full_data.js');
const P = require('../../core/p2_pretrain_data.js');

const FIX = path.join(__dirname, '../../fixtures');
const tokJson = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_m1_tokenizer.json'), 'utf8'));
const tok = BPE.load(tokJson);
const EOS = Object.keys(tokJson.model.vocab).length;   // 320
const exp = JSON.parse(fs.readFileSync(path.join(FIX, 'p2_zh_expected.json'), 'utf8'));
const shardBytes = new Uint8Array(fs.readFileSync(path.join(FIX, 'p2_zh_long.jsonl')));
const docs = fs.readFileSync(path.join(FIX, 'p2_zh_long.jsonl'), 'utf8').split('\n').filter((x) => x.trim()).map((x) => JSON.parse(x).text);

function memShard(name, u8) { return { name, size: u8.length, read: async (off, len) => u8.subarray(off, off + len) }; }
function readerOpts(extra) {
  return Object.assign({ shards: [memShard('zh', shardBytes)], T: exp.T, eos: EOS, encodeDoc: (t) => BPE.encode(tok, t), textOf: (o) => LD.flattenRow(o), seed: 3, epochs: 1, chunkSize: 4096 }, extra || {});
}
async function allWindows(reader) {
  const out = [];
  for (;;) { const b = await reader.nextBatch(1); if (!b) break; out.push(b.rows[0]); }
  return out;
}

let pass = 0, fail = 0;
async function check(name, fn) {
  try { await fn(); pass++; console.log('ok   ' + name); }
  catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + ((e && e.message) || e).slice(0, 400)); }
}

(async () => {
  await check('每篇的 BPE 詞元 id 與 HF tokenizers 逐 id 一致（' + docs.length + ' 篇，共 ' + exp.doc_ids.reduce((a, x) => a + x.length, 0) + ' 個詞元）', () => {
    assert.strictEqual(docs.length, exp.doc_ids.length);
    docs.forEach((d, i) => {
      const got = BPE.encode(tok, d);
      assert.strictEqual(got.length, exp.doc_ids[i].length, '第 ' + i + ' 篇長度 ' + got.length + ' vs HF ' + exp.doc_ids[i].length);
      for (let k = 0; k < got.length; k++) {
        if (got[k] !== exp.doc_ids[i][k]) assert.fail('第 ' + i + ' 篇第 ' + k + ' 個詞元 ' + got[k] + ' vs HF ' + exp.doc_ids[i][k]);
      }
    });
  });

  await check('超長文件會跨窗口（單篇詞元數 > T+1）；EOS 插在每篇之後（窗口內的 EOS 數＝串流中落在保留區的 EOS 數）', () => {
    assert.ok(exp.doc_ids.some((x) => x.length > exp.T + 1), '沒有超過一窗的文件');
    // 串流重建：每篇 ids 後接 EOS；保留區＝窗口覆蓋的長度
    const stream = [];
    exp.doc_ids.forEach((x) => { x.forEach((v) => stream.push(v)); stream.push(EOS); });
    const kept = exp.windows.length * (exp.T + 1);
    const expEos = stream.slice(0, kept).filter((v) => v === EOS).length;
    assert.strictEqual(exp.windows.flat().filter((v) => v === EOS).length, expEos);
    assert.ok(expEos >= 1 && expEos < docs.length, 'EOS 數 ' + expEos + '：應該有幾篇的 EOS 落在保留區，而尾端的篇末 EOS 被丟掉');
  });

  await check('打包窗口（T=' + exp.T + '）與 HF 參考逐位一致（' + exp.windows.length + ' 窗，尾端 ' + (exp.stream_len - exp.windows.length * (exp.T + 1)) + ' 個詞元丟棄）', async () => {
    const got = await allWindows(P.createPretrainReader(readerOpts()));
    assert.strictEqual(got.length, exp.windows.length, '窗口數 ' + got.length + ' vs ' + exp.windows.length);
    assert.deepStrictEqual(got, exp.windows);
  });

  await check('分段大小 64、4096、1<<20 的窗口相同（切行與分段無關）', async () => {
    const a = await allWindows(P.createPretrainReader(readerOpts({ chunkSize: 64 })));
    const b = await allWindows(P.createPretrainReader(readerOpts({ chunkSize: 1 << 20 })));
    assert.deepStrictEqual(a, exp.windows);
    assert.deepStrictEqual(b, exp.windows);
  });

  console.log('\n' + pass + ' 通過，' + fail + ' 失敗');
  process.exitCode = fail ? 1 : 0;
})();
