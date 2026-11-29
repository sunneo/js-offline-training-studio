(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaP2PretrainData = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// P2 預訓練資料入口（無遮罩、打包）。純邏輯，不碰檔案系統；分片來源由呼叫端給。
//
// 分片來源 shard = { name, size, read(off, len) → Uint8Array（可以是 Promise）}，與 jsonl_stream_core 的來源相同。
// 讀取順序：第 e 個 epoch 用 seed 與 e 決定的 Fisher–Yates 排列決定分片順序；分片內逐行讀（切行規則同 jsonl_stream_core.streamLines）。
// 文件：每行的 JSON 經 textOf(obj) 取文字（沒有文字的行略過並計數），encodeDoc(text) 得到詞元，後面加一個 eos。
// 打包：所有文件接成一條詞元流，切成長度 T+1 的不重疊窗口；不足一窗的尾端留在進位區，不補齊。無遮罩：每個位置都計損失。
// 批次：每批 B 個窗口；最後一批不足 B 個就丟棄（回 null），不補齊。
//
// 讀取位置（state，可 JSON 序列化，存進檢查點）：
//   { epoch, k（本 epoch 排列中的第幾個分片）, lineOffset（目前分片內最後消費的那一行的起點位元組，未開始為 -1）,
//     carry（尚未成窗的詞元）, windows（已產出窗口數）, epochWindows（本 epoch 已產出窗口數）, skipped（略過的行數），
//     sig（分片名稱與大小、T、seed、eos 的指紋，續訓時必須相同） }
// 續訓：以 state 建立 reader，會從 lineOffset 那一行重讀並跳過它（那行的內容已在 carry 裡），所以不重複、不遺漏。

const DEFAULT_CHUNK = 65536;
const MAX_LINE_BYTES = 16 * 1024 * 1024;   // 單行上限：行要整行進記憶體，超過就明確報錯，不靜默吃光記憶體

function rngOf(seed) {
  let a = seed >>> 0;
  return function () { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// 第 epoch 個 epoch 的分片排列（只依 seed、epoch、分片數決定，可重現）
function epochOrder(n, seed, epoch) {
  const r = rngOf((seed >>> 0) ^ Math.imul(epoch + 1, 0x9E3779B1));
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
  return a;
}

// 串流切行（與 jsonl_stream_core.streamLines 同一套切行規則，但允許從分片中的任一行起點 base 開始）。
// 直接以 chunkSize 分段讀取，每次讀取長度不超過 chunkSize；回傳的 offset 是分片內的絕對位置。
async function* linesFrom(shard, base, chunkSize, maxLineBytes) {
  const dec = new TextDecoder('utf-8', { fatal: true });
  const lineCap = maxLineBytes || MAX_LINE_BYTES;
  const size = shard.size;
  let cur = [];
  let lineOff = base;
  let pos = base;
  while (pos < size) {
    const len = Math.min(chunkSize, size - pos);
    const buf = await shard.read(pos, len);
    if (!buf || buf.length !== len) throw new Error('預訓練資料：分段讀取長度不符（分片 ' + shard.name + '，位置 ' + pos + '，要 ' + len + '，得 ' + (buf ? buf.length : 'null') + '）');
    let seg = 0;
    for (let i = 0; i < buf.length; i++) {
      if (buf[i] === 0x0a) {
        if (cur.length + (i - seg) > lineCap) throw new Error('預訓練資料：單行超過 ' + lineCap + ' 位元組（分片 ' + shard.name + '，行起點 ' + lineOff + '）；請把超長的行拆開');
        for (let j = seg; j < i; j++) cur.push(buf[j]);
        yield { line: dec.decode(Uint8Array.from(cur)).replace(/\r$/, ''), offset: lineOff };
        cur = [];
        seg = i + 1;
        lineOff = pos + i + 1;
      }
    }
    for (let j = seg; j < buf.length; j++) cur.push(buf[j]);
    if (cur.length > lineCap) throw new Error('預訓練資料：單行超過 ' + lineCap + ' 位元組（分片 ' + shard.name + '，行起點 ' + lineOff + '）；請把超長的行拆開');
    pos += len;
  }
  if (cur.length) yield { line: dec.decode(Uint8Array.from(cur)).replace(/\r$/, ''), offset: lineOff };
}

function createPretrainReader(o) {
  if (!o || !Array.isArray(o.shards) || !o.shards.length) throw new Error('預訓練資料：至少要一個分片');
  const T = Number(o.T);
  if (!(T >= 1 && Math.floor(T) === T)) throw new Error('預訓練資料：T 必須是正整數');
  const W = T + 1;
  const eos = Number(o.eos);
  if (!Number.isInteger(eos) || eos < 0) throw new Error('預訓練資料：eos 必須是非負整數');
  if (typeof o.encodeDoc !== 'function') throw new Error('預訓練資料：缺 encodeDoc(text) → 詞元陣列');
  if (typeof o.textOf !== 'function') throw new Error('預訓練資料：缺 textOf(obj) → 文字或 null');
  const seed = o.seed == null ? 1 : Number(o.seed) >>> 0;
  const epochs = o.epochs == null ? Infinity : Number(o.epochs);
  const chunkSize = Math.max(1, o.chunkSize || DEFAULT_CHUNK);
  const n = o.shards.length;
  const sig = JSON.stringify({ shards: o.shards.map((s) => [s.name, s.size]), T, seed, eos });

  let st = { epoch: 0, k: 0, lineOffset: -1, carry: [], windows: 0, epochWindows: 0, skipped: 0 };
  if (o.state) {
    if (o.state.sig !== sig) throw new Error('預訓練資料：讀取位置與目前的分片、T、seed 或 eos 不符（檢查點不能換資料）');
    st = Object.assign({}, o.state, { carry: o.state.carry.slice() });
  }
  let order = epochOrder(n, seed, st.epoch);
  let carryHead = 0;                 // carry 的讀取位置（避免每窗都 splice）
  let it = null, skipNext = false;
  let resumeCut = st.lineOffset >= 0;  // 下一次開分片時，從 lineOffset 續讀並跳過那一行
  let done = false;

  function carryLen() { return st.carry.length - carryHead; }
  function compact() { if (carryHead > 0) { st.carry = st.carry.slice(carryHead); carryHead = 0; } }

  // 讀下一行並消費（把文件詞元推進進位區）。回傳 false 表示所有 epoch 都讀完。
  async function pumpOne() {
    for (;;) {
      if (!it) {
        if (st.k >= n) {
          // epoch 結束
          if (st.epoch + 1 >= epochs) return false;
          if (st.epochWindows === 0) throw new Error('預訓練資料：epoch ' + st.epoch + ' 沒有產出任何窗口（分片為空或沒有可用文字）');
          st.epoch++; st.k = 0; st.lineOffset = -1; st.epochWindows = 0;
          order = epochOrder(n, seed, st.epoch);
          resumeCut = false;
        }
        const shard = o.shards[order[st.k]];
        const base = resumeCut ? st.lineOffset : 0;
        skipNext = resumeCut;
        resumeCut = false;
        it = linesFrom(shard, base, chunkSize, o.maxLineBytes)[Symbol.asyncIterator]();
      }
      const r = await it.next();
      if (r.done) { it = null; st.k++; st.lineOffset = -1; continue; }
      const rec = r.value;
      if (skipNext) { skipNext = false; continue; }
      st.lineOffset = rec.offset;
      if (!rec.line.trim()) return true;
      let obj = null;
      try { obj = JSON.parse(rec.line); } catch (e) { obj = null; }
      const txt = obj == null ? null : o.textOf(obj);
      if (txt == null || !String(txt).length) { st.skipped++; return true; }
      const ids = o.encodeDoc(String(txt));
      for (let i = 0; i < ids.length; i++) st.carry.push(ids[i]);
      st.carry.push(eos);
      return true;
    }
  }

  return {
    // 取下一批 B 個窗口（每個長 T+1）。資料用完且不足一批 → 回 null。
    async nextBatch(B) {
      if (done) return null;
      const size = Math.max(1, Number(B) | 0);
      const rows = [];
      while (rows.length < size) {
        if (carryLen() >= W) {
          rows.push(st.carry.slice(carryHead, carryHead + W));
          carryHead += W;
          st.windows++; st.epochWindows++;
          continue;
        }
        compact();
        const more = await pumpOne();
        if (!more) { done = true; return null; }
      }
      return { rows, state: this.state(), epoch: st.epoch };
    },
    // 目前讀取位置（可 JSON 序列化）。應在批次之間呼叫。
    state() {
      compact();
      return { epoch: st.epoch, k: st.k, lineOffset: st.lineOffset, carry: st.carry.slice(), windows: st.windows, epochWindows: st.epochWindows, skipped: st.skipped, sig };
    },
    get finished() { return done; },
  };
}

// 一批窗口 → 輸入與目標（目標是輸入右移一格；無遮罩）
function splitXY(rows, T) {
  const x = [], y = [];
  rows.forEach((r) => { if (r.length !== T + 1) throw new Error('預訓練資料：窗口長度應為 ' + (T + 1) + '（實際 ' + r.length + '）'); x.push(r.slice(0, T)); y.push(r.slice(1)); });
  return { x, y };
}

return { createPretrainReader, epochOrder, splitXY, linesFrom };
});
