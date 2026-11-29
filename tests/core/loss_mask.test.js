'use strict';
// 損失遮罩（full_param_train.js，CPU 路徑）：SFT 只對助理回覆的目標位置計損失。
// 用法：node tests/core/loss_mask.test.js
// 涵蓋：
//   1. 全 1 遮罩 ＝ 沒有遮罩（與舊行為逐位相同）
//   2. 遮罩後的損失 ＝ 被計入位置的單點損失平均（只與回覆位置有關；被遮位置不進分子也不進分母）
//   3. 全 0 遮罩：損失 0、梯度 0
//   4. 遮罩格式錯誤（長度不符、非 0／1）會丟錯，不靜默
// 註：「換掉提示 token、損失不變」對因果語言模型不成立（提示是回覆的上文，會影響回覆位置的預測）。
//     這裡改測「被遮位置的目標不影響損失」的等價性質：被計入的位置各自的單點損失加總後，與整批遮罩結果一致。
const path = require('path');
const fs = require('fs');
const T = require(path.join(__dirname, '../../core/full_param_train.js'));

let ok = 0, bad = 0;
const check = (name, c, d) => { if (c) { ok++; console.log('ok   ' + name); } else { bad++; console.log('FAIL ' + name + (d === undefined ? '' : ' ' + JSON.stringify(d).slice(0, 300))); } };

const fixPath = path.join(__dirname, '../../fixtures/full_param_parity_f64.json');
if (!fs.existsSync(fixPath)) { console.log('FAIL 找不到 fixture ' + fixPath); process.exit(1); }
const fx = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
const cfg = fx.cfg;
const tokens = fx.batches[0];
const Tn = tokens.length - 1;   // 目標位置數

(async () => {
  const be = T.cpuBackend();
  const fresh = () => T.fromInit(cfg, fx.init);

  // 1. 全 1 ＝ 沒有遮罩
  const base = await T.forward(fresh(), tokens, be);
  const ones = new Array(Tn).fill(1);
  const all1 = await T.forward(fresh(), tokens, be, undefined, ones);
  check('全 1 遮罩的損失 ＝ 沒有遮罩（相對誤差 < 1e-12）', Math.abs(all1.loss - base.loss) <= 1e-12 * Math.abs(base.loss), { a: all1.loss, b: base.loss });
  let dmax = 0; for (let i = 0; i < base.cache.dl.length; i++) dmax = Math.max(dmax, Math.abs(all1.cache.dl[i] - base.cache.dl[i]));
  check('全 1 遮罩的 dlogits ＝ 沒有遮罩（絕對誤差 < 1e-15）', dmax < 1e-15, { dmax });

  // 2. 遮罩後的損失 ＝ 被計入位置單點損失的平均
  const answerFrom = Math.floor(Tn / 2);   // 後半是「回覆」
  const mask = []; for (let t = 0; t < Tn; t++) mask.push(t >= answerFrom ? 1 : 0);
  const masked = await T.forward(fresh(), tokens, be, undefined, mask);
  const perPos = [];
  for (let t = 0; t < Tn; t++) {
    const one = new Array(Tn).fill(0); one[t] = 1;
    perPos.push((await T.forward(fresh(), tokens, be, undefined, one)).loss);   // 單點：cnt＝1，損失＝−log p_t
  }
  let sumCounted = 0, nCounted = 0;
  for (let t = 0; t < Tn; t++) if (mask[t]) { sumCounted += perPos[t]; nCounted++; }
  const want = sumCounted / nCounted;
  check('遮罩後損失 ＝ 被計入位置單點損失的平均（絕對誤差 < 1e-12）', Math.abs(masked.loss - want) < 1e-12, { got: masked.loss, want });
  check('遮罩後損失與沒遮罩的整體平均不同（遮罩確實生效）', Math.abs(masked.loss - base.loss) > 1e-9, { masked: masked.loss, base: base.loss });

  // 被遮位置的梯度為 0
  let zeroRows = true;
  for (let t = 0; t < Tn; t++) if (!mask[t]) for (let j = 0; j < cfg.V; j++) if (masked.cache.dl[t * cfg.V + j] !== 0) zeroRows = false;
  check('被遮位置的 dlogits 列全為 0', zeroRows);

  // 3. 全 0：損失 0、梯度範數 0（trainStep 回傳的 gradNorm）
  const zeros = new Array(Tn).fill(0);
  const z = await T.forward(fresh(), tokens, be, undefined, zeros);
  check('全 0 遮罩：損失 0', z.loss === 0, z.loss);
  const m0 = fresh();
  const r0 = await T.trainStep(m0, tokens, T.adamInit(m0), { lr: fx.lr, wd: 0, clip: fx.clip, lossMask: zeros });
  check('全 0 遮罩：梯度範數 0', r0.gradNorm === 0, r0.gradNorm);

  // 4. 格式錯誤會丟錯
  let threw1 = false; try { await T.forward(fresh(), tokens, be, undefined, [1, 0]); } catch (e) { threw1 = /長度/.test(String(e.message)); }
  check('長度不符會丟錯', threw1);
  let threw2 = false; try { await T.forward(fresh(), tokens, be, undefined, mask.map((x, i) => (i === 0 ? 2 : x))); } catch (e) { threw2 = /0 或 1/.test(String(e.message)); }
  check('值不是 0／1 會丟錯', threw2);

  // 5. 被遮的目標不影響損失：tokens[T] 只是目標（輸入是 tokens[0..T)），把它換掉、它的位置被遮 → 損失與 dlogits 完全不變。
  //    對照：換掉「提示」的輸入詞元會改變損失（提示是回覆的上文，因果模型必然如此）。
  {
    const maskPrompt = new Array(Tn).fill(0); for (let t = answerFrom; t < Tn; t++) maskPrompt[t] = 1;
    maskPrompt[Tn - 1] = 0;   // 最後一個目標位置被遮（它只當目標，不是輸入）
    const orig = await T.forward(fresh(), tokens, be, undefined, maskPrompt);
    const swapped = tokens.slice(); swapped[Tn] = (tokens[Tn] + 7) % cfg.V;   // 換掉被遮目標
    const sw = await T.forward(fresh(), swapped, be, undefined, maskPrompt);
    check('被遮目標換掉：損失完全不變', orig.loss === sw.loss, { orig: orig.loss, sw: sw.loss });
    let dd = 0; for (let i = 0; i < orig.cache.dl.length; i++) dd = Math.max(dd, Math.abs(orig.cache.dl[i] - sw.cache.dl[i]));
    check('被遮目標換掉：dlogits 不變', dd === 0, { dd });
    const inp = tokens.slice(); inp[1] = (tokens[1] + 5) % cfg.V;   // 換掉提示的輸入詞元
    const ci = await T.forward(fresh(), inp, be, undefined, maskPrompt);
    check('對照：換掉提示的輸入詞元會改變回覆損失（因果上文）', Math.abs(ci.loss - orig.loss) > 1e-9, { ci: ci.loss, orig: orig.loss });
  }

  console.log('\n' + ok + ' passed, ' + bad + ' failed');
  if (bad) process.exit(1);
})().catch((e) => { console.error(e); process.exit(1); });
