(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else (root.FaVlmRun = factory()); })(typeof self !== 'undefined' ? self : this, function () {
'use strict';
// VLM 路由的 cudaweb 訓練迴圈（B3）：每步＝
//   1) 編碼器前向（裝置）：合成影像 → patch → pe → 前置列 pref（讀回主機）
//   2) LM 整步（裝置，applyUpdate:true）：前置嵌入＋文字遮罩（影像位置不計損失、只計助理）→ 損失、LM 權重更新、前置列梯度 dPref
//   3) 編碼器反向（裝置）：dPref → dWp、dpos、dWproj（讀回）→ 主機端 AdamW 更新編碼器
// 裁剪只作用於 LM 梯度（與 cpu-py 端相同；編碼器梯度不裁剪）。全部 GPU 相關函式由呼叫端注入，所以在 node 可測。
// 誠實標示：沒有檢查點（編碼器不在 fa-ckpt 格式內）；位置固定從第 0 列起（同 llm_full 的 next_batch＝0）。
async function runVlm(o) {
  const { job, rows, masks, images, vis, VC, nn, device, cfg, init, fullParamStep, makeResidentState, encForward, encBackward, onStep } = o;
  if (!rows || !rows.length) throw new Error('VLM：沒有資料列');
  const d = cfg.d, P = vis.P, pd = vis.pd, de = vis.de;
  const f32 = (a) => Float32Array.from(a);
  const enc = { Wp: Float64Array.from(vis.enc.Wp), pos: Float64Array.from(vis.enc.pos), Wproj: Float64Array.from(vis.enc.Wproj) };
  const mom = {}; const sec = {};
  Object.keys(enc).forEach((k) => { mom[k] = new Float64Array(enc[k].length); sec[k] = new Float64Array(enc[k].length); });
  const S = makeResidentState(device, cfg, init);
  const records = [];
  for (let k = 1; k <= job.steps; k++) {
    const idx = (k - 1) % rows.length;
    const seed = images && images[idx] != null ? images[idx] : 0;
    const patches = VC.patchify(VC.synthImage(seed, vis.H, vis.W, vis.C), vis.H, vis.W, vis.C, vis.patch);
    const t0 = Date.now();
    const B1 = nn.createBatch(device);
    const f1 = encForward(B1, { patches: f32(patches), Wp: f32(enc.Wp), pos: f32(enc.pos), Wproj: f32(enc.Wproj), P, pd, de, d });
    const pref = (await B1.read([[f1.pref, P * d]]))[0];
    const r = await fullParamStep({ nn, device, state: S, seqs: [rows[idx]], lossMasks: masks ? [masks[idx]] : null, prefixes: [pref], applyUpdate: true, lr: job.lr, wd: job.wd, clip: job.clip });
    const dPref = r.prefixGrads[0].grad;
    const B2 = nn.createBatch(device);
    const bw = encBackward(B2, { patches: f32(patches), Wp: f32(enc.Wp), pos: f32(enc.pos), Wproj: f32(enc.Wproj), P, pd, de, d, dPref: f32(dPref) });
    const g = await B2.read([[bw.dWp, pd * de], [bw.dpos, P * de], [bw.dWproj, de * d]]);
    const grads = { Wp: g[0], pos: g[1], Wproj: g[2] };
    Object.keys(enc).forEach((nm) => VC.adamwStep(enc[nm], grads[nm], mom[nm], sec[nm], k, { lr: job.lr, wd: job.wd }));
    const rec = { step: k, loss: r.loss, ms: Date.now() - t0 };
    records.push(rec);
    if (onStep) onStep(rec);
  }
  return { records, enc, step: job.steps };
}
return { runVlm };
});
