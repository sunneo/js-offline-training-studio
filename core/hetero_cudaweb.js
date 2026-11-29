'use strict';
// cudaweb 梯度資源（配接器）：把 fullParamStepDevice({applyUpdate:false}) 包成協調端的資源（hetero_resources）。
// 每次 gradient：把協調端的參數寫進裝置的權重緩衝區，再以 applyUpdate:false 只算平均梯度（不更新、不前進步數），
// 把梯度轉成 Float64Array 回傳。
//
// 上傳方式（upload）：
//   'direct'（預設）：每個張量用一個常駐的 Float32Array 暫存（逐次重用，不每步配置），只寫權重緩衝區 P。
//       applyUpdate:false 的梯度路徑不讀 M、V，所以不寫它們（逐位相同，見 hetero_cudaweb.test.js）。
//   'loadResident'：舊路徑，呼叫 loadResident 寫 P、M、V（M、V 為零），每步多配置三組陣列。保留只為 A／B 量測對照。
//
// 依賴以參數注入（fullParamStepDevice、loadResident 由呼叫端從 gpu/ 目錄傳入），本檔本身不 require GPU 程式。
//
//   createCudawebResource({ id, rate?, nn, device, state, clip?, fullParamStepDevice, loadResident?, upload?, phases? })
//     state：makeResidentState(device, cfg, init) 的結果（state.P[名稱].n 是長度、state.P[名稱].buf 是權重緩衝區）
//     phases：可省略；若給一個物件，每次 gradient 會把各段耗時（ms）累加進去（量測用，預設不計時）
//   → { id, kind:'cudaweb', rate, impl:{ gradient({params, seqs}) } }
//
// 注意：本檔的測試只用假的裝置與假的 fullParamStepDevice 驗證呼叫形狀與數值轉換；
// 真的 WebGPU 上的梯度對拍與速度量測見 scripts/eval 與 DESIGN 補充節。
function createCudawebResource(opts) {
  const o = Object.assign({ clip: 1.0, upload: 'direct' }, opts || {});
  if (typeof o.fullParamStepDevice !== 'function') throw new Error('需要 fullParamStepDevice');
  if (o.upload !== 'direct' && o.upload !== 'loadResident') throw new Error('upload 只能是 direct 或 loadResident');
  if (o.upload === 'loadResident' && typeof o.loadResident !== 'function') throw new Error('upload=loadResident 需要 loadResident');
  if (!o.state || !o.state.P) throw new Error('需要 state（makeResidentState 的結果）');
  const names = Object.keys(o.state.P);
  const stage = {};
  if (o.upload === 'direct') {
    if (!o.device || !o.device.queue) throw new Error('upload=direct 需要 device.queue');
    for (const k of names) stage[k] = new Float32Array(o.state.P[k].n);
  }
  const now = () => (typeof performance !== 'undefined' ? performance : Date).now();
  const ph = o.phases || null;
  const add = (key, t0) => { if (ph) ph[key] = (ph[key] || 0) + (now() - t0); };
  const impl = {
    async gradient({ params, seqs }) {
      const t0 = now();
      if (o.upload === 'direct') {
        for (const k of names) {
          const v = params[k];
          if (!v || v.length !== o.state.P[k].n) throw new Error('參數 ' + k + ' 長度不符');
        }
        const tS = now();
        for (const k of names) stage[k].set(params[k]);       // Float64 → Float32，寫進常駐暫存（不配置）
        add('snapMs', tS);
        const tU = now();
        for (const k of names) o.device.queue.writeBuffer(o.state.P[k].buf, 0, stage[k]);
        o.state.t = 0;
        add('uploadMs', tU);
      } else {
        const tS = now();
        const snap = { P: {}, M: {}, V: {}, t: 0 };
        for (const k of names) {
          const len = o.state.P[k].n;
          const v = params[k];
          if (!v || v.length !== len) throw new Error('參數 ' + k + ' 長度不符');
          snap.P[k] = Float32Array.from(v);
          snap.M[k] = new Float32Array(len);
          snap.V[k] = new Float32Array(len);
        }
        add('snapMs', tS);
        const tU = now();
        o.loadResident(o.device, o.state, snap);
        add('uploadMs', tU);
      }
      const tF = now();
      const r = await o.fullParamStepDevice({ nn: o.nn, device: o.device, state: o.state, seqs, lr: 0, wd: 0, clip: o.clip, applyUpdate: false });
      add('stepMs', tF);
      if (!r || !r.grads) throw new Error('fullParamStepDevice 沒有回傳梯度（applyUpdate:false 未生效）');
      const tG = now();
      const grads = {};
      for (const k of names) grads[k] = Float64Array.from(r.grads[k]);
      add('gradConvMs', tG);
      return { loss: r.loss, n: seqs.length, grads, ms: now() - t0, computeMs: typeof r.ms === 'number' ? r.ms : null };
    },
  };
  return { id: o.id, kind: 'cudaweb', rate: typeof o.rate === 'number' && o.rate > 0 ? o.rate : null, impl };
}

(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FaHeteroCudaweb = factory(); })(typeof self !== 'undefined' ? self : this, function () { return { createCudawebResource: createCudawebResource }; });
