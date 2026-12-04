/* Studio 檢視器的「假伺服器」路由核心（UMD，依賴注入，不碰 DOM／window）。檢視器（沙盒 iframe）用 fetch('http://mock.local/api/…') 呼叫，
 * 主程式的 floating-assistant.js 負責把 iframe 的 postMessage 轉進來（同 AIDoc 的做法）。設計見 DESIGN.TODO.offline-training-studio.md §4、§4.1。
 * createServer(h)，h 是主程式提供的接口：
 *   h.storage        createStorage() 的實例（資產儲存層）
 *   h.desktop        true＝桌面版（可以叫主行程做訓練／基準）
 *   h.call(op,payload,timeoutMs)  → 主行程 studio_* 操作（網頁版沒有，回 {ok:false,…}）
 *   h.download(name, u8, mime)   讓使用者存檔；h.pickFile() → {name, bytes}|null（需要使用者手勢，呼叫端負責）
 *   h.otExport()／h.otImport(bundle, opts)   離線訓練器 bundle（_otBundleExport／_otBundleImport）
 *   h.prefsGet()／h.prefsSet(o)  版面等偏好（主程式 localStorage）
 *   h.workDir()      → 桌面版訓練輸出根目錄（絕對路徑）或 null
 *   h.builtin        FaStudioBuiltin.createProvider(...) 的實例（唯讀內建資產；選填，沒有就只列儲存層）
 *   h.sym            符號式評量與訓練需要的模組與接口（見 sym_suites_core.js 檔頭；選填，沒給就在畫面寫「這個環境沒有接上」）
 *   h.localReadDir／localStat／localReadFile  桌面版以路徑讀本機（rawfs）；fapList／fapRead  檔案存取資料夾參照；fetchUrl  使用者確認後才連網取文字（皆選填，缺了該類輸入回具體原因）
 *   h.teacherAI      async ({system, prompt, tools, maxRounds}) → {text, calls}  線上 AI 子任務（只有白名單工具）；沒給＝老師迴圈寫明沒有線上 AI
 *   h.domain         { runtime, solve, runRef, corpus? } 使用者領域的執行期載入器與評量接口（domain_routes_core.js 檔頭；選填，缺了領域分頁只能編輯，畫面寫具體原因）
 *   h.now()
 * 回傳 { route(method, url(URL物件), body) → {s, j}, push(obj)（由呼叫端接上）, log[] } */
(function (root, factory) {
    const A = (typeof module === 'object' && module.exports) ? require('../core/asset_core.js') : root.FaStudioAsset;
    const F = (typeof module === 'object' && module.exports) ? require('../core/fatrain_core.js') : root.FaFatrain;
    const T = (typeof module === 'object' && module.exports) ? require('../core/trainer_adapter.js') : root.FaStudioTrainerAdapter;
    const Lay = (typeof module === 'object' && module.exports) ? require('../core/studio_layout_core.js') : root.FaStudioLayout;
    const Ing = (typeof module === 'object' && module.exports) ? require('../core/ingest_core.js') : root.FaStudioIngest;
    const Cln = (typeof module === 'object' && module.exports) ? require('../core/clean_core.js') : root.FaStudioClean;
    const Reg = (typeof module === 'object' && module.exports) ? require('../core/lora_registry_core.js') : root.FaLoraRegistry;
    const LoraBuiltin = (typeof module === 'object' && module.exports) ? require('../core/lora_builtin_core.js') : root.FaLoraBuiltin;
    const LoraRoute = (typeof module === 'object' && module.exports) ? require('../core/lora_route_core.js') : root.FaLoraRoute;
    const Ev = (typeof module === 'object' && module.exports) ? require('../core/eval_core.js') : root.FaStudioEval;
    const Sy = (typeof module === 'object' && module.exports) ? require('../core/sym_suites_core.js') : root.FaStudioSym;
    const ST = (typeof module === 'object' && module.exports) ? require('../core/sym_train_core.js') : root.FaStudioSymTrain;
    const LFD = (typeof module === 'object' && module.exports) ? require('../core/llm_full_data.js') : root.FaLlmFullData;
    const LFR = (typeof module === 'object' && module.exports) ? require('../core/llm_full_run.js') : root.FaLlmFullRun;
    const VCo = (typeof module === 'object' && module.exports) ? require('../core/vision_core.js') : root.FaVisionCore;
    const VRn = (typeof module === 'object' && module.exports) ? require('../core/vlm_run.js') : root.FaVlmRun;
    const VEd = (typeof module === 'object' && module.exports) ? require('../training/vision_encoder_device.js') : root.FaVisionEncoderDevice;
    const DCo = (typeof module === 'object' && module.exports) ? require('../core/diffusion_port_core.js') : root.FaDiffusionPortCore;
    const LFA = (typeof module === 'object' && module.exports) ? require('../core/llm_full_autoselect.js') : root.FaLlmFullAutoselect;
    const HCP = (typeof module === 'object' && module.exports) ? require('../core/hetero_coop_prefs.js') : root.FaHeteroCoopPrefs;
    const LFC = (typeof module === 'object' && module.exports) ? require('../core/llm_full_coop.js') : root.FaLlmFullCoop;
    const HR = (typeof module === 'object' && module.exports) ? require('../core/hetero_resources.js') : root.FaHeteroResources;
    const HCW = (typeof module === 'object' && module.exports) ? require('../core/hetero_cudaweb.js') : root.FaHeteroCudaweb;
    const CKC = (typeof module === 'object' && module.exports) ? require('../core/checkpoint_core.js') : root.FaCheckpointCore;
    const CovM = (typeof module === 'object' && module.exports) ? require('../web/cudaweb_coverage.js') : root.FaCudawebCoverage;
    const TypesM = (typeof module === 'object' && module.exports) ? require('../core/model_types_core.js') : root.FaStudioModelTypes;
    const Si = (typeof module === 'object' && module.exports) ? require('../core/source_input_core.js') : root.FaStudioSourceInput;
    const Te = (typeof module === 'object' && module.exports) ? require('../core/teacher_core.js') : root.FaStudioTeacher;
    const PPl = (typeof module === 'object' && module.exports) ? require('../core/pipeline_core.js') : root.FaStudioPipeline;
    const PLv = (typeof module === 'object' && module.exports) ? require('../core/pipeline_live_core.js') : root.FaStudioLive;
    const PAd = (typeof module === 'object' && module.exports) ? require('../core/train_advice_core.js') : root.FaStudioAdvice;
    const PRt = (typeof module === 'object' && module.exports) ? require('../core/pipeline_routes_core.js') : root.FaStudioPipelineRoutes;
    const PLm = (typeof module === 'object' && module.exports) ? require('../core/lora_manage_core.js') : root.FaStudioLoraManage;
    const LXp = (typeof module === 'object' && module.exports) ? require('../core/llm_export_core.js') : root.FaStudioLlmExport;
    const DEd = (typeof module === 'object' && module.exports) ? require('../core/dataset_edit_core.js') : root.FaStudioDatasetEdit;
    const MEv = (typeof module === 'object' && module.exports) ? require('../core/model_eval_core.js') : root.FaStudioModelEval;
    const EGr = (typeof module === 'object' && module.exports) ? require('../core/eval_groups_core.js') : root.FaStudioEvalGroups;
    if (typeof module === 'object' && module.exports) module.exports = factory(A, F, T, Lay, Ing, Cln, Reg, LoraBuiltin, LoraRoute, Ev, Sy, ST, Te, Si, PPl, PLv, PAd, PRt, PLm, LXp, DEd, MEv, EGr, LFD, LFR, LFA, HCP, CKC, CovM, TypesM, LFC, HR, HCW, VCo, VRn, VEd, DCo);
    else root.FaStudioServer = factory(A, F, T, Lay, Ing, Cln, Reg, LoraBuiltin, LoraRoute, Ev, Sy, ST, Te, Si, PPl, PLv, PAd, PRt, PLm, LXp, DEd, MEv, EGr, LFD, LFR, LFA, HCP, CKC, CovM, TypesM, LFC, HR, HCW, VCo, VRn, VEd, DCo);
})(typeof self !== 'undefined' ? self : this, function (Asset, Fatrain, Trainer, Layout, Ingest, Clean, LoraReg, LoraBuiltin, LoraRoute, EvalCore, Sym, SymTrain, Teacher, SourceInput, PipeLib, PipeLive, PipeAdvice, PipeRoutes, PipeManage, LlmExp, DatasetEdit, ModelEval, EvalGroups, LFD, LFR, LFA, HCP, CKC, CovM, TypesM, LFC, HR, HCW, VCo, VRn, VEd, DCo) {
    'use strict';
    const KIND_LABEL = { colu: 'CoLU', blockly: '積木課程', matrix: '矩陣層', uml: 'UML 設計', trainer: '離線訓練器', lora: 'LoRA', llm: 'LLM 模型（匯出）' };
    const dec = (u) => new TextDecoder('utf-8').decode(u);
    const WEB_BACKENDS = [
        { id: 'cpu-py', available: false, reason: '網頁版沒有 Python 子行程；請「匯出訓練包」（.fatrain）後到桌面版訓練' },
        { id: 'webgpu', available: false, reason: 'WebGPU 尚未點亮：反向圖產生器與逐層引擎已在本機 WebGPU 跑通 28 層並與處理器版一致（舊顯示卡約 3 token/s），但還沒做頁內宿主接線與 30 步以上對拍；目前請用「網頁處理器」', planned: true },
        { id: 'wasm-web', available: false, reason: '頁內訓練宿主（h.webTrain）還沒接上這個環境', planned: true },
        { id: 'directml', available: false, reason: 'DirectML 只在桌面版原生路徑有意義，且尚未實作', planned: true },
        { id: 'vulkan', available: false, reason: 'Vulkan 後端尚未實作', planned: true },
    ];
    const LORA_SLOT_RANK = 16;   // 槽版 ONNX 的 rank 總容量（匯出時固定，DESIGN.lora-training.md §14.1）
    const LORA_APPLY_BLOCKER = '目前環境沒有原生推論套用器：桌面版需要原生執行包 1.22.0-2 以上（nr-host／nr-child 轉傳 lora，見設計文件 §14）；網頁版的 transformers.js 接點尚未接（阻礙見 §14）。所以這裡只做到「選用與載入到記憶體」，不假裝已套用';
    const SOURCES = ['wiki', 'open_source', 'book', 'aidoc'];
    // 網頁版（沒有子行程）：wasm-web 由頁內宿主 h.webTrain 提供；沒接上就誠實寫原因
    async function webBackendList(h) {
        const base = WEB_BACKENDS.map((b) => Object.assign({}, b)); const i = base.findIndex((b) => b.id === 'wasm-web');
        if (h.webTrain && h.webTrain.probe) { try { const p = await h.webTrain.probe(); base[i] = Object.assign({ id: 'wasm-web' }, p); } catch (e) { base[i] = { id: 'wasm-web', available: false, reason: '探測失敗：' + String((e && e.message) || e) }; } }
        // WebNN 處理器（webnn-npu／gpu／cpu）是 wasm-web 的選項：探測結果由頁內宿主給；預設不選
        if (base[i] && Array.isArray(base[i].processors)) { base.push(...base[i].processors.map((x) => Object.assign({}, x, { planned: false }))); delete base[i].processors; }
        // 順序：可用的排前面（wasm-web 在網頁版是主要後端）
        base.sort((a, b) => (b.available ? 1 : 0) - (a.available ? 1 : 0)); return base;
    }
    const NOT_DESKTOP = '這個功能要在桌面版執行（需要主行程子行程）；網頁版請用「匯出訓練包」到桌面版訓練';
    // 初始權重 → 二進位（與主行程寫 params_init.f32 的格式相同）→ base64。XL 約 61 MB；直接傳 JSON 數字陣列會在郵箱傳輸上花掉數百秒（實測 694 s），改傳二進位。
    const initB64Of = (init) => { const u8 = CKC.encodeTensors(LFD.initTensorList(init)); let s = ''; const CH = 0x8000; for (let i = 0; i < u8.length; i += CH) s += String.fromCharCode.apply(null, u8.subarray(i, i + CH)); return btoa(s); };

    function createServer(h) {
        const SYMBOLIC = ['trainer', 'colu', 'uml', 'blockly', 'matrix'];
        const S = { evals: {}, teachers: new Map(), log: [], pending: null, seq: 0, lastTrain: null, lastBench: null, ingest: null, registry: null, regSha: {} };
        const chunkBrief = (c) => ({ id: c.id, tokens: c.tokens_est, split: c.split, code: !!c.code, heading: c.meta.heading || c.meta.title || '', path: c.meta.path || '', license: c.meta.license, builtin_allowed: !!(c.meta.license_policy && c.meta.license_policy.builtin_allowed), user_supplied: !!c.meta.user_supplied, redactions: c.meta.redactions, head: c.text.slice(0, 200) });
        const ingestView = () => {
            const I = S.ingest; if (!I) return { has: false };
            const lic = {}; I.chunks.forEach((c) => { lic[c.meta.license] = (lic[c.meta.license] || 0) + 1; });
            const q = { pending: 0, claimed: 0, done: 0 }; I.requests.forEach((r) => { q[r.status] = (q[r.status] || 0) + 1; });
            return { has: true, inputs: I.inputs || null, source: I.source, stats: I.stats, sizing: I.sizing, licenses: lic, skipped: (I.skipped || []).slice(0, 30), skippedTotal: (I.skipped || []).length, rejectedTotal: I.rejected.length, rejected: I.rejected.slice(0, 30), preview: I.chunks.slice(0, 8).map(chunkBrief), requests: q, samples: I.samples.length, savedAs: I.savedAs || null };
        };
        // 主程式目前的基底模型與 LoRA 槽版 ONNX 的條件（make_lora_onnx.py build 的單槽 rank 16；提示格式版本 1）。
        // 工具清單雜湊（shape-v2）由主程式的 h.toolCatalogSha256() 給，第一次使用前由 loraEnv() 填入；算不出來就留空，相容性檢查會寫明「算不出」。
        const LORA_ENV = { base: 'Qwen/Qwen3-0.6B', rank_slots: [16], prompt_format_version: 1 };
        async function loraEnv() {
            if (!LORA_ENV.tool_catalog_sha256 && typeof h.toolCatalogSha256 === 'function') {
                try { const v = await h.toolCatalogSha256(); if (v) LORA_ENV.tool_catalog_sha256 = String(v); } catch (_) { /* 留空＝相容性檢查寫「主程式算不出」 */ }
            }
            return LORA_ENV;
        }
        // ---- 內建 LoRA（DESIGN §33 批 2）：清單與下載在主行程（h.builtinCall），這裡做規劃、匯入儲存層、以及每輪按需下載（只下載路由真的會選的）
        const BUILTIN_PURPOSE = { decompose: '拆題', toolcall: '工具呼叫', colu: '選單', plan: '規劃', codewrite: '寫程式', reading: '閱讀理解' };
        const builtinPrefs = () => { const p = (h.prefsGet && h.prefsGet()) || {}, b = p.builtinLora || {}; return { master: b.master !== false, enabled: Object.assign({}, b.enabled), ids: Array.isArray(p.builtinIds) ? p.builtinIds.slice() : [] }; };
        const builtinOn = (id, defaultOn) => { const b = builtinPrefs(); if (!b.master) return false; return Object.prototype.hasOwnProperty.call(b.enabled, id) ? !!b.enabled[id] : !!defaultOn; };
        const builtinSave = (patch) => { const p = Object.assign({}, (h.prefsGet && h.prefsGet()) || {}), b = builtinPrefs(); p.builtinLora = { master: patch.master !== undefined ? !!patch.master : b.master, enabled: Object.assign({}, b.enabled, patch.enabled || {}) }; if (patch.ids) p.builtinIds = patch.ids; h.prefsSet(p); };
        const bl = { manifest: null, at: 0, failed: {}, busy: null }; // 清單快取 10 分鐘；下載失敗冷卻 10 分鐘（不每一輪重試）；同時只做一個下載
        const BL_COOL = 600000;
        async function builtinManifest(force) {
            if (!h.builtinCall) return { ok: false, available: false, message: '只有桌面版可以下載內建 LoRA' };
            if (!force && bl.manifest && Date.now() - bl.at < BL_COOL) return bl.manifest;
            const r = await h.builtinCall('builtin_manifest', {}, 60000).catch((e) => ({ ok: false, code: 'network', message: String((e && e.message) || e) }));
            if (!r || !r.ok) { bl.manifest = null; return { ok: false, available: true, message: (r && r.message) || '抓不到內建清單' }; }
            const v = LoraBuiltin.validManifest ? LoraBuiltin.validManifest(r.manifest) : [];
            if (v && v.length) return { ok: false, available: true, message: '內建清單格式不對：' + v.join('；') };
            bl.manifest = { ok: true, available: true, manifest: r.manifest, source: r.source, note: r.note || '' }; bl.at = Date.now();
            return bl.manifest;
        }
        async function builtinView() {
            const b = builtinPrefs(), m = await builtinManifest(false);
            if (!h.builtinCall) return { ok: false, available: false, master: b.master, entries: [], message: '只有桌面版可以使用內建 LoRA（網頁版目前只有桌面版啟用）' };
            if (!m.ok) return { ok: false, available: true, master: b.master, entries: [], message: m.message };
            const st = (await h.builtinCall('builtin_status', {}, 10000).catch(() => null)) || {};
            const plan = LoraBuiltin.planBuiltin(m.manifest, { master: b.master, enabled: b.enabled, downloaded: st.downloaded || {} });
            const entries = plan.entries.map((x) => {
                const raw = m.manifest.entries.find((y) => y.id === x.id) || {};
                const pr = (st.progress || {})[x.id] || null;
                return Object.assign({}, x, { purpose: (x.domains || []).map((d) => BUILTIN_PURPOSE[d] || d).join('、'), limits: raw.limits || [], evalSummary: raw.gate && raw.gate.reason || '', sizeMB: Math.round(x.size / 1e5) / 10, failed: bl.failed[x.id] ? bl.failed[x.id].message : '', progress: pr && pr.state === 'running' ? { part: pr.part, parts: pr.parts } : null });
            });
            return { ok: true, available: true, master: b.master, source: m.source, note: m.note, entries, message: '' };
        }
        // 下載＋逐片校驗（主行程）→ 讀位元組 → 放進 LoRA 儲存層（沿用 Fatrain.importAsset；已存在就取代）
        async function builtinDownload(e, onProgress) {
            const note = '第一次使用，正在下載『' + ((e.domains || []).map((d) => BUILTIN_PURPOSE[d] || d).join('、') || e.id) + '』強化模組（約 ' + Math.round(e.size / 1e6) + ' MB）';
            if (onProgress) { try { onProgress(note); } catch (_) { /* */ } }
            const timer = onProgress ? setInterval(async () => { const st = await h.builtinCall('builtin_status', {}, 5000).catch(() => null); const pr = st && st.progress && st.progress[e.id]; if (pr && pr.state === 'running') { try { onProgress('正在下載『' + e.id + '』：第 ' + pr.part + ' ／ ' + pr.parts + ' 片'); } catch (_) { /* */ } } }, 1000) : null;
            let r = null;
            try { r = await h.builtinCall('builtin_fetch', { id: e.id }, 900000); } finally { if (timer) clearInterval(timer); }
            if (!r || !r.ok) return { ok: false, id: e.id, message: (r && r.message) || '下載失敗' };
            let bytes; try { bytes = await h.readBytes(r.path); } catch (err) { return { ok: false, id: e.id, message: '讀取下載的檔案失敗：' + String((err && err.message) || err) }; }
            const existing = await h.storage.loadManifest('lora', e.id).catch(() => null);
            const imp = await Fatrain.importAsset(bytes, { storage: h.storage, confirmed: true, mode: existing ? 'replace' : 'auto' });
            if (!imp || !imp.ok) return { ok: false, id: e.id, message: '放進 LoRA 儲存層失敗：' + ((imp && (imp.error || (imp.errors || []).join('；'))) || '未知原因') };
            const ids = Array.from(new Set(builtinPrefs().ids.concat([e.id])));
            builtinSave({ ids });
            bl.failed[e.id] && delete bl.failed[e.id];
            return { ok: true, id: e.id, bytes: bytes.length };
        }
        // 每輪路由前呼叫：這個任務領域有內建 LoRA、它還沒載入、領域政策也符合，才下載（失敗不丟例外，回原因，呼叫端用基底）
        async function builtinEnsure(task, text, onProgress) {
            const domain = LoraRoute && LoraRoute.taskDomain(task);
            if (!domain || !h.builtinCall) return { ok: true, skipped: 'no-domain' };
            if (!builtinPrefs().master) return { ok: true, skipped: 'master-off' };
            if (LoraReg.triggerPolicyOk(domain, text) === false) return { ok: true, skipped: 'policy' };
            const m = await builtinManifest(false);
            if (!m.ok) return { ok: true, skipped: 'no-manifest', message: m.message };
            const cands = m.manifest.entries.filter((e) => (e.domains || []).indexOf(domain) >= 0 && e.gate && e.gate.pass && builtinOn(e.id, e.defaultOn === true));
            if (!cands.length) return { ok: true, skipped: 'none' };
            const reg = (await syncRegistry()).reg;
            const need = cands.find((e) => !reg.get(e.id));
            if (!need) return { ok: true, skipped: 'loaded' };
            const f = bl.failed[need.id];
            if (f && Date.now() - f.at < BL_COOL) return { ok: false, id: need.id, cooldown: true, message: f.message };
            if (bl.busy) return bl.busy;
            bl.busy = builtinDownload(need, onProgress).then((r) => {
                if (r.ok) return { ok: true, id: need.id, downloaded: true };
                bl.failed[need.id] = { at: Date.now(), message: r.message };
                return { ok: false, id: need.id, message: r.message };
            }).finally(() => { bl.busy = null; });
            return bl.busy;
        }
        // 由 kind:'lora' 且帶權重的資產建立登錄項；只含資料的資產（資料匯入的結果）不是 adapter
        async function syncRegistry() {
            await loraEnv();
            if (!S.registry) S.registry = LoraReg.createRegistry({ env: LORA_ENV, slotCapacity: LORA_SLOT_RANK, maxActive: h.loraApply ? (h.loraMaxActive >= 1 ? h.loraMaxActive : 4) : 1, loader: LoraReg.nrEngineLoader({ readBytes: async (e) => { const r = await h.storage.loadAsset('lora', e.asset_name); if (!r || !r.asset.files[e.weight_file]) throw new Error('讀不到權重檔 ' + e.weight_file); return r.asset.files[e.weight_file]; }, sha256Hex: Asset.sha256Hex }) });
            const reg = S.registry, prefs = (h.prefsGet && h.prefsGet()) || {}, en = prefs.loraEnabled || {}, imp = new Set(Array.isArray(prefs.imported) ? prefs.imported : []), bIds = new Set(builtinPrefs().ids);
            const seen = new Set(), invalid = [], dataOnly = [], items = await h.storage.listAssets();
            for (const it of items) {
                if (it.kind !== 'lora') continue;
                const m = await h.storage.loadManifest('lora', it.name);
                if (!m) { invalid.push({ id: it.name, error: '讀不到 manifest' }); continue; }
                const wf = LoraReg.weightFile(m);
                // 只含資料的 lora 資產（資料匯入存下來的 corpus、requests、train.jsonl）不是 adapter：列在 dataOnly，不進登錄表，但也不會靜默消失
                if (!wf) { dataOnly.push(it.name); continue; }
                const ex = (m.extra && m.extra.lora) || {}, id = it.name;
                const e = LoraReg.entryFromManifest(Object.assign({}, m, { sha256: undefined, total_size: undefined, size: undefined }), { id, name: it.name, source: (m.owner === 'builtin' || bIds.has(it.name)) ? 'builtin' : (imp.has('lora/' + it.name) ? 'imported' : 'user'), domains: ex.domains || m.domains || [], location: 'asset:lora/' + it.name, size: ex.size || (m.counts && m.counts.weight_bytes) || 0, sha256: m.sha256[wf], enabled: en[id] !== false, asset_name: it.name, weight_file: wf, triggers: ex.triggers, priority: ex.priority });
                seen.add(id);
                const cur = reg.get(id);
                if (cur && S.regSha[id] === e.sha256) continue;
                try { if (cur) await reg.unregister(id); reg.register(e); S.regSha[id] = e.sha256; } catch (err) { invalid.push({ id, error: String((err && err.message) || err) }); seen.delete(id); }
            }
            for (const e of reg.list()) if (!seen.has(e.id)) await reg.unregister(e.id);
            // 內建 LoRA 的啟用狀態來自 builtinLora（總開關＋單顆），與使用者手動啟用的 loraEnabled 分開
            for (const x of reg.list()) if (x.source === 'builtin') { const want = builtinOn(x.id, true); if (!!x.enabled !== want) await reg.setEnabled(x.id, want); }
            const loaded = new Set(reg.loaded().map((x) => x.id));
            const entries = reg.list().map((e) => ({ id: e.id, name: e.name, source: e.source, base: e.base, rank: e.rank, size: e.size, domains: e.domains, enabled: e.enabled, compat: reg.checkCompat(e), verdict: LoraReg.evalVerdict(e.eval), loaded: loaded.has(e.id), prompt_format_version: e.prompt_format_version }));
            return { reg, entries, invalid, dataOnly };
        }
        const now = () => (h.now ? h.now() : Date.now());
        const prefsObj = () => (h.prefsGet && h.prefsGet()) || {};
        const jsonl = (u8) => dec(u8).split('\n').map((l) => l.trim()).filter(Boolean).map((l) => { try { return JSON.parse(l); } catch (_) { return null; } }).filter(Boolean);
        // 從資產取題目／情境對（data/tasks.jsonl、data/pairs.jsonl）；沒有就回 null 與原因
        async function tasksFrom(ref, file) {
            const m = /^([a-z]+)\/(.+)$/.exec(String(ref || '')); if (!m) return { tasks: null, why: '資產參照格式是 kind/name' };
            const r = await readAsset(m[1], m[2]); if (!r) return { tasks: null, why: '找不到資產 ' + ref }; const f = r.asset.files[file]; if (!f) return { tasks: null, why: ref + ' 沒有 ' + file };
            return { tasks: jsonl(f) };
        }
        async function evalKind(kind, fromAsset) {
            const p = prefsObj(); let suites = Sym.evalSuites(kind, h.sym);
            if (fromAsset) { const t = await tasksFrom(fromAsset, 'data/tasks.jsonl'); if (!t.tasks) throw new Error('無法取題目：' + t.why); suites = suites.concat(Sym.taskSuites(kind, t.tasks, h.sym)); }
            return EvalCore.runEval(kind, suites, { baseline: (p.evalBaseline || {})[kind] || {}, gate: p.evalGate, now });
        }
        let teacherObj = null;
        const getTeacher = () => teacherObj || (teacherObj = Teacher.createTeacher({
            now, Eval: EvalCore, hash: Clean.hash64,
            kinds: Sym.teacherKinds(Object.assign({}, h.sym || {}, { cleanValidateRow: Clean.validateRow, verifyTeacherSample: Clean.verifyTeacherSample, ingestChunk: (id) => (S.ingest ? S.ingest.chunks.find((c) => c.id === id) : null) })),
            evaluate: (kind) => evalKind(kind), trial: h.sym && h.sym.trial ? h.sym.trial : null, ai: h.teacherAI || null,
            whyNot: (k) => (k === 'colu' ? 'colu 的資料是使用者「採用／退回」推薦的標註，那是使用者的決定，老師不能代做；解除條件：使用者自己累積，或匯入別人的回饋資產' : (k === 'trainer' ? 'trainer 的資料是離線訓練器實際成功的案例，只能由實際執行產生；要讓 AI 教它請用 /offline-trainer-by-ai（有自己的老師迴圈與回滾）' : '')),
            loadExisting: async (kind, ref) => {
                const train = [], heldout = []; const push = (r) => { const sp = r && r.split; (sp === 'heldout' || sp === 'holdout' ? heldout : train).push(r); };
                if (ref) { const m = /^([a-z]+)\/(.+)$/.exec(ref); const a = m && await readAsset(m[1], m[2]); if (a) Object.keys(a.asset.files).filter((p) => /^data\/.*\.jsonl$/.test(p)).forEach((p) => jsonl(a.asset.files[p]).forEach(push)); }
                if (kind === 'lora' && S.ingest) S.ingest.samples.forEach(push);
                return { train, heldout };
            }
        }));
        let runner = null;
        const getRunner = () => runner || (runner = SymTrain.createRunner({ storage: h.storage, Asset, Trainer, now, onChange: () => { if (S.push) { try { S.push({ type: 'sym_progress' }); } catch (_) { /* */ } } } }));
        const log = (text, extra) => { const r = Object.assign({ at: now(), text }, extra || {}); S.log.push(r); if (S.log.length > 500) S.log.shift(); if (S.push) { try { S.push({ type: 'log', rec: r }); } catch (_) { /* */ } } return r; };
        const ok = (j) => ({ j: Object.assign({ ok: true }, j) });
        const bad = (s, error, extra) => ({ s, j: Object.assign({ ok: false, error }, extra || {}) });
        const imported = () => { const p = (h.prefsGet && h.prefsGet()) || {}; return Array.isArray(p.imported) ? p.imported : []; };
        const markImported = (kind, name) => { const p = Object.assign({}, h.prefsGet ? h.prefsGet() : {}); const a = imported().filter((x) => x !== kind + '/' + name); a.push(kind + '/' + name); p.imported = a.slice(-500); h.prefsSet(p); };
        const fapNote = async () => { const st = await h.storage.fapState(); return st.ok ? { ok: true } : { ok: false, message: st.message, reason: st.reason }; };
        const callHost = async (op, payload, t) => { if (!h.desktop || !h.call) return { ok: false, error: NOT_DESKTOP, notDesktop: true }; const r = await h.call(op, payload || {}, t || 20000); if (r && r.ok === false && !r.error) r.error = r.message || r.code || '主行程沒有回應'; return r; };
        // 儲存層優先；沒有同名的才看唯讀內建資產（h.builtin，見 builtin_assets_core.js）
        const readAsset = async (kind, name) => { const r = await h.storage.loadAsset(kind, name); if (r) return r; return h.builtin ? h.builtin.read(kind, name) : null; };
        const builtinItems = async (stored) => { if (!h.builtin) return []; const have = new Set(stored.map((x) => x.kind + '/' + x.name)); return (await h.builtin.list()).filter((x) => !have.has(x.kind + '/' + x.name)); };

        async function listAssets() {
            const items = await h.storage.listAssets(), imp = new Set(imported()), groups = {};
            Asset.KINDS.forEach((k) => { groups[k] = { kind: k, label: KIND_LABEL[k] || k, items: [] }; });
            for (const it of items) { if (!groups[it.kind]) continue; const origin = it.owner === 'builtin' ? 'builtin' : (imp.has(it.kind + '/' + it.name) ? 'imported' : 'mine'); groups[it.kind].items.push(Object.assign({}, it, { origin })); }
            for (const it of await builtinItems(items)) if (groups[it.kind]) groups[it.kind].items.unshift(it);
            return Asset.KINDS.map((k) => { const g = groups[k]; g.counts = { builtin: 0, mine: 0, imported: 0 }; g.items.forEach((x) => { g.counts[x.origin] = (g.counts[x.origin] || 0) + 1; }); return g; });
        }

        // 「領域」分頁（blockly／matrix 新增領域與操作，domain_routes_core.js）：不是領域路由就回 null
        const LlmWeb = (typeof module === 'object' && module.exports) ? require('../web/llm_web_core.js') : self.FaLlmWeb;
        const DomApi = (typeof module === 'object' && module.exports) ? require('../core/domain_routes_core.js') : self.FaStudioDomainApi;
        const domainApi = DomApi ? DomApi.createDomainApi({ storage: h.storage, prefsGet: h.prefsGet, prefsSet: h.prefsSet, now: h.now, Asset, Eval: EvalCore, sym: h.sym, domain: h.domain, teacherAI: h.teacherAI, log: (t) => log(t), push: (o) => { if (S.push) S.push(o); } }) : null;

        // 流程總覽與建議（pipeline_routes_core.js，DESIGN §19）：讀真實的 train.log／run.pid（經主行程 studio_run_info）與資產的 eval.json
        // LLM 匯出工具狀態（DESIGN §20.3 第 2 項）：向主行程問（studio_export_tools），節流 30 秒；網頁版問不到就全部視為沒有
        const exportState = { tools: {}, at: -Infinity };
        async function refreshExportTools() {
            if (!LlmExp || now() - exportState.at < 30000) return;
            exportState.at = now();
            const r = await callHost('studio_export_tools', {}, 5000);
            exportState.tools = r && r.ok && r.tools ? r.tools : {};
        }
        const exportCaps = () => (LlmExp ? LlmExp.exportCapsFrom(exportState.tools) : { onnxExport: false, ggufExport: false });
        const pipeApi = PipeRoutes && PipeLib && PipeLive && PipeAdvice ? PipeRoutes.createPipelineApi({ storage: h.storage, now, readRunLog: async (dir) => { const r = await callHost('studio_run_info', { runDir: dir }); return r && r.ok ? r : null; }, exportCaps,Pipeline: PipeLib, Live: PipeLive, Advice: PipeAdvice, LoraManage: PipeManage }) : null;
        async function route(method, u, body) {
            const P = u.pathname, Q = (k) => u.searchParams.get(k) || '';
            body = body || {};
            try {
                if (pipeApi && /^\/api\/(pipeline|advice|lora\/card)/.test(P)) { if (P === '/api/pipeline') await refreshExportTools(); const pr = await pipeApi.route(method, u, body); if (pr) return pr; }
                if (domainApi && /^\/api\/domains?(\/|$)/.test(P)) { const dr = await domainApi.route(method, u, body); if (dr) return dr; }
                if (method === 'GET' && P === '/api/info') {
                    const fs = await fapNote();
                    return ok({ desktop: !!h.desktop, webTrain: !!h.webTrain, storage: fs, kinds: Asset.KINDS.filter((k) => k !== 'llm').map((k) => ({ kind: k, label: KIND_LABEL[k] })), tabs: Layout.TABS, workDir: h.workDir ? await h.workDir() : null, webgpu: !!(h.webgpu && h.webgpu()) });
                }
                if (method === 'GET' && P === '/api/prefs') return ok({ layout: Layout.normalize(((h.prefsGet && h.prefsGet()) || {}).layout) });
                if (method === 'POST' && P === '/api/prefs') {
                    const p = Object.assign({}, h.prefsGet ? h.prefsGet() : {});
                    p.layout = body.reset ? Layout.defaults() : Layout.normalize(body.layout);
                    h.prefsSet(p); return ok({ layout: p.layout });
                }
                // ---- 協作開關（實驗功能，預設關）：偏好存在 prefs.heteroCoop；開啟需要 cudaweb 可用，否則寫原因不生效 ----
                if (P === '/api/hetero/coop' && (method === 'GET' || method === 'POST')) {
                    const cur = HCP.normalize(((h.prefsGet && h.prefsGet()) || {}).heteroCoop);
                    const gpu = h.llmFullGpu ? await h.llmFullGpu().catch((e) => ({ device: null, reason: 'WebGPU 取得失敗：' + String((e && e.message) || e) })) : null;
                    const cudaweb = { available: !!(gpu && gpu.device), reason: gpu && gpu.device ? '' : ((gpu && gpu.reason) || '這個環境沒有 WebGPU 裝置') };
                    if (method === 'GET') return ok({ prefs: cur, canEnable: HCP.canEnable(cudaweb), note: HCP.NOTE, modes: HCP.MODES, shareRange: [HCP.SHARE_MIN, HCP.SHARE_MAX] });
                    const r = HCP.apply(cur, body, cudaweb);
                    if (!r.ok) return bad(409, r.reason);
                    const p = Object.assign({}, h.prefsGet ? h.prefsGet() : {}); p.heteroCoop = r.prefs; h.prefsSet(p);
                    return ok({ prefs: r.prefs, canEnable: HCP.canEnable(cudaweb), note: HCP.NOTE });
                }
                // ---- 資產 ----
                if (method === 'GET' && P === '/api/assets') return ok({ groups: await listAssets(), storage: await fapNote() });
                if (method === 'GET' && P === '/api/asset') {
                    const r = await readAsset(Q('kind'), Q('name')); if (!r) return bad(404, '沒有這個資產');
                    return ok({ readonly: !!r.builtin, manifest: r.asset.manifest, verify: { ok: r.verify.ok, message: r.verify.message || '' }, files: Object.keys(r.asset.files).map((p) => ({ path: p, bytes: r.asset.files[p].length })) });
                }
                if (method === 'GET' && P === '/api/asset-file') {
                    const r = await readAsset(Q('kind'), Q('name')); if (!r) return bad(404, '沒有這個資產'); const f = r.asset.files[Q('path')]; if (!f) return bad(404, '資產裡沒有這個檔案');
                    const head = f.subarray(0, 6000); let text; try { text = dec(head); } catch (_) { text = ''; }
                    return ok({ path: Q('path'), bytes: f.length, truncated: f.length > head.length, text });
                }
                if (method === 'POST' && P === '/api/asset/delete') {
                    if (!body.confirmed) return bad(400, '刪除資產要先確認（confirmed:true）', { needsConfirm: true });
                    if (h.builtin && !(await h.storage.loadManifest(String(body.kind || ''), String(body.name || ''))) && await h.builtin.has(String(body.kind || ''), String(body.name || ''))) return bad(409, '這是內建資產（唯讀，內容來自程式本身），不能刪除');
                    const r = await h.storage.deleteAsset(String(body.kind || ''), String(body.name || '')); log('刪除資產 ' + body.kind + '/' + body.name + '（' + r.removed + ' 個檔案）'); return ok(r);
                }
                // LLM 匯出（DESIGN §25）：工具可用性、開始匯出、看進度；網頁版沒有主行程，照實回報
                if (method === 'GET' && P === '/api/llm/tools') {
                    const r = await callHost('studio_export_tools', {}, 20000); if (!r || r.ok === false) return bad(r && r.notDesktop ? 400 : 502, r && r.error || '工具偵測失敗', { notDesktop: !!(r && r.notDesktop) });
                    const av = LlmExp ? LlmExp.exportAvailability(r.tools || {}) : {};
                    return ok({ tools: r.tools, availability: av, paths: r.paths || null, checkedAt: r.checkedAt });
                }
                if (method === 'POST' && P === '/api/llm/export') {
                    const r = await callHost('studio_llm_export', { format: String(body.format || ''), baseDir: String(body.baseDir || ''), adapterDir: String(body.adapterDir || ''), workDir: String(body.workDir || ''), recipe: String(body.recipe || 'full') }, 60000);
                    if (!r || r.ok === false) return bad(r && r.notDesktop ? 400 : 409, (r && r.error) || '匯出沒有啟動', { notDesktop: !!(r && r.notDesktop), tools: r && r.tools });
                    log('LLM 匯出開始（' + body.format + '）：' + r.workDir); return ok({ jobId: r.jobId, workDir: r.workDir, outDir: r.outDir, steps: r.steps });
                }
                if (method === 'POST' && (P === '/api/llm/export/pause' || P === '/api/llm/export/cancel' || P === '/api/llm/export/resume')) {
                    const op = P === '/api/llm/export/pause' ? 'studio_llm_export_pause' : P === '/api/llm/export/cancel' ? 'studio_llm_export_cancel' : 'studio_llm_export_resume';
                    const r = await callHost(op, { jobId: String(body.jobId || ''), workDir: String(body.workDir || ''), baseDir: String(body.baseDir || ''), adapterDir: String(body.adapterDir || ''), recipe: String(body.recipe || '') }, 30000);
                    if (!r || r.ok === false) return bad(r && r.notDesktop ? 400 : 409, (r && r.error) || '操作沒有成功', { notDesktop: !!(r && r.notDesktop) });
                    log('LLM 匯出：' + (P.split('/').pop()) + (r.state ? '（' + r.state + '）' : '') + (r.jobId ? ' ' + r.jobId : '')); return ok(r);
                }
                // 匯出成功後登錄成 kind:'llm' 資產：部署用的權重（q8／Q8_0）與小檔都是資產的一般檔案（進儲存層，.fatrain 會分片）
                if (method === 'POST' && P === '/api/llm/export/register') {
                    // 桌面版：主行程直接從磁碟登錄（不經渲染程序的 base64 IPC；大檔會超過字串上限）
                    if (h.desktop) {
                        const r = await callHost('studio_llm_register', { jobId: String(body.jobId || ''), name: body.name ? String(body.name) : '' }, 600000);
                        if (!r || r.ok === false) { const msg = (r && r.error) || '登錄失敗'; return bad(/已存在/.test(msg) ? 409 : (r && r.notDesktop ? 400 : 500), msg, { notDesktop: !!(r && r.notDesktop) }); }
                        log('登錄 LLM 資產 llm/' + r.name + '（' + r.files.length + ' 個檔，' + r.bytes + ' 位元組；未進資產：' + (r.excluded.join('、') || '無') + '）');
                        return ok(r);
                    }
                    const b = await callHost('studio_llm_export_bundle', { jobId: String(body.jobId || '') }, 60000);
                    if (!b || b.ok === false) return bad(b && b.notDesktop ? 400 : 409, (b && b.error) || '登錄失敗', { notDesktop: !!(b && b.notDesktop) });
                    if (!h.localReadBytes) return bad(400, '這個環境不能讀本機檔案（網頁版）；請在桌面版登錄，或在桌面版匯出 .fatrain 後匯入');
                    const stamp = new Date(now()).toISOString().replace(/[:.]/g, '-');
                    const name = String(body.name || ('llm-' + b.format + '-' + stamp));
                    if (!Asset.safeName(name)) return bad(400, '名稱不合法：' + name);
                    if (await h.storage.loadManifest('llm', name)) return bad(409, '「' + name + '」已存在（換一個名稱）');
                    const files = {};
                    for (const f of b.files) { const u = await h.localReadBytes(f.path); if (!u) return bad(500, '讀不到 ' + f.path); if (u.length !== f.bytes) return bad(500, '大小與 manifest 不符：' + f.rel); files[f.rel] = u; }
                    const base = (b.source.baseDir || '').split(/[\\/]/).pop() || null, adapter = (b.source.adapterDir || '').split(/[\\/]/).pop() || null;
                    const m = Asset.createManifest({ kind: 'llm', name, files, owner: 'user', base, compat: { base, adapter }, counts: {}, eval: null });
                    m.llm = { format: b.format, quant: b.quant, recipe: b.recipe, excluded: b.excluded };
                    m.counts = { files: Object.keys(files).length, bytes: Object.keys(files).reduce((x, k) => x + files[k].length, 0) };
                    const v = Asset.validateManifest(m); if (!v.ok) return bad(500, '資產 manifest 不合法：' + v.errors.join('；'));
                    const w = await h.storage.saveAsset({ manifest: m, files }); if (!w.ok) return bad(500, w.error || '儲存失敗');
                    log('登錄 LLM 資產 llm/' + name + '（' + Object.keys(files).length + ' 個檔，' + m.counts.bytes + ' 位元組；未進資產：' + (b.excluded.join('、') || '無') + '）' + (w.dataMayBeLost ? '；注意：' + w.warning : ''));
                    return ok({ kind: 'llm', name, files: Object.keys(files), bytes: m.counts.bytes, excluded: b.excluded, dataMayBeLost: !!w.dataMayBeLost, warning: w.warning || '' });
                }
                if (method === 'GET' && P === '/api/llm/use') { const r = await callHost('studio_llm_use_current', {}, 10000); return r && r.ok === false ? bad(502, r.error || '讀取失敗') : ok(r); }
                if (method === 'POST' && P === '/api/llm/use/clear') { const r = await callHost('studio_llm_use_clear', {}, 10000); return r && r.ok === false ? bad(502, r.error || '失敗') : ok(r); }
                if (method === 'POST' && P === '/api/llm/use') {
                    const name = String(body.name || ''); const m = await h.storage.loadManifest('llm', name); if (!m) return bad(404, '沒有這個 llm 資產');
                    if (m.llm && m.llm.format !== 'onnx') return bad(400, 'GGUF 不是桌面版離線模型的格式（只能列出、匯出、下載；要用它請在 llama.cpp 端）');
                    if (!h.desktop) return bad(400, '桌面版才能設為離線模型（網頁版請用「網頁版模型」）');
                    const r = await callHost('studio_llm_use', { name }, 20000);
                    if (!r || r.ok === false) return bad(r && r.notDesktop ? 400 : 409, (r && r.error) || '設定失敗', { notDesktop: !!(r && r.notDesktop) });
                    log('離線模型改用 llm/' + name); return ok(r);
                }
                // 網頁版模型（DESIGN §25）：列出 kind:'llm' 的 ONNX q8 資產；頁內用 onnxruntime-web（h.llmWeb.loadOrt 注入）貪婪解碼
                if (method === 'GET' && P === '/api/llm/web/models') {
                    const items = (await h.storage.listAssets()).filter((x) => x.kind === 'llm');
                    const models = [];
                    for (const it of items) {
                        const m = await h.storage.loadManifest('llm', it.name); if (!m) continue;
                        const fmt = (m.llm && m.llm.format) || '';
                        const files = Object.keys(m.sha256 || {});
                        const tokRel = files.indexOf('tokenizer.json') >= 0 ? 'tokenizer.json' : (files.indexOf('q8/tokenizer.json') >= 0 ? 'q8/tokenizer.json' : '');
                        const wOk = files.indexOf('q8/model_quantized.onnx') >= 0 && !!tokRel;
                        const ready = fmt === 'onnx' && wOk;
                        models.push({ name: it.name, format: fmt, quant: (m.llm && m.llm.quant) || '', bytes: (m.counts && m.counts.bytes) || 0, ready, reason: ready ? '' : (fmt === 'gguf' ? 'GGUF 不在網頁版推論範圍（用 llama.cpp）' : '缺 q8/model_quantized.onnx 或 tokenizer.json') });
                    }
                    return ok({ models, ortAvailable: !!h.llmWeb, desktop: !!h.desktop });
                }
                if (method === 'POST' && P === '/api/llm/web/generate') {
                    if (!h.llmWeb) return bad(400, '這個環境沒有網頁版推論（onnxruntime-web 未注入）；桌面版請用「設為離線模型」');
                    if (!LlmWeb) return bad(500, 'llm_web_core 沒有載入');
                    const name = String(body.name || ''); const prompt = String(body.prompt || '');
                    const maxNew = Math.max(1, Math.min(64, Number(body.maxNew) || 16));
                    if (!prompt) return bad(400, '提示是空的');
                    const r = await h.storage.loadAsset('llm', name); if (!r) return bad(404, '沒有這個 llm 資產');
                    if (!r.verify || !r.verify.ok) return bad(409, '資產雜湊核對不過，不推論：' + ((r.verify && r.verify.message) || ''));
                    if (!r.asset.manifest.llm || r.asset.manifest.llm.format !== 'onnx') return bad(400, '只有 ONNX 格式能在網頁版推論（GGUF 請用 llama.cpp）');
                    const mdl = r.asset.files['q8/model_quantized.onnx'], tokb = r.asset.files['tokenizer.json'] || r.asset.files['q8/tokenizer.json'];
                    if (!mdl || !tokb) return bad(400, '資產缺 q8/model_quantized.onnx 或 tokenizer.json');
                    let tokj; try { tokj = JSON.parse(dec(tokb)); } catch (e) { return bad(400, 'tokenizer.json 不是合法 JSON：' + e.message); }
                    let tok; try { tok = LlmWeb.createTokenizer(tokj); } catch (e) { return bad(400, '分詞器不能用：' + e.message); }
                    const eosIds = (tokj.added_tokens || []).filter((t) => ['<|im_end|>', '<|endoftext|>'].indexOf(t.content) >= 0).map((t) => t.id);
                    const t0 = Date.now();
                    let ort; try { ort = await h.llmWeb.loadOrt(); } catch (e) { return bad(502, '無法載入 onnxruntime-web：' + String((e && e.message) || e)); }
                    S.llmSess = S.llmSess || {};
                    if (!S.llmSess[name]) {
                        try { S.llmSess[name] = await LlmWeb.loadSession(ort, mdl, { executionProviders: ['wasm'] }); } catch (e) { return bad(502, 'ONNX 模型載入失敗：' + String((e && e.message) || e)); }
                    }
                    const loadMs = Date.now() - t0;
                    // 選用：Qwen3 q8 整段 GPU 解碼（設定 qwenGpuDecode，預設關）；準備失敗只記原因，照原路徑生成
                    let gpuDecode = null, gdWhy = '';
                    if (h.llmWeb.gpuDecode && typeof h.llmWeb.gpuDecode.enabled === 'function' && h.llmWeb.gpuDecode.enabled()) {
                        try { gpuDecode = await h.llmWeb.gpuDecode.prepare(mdl); } catch (e) { gdWhy = 'GPU 解碼準備失敗：' + String((e && e.message) || e).slice(0, 300); }
                    }
                    let g; try { g = await LlmWeb.greedyGenerate(ort, S.llmSess[name], tok.encode(prompt), { maxNew, eosIds, layers: 28, kvHeads: 8, headDim: 128, gpuDecode }); } catch (e) { return bad(502, '推論失敗：' + String((e && e.message) || e)); }
                    if (g.gpuDecode && gdWhy) { g.gpuDecode.reason = g.gpuDecode.reason || gdWhy; }
                    log('網頁版推論 llm/' + name + '（' + g.tokens.length + ' token，' + g.stoppedBy + '）');
                    return ok({ name, text: tok.decode(g.tokens), tokens: g.tokens, stoppedBy: g.stoppedBy, loadMs, genMs: Date.now() - t0 - loadMs, gpuDecode: g.gpuDecode ? Object.assign({}, g.gpuDecode, { reason: g.gpuDecode.reason || gdWhy }) : undefined });
                }
                // 下載資產內的一個檔（GGUF 等大檔）：交給主程式的 download（網頁版＝瀏覽器下載；桌面版＝存檔對話框）
                if (method === 'POST' && P === '/api/asset/download') {
                    const r = await readAsset(String(body.kind || ''), String(body.name || '')); if (!r) return bad(404, '沒有這個資產');
                    const f = r.asset.files[String(body.path || '')]; if (!f) return bad(404, '資產裡沒有這個檔案');
                    const base = String(body.path).split('/').pop();
                    await h.download(base, f, 'application/octet-stream'); log('下載 ' + body.kind + '/' + body.name + ' › ' + body.path + '（' + f.length + ' 位元組）');
                    return ok({ file: base, bytes: f.length });
                }
                if (method === 'GET' && P === '/api/llm/export/status') {
                    const r = await callHost('studio_llm_export_status', { jobId: Q('jobId') || '' }, 20000); if (!r || r.ok === false) return bad(r && r.notDesktop ? 400 : 502, r && r.error || '讀取匯出狀態失敗', { notDesktop: !!(r && r.notDesktop) });
                    return ok(r);
                }
                if (method === 'POST' && P === '/api/export') {
                    const r = await readAsset(String(body.kind || ''), String(body.name || '')); if (!r) return bad(404, '沒有這個資產');
                    if (!r.verify.ok) return bad(409, '資產自己的雜湊核對不過，不匯出：' + (r.verify.message || ''), { verify: r.verify });
                    const e = Fatrain.exportAsset(r.asset, {}); if (!e.ok) return bad(500, e.error);
                    await h.download(e.name, e.bytes, 'application/zip'); log('匯出 ' + e.name + '（' + e.size + ' 位元組' + (e.sharded.length ? '，大檔已分片' : '') + '）');
                    return ok({ filename: e.name, bytes: e.size, sharded: e.sharded });
                }
                if (method === 'POST' && P === '/api/import/pick') {
                    const f = await h.pickFile(); if (!f) return ok({ cancelled: true });
                    const r = await Fatrain.importAsset(f.bytes, { storage: h.storage, confirmed: false });
                    if (!r.ok) { log('匯入被拒：' + (r.error || '') + '（' + f.name + '）'); return bad(409, r.error || '匯入失敗', r); }
                    S.pending = { id: 'imp' + (++S.seq), bytes: f.bytes, name: f.name };
                    // LoRA 說明：相容性（會不會被登錄表拒絕）與同名現有資產的版本差異；不是 LoRA 的不給
                    let loraReport = null; const parsed = Fatrain.readAsset(f.bytes, {});
                    if (parsed.ok && parsed.asset.manifest.kind === 'lora') { const mf = parsed.asset.manifest; const existing = await h.storage.loadManifest('lora', mf.name).catch(() => null); loraReport = LoraReg.importReport(mf, { env: await loraEnv(), existing: existing || null }); }
                    return ok(Object.assign({ pendingId: S.pending.id, file: f.name, loraReport }, r));
                }
                if (method === 'POST' && P === '/api/import/confirm') {
                    const pd = S.pending; if (!pd || pd.id !== body.pendingId) return bad(409, '沒有待確認的匯入（可能已取消，請重新選檔）');
                    const r = await Fatrain.importAsset(pd.bytes, { storage: h.storage, confirmed: true, mode: body.mode || 'auto', forkName: body.forkName });
                    if (!r.ok) return bad(409, r.error || '匯入失敗', r);
                    S.pending = null; markImported(r.plan.kind, r.plan.target); log('匯入 ' + r.plan.kind + '/' + r.plan.target + '（' + r.plan.action + '）' + (r.dataMayBeLost ? '，注意：只存在記憶體' : ''));
                    if (S.push) S.push({ type: 'asset_changed' }); return ok(r);
                }
                if (method === 'POST' && P === '/api/import/cancel') { S.pending = null; return ok({}); }
                // ---- 離線訓練器 bundle 往返 ----
                if (method === 'POST' && P === '/api/trainer/snapshot') {
                    if (!h.otExport) return bad(501, '這個版本沒有離線訓練器匯出');
                    const bundle = await h.otExport(); if (!bundle || bundle.ok === false) return bad(500, '離線訓練器匯出失敗：' + ((bundle && (bundle.error || bundle.message)) || ''));
                    const name = String(body.name || 'trainer-' + new Date(now()).toISOString().slice(0, 10));
                    if (!Asset.safeName(name)) return bad(400, '名稱不合法：' + name);
                    const c = Trainer.bundleToAsset(bundle, { name }); if (!c.ok) return bad(500, c.error);
                    if (!body.overwrite && await h.storage.loadManifest('trainer', name)) return bad(409, '「' + name + '」已存在（要覆蓋請帶 overwrite:true）');
                    const w = await h.storage.saveAsset(c.asset, { replace: true }); if (!w.ok) return bad(500, w.error);
                    log('把目前的離線訓練器存成資產 trainer/' + name); if (S.push) S.push({ type: 'asset_changed' }); return ok({ name, write: w, warnings: c.warnings });
                }
                if (method === 'POST' && P === '/api/trainer/apply') {
                    if (!h.otImport) return bad(501, '這個版本沒有離線訓練器匯入');
                    const r = await readAsset('trainer', String(body.name || '')); if (!r) return bad(404, '沒有這個 trainer 資產');
                    const b = Trainer.assetToBundle(r.asset); if (!b.ok) return bad(409, b.error);
                    const res = await h.otImport(b.bundle, { mode: body.mode || 'merge', dry_run: !body.confirmed, confirmed: !!body.confirmed, overwrite: !!body.overwrite });
                    if (body.confirmed) log('把 trainer/' + body.name + ' 套用到離線訓練器');
                    return ok({ applied: !!body.confirmed, result: res });
                }
                // ---- 資料集（先唯讀）／評量 ----
                if (method === 'GET' && P === '/api/datasets') {
                    const out = []; const st0 = await h.storage.listAssets(); for (const it of st0.concat(await builtinItems(st0))) { const r = await readAsset(it.kind, it.name); if (!r) continue; Object.keys(r.asset.files).filter((p) => /^data\//.test(p)).forEach((p) => out.push({ kind: it.kind, name: it.name, path: p, bytes: r.asset.files[p].length, readonly: !!r.builtin })); }
                    return ok({ files: out, note: out.length ? '' : '還沒有任何資產帶資料檔（data/）。把離線訓練器存成資產後這裡會出現 solutions／synonyms 等資料。' });
                }
                // 逐筆編輯（dataset_edit_core.js，DESIGN §22.2 第 3 項）：只能改 data/ 底下 .jsonl／.json；內建資產唯讀；寫回時重算 manifest
                if (method === 'GET' && P === '/api/dataset/rows') {
                    const kind = Q('kind'), name = Q('name'), path = Q('path');
                    if (!DatasetEdit) return bad(501, '這個環境沒有接上逐筆編輯模組');
                    if (!/^data\//.test(path)) return bad(400, '只能看 data/ 底下的檔案');
                    const r = await readAsset(kind, name); if (!r) return bad(404, '沒有這個資產');
                    const f = r.asset.files[path]; if (!f) return bad(404, '資產裡沒有這個檔案');
                    const parsed = DatasetEdit.parseRows(path, dec(f));
                    if (!parsed.ok) return ok({ editable: false, reason: parsed.error, path, bytes: f.length });
                    const pg = DatasetEdit.pageRows(parsed.rows, Q('offset'), Q('limit'));
                    return ok(Object.assign({ editable: !r.builtin && !!r.verify.ok, reason: r.builtin ? '內建資產是唯讀的（內容來自程式本身）；要改請另存成自己的資產' : (r.verify.ok ? '' : '資產的雜湊核對不過，先不編輯：' + (r.verify.message || '')), path, format: parsed.format, bytes: f.length, evalStale: !!r.asset.manifest.eval }, pg));
                }
                if (method === 'POST' && P === '/api/dataset/edit') {
                    const kind = String(body.kind || ''), name = String(body.name || ''), path = String(body.path || ''), op = String(body.op || '');
                    if (!DatasetEdit) return bad(501, '這個環境沒有接上逐筆編輯模組');
                    if (!/^data\//.test(path)) return bad(400, '只能編輯 data/ 底下的檔案');
                    if (op === 'delete' && !body.confirmed) return bad(400, '刪除一筆要先確認（confirmed:true）', { needsConfirm: true });
                    const r = await readAsset(kind, name); if (!r) return bad(404, '沒有這個資產');
                    if (r.builtin) return bad(409, '這是內建資產（唯讀），不能編輯；請另存成自己的資產後再編輯');
                    if (!r.verify.ok) return bad(409, '資產的雜湊核對不過，先不編輯：' + (r.verify.message || ''));
                    const f = r.asset.files[path]; if (!f) return bad(404, '資產裡沒有這個檔案');
                    const parsed = DatasetEdit.parseRows(path, dec(f)); if (!parsed.ok) return bad(409, parsed.error);
                    const res = DatasetEdit.applyEdit(parsed.rows, { op, index: body.index, row: body.row }); if (!res.ok) return bad(400, res.error);
                    const files = Object.assign({}, r.asset.files); files[path] = new TextEncoder().encode(DatasetEdit.serializeRows(parsed.format, res.rows));
                    const mf = r.asset.manifest;
                    const m = Asset.createManifest({ kind, name, files, counts: Object.assign({}, mf.counts), owner: mf.owner, created: mf.created, parent: mf.parent, base: mf.base, compat: mf.compat, eval: mf.eval, extra: mf.extra });
                    const w = await h.storage.saveAsset({ manifest: m, files }, { replace: true }); if (!w.ok) return bad(500, w.error);
                    log('逐筆編輯 ' + kind + '/' + name + ' › ' + path + '：' + op + '（現在 ' + res.rows.length + ' 筆）');
                    if (S.push) S.push({ type: 'asset_changed' });
                    return ok({ total: res.rows.length, op, evalStale: !!mf.eval });
                }
                if (method === 'GET' && P === '/api/eval') {
                    const out = []; const st1 = await h.storage.listAssets(); for (const it of st1) { const m = await h.storage.loadManifest(it.kind, it.name); if (m && m.eval) out.push({ kind: it.kind, name: it.name, eval: m.eval }); } for (const it of await builtinItems(st1)) if (it.eval) out.push({ kind: it.kind, name: it.name, eval: it.eval, builtin: true });
                    const p = prefsObj(); return ok({ implemented: true, kinds: Asset.KINDS.filter((k) => k !== 'llm').map((k) => ({ kind: k, label: KIND_LABEL[k], available: SYMBOLIC.indexOf(k) >= 0 ? !!h.sym : k === 'lora' })), items: out, last: S.evals, gate: Object.assign({}, EvalCore.DEFAULT_GATE, p.evalGate || {}), baseline: p.evalBaseline || {}, models: S.modelEvals || {}, evalGroups: EvalGroups.describeAll({ judge: !!h.judgeCode }) });
                }
                if (method === 'POST' && P === '/api/eval/run') {
                    const kind = String(body.kind || ''); if (Asset.KINDS.indexOf(kind) < 0) return bad(400, '不認得的種類：' + kind); if (kind === 'llm') return bad(400, 'LLM 資產不評量（只能匯出、列出、下載）');
                    if (!h.sym) return bad(501, '這個環境沒有接上評量需要的模組（h.sym）；更新到含 sym 接口的版本');
                    let res; try { res = await evalKind(kind, body.fromAsset); } catch (e) { return bad(409, String((e && e.message) || e)); }
                    S.evals[kind] = res; log('評量 ' + kind + '：' + res.summary.ran + '/' + res.summary.groups + ' 組有跑，退步 ' + res.summary.regressed + '、未過門檻 ' + res.summary.belowGate);
                    if (body.saveBaseline && res.summary.ran) { const np = Object.assign({}, prefsObj()); np.evalBaseline = Object.assign({}, np.evalBaseline); np.evalBaseline[kind] = EvalCore.saveBaseline(res, np.evalBaseline[kind]); h.prefsSet(np); res.baselineSaved = true; }
                    return ok(res);
                }
                // 模型評測：LoRA 與基底在同一批留出題上並排（桌面版由宿主注入 h.modelEval 執行；完整模型現在只回原因）
                if (method === 'POST' && P === '/api/eval/model') {
                    const tg = (body && body.target) || {}; const plan = ModelEval.planTarget(tg); if (!plan.ok) return bad(400, plan.reason);
                    if (!h.modelEval) return bad(501, '這個環境還沒有接上模型評測的執行器（h.modelEval）。LoRA 的留出題評測需要桌面版的原生推論，請在桌面版執行；網頁版目前不能做這個評測。');
                    let out; try { out = await h.modelEval({ target: tg }); } catch (e) { return bad(409, String((e && e.message) || e)); }
                    const cmp = ModelEval.compare(out.base, out.cand); cmp.gate = ModelEval.gateFor(tg, cmp); const rec = { target: tg, ranAt: now(), compare: cmp, base: ModelEval.publicView(out.base), cand: ModelEval.publicView(out.cand) };
                    S.modelEvals = Object.assign({}, S.modelEvals || {}); S.modelEvals[tg.kind + '/' + tg.id] = rec; log('模型評測 ' + tg.kind + '/' + tg.id + '：把關' + (rec.compare.gate.ok ? '通過' : '未通過'));
                    return ok(rec);
                }
                if (method === 'POST' && P === '/api/eval/gate') { const np = Object.assign({}, prefsObj()); const d = Number(body.default); np.evalGate = { default: d >= 0 && d <= 1 ? d : EvalCore.DEFAULT_GATE.default, groups: Object.assign({}, body.groups || {}) }; h.prefsSet(np); return ok({ gate: np.evalGate }); }
                if (method === 'GET' && P === '/api/teacher') { const v = ingestView(); return ok({ implemented: true, canRun: !!h.teacherAI, whyNot: h.teacherAI ? '' : '這個環境沒有接上線上 AI 子任務（h.teacherAI）；桌面版與網頁版都在設定→AI 有線上模型時才能跑老師', tools: Teacher.TOOLS, limits: Teacher.LIMITS, kinds: ['blockly', 'matrix', 'uml', 'lora'], sessions: getTeacher().list(), queue: v.has ? v.requests : null, samples: v.has ? v.samples : 0 }); }
                if (method === 'POST' && P === '/api/teacher/plan') { if (!h.sym) return bad(501, '這個環境沒有接上評量模組（h.sym），無法算缺口'); const r = await getTeacher().plan({ kind: body.kind, goal: body.goal, fromAsset: body.fromAsset, target: body.target, limits: body.limits }); if (!r.ok) return bad(409, r.error); log('老師工作階段 ' + r.session.id + '（' + r.session.kind + '）建立；弱項 ' + (getTeacher().sessions.get(r.session.id).gap.weak.length)); return ok(r); }
                if (method === 'POST' && P === '/api/teacher/run') { const r = await getTeacher().run(String(body.id || ''), { confirmed: !!body.confirmed, previewHash: body.previewHash, model: body.model }); if (r.needsConfirm) return bad(400, r.error, r); if (!r.ok) return bad(409, r.error); log('老師執行完成：' + r.session.state + '，新增 ' + r.session.counts.accepted + ' 筆（尚未寫入資產）'); return ok(r); }
                if (method === 'GET' && P === '/api/teacher/session') { const v = getTeacher().view(Q('id')); return v ? ok({ session: v }) : bad(404, '沒有這個老師工作階段'); }
                if (method === 'POST' && P === '/api/teacher/reject') { const r = getTeacher().reject(String(body.id || ''), String(body.itemId || ''), body.reason); return r.ok ? ok(r) : bad(409, r.error); }
                if (method === 'POST' && P === '/api/teacher/stop') { const r = getTeacher().stop(String(body.id || '')); return r.ok ? ok(r) : bad(404, r.error); }
                if (method === 'POST' && P === '/api/teacher/commit') {
                    const T = getTeacher(); const v = T.view(String(body.id || '')); if (!v) return bad(404, '沒有這個老師工作階段'); const rows = T.rowsToCommit(v.id); if (!rows.length) return bad(409, '沒有可寫入的資料（全部被拒絕、回滾或根本沒新增）');
                    const name = String(body.name || v.target || ''); if (!name || !Asset.safeName(name)) return bad(400, '請填合法的資產名稱（寫入 ' + v.kind + '/名稱 的 data/teacher.jsonl；不會開始訓練）');
                    const ex = await h.storage.loadAsset(v.kind, name); const files = ex ? Object.assign({}, ex.asset.files) : {}; const old = files['data/teacher.jsonl'] ? jsonl(files['data/teacher.jsonl']) : [];
                    const all = old.concat(rows); files['data/teacher.jsonl'] = new TextEncoder().encode(all.map((x) => JSON.stringify(x)).join('\n'));
                    const m = Asset.createManifest({ kind: v.kind, name, files, counts: Object.assign({}, ex ? ex.asset.manifest.counts : {}, { teacher_rows: all.length }), owner: 'user', created: ex ? ex.asset.manifest.created : new Date(now()).toISOString(), parent: ex ? ex.asset.manifest.parent : null, base: ex ? ex.asset.manifest.base : null, compat: ex ? ex.asset.manifest.compat : undefined, eval: ex ? ex.asset.manifest.eval : null, extra: ex ? ex.asset.manifest.extra : undefined });
                    const w = await h.storage.saveAsset({ manifest: m, files }, { replace: true }); if (!w.ok) return bad(500, w.error); log('老師資料寫入 ' + v.kind + '/' + name + '（' + rows.length + ' 筆；沒有開始訓練）'); if (S.push) S.push({ type: 'asset_changed' }); return ok({ written: rows.length, total: all.length, asset: v.kind + '/' + name, note: '已寫入資料集；訓練是另一個動作，請到「訓練」分頁開始。' });
                }
                if (method === 'GET' && P === '/api/log') return ok({ log: S.log.slice(-300) });
                // ---- 運算後端／基準／訓練 ----
                if (method === 'GET' && P === '/api/backends') {
                    const kind = Q('kind') || 'lora';
                    if (!h.desktop) { const bl = kind === 'lora' ? await webBackendList(h) : null; const wt = !!(bl && bl.some((b) => b.id === 'wasm-web' && b.available)); return ok({ desktop: false, kind, symbolic: kind !== 'lora', webTrain: wt, backends: kind === 'lora' ? bl : [{ id: 'cpu-js', available: true, reason: '', note: '只需處理器' }], note: kind === 'lora' && wt ? '' : NOT_DESKTOP }); }
                    const r = await callHost('studio_probe', { kind }, 30000); if (r.ok === false) return bad(502, r.error);
                    // 桌面版也能用頁內 wasm-web：主行程的清單把它列為「由渲染行程執行」的不可用項，這裡用頁內宿主的探測結果取代
                    if (kind === 'lora' && h.webTrain && Array.isArray(r.backends)) { let p; try { p = await h.webTrain.probe(); } catch (e) { p = { available: false, reason: '探測失敗：' + String((e && e.message) || e) }; } const e = Object.assign({ id: 'wasm-web' }, p); const i = r.backends.findIndex((b) => b.id === 'wasm-web'); if (i >= 0) r.backends[i] = e; else r.backends.push(e); if (Array.isArray(e.processors)) { r.backends.push(...e.processors.map((x) => Object.assign({}, x, { planned: false }))); delete e.processors; } r.webTrain = !!p.available; }
                    // cudaweb：主行程的 probe 沒有 GPU 上下文（會說明原因）；渲染行程的執行期才是實際狀態，由 h.cudawebEnvProbe() 取得 backendInfo 後取代。
                    // 判斷與 backend_cudaweb.js 的 probe／layerText 相同（backend_cudaweb 不在渲染行程的 FaStudio 套件裡，所以這裡重寫這段純判斷）。
                    if (kind === 'lora' && h.cudawebEnvProbe && Array.isArray(r.backends)) {
                        let bi = null; let perr = null;
                        try { bi = await h.cudawebEnvProbe(); } catch (e) { perr = String((e && e.message) || e); }
                        const okCw = !!(bi && (bi.deviceReady || (bi.webgl2 && bi.webgl2.available)));
                        const tier = bi && bi.deviceReady ? 'WebGPU（T1）' : 'WebGL2（T3）';
                        const lastL = bi && bi.last ? bi.last.layer : null;
                        const cwEntry = { id: 'cudaweb', available: okCw, reason: okCw
                            ? '可用（能力檔 ' + ((bi && bi.profile) || '未知') + '，目前走 ' + tier + (lastL ? '，最後一次呼叫的層為 ' + lastL : '') + '）；訓練熱點（矩陣乘）已接入，LayerNorm、softmax、AdamW 仍在 CPU'
                            : '沒有可用的 WebGPU 裝置或 WebGL2 上下文（' + (perr || (bi && (bi.probeReason || (bi.webgl2 && bi.webgl2.reason))) || '渲染行程沒有回報 GPU 運算核心') + '）',
                            layer: okCw ? (bi.deviceReady ? 'T1' : 'T3') : null, source: 'renderer' };
                        const ci = r.backends.findIndex((b) => b.id === 'cudaweb'); if (ci >= 0) r.backends[ci] = Object.assign({}, r.backends[ci], cwEntry); else r.backends.push(cwEntry);
                    }
                    const sel = kind === 'lora' ? await callHost('studio_select', { kind }, 30000) : null;
                    return ok(Object.assign({ desktop: true, selection: sel && { chosen: sel.chosen, order: sel.order, needsRebench: sel.needsRebench, reason: sel.reason, source: sel.source } }, r));
                }
                if (method === 'GET' && P === '/api/config') { const r = await callHost('studio_config_get'); return r.ok === false ? bad(502, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/config') { const r = await callHost('studio_config_set', { patch: body.patch }); if (r.ok === false) return bad(502, r.error); log('Studio 設定更新：' + JSON.stringify(body.patch)); return ok(r); }
                if (method === 'POST' && P === '/api/bench/start') { const r = await callHost('studio_bench_start', { kind: body.kind || 'lora', base: body.base }); if (r.ok === false) return bad(r.notDesktop ? 400 : 409, r.error); S.lastBench = r.jobId; log('開始基準測試（' + r.jobId + '）'); return ok(r); }
                if (method === 'POST' && P === '/api/bench/stop') { const r = await callHost('studio_bench_stop', { jobId: body.jobId || S.lastBench }); log('要求停止基準測試'); return ok(r); }
                if (method === 'GET' && P === '/api/bench/status') { const r = await callHost('studio_bench_status', { jobId: Q('jobId') || S.lastBench }); return r.ok === false ? bad(404, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/train/start' && SYMBOLIC.indexOf(String(body.kind || '')) >= 0) {
                    const kind = String(body.kind); const name = String(body.name || ''); if (!name || !Asset.safeName(name)) return bad(400, '請先填一個合法的名稱（不可含斜線或 ..）');
                    if (!h.sym) return bad(501, '這個環境沒有接上符號式訓練需要的模組（h.sym）');
                    const opts = Object.assign({}, body.cfg || {});
                    if (body.fromAsset) { const file = kind === 'uml' ? 'data/pairs.jsonl' : 'data/tasks.jsonl'; const t = await tasksFrom(body.fromAsset, file); if (!t.tasks) return bad(409, '無法取題目：' + t.why); if (kind === 'uml') opts.pairs = t.tasks; else opts.tasks = t.tasks; }
                    const prep = await Sym.prepareTrain(kind, h.sym, opts); if (!prep.ok) { log('符號式訓練沒有啟動（' + kind + '）：' + prep.error, { level: 'error' }); return bad(409, prep.error); }
                    const r = getRunner().start(kind, name, prep, opts); if (!r.ok) return bad(409, r.error);
                    S.lastSym = r.jobId; log('開始 ' + kind + ' 訓練 → ' + kind + '/' + name + '（' + r.total + ' 段）'); return ok(Object.assign({ sym: true }, r));
                }
                // ---- 網頁版頁內訓練（wasm-web）：沒有子行程，由 h.webTrain 在頁面裡跑 ----
                const wantWeb = (b) => !!h.webTrain && (/^(wasm-web|webgpu|webnn-(npu|gpu|cpu))$/.test(String((b && b.backend) || '')) || !h.desktop);
                // 網頁處理器（頁內 WebAssembly）訓練：沒有子行程，由 h.webTrain 在頁面裡跑。桌面版的 Python／GPU 後端不能用時，「自動」會退到這裡（fallback 說明寫進回傳與紀錄）
                const startWeb = async (b, fb) => {
                    const name = String(b.name || ''); if (!name || !Asset.safeName(name)) return bad(400, '請先填一個合法的名稱（不可含斜線或 ..）');
                    const cfg = Object.assign({}, b.cfg || {}); if (/^(webnn-(npu|gpu|cpu)|webgpu)$/.test(String(b.backend || ''))) cfg.processor = String(b.backend); if (fb) { cfg.steps = Number(cfg.steps) > 0 ? cfg.steps : 100; cfg.lr = Number(cfg.lr) > 0 ? cfg.lr : 0.001; }
                    const r = await h.webTrain.start({ name, cfg, resume: !!b.resume, fromAsset: b.fromAsset || cfg.fromAsset });
                    if (!r || r.ok === false) { log('網頁版訓練沒有啟動：' + (r && r.error), { level: 'error' }); return bad(409, (fb ? '桌面版的 Python 後端不能用（' + fb.slice(0, 160) + '），已自動改用網頁處理器，但它也沒有啟動：' : '') + ((r && r.error) || '啟動失敗')); }
                    S.lastTrain = r.jobId; S.webJob = r.jobId; S.webName = name;
                    log((fb ? '桌面版後端不能用（' + fb.slice(0, 120) + '）→ 自動改用網頁處理器 ' : (b.resume ? '網頁版續訓 ' : '網頁版開始訓練 ')) + name + '（' + r.jobId + '，頁內處理器）');
                    return ok(Object.assign({ web: true }, fb ? { fallback: { from: 'cpu-py', to: 'wasm-web', reason: fb, note: '桌面版的 Python／GPU 後端不能用，已自動改用網頁處理器（頁內 WebAssembly，慢但正確、可暫停、可匯出檢查點）。想用桌面版後端：安裝缺少的套件（見「運算後端」的原因）。' } } : {}, r));
                };
                if (method === 'POST' && P === '/api/train/start' && wantWeb(body)) return startWeb(body, null);
                const isWebJob = (id) => !!h.webTrain && !!(S.webJob) && (!id || id === S.webJob || String(id).indexOf('web') === 0);
                if (method === 'GET' && P === '/api/train/status' && isWebJob(Q('jobId') || S.lastTrain)) { const r = await h.webTrain.status(Q('jobId') || S.webJob); return r.ok === false ? bad(502, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/train/pause' && isWebJob(body.jobId || S.lastTrain)) { const r = await h.webTrain.pause(body.jobId || S.webJob); log('網頁版暫停訓練：' + (r.ok ? '已存檢查點 step=' + r.step : r.error)); return r.ok === false ? bad(409, r.error || '暫停失敗', r) : ok(r); }
                if (method === 'POST' && P === '/api/train/stop' && isWebJob(body.jobId || S.lastTrain)) { const r = await h.webTrain.stop(body.jobId || S.webJob); log('網頁版停止訓練'); return ok(r); }
                if (method === 'POST' && P === '/api/train/checkpoint/export') {
                    if (!h.webTrain) return bad(400, '這個環境沒有頁內訓練宿主'); const name = String(body.name || S.webName || ''); if (!name) return bad(400, '請填名稱');
                    const r = await h.webTrain.exportCheckpoint(name); if (!r.ok) return bad(404, r.error); if (!h.download) return bad(501, '這個環境沒有存檔接口'); h.download(r.name, r.bytes, 'application/octet-stream'); log('匯出續訓檢查點 ' + r.name + '（' + r.bytes.length + ' 位元組）'); return ok({ name: r.name, size: r.bytes.length });
                }
                if (method === 'POST' && P === '/api/train/checkpoint/import') {
                    if (!h.webTrain) return bad(400, '這個環境沒有頁內訓練宿主'); if (!h.pickFile) return bad(501, '這個環境沒有檔案挑選器');
                    const f = await h.pickFile(); if (!f) return ok({ cancelled: true }); const nm = String(body.name || String(f.name || '').replace(/\.fackpt$/i, '') || S.webName || 'imported');
                    const r = await h.webTrain.importCheckpoint(f.bytes, nm); if (!r.ok) return bad(409, r.error); S.webName = nm; log('匯入續訓檢查點 → ' + nm + '（step=' + r.step + '）'); return ok(r);
                }
                // ---- 聲音擬合（voicefit）：無梯度演化策略調 Kokoro 語音包，目標是與使用者錄音的聲紋相似度；宿主由 h.voiceFit 提供（沒接上就說明原因）----
                if (P === '/api/voicefit/probe' && method === 'GET') { if (!h.voiceFit) return ok({ available: false, reason: '聲音擬合還沒接上這個環境（h.voiceFit）' }); return ok(await h.voiceFit.probe()); }
                if (P === '/api/voicefit/start' && method === 'POST') { if (!h.voiceFit) return bad(409, '聲音擬合還沒接上這個環境（h.voiceFit）'); const r = await h.voiceFit.start(body); return r && r.ok === false ? bad(409, r.error) : ok(r); }
                if (P === '/api/voicefit/status' && method === 'GET') { if (!h.voiceFit) return ok({ ok: true, state: 'idle' }); return ok(h.voiceFit.status(Q('jobId'))); }
                if (P === '/api/voicefit/stop' && method === 'POST') { if (!h.voiceFit) return ok({ ok: true, state: 'idle' }); return ok(h.voiceFit.stop()); }
                if (method === 'POST' && P === '/api/train/start') {
                    if (!h.desktop) return bad(400, NOT_DESKTOP);
                    const kind = String(body.kind || 'lora');
                    const wd = h.workDir ? await h.workDir() : null; const name = String(body.name || '');
                    if (!name || !Asset.safeName(name)) return bad(400, '請先填一個合法的名稱（不可含斜線或 ..）');
                    const cfg = Object.assign({ base: 'Qwen/Qwen3-0.6B', epochs: 1, batch: 1, accum: 4, seqLen: 256, saveSteps: 50 }, body.cfg || {});
                    if (cfg.datasetRef) { // 從資產挑的資料集（kind/name::data/xxx.jsonl）：讀出內容交給主程序寫成訓練檔
                        const m = /^([a-z]+)\/([^:]+)::(.+)$/.exec(String(cfg.datasetRef)); const ra = m && await readAsset(m[1], m[2]); const fb = ra && ra.asset.files[m[3]];
                        if (!fb) return bad(404, '找不到資料集 ' + cfg.datasetRef); cfg.trainText = dec(fb); cfg.fromAsset = m[1] + '/' + m[2]; delete cfg.trainFile;
                    }
                    if (!cfg.trainFile && !cfg.trainText) return bad(400, '請從清單挑一個資料集，或填訓練資料檔路徑（.jsonl）');
                    if (!cfg.outputDir) { if (!wd) return bad(500, '找不到使用者資料夾，請手動指定輸出資料夾'); cfg.outputDir = wd + '/runs/' + name; }
                    const autoPick = !body.backend || body.backend === 'auto', canWebFb = autoPick && kind === 'lora' && !!h.webTrain;
                    // 自動模式：桌面版沒有任何可用的後端（例如 Python 缺 transformers／peft）→ 直接退到網頁處理器，不要叫使用者先去裝套件
                    if (canWebFb) {
                        const pr = await callHost('studio_probe', { kind }, 30000).catch(() => null);
                        const list = pr && Array.isArray(pr.backends) ? pr.backends : null;
                        if (list && !list.some((x) => x.available)) {
                            const why = list.map((x) => x.id + '：' + String(x.reason || '').slice(0, 100)).join('；');
                            const wp = await h.webTrain.probe().catch(() => null);
                            if (wp && wp.available !== false) return startWeb({ name, cfg: Object.assign({}, cfg, { fromAsset: body.fromAsset || cfg.fromAsset || cfg.trainFile }), resume: !!body.resume, fromAsset: body.fromAsset || cfg.fromAsset || cfg.trainFile }, why);
                        }
                    }
                    const r = await callHost('studio_train_start', { kind, backend: body.backend && body.backend !== 'auto' ? body.backend : undefined, cfg, resume: !!body.resume }, 60000);
                    if (r.ok === false && canWebFb) { // 桌面版啟動失敗（缺套件、找不到模型…）：自動模式再試網頁處理器
                        const wp = await h.webTrain.probe().catch(() => null);
                        if (wp && wp.available !== false) return startWeb({ name, cfg: Object.assign({}, cfg, { fromAsset: body.fromAsset || cfg.fromAsset || cfg.trainFile }), resume: !!body.resume, fromAsset: body.fromAsset || cfg.fromAsset || cfg.trainFile }, String(r.error || '啟動失敗'));
                    }
                    if (r.ok === false) { log('訓練沒有啟動：' + r.error, { level: 'error' }); return bad(409, r.error); }
                    S.lastTrain = r.jobId; log((body.resume ? '續訓 ' : '開始訓練 ') + kind + '/' + name + '（' + r.jobId + '）→ ' + cfg.outputDir); return ok(Object.assign({ outputDir: cfg.outputDir }, r));
                }
                if (method === 'GET' && P === '/api/train/sym-status') return ok(getRunner().status(Q('jobId') || S.lastSym));
                if (method === 'POST' && P === '/api/train/sym-pause') { const r = await getRunner().pause(body.jobId || S.lastSym); log('暫停符號式訓練'); return r.ok === false ? bad(409, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/train/sym-resume') { const r = getRunner().resume(body.jobId || S.lastSym); return r.ok === false ? bad(409, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/train/sym-stop') { const r = getRunner().stop(body.jobId || S.lastSym); log('停止符號式訓練'); return ok(r); }
                if (method === 'GET' && P === '/api/train/status') { const r = await callHost('studio_train_status', { jobId: Q('jobId') || S.lastTrain, tail: 30 }); return r.ok === false ? bad(502, r.error) : ok(r); }
                if (method === 'POST' && P === '/api/train/pause') { const r = await callHost('studio_train_pause', { jobId: body.jobId || S.lastTrain }, 180000); log('暫停訓練：' + (r.ok ? '已存檢查點 step=' + r.step : r.error || r.reason)); return r.ok === false && !r.checkpoint ? bad(409, r.error || r.reason || '暫停失敗', r) : ok(r); }
                // ---- 外部訓練作業（作曲、語音辨識…；ext_job_core.js）：只有桌面版（主行程跑子行程）----
                // ---- llm_full（小型語言模型，全參數）：cudaweb（渲染行程、WebGPU）或 cpu-py（主行程跑 llm_full_cpu.py）。兩條共用同一份工作檔（初始權重、資料列、超參數）----
                // 擴散（畫圖）訓練路由：移植自 diffusers v0.35.2 的 PixArtTransformer2DModel、DDPMScheduler、DDIMScheduler、EMAModel 與官方訓練範例的迴圈。
                // 後端：js-port（JS 移植版，CPU，在本行程）或 cpu-py（主行程跑 python/diffusion_port_job.py，呼叫 vendored diffusers 原樣）。
                // 舊的 cudaweb 顯示卡路徑對擴散不提供（要求時回 409 並說明）；顯示卡請用 js-gpu（WebGPU 移植版，實驗、預設關）。檢查點 v2（diffusers state_dict 鍵名）：cpu-py、js-port、js-gpu 都能存檔與續訓。
                if (P.indexOf('/api/diffusion/') === 0) {
                    const DF = S.diffusion || (S.diffusion = { state: 'idle', backend: null, name: null, records: [], error: null, jobId: null, run: null });
                    // GPU 移植版失敗後「永久退回 CPU」：記在偏好（跨重啟），使用者要重新試要自己清掉 diffusionGpuBroken
                    const gpuBroken = () => S.diffusionGpuBroken || ((h.prefsGet && h.prefsGet()) || {}).diffusionGpuBroken || null;
                    const gpuMarkBroken = (msg) => { S.diffusionGpuBroken = msg; try { if (h.prefsSet) h.prefsSet(Object.assign({}, (h.prefsGet && h.prefsGet()) || {}, { diffusionGpuBroken: msg })); } catch (e) { /* 偏好存不了也不影響本次 */ } };
                    const MAXTOK = DCo.MAXTOK, MAXSTEPS = 12000, GUIDE_DEF = 3, MAXIMG = 128;
                    const ENGINE = DCo.SOURCE.replace('diffusers v0.35.2 ', '') + '（移植自 diffusers v0.35.2）';
                    // base64（檢查點檔案在渲染行程與主行程之間傳遞）；sha256：沒有 Node crypto（瀏覽器）時接上 asset_core 的純 JS 版
                    const b64enc = (u) => { if (typeof Buffer !== 'undefined') return Buffer.from(u).toString('base64'); let o = ''; for (let i = 0; i < u.length; i += 0x8000) o += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(o); };
                    const b64dec = (t) => { if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(t, 'base64')); const b = atob(t), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
                    try { DCo.fingerprintHash({}); } catch (e) { DCo.setSha((u) => Asset.sha256Hex(u)); }
                    // 依圖的邊長挑模型大小（可用 body.model 覆寫 d、heads、L、patch）：8 邊長用小的；16 以上用大一點的
                    const modelFor = (size) => size <= 8 ? { d: 16, heads: 2, L: 2, patch: 2 } : { d: 64, heads: 4, L: 3, patch: 2 };
                    const normSamples = (smp, caps) => {
                        const groups = Array.isArray(smp.groups) && smp.groups.length ? smp.groups.map((g, i) => ({ caption: (caps && caps[i]) || '', images: g.images || [] })) : [{ caption: '', images: smp.images || [] }];
                        return { n: smp.n, H: smp.H, W: smp.W, C: smp.C || 1, ddimSteps: smp.k, finite: smp.finite, guidance: smp.guidance == null ? null : smp.guidance, groups, images: groups[0].images };
                    };
                    const engineInfo = () => ({ engine: ENGINE, device: DF.backend === 'cpu-py' ? '處理器（Python／torch）' : (DF.backend === 'js-gpu' && !DF.gpuFallback) ? '顯示卡（WebGPU，f32；實驗，預設關）' : DF.gpuFallback ? '處理器（JS，Float64；GPU 失敗後永久退回，原因：' + DF.gpuFallback + '）' : '處理器（JS，Float64）', backend: DF.backend, gpuFallback: DF.gpuFallback || null });
                    if (method === 'GET' && P === '/api/diffusion/checkpoints') {
                        if (!h.desktop) return bad(400, NOT_DESKTOP);
                        const r = await callHost('studio_diffusion_ckpts', {}, 20000);
                        return ok(r && r.ok !== false ? r : { runs: [], error: r && r.error });
                    }
                    if (method === 'GET' && P === '/api/diffusion/status') {
                        if (DF.backend === 'cpu-py' && DF.jobId && DF.state === 'running') {
                            const r = await callHost('studio_llmfull_status', { jobId: DF.jobId }, 20000);
                            if (r.ok !== false) { DF.records = r.records || DF.records; DF.state = r.state || DF.state; DF.error = r.error || DF.error; if (r.samples) DF.samples = normSamples(r.samples, DF.promptCaptions); if (r.weights) DF.weights = r.weights; }
                        }
                        const rs = DF.records, keep = rs.length <= 600 ? rs : rs.filter((_, i) => i < 2 || i === rs.length - 1 || i % Math.ceil(rs.length / 600) === 0);
                        return ok(Object.assign({ backend: DF.backend, name: DF.name, state: DF.state, error: DF.error, count: rs.length, records: keep, samples: DF.samples || null, trainImages: DF.trainImages || null, dataKind: DF.dataKind || null, textCond: !!DF.textCond, captions: DF.captions || null, sampleReady: DF.state === 'done' && !!(DF.cfg && (DF.W || DF.weights)) }, engineInfo()));
                    }
                    if (method === 'POST' && P === '/api/diffusion/start') {
                        if (DF.state === 'running') return bad(409, '已有一個擴散訓練在跑，請等它結束');
                        const name = String(body.name || ''); if (!name || !Asset.safeName(name)) return bad(400, '請先填一個合法的名稱（不可含斜線或 ..）');
                        const backend = String(body.backend || 'js-port');
                        if (backend === 'cudaweb') return bad(409, '舊的 cudaweb 顯示卡路徑對擴散模型不提供（WGSL 版改以 js-gpu 提供，實驗、預設關）；請改用 js-port、cpu-py 或 js-gpu。引擎：' + ENGINE);
                        if (backend !== 'js-port' && backend !== 'cpu-py' && backend !== 'js-gpu') return bad(400, '未知的後端：' + backend + '（可選 js-port、cpu-py、js-gpu）');
                        let spec, sampleN = 4, resumeFrom = null, resumeMore = 0, ckptAt = [], trainImages = null, dataKind = 'seeds', captions = null, promptToks = null, promptCaps = null, guidance = GUIDE_DEF, textCond = false;
                        try {
                            const steps = Math.max(1, Math.min(MAXSTEPS, parseInt(body.steps, 10) || 2));
                            sampleN = Math.max(1, Math.min(8, parseInt(body.sampleK, 10) || 4));
                            guidance = body.guidance == null ? GUIDE_DEF : Number(body.guidance); if (!Number.isFinite(guidance) || guidance < 0 || guidance > 20) throw new Error('guidance 必須是 0 到 20 的數字');
                            if (body.opt === 'sgd') throw new Error('移植版用 AdamW（照 diffusers 官方訓練範例），不提供 sgd');
                            const pred = body.pred == null ? 'epsilon' : String(body.pred); if (['epsilon', 'sample', 'v_prediction'].indexOf(pred) < 0) throw new Error('pred 只能是 epsilon、sample 或 v_prediction（diffusers 的 prediction_type）');
                            let cfg = { H: 8, W: 8, C: 1, patch: 2, d: 16, heads: 2, L: 2, T: 100 };
                            const seeds = Array.isArray(body.seeds) && body.seeds.length ? body.seeds.map((x) => Number(x)) : Array.from({ length: steps }, (_, i) => i + 1);
                            if (seeds.some((x) => !Number.isInteger(x) || x < 0)) throw new Error('seeds 必須是非負整數');
                            // 資料來源二選一：images（每張 H×W 灰階或 H×W×3 彩色，值 -0.5 到 0.5，最多 128 張；可再帶 texts：每張一句描述）或 seeds（合成灰階圖樣）
                            let imgs = null, caps = null;
                            if (Array.isArray(body.images) && body.images.length) {
                                if (body.images.length > MAXIMG) throw new Error('images 最多 ' + MAXIMG + ' 張');
                                const len0 = body.images[0] && body.images[0].length;
                                let size = body.size != null ? parseInt(body.size, 10) : ([8, 16, 32].find((z) => len0 === z * z * 3 || len0 === z * z) || 8);
                                if ([8, 16, 32].indexOf(size) < 0) throw new Error('size 只能是 8、16 或 32');
                                const md = Object.assign(modelFor(size), body.model && typeof body.model === 'object' ? body.model : {});
                                if (md.cEvery) throw new Error('每區塊加條件（cEvery）是舊的自設計模型的選項，diffusers 的 PixArt 沒有，已不提供');
                                cfg = Object.assign({ H: size, W: size, C: 1, T: 100 }, { d: md.d, heads: md.heads, L: md.L, patch: md.patch });
                                if (size % cfg.patch || cfg.d % cfg.heads || cfg.d > 128 || cfg.L > 6) throw new Error('model 設定不合理（邊長要能被 patch 整除、d 要能被 heads 整除、d ≤ 128、L ≤ 6）');
                                cfg.C = len0 === cfg.H * cfg.W * 3 ? 3 : 1;
                                const want = cfg.H * cfg.W * cfg.C;
                                imgs = body.images.map((a) => { if (!Array.isArray(a) || a.length !== want || a.some((v) => !Number.isFinite(Number(v)))) throw new Error('images 每張必須是 ' + want + ' 個數字（' + cfg.H + '×' + cfg.W + (cfg.C === 3 ? '×3 彩色' : ' 灰階') + '，-0.5 到 0.5；同一批要一致）'); return Float64Array.from(a, (v) => Math.max(-0.5, Math.min(0.5, Number(v)))); });
                                dataKind = 'images';
                                if (Array.isArray(body.texts)) {
                                    if (body.texts.length !== imgs.length) throw new Error('texts 要和 images 一樣多（' + imgs.length + ' 筆；沒有描述的填空字串）');
                                    caps = body.texts.map((x) => String(x == null ? '' : x).trim());
                                    if (caps.some((x) => x)) { textCond = true; cfg.textCond = true; cfg.Tt = MAXTOK; }
                                }
                            } else {
                                const uniq = Array.from(new Set(seeds)).slice(0, 64);
                                imgs = uniq.map((sd) => DCo.synthGray(sd, cfg.H, cfg.W));
                            }
                            captions = caps;
                            trainImages = imgs.slice(0, 4).map((a) => Array.from(a, (v) => Math.round(v * 10000) / 10000));
                            if (textCond) {
                                const uniq = []; caps.forEach((c) => { if (c && uniq.indexOf(c) < 0) uniq.push(c); });
                                promptCaps = uniq.slice(0, 4); promptToks = promptCaps.map((c) => DCo.encodeText(c, MAXTOK)); sampleN = Math.max(1, Math.min(4, parseInt(body.sampleK, 10) || 2));
                            }
                            const lr = body.lr != null ? Number(body.lr) : (cfg.d <= 16 ? 1e-3 : 3e-4);
                            if (!Number.isFinite(lr) || lr <= 0) throw new Error('lr 必須是正數');
                            const batch = Math.max(1, Math.min(16, parseInt(body.batch, 10) || Math.min(8, imgs.length)));
                            spec = { cfg: cfg, lr: lr, pred: pred, batch: batch, imgs: imgs, caps: caps, steps: steps, schedule: body.schedule === 'cos' ? 'cos' : null, drop: textCond ? 0.1 : 0 };
                        } catch (e) { return bad(400, String((e && e.message) || e)); }
                        const reset = () => { DF.records = []; DF.error = null; DF.samples = null; DF.trainImages = trainImages; DF.dataKind = dataKind; DF.textCond = textCond; DF.captions = captions; DF.promptCaptions = promptCaps; DF.cfg = spec.cfg; DF.pred = spec.pred; DF.W = null; DF.weights = null; DF.guidance = guidance; };
                        if (body.resumeFrom) { resumeFrom = String(body.resumeFrom); resumeMore = parseInt(body.more, 10) || 0; if (resumeMore <= 0) return bad(400, '續訓要再訓練的步數 more 必須是正整數'); }
                        if (Array.isArray(body.ckptAt)) ckptAt = body.ckptAt.map((x) => parseInt(x, 10)).filter((x) => x > 0);
                        if (backend === 'js-port' || backend === 'js-gpu') {
                            // GPU 移植版（實驗、預設關）：要有 WebGPU 裝置；沒有或曾經失敗過（永久退回）就說明並照 CPU 移植版跑，不默默假裝
                            let gpu = null, gpuNote = null;
                            if (backend === 'js-gpu') {
                                if (gpuBroken()) gpuNote = '先前 GPU 移植版失敗過，已永久退回 CPU 移植版：' + gpuBroken();
                                else if (!DCo.gpuAvailable()) gpuNote = '這個環境沒有載入 GPU 移植版模組';
                                else { const G = h.llmFullGpu ? await h.llmFullGpu() : null; if (!G || !G.device) gpuNote = (G && G.reason) || '這個環境沒有 WebGPU 裝置（需要在渲染行程裡執行）'; else gpu = { dev: G.device }; }
                                if (!gpu) { DF.gpuFallback = gpuNote; }
                            }
                            if ((resumeFrom || ckptAt.length) && !h.desktop) return bad(400, NOT_DESKTOP);
                            const jobJ = { cfg: spec.cfg, lr: spec.lr, batch: spec.batch, pred: spec.pred, drop: spec.drop, steps: resumeFrom ? resumeMore : spec.steps, seed: 7, emaDecay: 0.999, clip: 1, wd: 0.01, schedule: spec.schedule, dtype: backend === 'js-gpu' ? 'float32' : 'float64' };
                            const fieldsJ = DCo.fingerprintFields(jobJ);
                            const tr = DCo.createTrainer({ cfg: spec.cfg, seed: 7, lr: spec.lr, batch: spec.batch, pred: spec.pred, imgs: spec.imgs, caps: spec.caps, drop: spec.drop, steps: spec.steps, schedule: spec.schedule, emaDecay: 0.999, clip: 1, wd: 0.01 });
                            // 續訓：從主行程讀檢查點（diffusers state_dict 鍵名；本行程寫的另帶 Float64 精確副檔，續訓與不中斷逐位相同）
                            let target = spec.steps;
                            if (resumeFrom) {
                                const rd = await callHost('studio_diffusion_ckpt_read', { dir: resumeFrom }, 60000);
                                if (rd.ok === false) return bad(409, rd.error);
                                try {
                                    const files = {}; Object.keys(rd.files).forEach((fn) => { files[fn] = b64dec(rd.files[fn]); });
                                    if (rd.ckpt.cursor && rd.ckpt.cursor.lines !== spec.imgs.length) throw new Error('資料拒絕續訓：檢查點記錄 ' + rd.ckpt.cursor.lines + ' 張圖，目前是 ' + spec.imgs.length + ' 張');
                                    DCo.restoreInto(tr, { ckpt: rd.ckpt, files: files }, fieldsJ);
                                } catch (e) { return bad(409, String((e && e.message) || e)); }
                                target = tr.step + resumeMore; tr.steps = target;
                            }
                            DF.state = 'running'; DF.backend = backend; DF.name = name; DF.jobId = null; reset(); DF.gpuFallback = backend === 'js-gpu' && !gpu ? gpuNote : null;
                            const every = h.desktop ? Math.max(1, Math.floor(target / 10)) : 0;
                            const saveCkpt = async (tag) => {
                                if (gpu) await DCo.gpuSync(tr, gpu);
                                const pk = DCo.packCkpt(tr, fieldsJ, null), files = {}; Object.keys(pk.files).forEach((fn) => { files[fn] = b64enc(pk.files[fn]); });
                                const w = await callHost('studio_diffusion_ckpt_write', { name: name, tag: tag, ckpt: pk.ckpt, files: files }, 120000);
                                if (w.ok === false) throw new Error('存檢查點失敗：' + w.error);
                                if (w.dir) DF.ckptDir = String(w.dir).replace(/[\\/][^\\/]*$/, '');
                            };
                            DF.run = (async () => {
                                while (tr.step < target) {
                                    const t0 = Date.now(); let r;
                                    if (gpu) {
                                        try { r = await DCo.trainStepGpu(tr, gpu); }
                                        catch (e) {
                                            // GPU 失敗：永久退回 CPU 移植版。主機狀態退回上次 sync 的快照，那幾步在 CPU 重跑（記錄也截回）
                                            gpuMarkBroken(String((e && e.message) || e)); DF.gpuFallback = gpuBroken();
                                            const back = DCo.gpuRestore(tr, gpu); gpu = null; DF.records = DF.records.filter((x) => x.step <= back);
                                            log('擴散（js-gpu）失敗，永久退回 CPU 移植版（從第 ' + back + ' 步重跑）：' + DF.gpuFallback, { level: 'warn' });
                                            r = DCo.trainStep(tr);
                                        }
                                    } else r = DCo.trainStep(tr);
                                    DF.records.push({ step: r.step, loss: r.loss, ms: Date.now() - t0 });
                                    if (h.desktop && (r.step === target || ckptAt.indexOf(r.step) >= 0 || (every && r.step % every === 0))) await saveCkpt((r.step === target ? 'fin_' : ckptAt.indexOf(r.step) >= 0 ? 'fix_' : 'auto_') + String(r.step).padStart(8, '0'));
                                    await new Promise((res) => setTimeout(res, 0));   // 讓出事件圈，狀態查詢才能回應
                                }
                                // 訓練後用 EMA 權重（diffusers 官方範例的取樣慣例）取樣：DDIM 十步；有文字就對每個訓練描述各畫 sampleN 張（引導係數 guidance），沒有文字就畫 sampleN 張不依文字的
                                if (gpu) await DCo.gpuSync(tr, gpu);
                                const sm = DCo.sample(tr.ema.shadow, spec.cfg, { steps: 10, n: sampleN, seed: 3, guidance: guidance, prompts: promptToks, pred: spec.pred });
                                DF.samples = normSamples(Object.assign({}, sm, { groups: sm.groups }), promptCaps); DF.samples.guidance = textCond ? guidance : null;
                                DF.W = tr.ema.shadow; DF.state = 'done';
                            })().catch((e) => { DF.state = 'error'; DF.error = String((e && e.message) || e); log('擴散（js-port）失敗：' + DF.error, { level: 'error' }); });
                            log('擴散（' + backend + '，' + ENGINE + '）開始：' + name + '，' + (resumeFrom ? '從檢查點續訓再 ' + resumeMore + ' 步' : spec.steps + ' 步') + (textCond ? '，有文字條件' : ''));
                            return ok(Object.assign({ started: true, backend: backend, steps: spec.steps, textCond: textCond, resumeFrom: resumeFrom, resumeMore: resumeMore }, engineInfo()));
                        }
                        // cpu-py：工作檔交給主行程（llm_full_cpu.py 的 diffusion 區塊 → diffusion_port_job.py）；訓練後送回 EMA 與原始權重（diffusers 鍵名），之後的取樣（/api/diffusion/sample）在本行程用移植版做
                        if (!h.desktop) return bad(400, NOT_DESKTOP);
                        const jobD = { cfg: spec.cfg, lr: spec.lr, batch: spec.batch, pred: spec.pred, drop: spec.drop, steps: resumeFrom ? resumeMore : spec.steps, seed: 7, emaDecay: 0.999, clip: 1, wd: 0.01, schedule: spec.schedule, dtype: 'float32' };
                        const fields = DCo.fingerprintFields(jobD);
                        const dj = Object.assign({}, jobD, { src: { imgs: spec.imgs.map((a) => Array.from(a)), caps: spec.caps }, fingerprint_canon: DCo.canon(fields), sample: { k: 10, n: sampleN, seed: 3, guidance: guidance, prompts: promptToks }, emit_weights: true, ckpt_at: ckptAt });
                        const r = await callHost('studio_llmfull_start', { name, job: { diffusion: dj, steps: spec.steps, cfg: spec.cfg, lr: spec.lr, wd: 0, clip: 1, seed: 7 }, rows: [], masks: null, initB64: null, resumeJobId: null, diffusionResumeFrom: resumeFrom, diffusionMore: resumeMore }, 60000);
                        if (r.ok === false) return bad(409, r.error);
                        DF.state = 'running'; DF.backend = 'cpu-py'; DF.name = name; DF.jobId = r.jobId; DF.ckptDir = r.ckptDir || null; reset();
                        log('擴散（cpu-py，vendored diffusers）開始：' + name + '，' + (resumeFrom ? '從檢查點續訓再 ' + resumeMore + ' 步' : spec.steps + ' 步') + (textCond ? '，有文字條件' : ''));
                        return ok(Object.assign({ started: true, backend: 'cpu-py', jobId: r.jobId, steps: spec.steps, textCond: textCond, ckptDir: r.ckptDir || null, resumeFrom: resumeFrom, resumeMore: resumeMore }, engineInfo()));
                    }
                    // 訓練後輸入一句話取樣：text 空白＝不用文字；模型沒用文字訓練時，文字被忽略並說明（退回不依文字）。兩個後端都用移植版（JS）對 EMA 權重取樣。
                    if (method === 'POST' && P === '/api/diffusion/sample') {
                        if (DF.state !== 'done' || !DF.cfg) return bad(409, '還沒有訓練好的模型：請先完成一次畫圖訓練');
                        const textsIn = Array.isArray(body.texts) ? body.texts.slice(0, 16).map((x) => String(x == null ? '' : x).trim()) : null;
                        const text = textsIn ? textsIn[0] || '' : String(body.text == null ? '' : body.text).trim();
                        const w = body.guidance == null ? GUIDE_DEF : Number(body.guidance); if (!Number.isFinite(w) || w < 0 || w > 20) return bad(400, 'guidance 必須是 0 到 20 的數字');
                        const n = Math.max(1, Math.min(8, parseInt(body.n, 10) || 4)), seed = Number.isInteger(Number(body.seed)) ? Math.max(0, Number(body.seed)) : 3;
                        const useText = !!(DF.cfg.textCond && text), tok = useText ? DCo.encodeText(text, MAXTOK) : null;
                        const promptList = textsIn ? textsIn.map((x) => (DF.cfg.textCond && x) ? DCo.encodeText(x, MAXTOK) : []) : (tok ? [tok] : null);
                        let W = DF.W;
                        if (!W) {
                            if (!DF.weights || !DF.weights.ema) return bad(409, '取樣不可用：訓練後的權重還沒送回來');
                            try { W = DF.W = DCo.loadStateDict(DF.weights.ema, DF.cfg); } catch (e) { return bad(500, '載入權重失敗：' + String((e && e.message) || e)); }
                        }
                        let groups;
                        try { groups = DCo.sample(W, DF.cfg, { steps: 10, n: n, seed: seed, guidance: w, prompts: promptList, pred: DF.pred }).groups; } catch (e) { return bad(500, '取樣失敗：' + String((e && e.message) || e)); }
                        const rnd4 = (a) => a.map((v) => Math.round(v * 10000) / 10000);
                        return ok(Object.assign({ groups: textsIn ? groups.map((g, i) => ({ text: textsIn[i], images: g.images.map(rnd4) })) : undefined, images: groups[0].images.map(rnd4), H: DF.cfg.H, W: DF.cfg.W, C: DF.cfg.C || 1, guidance: w, n: n, seed: seed, text: text, textUsed: useText, textCond: !!DF.cfg.textCond, note: !DF.cfg.textCond && text ? '這次訓練的資料沒有文字，所以文字被忽略，畫的是不依文字的圖。' : null }, engineInfo()));
                    }
                    return bad(404, '沒有這個擴散路由');
                }
                if (P.indexOf('/api/llmfull/') === 0) {
                    const LF = S.llmfull || (S.llmfull = { backend: null, name: null, state: 'idle', error: null, records: [], ckpt: null, checkpoint: null, jobId: null, run: null });
                    // A1 能力查詢：引導入口的 MoE 標示依這裡的旗標（cpuPy＝cpu-py 路由已接；cudaweb＝cudaweb 的 MoE 裝置路徑已接，目前 false）
                    if (method === 'GET' && P === '/api/llmfull/capabilities') return ok({ moe: { cpuPy: true, cudaweb: false }, diffusion: { cpuPy: true, jsPort: true, jsGpu: DCo.gpuAvailable() && !(S.diffusionGpuBroken || ((h.prefsGet && h.prefsGet()) || {}).diffusionGpuBroken), jsGpuDefault: false, jsGpuNote: '顯示卡（WebGPU）移植版：實驗、預設關、f32；整步一次提交、狀態常駐，D64×3 區塊×批次 8 約比 CPU 移植版快 8–9 倍、小設定只是持平（見 js-gpgpu CHANGELOG 1.11.0）；可存檔續訓；失敗會永久退回 CPU 移植版', cudaweb: false, cudawebReason: '舊的 cudaweb 路徑不提供；顯示卡請用 js-gpu（WGSL 移植版，實驗、預設關）', engine: DCo.SOURCE.replace('diffusers v0.35.2 ', '') + '（移植自 diffusers v0.35.2）', textCond: true, guidance: true, maxStepsPerRun: 12000, cumulativeByResume: true, resumeCpuPy: true, resumeJsPort: true } });
                    if (method === 'GET' && P === '/api/llmfull/status') {
                        if (LF.backend === 'cpu-py' && LF.jobId && LF.state === 'running') { const r = await callHost('studio_llmfull_status', { jobId: LF.jobId }, 20000); if (r.ok !== false) { LF.records = r.records || LF.records; LF.state = r.state || LF.state; LF.error = r.error || LF.error; LF.ckpt = r.ckpt || LF.ckpt; } }
                        return ok({ backend: LF.backend, name: LF.name, state: LF.state, error: LF.error, records: LF.records.slice(-500), ckpt: LF.ckpt, selection: LF.selection || null });
                    }
                    if (method === 'POST' && P === '/api/llmfull/start') {
                        if (LF.state === 'running' || LF.state === 'selecting') return bad(409, '已有一個 llm_full 訓練在跑（或正在選後端），請等它結束');
                        const name = String(body.name || ''); if (!name || !Asset.safeName(name)) return bad(400, '請先填一個合法的名稱（不可含斜線或 ..）');
                        let backend = String(body.backend || 'cudaweb');
                        if (backend !== 'cudaweb' && backend !== 'cpu-py' && backend !== 'auto') return bad(400, '未知的後端：' + backend + '（可選 auto、cudaweb、cpu-py）');
                        // 全有或全無：cudaweb 的覆蓋表不完整時寫明缺項、不退回（型態登錄的閘門）
                        const gate = TypesM.cudawebGate('llm_full', 'dense', CovM);
                        // 續訓一律沿用檢查點的後端（兩後端數值不逐位相同，中途換後端會破壞續訓的逐位一致）
                        if (body.resume && backend === 'auto') backend = LF.backend || 'cudaweb';
                        if (backend === 'cudaweb' && !gate.listed) return bad(409, '不能用 cudaweb：' + gate.reason);
                        // cpu-py 續訓：沿用上一個 cpu-py 作業的檢查點（主行程保管），後端必須與上一次相同
                        if (body.resume && backend === 'cpu-py' && LF.backend !== 'cpu-py') return bad(409, '上一次訓練不是 cpu-py，不能用 cpu-py 續訓（續訓要沿用同一後端）');
                        if (body.resume && backend === 'cpu-py' && !LF.jobId) return bad(409, '沒有可續訓的 cpu-py 作業（先跑完一次 cpu-py 訓練）');
                        // 協作（cudaweb＋cpu-py）：開關＝請求的 coop.enabled，沒有就用已存的偏好（預設關）。自動模式不含協作（只留 A）。
                        // 只有硬條件會擋（缺後端、缺 WebGPU、沒有桌面版主行程），都附具體原因；沒有傳輸成本比例閘門。
                        const coopPref = HCP.normalize(((h.prefsGet && h.prefsGet()) || {}).heteroCoop);
                        const coopReq = body.coop && typeof body.coop === 'object' ? body.coop.enabled === true : coopPref.enabled === true;
                        const coopBatch = body.coop && body.coop.batch != null ? Number(body.coop.batch) : 4;
                        if (coopReq) {
                            if (backend === 'auto') return bad(409, '協作不在自動選擇的候選內（自動只在 cudaweb 與 cpu-py 之間選）；請手動選 cudaweb 再開啟協作');
                            if (backend !== 'cudaweb') return bad(409, '協作需要 cudaweb 當 GPU 那一側；目前後端是 ' + backend);
                            if (!h.desktop) return bad(409, '協作需要桌面版（cpu-py 工作者在主行程）：' + NOT_DESKTOP);
                            if (!Number.isInteger(coopBatch) || coopBatch < 2) return bad(400, '協作的每步序列數 batch 必須是 ≥ 2 的整數（只有一個序列無法切給兩邊）');
                        }
                        let job, data, init;
                        try {
                            job = LFD.makeJob({ cfg: body.cfg || {}, lr: body.lr, wd: body.wd, clip: body.clip, steps: body.steps, seed: body.seed });
                            // P2：body.rows＝預訓練讀取器已打包好的窗口（長 T+1）；否則照舊從 trainText 打包
                            if (Array.isArray(body.rows)) data = { rows: LFD.validateRows(body.rows, job.cfg.T, job.cfg.V), skipped: 0, lines: body.rows.length };
                            else data = LFD.rowsFromJsonl(String(body.trainText || ''), job.cfg.T, job.cfg.V);
                            // A1：MoE 路由（body.moe＝{experts, k, aux}）：路由與 3D 專家權重的初始化；沒有 moe → 密集路徑（不變）
                            if (body.moe) { job.moe = LFD.validateMoe(body.moe); init = LFD.makeMoeInit(job.cfg, job.seed, body.moe); }
                            else init = LFD.makeInit(job.cfg, job.seed);
                        } catch (e) { return bad(400, String((e && e.message) || e)); }
                        if (!Array.isArray(body.rows) && !String(body.trainText || '').trim()) return bad(400, '請提供訓練資料（每行一筆 messages 或 text 的 jsonl）');
                        if (!data.rows.length) return bad(400, '資料沒有可用的列（共 ' + data.lines + ' 行，略過 ' + data.skipped + ' 行）');
                        // B3：VLM 路由（資料行帶 "image" 種子）＝最小視覺編碼器＋LM 前置嵌入、合成影像；只走手動選的 cudaweb 或 cpu-py，不走協作與自動選擇。
                        // 沒有 image 的資料行走原本的密集路徑（不變）。
                        // A1：MoE 只接 cpu-py（cudaweb 的 MoE 裝置路徑尚未接上整步，不假裝可用）；不與 VLM、協作、自動選擇同時用
                        if (job.moe) {
                            if (backend === 'cudaweb') return bad(409, 'cudaweb 尚未接上 MoE 路由（每層 MLP 換成 MoE 裝置路徑還沒完成）；請改選 cpu-py');
                            if (backend === 'auto') return bad(409, 'MoE 路由請手動選 cpu-py（自動選擇不含 MoE）');
                            if (coopReq) return bad(409, 'MoE 路由目前不接協作（只跑單一後端）');
                            if (Array.isArray(data.images) && data.images.some((x) => x != null)) return bad(409, 'MoE 與 VLM 目前不能同時用');
                        }
                        const visionOn = !Array.isArray(body.rows) && Array.isArray(data.images) && data.images.some((x) => x != null);
                        if (visionOn) {
                            if (backend === 'auto') return bad(409, 'VLM 路由請手動選 cudaweb 或 cpu-py（自動選擇不含 VLM）');
                            if (coopReq) return bad(409, 'VLM 路由目前不接協作（只跑單一後端）');
                            const vis = VCo.visionCfg({ de: 12, d: job.cfg.d });
                            job.vision = { H: vis.H, W: vis.W, C: vis.C, patch: vis.patch, P: vis.P, pd: vis.pd, de: vis.de, d: job.cfg.d, enc: VCo.encInit(77, vis), images: data.images.map((x) => (x == null ? 0 : x)) };
                        }
                        if (body.resume && backend !== 'cpu-py' && !LF.checkpoint) return bad(409, '沒有可續訓的檢查點（先跑完一次訓練）');
                        // P2：續訓時，讀取器的起點窗口數必須等於檢查點的 next_batch（兩邊位置一致才接得上）
                        if (body.resume && body.dataStart && LF.checkpoint && Number(body.dataStart.windows) !== Number(LF.checkpoint.ckpt.next_batch)) return bad(409, '讀取位置與檢查點不一致：讀取器窗口 ' + body.dataStart.windows + '，檢查點 next_batch ' + LF.checkpoint.ckpt.next_batch);
                        const note = { rows: data.rows.length, skipped: data.skipped, lines: data.lines, steps: job.steps, seed: job.seed, rowsWindow: job.cfg.T + 1 };
                        // 損失遮罩（messages 資料只計助理回覆）：cudaweb 的 GPU 步還沒有忽略標籤（需 js-gpgpu 上游），不能靜默忽略遮罩。
                        // 只有真的有被遮的位置（至少一個 0）才算有遮罩；全 1 等同沒有遮罩（text 資料就是全 1）
                        // 遮罩在 cudaweb 的 GPU 整步內以「逐列乘 0／1」實作（full_param_step_device.js）。協作路徑尚未接遮罩，有遮罩時明確擋下。
                        const hasMask = Array.isArray(data.masks) && !Array.isArray(body.rows) && data.masks.some((mk) => mk.some((x) => x === 0));
                        if (hasMask && coopReq) return bad(409, '協作路徑尚未接上損失遮罩（協作的分派還沒帶遮罩）；請關閉協作，或改用不含遮罩的資料');
                        // 自動模式：新訓練才做短暫試跑（各後端 LFA.TRIAL 步、去冷啟動取中位數），結果依（規模、GPU、版本）快取；手動指定的後端不經這裡
                        let selection = null;
                        if (backend === 'auto') {
                            const sleepMs = (ms) => new Promise((res) => setTimeout(res, ms));
                            const autoCache = LF.autoCache || (LF.autoCache = LFA.createCache());
                            const autoSelect = async () => {
                                const aT0 = Date.now();
                                const gpu = h.llmFullGpu ? await h.llmFullGpu().catch((e) => ({ device: null, reason: 'WebGPU 取得失敗：' + String((e && e.message) || e) })) : null;
                                const gpuMs = Date.now() - aT0;
                                const gpuKey = gpu && gpu.device ? String(gpu.info || 'webgpu') : 'none';
                                const verRaw = typeof h.appVersion === 'function' ? await h.appVersion().catch(() => null) : h.appVersion;
                                const key = LFA.makeKey({ cfg: job.cfg, gpu: gpuKey, version: verRaw || 'unknown' });
                                const hit = autoCache.get(key);
                                if (hit) return Object.assign({}, hit.decision, { cached: true, key: key, trials: hit.trials, at: hit.at });
                                const trials = {};
                                let cpHostTiming = null;
                                // cudaweb 試跑（閘門未通過或沒有 WebGPU 就不試，寫明原因）
                                if (!gate.listed) trials.cudaweb = { ok: false, ms: null, reason: '型態閘門未通過：' + gate.reason, samples: [] };
                                else if (!gpu || !gpu.device) trials.cudaweb = { ok: false, ms: null, reason: 'cudaweb 不可用：' + ((gpu && gpu.reason) || '這個環境沒有 WebGPU 裝置'), samples: [] };
                                else {
                                    try {
                                        const samples = [];
                                        const cwT0 = Date.now();
                                        await LFR.runCudaweb({
                                            job: Object.assign({}, job, { steps: LFA.TRIAL }), rows: data.rows, nn: gpu.nn, device: gpu.device, cfg: job.cfg, init,
                                            fullParamStep: gpu.fullParamStep, makeResidentState: gpu.makeResidentState, readResident: gpu.readResident, loadResident: gpu.loadResident,
                                            onStep: (rec) => { samples.push(rec.ms); }, saveCheckpoint: false, resumeCkpt: null,
                                            sha256: (b) => Asset.sha256Hex(b instanceof Uint8Array ? b : new Uint8Array(b)), encodeTensors: CKC.encodeTensors, decodeTensors: CKC.decodeTensors,
                                        });
                                        const med = LFA.medianWarm(samples);
                                        trials.cudaweb = med === null ? { ok: false, ms: null, reason: '試跑沒有產生步時資料', samples: samples, wallMs: Date.now() - cwT0 } : { ok: true, ms: med, reason: null, samples: samples, wallMs: Date.now() - cwT0 };
                                    } catch (e) { trials.cudaweb = { ok: false, ms: null, reason: 'cudaweb 試跑失敗：' + String((e && e.message) || e), samples: [], wallMs: null }; }
                                }
                                // cpu-py 試跑（主行程的 llm_full_cpu.py，同一份工作檔，只跑 TRIAL 步）
                                if (!h.desktop) trials.cpuPy = { ok: false, ms: null, reason: 'cpu-py 不可用：' + NOT_DESKTOP, samples: [] };
                                else {
                                    try {
                                        const cpT0 = Date.now();
                                        const r = await callHost('studio_llmfull_start', { name: name + '-trial', job: Object.assign({}, job, { steps: LFA.TRIAL }), rows: data.rows, initB64: initB64Of(init) }, 60000);
                                        const cpSpawnMs = Date.now() - cpT0;
                                        cpHostTiming = r.timing || null;
                                        if (r.ok === false) throw new Error(r.error || 'cpu-py 試跑啟動失敗');
                                        if (!r.jobId) throw new Error('cpu-py 試跑啟動失敗：主行程沒有回傳 jobId');
                                        const samples = []; let st = null; const t0 = Date.now();
                                        for (;;) {
                                            st = await callHost('studio_llmfull_status', { jobId: r.jobId }, 20000);
                                            if (st && st.state === 'done') break;
                                            if (st && st.state === 'error') throw new Error(st.error || 'cpu-py 試跑失敗');
                                            if (!st || (st.state !== 'running' && st.state !== 'starting')) throw new Error('cpu-py 試跑狀態不明：' + JSON.stringify(st || null).slice(0, 120));
                                            if (Date.now() - t0 > 20 * 60 * 1000) throw new Error('cpu-py 試跑逾時（超過 20 分鐘）');
                                            await sleepMs(500);
                                        }
                                        (st.records || []).forEach((rec) => { if (typeof rec.ms === 'number') samples.push(rec.ms); });
                                        const med = LFA.medianWarm(samples);
                                        trials.cpuPy = med === null ? { ok: false, ms: null, reason: '試跑沒有產生步時資料', samples: samples, wallMs: Date.now() - cpT0, spawnMs: cpSpawnMs } : { ok: true, ms: med, reason: null, samples: samples, wallMs: Date.now() - cpT0, spawnMs: cpSpawnMs };
                                    } catch (e) { trials.cpuPy = { ok: false, ms: null, reason: 'cpu-py 試跑失敗：' + String((e && e.message) || e), samples: [], wallMs: null }; }
                                }
                                const decision = LFA.decide(trials.cudaweb, trials.cpuPy);
                                const at = Date.now();
                                // 等待時間分解（量測用）：gpu 取得、cudaweb 試跑、cpu-py 試跑（含啟動）、整段自動選擇
                                const phases = { gpuMs: gpuMs, cudawebMs: trials.cudaweb.wallMs == null ? null : trials.cudaweb.wallMs, cpuPyMs: trials.cpuPy.wallMs == null ? null : trials.cpuPy.wallMs, cpuPySpawnMs: trials.cpuPy.spawnMs == null ? null : trials.cpuPy.spawnMs, cpuPyHost: cpHostTiming, totalMs: at - aT0 };
                                autoCache.set(key, { decision: decision, trials: trials, at: at, phases: phases });
                                return Object.assign({}, decision, { cached: false, key: key, trials: trials, at: at, phases: phases });
                            };
                            LF.state = 'selecting'; LF.name = name; LF.error = null;
                            try { selection = Object.assign({ mode: 'auto' }, await autoSelect()); }
                            catch (e) { selection = { mode: 'auto', backend: 'cpu-py', reason: '自動選擇出錯，退回 cpu-py：' + String((e && e.message) || e), cached: false, trials: {} }; }
                            finally { LF.state = 'idle'; }
                            backend = selection.backend;
                            log('llm_full 自動選後端：' + backend + '（' + selection.reason + '）');
                        } else if (!body.resume) selection = { mode: 'manual', backend: backend, reason: '使用者手動指定' };
                        LF.selection = selection;
                        const prevCpuJobId = LF.jobId;   // cpu-py 續訓要用的上一個作業（下面會清空 LF.jobId）
                        LF.name = name; LF.backend = backend; LF.records = []; LF.error = null; LF.ckpt = null; LF.jobId = null;
                        // 協作執行：cudaweb（渲染行程的 WebGPU）＋cpu-py（主行程的工作者）；排程由 hetero_step 負責（逾時移走、探測回線），檢查點為 float64＋分派紀錄
                        const startCoop = async (G) => {
                            const shaFn = (b) => Asset.sha256Hex(b instanceof Uint8Array ? b : new Uint8Array(b));
                            const tensors = LFD.initTensorList(init);
                            const names = tensors.map((t) => t.name);
                            const params = {}; tensors.forEach((t) => { params[t.name] = Float64Array.from(t.data); });
                            let resumeState = null, startStep = 0, nextBatch = 0, resumeBatch;
                            if (body.resume) {
                                const cc = LF.checkpoint;
                                if (!cc || !cc.ckpt || !cc.ckpt.coop) return bad(409, '沒有可續訓的協作檢查點（先跑完一次協作訓練）');
                                let loaded = null;
                                try { loaded = LFC.loadCheckpoint(cc.ckpt, cc.files, shaFn); } catch (e) { return bad(409, '協作檢查點拒絕載入：' + String((e && e.message) || e)); }
                                resumeState = loaded.state; startStep = loaded.step; nextBatch = loaded.nextBatch; resumeBatch = loaded.batch;
                            }
                            const cudawebRes = HCW.createCudawebResource({ id: 'G', nn: G.nn, device: G.device, state: G.makeResidentState(G.device, job.cfg, init), fullParamStepDevice: G.fullParamStep, clip: job.clip, upload: 'direct' });
                            let cpuRes = null;
                            try { cpuRes = await LFC.createHostCpuResource({ id: 'C', callHost: (op, p, t) => callHost(op, p, t), cfg: job.cfg, names: names }); }
                            catch (e) { return bad(409, '協作的 cpu-py 側不可用：' + String((e && e.message) || e)); }
                            const resources = HR.createResourceSet();
                            resources.add({ id: 'G', kind: 'cudaweb', rate: null, impl: cudawebRes.impl });
                            resources.add({ id: 'C', kind: 'cpu-py', rate: null, impl: cpuRes.impl });
                            LF.state = 'running'; LF.backend = 'coop'; LF.name = name; LF.records = []; LF.error = null; LF.ckpt = null; LF.jobId = null;
                            LF.coop = { batch: coopBatch, resumed: !!body.resume, resources: { G: 'cudaweb', C: 'cpu-py' } };
                            LF.run = LFC.runCoop({ job, rows: data.rows, batch: coopBatch, resources, params, steps: job.steps, startStep, nextBatch, resumeState, resumeBatch,
                                saveCheckpoint: true, sha256: shaFn, producedBy: 'llm_full_coop(route)', onStep: (rec) => { LF.records.push(rec); } })
                                .then((res) => {
                                    if (body.dataState && typeof body.dataState === 'object') res.checkpoint.ckpt.data_state = body.dataState;
                                    LF.checkpoint = res.checkpoint; LF.ckpt = { step: res.checkpoint.ckpt.step, next_batch: res.checkpoint.ckpt.next_batch, sha256: res.checkpoint.ckpt.sha256, data_state: res.checkpoint.ckpt.data_state || null, coop: { batch: coopBatch, backends: res.checkpoint.ckpt.coop.backends } };
                                    LF.state = 'done'; log('llm_full（協作）完成：' + name + '，step=' + res.checkpoint.ckpt.step);
                                })
                                .catch((e) => { LF.state = 'error'; LF.error = String((e && e.message) || e); log('llm_full（協作）失敗：' + LF.error, { level: 'error' }); })
                                .then(() => { try { cpuRes.impl.close(); } catch (_) { /* 已關閉 */ } });
                            log('llm_full（協作 cudaweb＋cpu-py）開始：' + name + '，' + job.steps + ' 步，每步 ' + coopBatch + ' 個序列' + (body.resume ? '（續訓）' : ''));
                            return ok({ started: true, backend: 'coop', batch: coopBatch, resumed: !!body.resume });
                        };
                        if (backend === 'cudaweb') {
                            const G = h.llmFullGpu ? await h.llmFullGpu() : null;
                            if (!G || !G.device) return bad(409, 'cudaweb 不可用：' + ((G && G.reason) || '這個環境沒有 WebGPU 裝置（需要在渲染行程裡執行）'));
                            if (coopReq) return startCoop(G);
                            if (visionOn) {
                                LF.state = 'running'; LF.error = null;
                                LF.run = VRn.runVlm({ job, rows: data.rows, masks: data.masks, images: job.vision.images, vis: job.vision, VC: VCo,
                                    nn: G.nn, device: G.device, cfg: job.cfg, init, fullParamStep: G.fullParamStep, makeResidentState: G.makeResidentState,
                                    encForward: VEd.encForward, encBackward: VEd.encBackward, onStep: (rec) => { LF.records.push(rec); } }).then(() => {
                                    LF.state = 'done'; log('llm_full（VLM·cudaweb）完成：' + name + '，' + job.steps + ' 步');
                                }).catch((e) => { LF.state = 'error'; LF.error = String((e && e.message) || e); log('llm_full（VLM·cudaweb）失敗：' + LF.error, { level: 'error' }); });
                                log('llm_full（VLM·cudaweb）開始：' + name + '，' + job.steps + ' 步');
                                return ok(Object.assign({ started: true, backend: 'cudaweb', vlm: true, resumed: false }, note));
                            }
                            LF.state = 'running'; LF.checkpoint = LF.checkpoint || null;
                            LF.run = LFR.runCudaweb({ masks: hasMask ? data.masks : null,
                                job, rows: data.rows, nn: G.nn, device: G.device, cfg: job.cfg, init,
                                fullParamStep: G.fullParamStep, makeResidentState: G.makeResidentState, readResident: G.readResident, loadResident: G.loadResident,
                                onStep: (rec) => { LF.records.push(rec); }, saveCheckpoint: true,
                                resumeCkpt: body.resume ? LF.checkpoint : null,
                                sha256: (b) => Asset.sha256Hex(b instanceof Uint8Array ? b : new Uint8Array(b)), encodeTensors: CKC.encodeTensors, decodeTensors: CKC.decodeTensors,
                            }).then((res) => {
                                // P2：讀取位置（讀取器狀態，由呼叫端給）進檢查點，續訓時會核對
                                if (body.dataState && typeof body.dataState === 'object') res.checkpoint.ckpt.data_state = body.dataState;
                                LF.checkpoint = res.checkpoint; LF.ckpt = { step: res.checkpoint.ckpt.step, next_batch: res.checkpoint.ckpt.next_batch, sha256: res.checkpoint.ckpt.sha256, data_state: res.checkpoint.ckpt.data_state || null };
                                LF.state = 'done'; log('llm_full（cudaweb）完成：' + name + '，step=' + res.checkpoint.ckpt.step);
                            }).catch((e) => { LF.state = 'error'; LF.error = String((e && e.message) || e); log('llm_full（cudaweb）失敗：' + LF.error, { level: 'error' }); });
                            log('llm_full（cudaweb）開始：' + name + '，' + job.steps + ' 步' + (body.resume ? '（續訓）' : ''));
                            return ok(Object.assign({ started: true, backend: 'cudaweb', resumed: !!body.resume }, note));
                        }
                        // cpu-py：工作檔（初始權重、資料列、超參數）交給主行程，由 llm_full_cpu.py 跑
                        if (!h.desktop) return bad(400, NOT_DESKTOP);
                        const r = await callHost('studio_llmfull_start', { name, job, rows: data.rows, masks: (visionOn || hasMask) ? data.masks : null, initB64: initB64Of(init), resumeJobId: body.resume ? prevCpuJobId : null }, 60000);
                        if (r.ok === false) return bad(409, r.error);
                        LF.jobId = r.jobId; LF.state = 'running'; log('llm_full（cpu-py）開始：' + name + '，' + job.steps + ' 步');
                        return ok(Object.assign({ started: true, backend: 'cpu-py', jobId: r.jobId }, note));
                    }
                    return bad(404, '沒有這個 llm_full 路由');
                }
                if (P.indexOf('/api/ext/') === 0) {
                    if (!h.desktop) return bad(400, NOT_DESKTOP);
                    if (method === 'GET' && P === '/api/ext/check') { const r = await callHost('studio_ext_check', { type: Q('type'), params: {} }, 120000); return ok(r); }
                    if (method === 'POST' && P === '/api/ext/check') { const r = await callHost('studio_ext_check', { type: body.type, params: body.params || {}, paths: body.paths || {}, base: body.base, data: body.data, python: body.python }, 120000); return ok(r); }
                    if (method === 'POST' && P === '/api/ext/start') {
                        const r = await callHost('studio_ext_start', { type: body.type, name: body.name, params: body.params || {}, paths: body.paths || {}, base: body.base, data: body.data, python: body.python }, 120000);
                        if (r.ok === false) { log('外部訓練沒有啟動（' + body.type + '）：' + (r.error || ''), { level: 'error' }); return bad(409, r.error || '啟動失敗', r); }
                        S.lastExt = r.jobId; log('開始外部訓練 ' + body.type + '/' + body.name + '（' + r.jobId + '）→ ' + r.outDir); return ok(r);
                    }
                    if (method === 'GET' && P === '/api/ext/status') { const r = await callHost('studio_ext_status', { jobId: Q('jobId') || S.lastExt }, 20000); return r.ok === false ? bad(404, r.error) : ok(r); }
                    if (method === 'POST' && P === '/api/ext/stop') { const r = await callHost('studio_ext_stop', { jobId: body.jobId || S.lastExt }, 30000); log('要求停止外部訓練'); return ok(r); }
                    return bad(404, '沒有這個外部訓練的路由');
                }
                if (method === 'POST' && P === '/api/train/stop') { const r = await callHost('studio_train_stop', { jobId: body.jobId || S.lastTrain }, 30000); log('停止訓練'); return r.ok === false ? bad(409, r.error) : ok(r); }
                // ---- LoRA 登錄與按需載入（第二輪，接 lora_registry_core）----
                if (method === 'GET' && P === '/api/lora') { const reg = await syncRegistry(); return ok({ env: await loraEnv(), budget: reg.reg.budget, maxActive: reg.reg.maxActive, entries: reg.entries, invalid: reg.invalid, dataOnly: reg.dataOnly, loaded: reg.reg.loaded(), applyBlocker: h.loraApply ? '' : LORA_APPLY_BLOCKER }); }
                // 原生模型 LoRA 槽版（標準版 q8 → 槽版，主行程 native-slot-model.js）：狀態／開始轉換／使用者同意後下載
                if (P === '/api/lora/slot' || P === '/api/lora/slot/prepare' || P === '/api/lora/slot/download') {
                    if (!h.slotCall) return ok({ ok: false, available: false, error: '只有桌面版的原生推論需要 LoRA 槽版；這個環境沒有接上主行程' });
                    const op = P === '/api/lora/slot' ? 'slot_status' : (P.endsWith('/prepare') ? 'slot_prepare' : 'slot_download');
                    if (op !== 'slot_status' && method !== 'POST') return bad(405, '要用 POST');
                    const r = await h.slotCall(op, op === 'slot_download' ? { confirm: body.confirm === true, files: body.files } : {}, op === 'slot_download' ? 3600000 : 20000);
                    return ok(r || { ok: false, error: '主行程沒有回應' });
                }
                // ---- 內建 LoRA 設定（DESIGN §33 批 3 的後端）：總開關、單顆、手動下載、刪除重下、清單重抓
                if (method === 'GET' && P === '/api/builtin') return ok(await builtinView());
                if (method === 'POST' && P === '/api/builtin/master') { if (!h.builtinCall) return bad(501, '只有桌面版可以使用內建 LoRA'); builtinSave({ master: body.on !== false }); log('內建 LoRA 總開關：' + (body.on !== false ? '開' : '關')); await syncRegistry(); return ok(await builtinView()); }
                if (method === 'POST' && P === '/api/builtin/enable') {
                    if (!h.builtinCall) return bad(501, '只有桌面版可以使用內建 LoRA');
                    const m = await builtinManifest(false); if (!m.ok) return bad(409, m.message);
                    const id = String(body.id || ''); if (!m.manifest.entries.find((e) => e.id === id)) return bad(404, '沒有這個內建 LoRA');
                    builtinSave({ enabled: { [id]: !!body.on } }); const reg = (await syncRegistry()).reg; if (reg.get(id)) await reg.setEnabled(id, builtinOn(id, true));
                    log((body.on ? '啟用' : '停用') + '內建 LoRA ' + id); return ok(await builtinView());
                }
                if (method === 'POST' && P === '/api/builtin/fetch') {
                    if (!h.builtinCall) return bad(501, '只有桌面版可以使用內建 LoRA');
                    const m = await builtinManifest(true); if (!m.ok) return bad(409, m.message);
                    const e = m.manifest.entries.find((x) => x.id === String(body.id || '')); if (!e) return bad(404, '沒有這個內建 LoRA');
                    const r = await builtinDownload(e, null); if (!r.ok) { bl.failed[e.id] = { at: Date.now(), message: r.message }; return bad(409, r.message); }
                    await syncRegistry(); log('下載內建 LoRA ' + e.id + '（' + r.bytes + ' 位元組，已校驗並放進 LoRA 儲存層）'); return ok(await builtinView());
                }
                if (method === 'POST' && P === '/api/builtin/delete') {
                    if (!h.builtinCall) return bad(501, '只有桌面版可以使用內建 LoRA');
                    const id = String(body.id || ''); const r = await h.builtinCall('builtin_delete', { id }, 20000);
                    if (!r || !r.ok) return bad(409, (r && r.message) || '刪除失敗');
                    if (h.storage.deleteAsset) await h.storage.deleteAsset('lora', id).catch(() => null);
                    builtinSave({ ids: builtinPrefs().ids.filter((x) => x !== id) }); await syncRegistry(); log('刪除內建 LoRA ' + id + '（之後需要時會重新下載）'); return ok(await builtinView());
                }
                if (method === 'POST' && (P === '/api/builtin/refresh')) { await builtinManifest(true); return ok(await builtinView()); }
                if (method === 'POST' && P === '/api/lora/enable') {
                    const reg = await syncRegistry(); if (!reg.reg.get(String(body.id || ''))) return bad(404, '沒有這個 adapter');
                    await reg.reg.setEnabled(body.id, !!body.on); const p = Object.assign({}, h.prefsGet ? h.prefsGet() : {}); p.loraEnabled = Object.assign({}, p.loraEnabled); p.loraEnabled[body.id] = !!body.on; h.prefsSet(p);
                    log((body.on ? '啟用' : '停用') + ' LoRA ' + body.id); return ok({});
                }
                if (method === 'POST' && P === '/api/lora/select') { const reg = await syncRegistry(); return ok(reg.reg.select({ text: body.text, domains: body.domains, ids: body.ids, manual: !!(body.ids && body.ids.length) })); }
                if (method === 'POST' && P === '/api/lora/load') {
                    const reg = await syncRegistry(); const r = await reg.reg.resolve({ text: body.text, domains: body.domains, ids: body.ids, manual: !!(body.ids && body.ids.length) }); // resolve：不丟例外，沒有可用 adapter 回 fallback:'base'
                    let applied = false, applyNote = LORA_APPLY_BLOCKER, applyItems = null;
                    if (h.loraClear && !r.handles.length) { try { await h.loraClear(); applyNote = '沒有選到 adapter，原生推論已回到基底模型'; } catch (e) { applyNote = String((e && e.message) || e); } }
                    if (h.loraApply && r.handles.length) { try { const a = await h.loraApply(r.handles.map((x) => ({ id: x.id, bytes: x.handle && x.handle.bytes }))); applied = !!(a && a.ok); applyNote = (a && (a.error || a.note)) || ''; applyItems = (a && a.items) || null; } catch (e) { applyNote = String((e && e.message) || e); } }
                    log('LoRA 按需載入：' + (r.active.join('、') || '（沒有符合的）') + (applied ? '，已套用' : '，尚未套用到推論'));
                    return ok({ active: r.active, fallback: r.fallback, loaded: r.loaded, unloaded: r.unloaded, skipped: r.skipped, handles: r.handles.map((x) => ({ id: x.id, bytes: x.handle && x.handle.bytes ? x.handle.bytes.length : 0 })), applied, applyNote, applyItems });
                }
                if (method === 'POST' && P === '/api/lora/unload') {
                    // 卸載：指定 id 走 manualUnload（釘選與推論中拒絕，回 409）；不指定 id ＝卸載全部，但跳過釘選與推論中的
                    const reg = await syncRegistry(); const R2 = reg.reg;
                    if (body.id) {
                        if (!R2.get(String(body.id))) return bad(404, '沒有這個 adapter');
                        const u = await R2.manualUnload(String(body.id)); if (!u.ok) return bad(409, u.error, { active: R2.loaded().map((x) => x.id) });
                    } else {
                        for (const x of R2.loaded()) { const st = R2.status().slots.find((y) => y.id === x.id); if (st && (st.pinned || st.inUse)) continue; await R2.unload(x.id); }
                    }
                    if (h.loraClear) { try { await h.loraClear(); } catch (_) { /* 主程序沒回應不影響卸載 */ } }
                    return ok({ unloaded: body.id ? [String(body.id)] : [], active: R2.loaded().map((x) => x.id), status: R2.status() });
                }
                // 槽位與模型卡狀態（管理畫面）
                if (method === 'GET' && P === '/api/lora/status') { const reg = await syncRegistry(); const native = h.loraStatus ? await h.loraStatus().catch((e) => ({ ok: false, error: String((e && e.message) || e) })) : null; return ok(Object.assign({}, reg.reg.status(), { native: native || { ok: false, available: false, error: '這個環境沒有原生推論的套用狀態（不是桌面版）' } })); }
                // 版本比較：兩個已登錄的 LoRA 的摘要差異（版本、rank、槽寬、基底、領域、評量數字、已知限制）
                if (method === 'GET' && P === '/api/lora/compare') { const reg = await syncRegistry(); const ea = reg.reg.get(Q('a')), eb = reg.reg.get(Q('b')); if (!ea || !eb) return bad(404, '沒有這個 adapter（a 或 b）'); return ok({ a: LoraReg.summaryOf(ea), b: LoraReg.summaryOf(eb), diff: LoraReg.diffSummaries(LoraReg.summaryOf(ea), LoraReg.summaryOf(eb)) }); }
                // 釘選／解除釘選：釘選的 adapter 不被自動淘汰，也不能被手動卸載或替換（除非 force）
                if (method === 'POST' && (P === '/api/lora/pin' || P === '/api/lora/unpin')) {
                    const reg = await syncRegistry(); const id = String(body.id || '');
                    if (!reg.reg.get(id)) return bad(404, '沒有這個 adapter');
                    const r = reg.reg.pin(id, P === '/api/lora/pin' ? body.on !== false : false);
                    log((r.pinned ? '釘選' : '解除釘選') + ' LoRA ' + id); return ok(r);
                }
                // 替換：換出 out、換入 in（原子，失敗或套用失敗都還原，見 DESIGN.lora-training.md §14.4）
                if (method === 'POST' && P === '/api/lora/replace') {
                    const reg = await syncRegistry(); const outId = String(body.outId || body.out || ''), inId = String(body.inId || body.in || '');
                    if (!reg.reg.get(outId) || !reg.reg.get(inId)) return bad(404, '沒有這個 adapter（out 或 in）');
                    const applyFn = h.loraApply ? async (hs) => { const a = await h.loraApply(hs.map((x) => ({ id: x.id, bytes: x.handle && x.handle.bytes }))); return { ok: !!(a && a.ok), error: a && (a.error || a.note) }; } : null;
                    const r = await reg.reg.replace(outId, inId, { applyFn, force: body.force === true });
                    if (!r.ok) return bad(409, r.error, { rolledBack: !!r.rolledBack, state: r.state || null, active: r.active });
                    log('LoRA 替換：' + outId + ' → ' + inId); return ok({ out: outId, in: inId, active: r.active });
                }
                // ---- 資料匯入與清洗（第二輪，接 ingest_core／clean_core）----
                if (method === 'POST' && P === '/api/ingest/pick') {
                    const src = String(body.source || ''); if (SOURCES.indexOf(src) < 0) return bad(400, '來源必須是 ' + SOURCES.join('／'));
                    if (!h.pickFiles) return bad(501, '這個環境沒有檔案挑選器');
                    const files = await h.pickFiles({ directory: src === 'wiki' || src === 'open_source', accept: src === 'aidoc' ? '.json' : (src === 'book' ? '.txt,.md,.html' : '') });
                    if (!files || !files.length) return ok({ cancelled: true });
                    let docs = [], skipped = [], info = {};
                    try {
                        if (src === 'aidoc') { for (const f of files) { let o; try { o = JSON.parse(f.content); } catch (_) { skipped.push({ path: f.path, reason: '不是 JSON' }); continue; } const r = Ingest.ingest('aidoc', o, {}); docs = docs.concat(r.docs); skipped = skipped.concat(r.skipped || []); info = r.info || info; } }
                        else if (src === 'book') { const f = files[0]; const r = Ingest.ingest('book', { title: String(body.title || f.path.replace(/\.[^.]+$/, '')), author: body.author || undefined, text: f.content }, {}); docs = r.docs; skipped = r.skipped || []; info = r.info || {}; }
                        else { const r = Ingest.ingest(src, files.map((f) => ({ path: f.path, content: f.content })), {}); docs = r.docs; skipped = r.skipped || []; info = r.info || {}; }
                    } catch (e) { return bad(409, '匯入來源解析失敗：' + String((e && e.message) || e)); }
                    const cw = Number(body.contextWindowTokens) > 0 ? Number(body.contextWindowTokens) : 4096;
                    const cl = Clean.cleanDocs(docs, { contextWindowTokens: cw, now: new Date(now()).toISOString() });
                    const rq = Clean.buildSampleRequests(cl.chunks, { now: new Date(now()).toISOString() });
                    S.ingest = { source: src, chunks: cl.chunks, rejected: cl.rejected, stats: cl.stats, skipped, info, requests: rq.requests, samples: [], sizing: cl.sizing, savedAs: null };
                    log('資料匯入 ' + src + '：' + files.length + ' 個檔案 → ' + cl.chunks.length + ' 個語料塊、' + rq.requests.length + ' 張請求單（拒絕 ' + cl.rejected.length + '、略過 ' + skipped.length + '）');
                    return ok(ingestView());
                }
                // ---- 資料匯入的輸入欄位：本機路徑／fap 參照／網址／多個資料夾／釘選（設計 §15.4）----
                if (method === 'GET' && P === '/api/ingest/pins') return ok({ pins: prefsObj().ingestPins || [], can: { path: !!h.localReadDir, fap: !!h.fapList, url: !!h.fetchUrl } });
                if (method === 'POST' && P === '/api/ingest/pin') { const r = SourceInput.addPin(prefsObj().ingestPins, body); if (!r.ok) return bad(409, r.error); const np = Object.assign({}, prefsObj()); np.ingestPins = r.pins; h.prefsSet(np); return ok({ pins: r.pins, pin: r.pin }); }
                if (method === 'POST' && P === '/api/ingest/unpin') { const r = SourceInput.removePin(prefsObj().ingestPins, String(body.id || '')); if (!r.ok) return bad(404, '沒有這個釘選'); const np = Object.assign({}, prefsObj()); np.ingestPins = r.pins; h.prefsSet(np); return ok({ pins: r.pins }); }
                if (method === 'POST' && P === '/api/ingest/plan') { const inputs = (Array.isArray(body.inputs) ? body.inputs : String(body.lines || '').split(/\r?\n/).map(SourceInput.parseLine)).filter(Boolean); return ok({ inputs, urls: SourceInput.planUrls(inputs) }); }
                if (method === 'POST' && P === '/api/ingest/from') {
                    const src = String(body.source || ''); if (SOURCES.indexOf(src) < 0) return bad(400, '來源必須是 ' + SOURCES.join('／'));
                    const inputs = (Array.isArray(body.inputs) ? body.inputs : String(body.lines || '').split(/\r?\n/).map(SourceInput.parseLine)).filter((x) => x && x.value); if (!inputs.length) return bad(400, '請至少填一個輸入（本機路徑、fap:資料夾、或網址；一行一個）');
                    const urls = SourceInput.planUrls(inputs);
                    if (urls.length && !body.confirmedUrls) return bad(400, '要連網取得網址內容，請先確認（使用者主動操作）：' + urls.map((u) => u.url + (u.ok ? ' → ' + u.willFetch.join('、') : '（' + u.error + '）')).join('；'), { needsConfirm: true, urls });
                    const ex = await SourceInput.expandInputs(inputs, h, body.limits);
                    const files = ex.files.filter((f) => f.content != null);
                    if (!files.length) return bad(409, '沒有取得任何可用的文字檔：' + ex.sources.map((s) => s.type + ' ' + s.value + '：' + (s.error || '無檔案')).join('；'), { sources: ex.sources });
                    let docs = [], skipped = ex.files.filter((f) => f.content == null).map((f) => ({ path: f.path, reason: '二進位／過大／在略過目錄（' + f.size + ' 位元組）' })), info = {};
                    try {
                        if (src === 'aidoc') { for (const f of files) { let o; try { o = JSON.parse(f.content); } catch (_) { skipped.push({ path: f.path, reason: '不是 JSON' }); continue; } const r = Ingest.ingest('aidoc', o, {}); docs = docs.concat(r.docs); skipped = skipped.concat(r.skipped || []); info = r.info || info; } }
                        else if (src === 'book') { const f = files[0]; const r = Ingest.ingest('book', { title: String(body.title || f.path.replace(/\.[^.]+$/, '')), author: body.author || undefined, text: files.map((x) => x.content).join('\n\n') }, {}); docs = r.docs; skipped = skipped.concat(r.skipped || []); info = r.info || {}; }
                        else { const r = Ingest.ingest(src, files.map((f) => ({ path: f.path, content: f.content })), {}); docs = r.docs; skipped = skipped.concat(r.skipped || []); info = r.info || {}; }
                    } catch (e) { return bad(409, '匯入來源解析失敗：' + String((e && e.message) || e)); }
                    const cw = Number(body.contextWindowTokens) > 0 ? Number(body.contextWindowTokens) : 4096;
                    const cl = Clean.cleanDocs(docs, { contextWindowTokens: cw, now: new Date(now()).toISOString() });
                    const rq = Clean.buildSampleRequests(cl.chunks, { now: new Date(now()).toISOString() });
                    S.ingest = { source: src, chunks: cl.chunks, rejected: cl.rejected, stats: cl.stats, skipped, info, requests: rq.requests, samples: [], sizing: cl.sizing, savedAs: null, inputs: ex.sources };
                    log('資料匯入（輸入欄位）' + src + '：' + inputs.length + ' 個輸入、' + files.length + ' 個檔案、' + ex.totalBytes + ' 位元組 → ' + cl.chunks.length + ' 個語料塊');
                    return ok(ingestView());
                }
                if (method === 'GET' && P === '/api/ingest') return ok(ingestView());
                if (method === 'GET' && P === '/api/ingest/chunks') { if (!S.ingest) return ok({ chunks: [], total: 0 }); const off = Math.max(0, Number(Q('offset')) || 0), lim = Math.min(100, Number(Q('limit')) || 20); return ok({ total: S.ingest.chunks.length, chunks: S.ingest.chunks.slice(off, off + lim).map(chunkBrief) }); }
                if (method === 'POST' && P === '/api/ingest/drop') {
                    if (!S.ingest) return bad(409, '還沒有匯入資料'); const id = String(body.chunkId || ''); const i = S.ingest.chunks.findIndex((c) => c.id === id); if (i < 0) return bad(404, '沒有這個語料塊');
                    S.ingest.chunks.splice(i, 1); S.ingest.requests = S.ingest.requests.filter((r) => r.chunk_id !== id); S.ingest.samples = S.ingest.samples.filter((r) => !(r.meta && r.meta.chunk_id === id)); S.ingest.rejected.push({ id, reason: 'manual_drop' }); return ok(ingestView());
                }
                if (method === 'POST' && P === '/api/ingest/rules') {
                    if (!S.ingest) return bad(409, '還沒有匯入資料'); const rows = Clean.ruleSamples(S.ingest.chunks, {}); const hc = new Set(S.ingest.chunks.filter((c) => c.split === 'heldout').map((c) => c.id)); const have = new Set(S.ingest.samples.map((r) => r.id));
                    const good = [], badRows = []; rows.forEach((r) => { const v = Clean.validateRow(r); if (v.length) badRows.push({ id: r.id, problems: v }); else if (!have.has(r.id) && !hc.has(r.meta && r.meta.chunk_id)) good.push(r); });
                    S.ingest.samples = S.ingest.samples.concat(good); log('規則樣本：新增 ' + good.length + ' 列（不用 AI；答案逐字取自語料塊）'); return ok(Object.assign(ingestView(), { added: good.length, invalid: badRows.slice(0, 10) }));
                }
                if (method === 'POST' && P === '/api/ingest/save') {
                    if (!S.ingest) return bad(409, '還沒有匯入資料'); const name = String(body.name || ''); if (!Asset.safeName(name)) return bad(400, '請填合法的資產名稱（不可含斜線或 ..）');
                    if (!body.overwrite && await h.storage.loadManifest('lora', name)) return bad(409, '「' + name + '」已存在（要覆蓋請帶 overwrite:true）');
                    const enc = (x) => new TextEncoder().encode(x.map((r) => JSON.stringify(r)).join('\n') + (x.length ? '\n' : ''));
                    const files = { 'data/corpus.jsonl': enc(S.ingest.chunks), 'data/requests.jsonl': enc(S.ingest.requests), 'data/train.jsonl': enc(S.ingest.samples) };
                    const lic = {}; S.ingest.chunks.forEach((c) => { lic[c.meta.license] = (lic[c.meta.license] || 0) + 1; });
                    const m = Asset.createManifest({ kind: 'lora', name, files, counts: { chunks: S.ingest.chunks.length, requests: S.ingest.requests.length, samples: S.ingest.samples.length }, owner: 'user', extra: { ingest: { source: S.ingest.source, stats: S.ingest.stats, licenses: lic, data_only: true } } });
                    const w = await h.storage.saveAsset({ manifest: m, files }, { replace: true }); if (!w.ok) return bad(500, w.error); S.ingest.savedAs = name;
                    log('資料匯入結果存成資產 lora/' + name + '（資料檔，沒有權重）'); if (S.push) S.push({ type: 'asset_changed' }); return ok({ name, write: w });
                }
                if (method === 'POST' && P === '/api/ingest/load') {
                    const r = await readAsset('lora', String(body.name || '')); if (!r) return bad(404, '沒有這個資產'); const f = r.asset.files, dec2 = (u) => (u ? new TextDecoder().decode(u).split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
                    if (!f['data/corpus.jsonl']) return bad(409, '這個資產沒有 data/corpus.jsonl（不是資料匯入的結果）');
                    const ing = (r.asset.manifest.extra && r.asset.manifest.extra.ingest) || {};
                    S.ingest = { source: ing.source || '', chunks: dec2(f['data/corpus.jsonl']), rejected: [], stats: ing.stats || {}, skipped: [], info: {}, requests: dec2(f['data/requests.jsonl']), samples: dec2(f['data/train.jsonl']), savedAs: body.name };
                    return ok(ingestView());
                }
                // ---- 老師領取樣本請求單（§6；老師迴圈本身尚未實作，這裡是它領取與回交的接口）----
                if (method === 'POST' && P === '/api/teacher/claim') {
                    if (!S.ingest) return bad(409, '還沒有匯入資料，沒有請求單'); const lim = Math.min(20, Math.max(1, Number(body.limit) || 5)); const out = [];
                    for (const r of S.ingest.requests) { if (out.length >= lim) break; if (r.status === 'pending' && (!body.task || r.task === body.task)) { r.status = 'claimed'; r.claimed_at = now(); out.push(r); } }
                    log('老師領取 ' + out.length + ' 張請求單'); return ok({ requests: out });
                }
                if (method === 'POST' && P === '/api/teacher/release') { if (!S.ingest) return ok({ released: 0 }); let n = 0; S.ingest.requests.forEach((r) => { if (r.status === 'claimed' && (!body.ids || body.ids.indexOf(r.id) >= 0)) { r.status = 'pending'; n++; } }); return ok({ released: n }); }
                if (method === 'POST' && P === '/api/teacher/submit') {
                    if (!S.ingest) return bad(409, '還沒有匯入資料'); const rq = S.ingest.requests.find((r) => r.id === body.id); if (!rq) return bad(404, '沒有這張請求單'); if (rq.status !== 'claimed') return bad(409, '請求單不是「已領取」狀態（' + rq.status + '）');
                    const chunk = S.ingest.chunks.find((c) => c.id === rq.chunk_id); if (!chunk) return bad(409, '請求單引用的語料塊已被移除');
                    const row = Object.assign({ split: 'train', domain: rq.domain, verified_by: 'rejection_sampling', source_file: (rq.source && (rq.source.path || rq.source.url)) || chunk.meta.path || chunk.meta.source || 'corpus' }, body.row || {}); row.meta = Object.assign({}, row.meta, { author: 'teacher', chunk_id: chunk.id, task: rq.task });
                    if (!row.id) row.id = 'doc_knowledge:' + Clean.hash64(rq.id + '|' + String(row.completion || '').slice(0, 60));
                    const v = Clean.verifyTeacherSample(row, chunk, {}); if (!v.ok) { rq.status = 'pending'; rq.last_problems = v.problems; log('老師樣本被拒（' + rq.id + '）：' + v.problems[0]); return bad(422, '樣本驗證沒過：' + v.problems.join('；'), { problems: v.problems }); }
                    if (S.ingest.samples.some((r) => r.id === row.id)) return bad(409, '樣本 id 重複'); S.ingest.samples.push(row); rq.status = 'done'; return ok({ accepted: true, samples: S.ingest.samples.length });
                }
                return bad(404, '沒有這個路由：' + method + ' ' + P);
            } catch (e) { return bad(500, String((e && e.message) || e)); }
        }
        return { route, S, log, push: null, setPush(f) { S.push = f; }, registry: async () => (await syncRegistry()).reg, builtinEnsure, builtinView }; // registry：聊天每輪路由取得登錄表（不需要 HTTP 監聽）
    }
    return { createServer, WEB_BACKENDS, KIND_LABEL, NOT_DESKTOP };
});
