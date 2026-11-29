'use strict';
// Studio 假伺服器路由測試：資產列表／匯出／匯入（先確認再合併）／trainer 往返／版面偏好／後端與訓練的轉呼叫／網頁版誠實回報
const Asset = require('../../core/asset_core.js'), Storage = require('../../core/storage_core.js'), Fatrain = require('../../core/fatrain_core.js'), Trainer = require('../../core/trainer_adapter.js');
const { createServer } = require('../../host/studio_server_core.js');
let ok = 0; const bad = [];
const check = (n, c, x) => { if (c) ok++; else { bad.push(n); console.log('FAIL', n, x === undefined ? '' : JSON.stringify(x).slice(0, 400)); } };
const srvChunk = (tt, id) => tt.srv.S.ingest.chunks.find((c) => c.id === id);
const enc = (s) => new TextEncoder().encode(s);
function mk(desktop, hostOps) {
  const storage = Storage.createStorage({ memory: Storage.createMemoryStore() });
  let prefs = {}, downloads = [], picked = null, pickedFiles = null, calls = [], otImported = null;
  const bundle = { format: 'fa-offline-trainer', version: 2, exported_at: '2026-11-11T00:00:00Z', summary: 's', payload: { domains: [{ id: 'd1' }], solutions: [{ q: 1 }], synonyms: {} } };
  bundle.checksum = Trainer.bundleHash(JSON.stringify(bundle.payload));
  const h = { storage, desktop, now: () => 1000, prefsGet: () => prefs, prefsSet: (p) => { prefs = p; }, download: async (n, b) => { downloads.push({ n, b }); }, pickFile: async () => picked, pickFiles: async () => pickedFiles,
    call: async (op, p) => { calls.push([op, p]); return hostOps && hostOps[op] ? hostOps[op](p) : { ok: true }; }, workDir: async () => '/ud/studio', otExport: async () => bundle, otImport: async (b, o) => { otImported = { b, o }; return { ok: true, dry: o.dry_run }; } };
  const srv = createServer(h); const pushes = []; srv.setPush((o) => pushes.push(o));
  const req = async (m, path, body) => { const r = await srv.route(m, new URL('http://mock.local' + path), body); return { s: r.s || 200, j: r.j }; };
  return { h, srv, req, storage, downloads, setPicked: (f) => { picked = f; }, setPickFiles: (f) => { pickedFiles = f; }, calls, pushes, prefs: () => prefs, otImported: () => otImported };
}
(async () => {
  const t = mk(true, { studio_probe: () => ({ ok: true, backends: [{ id: 'cpu-py', available: false, reason: '找不到 Python' }] }), studio_select: () => ({ ok: false, chosen: null, reason: '沒有可用的後端' }), studio_train_start: (p) => (p.cfg.trainFile === 'bad' ? { ok: false, error: 'cpu-py 不可用：x' } : { ok: true, jobId: 'train1' }) });
  let r = await t.req('GET', '/api/info'); check('info', r.j.ok && r.j.desktop && r.j.tabs.length === 10 && r.j.workDir === '/ud/studio', r.j);
  // 流程總覽與建議（DESIGN §19）：路由接上；讀不到的資料照實說
  let q = await t.req('GET', '/api/pipeline?kind=lora&run=/ud/studio/none'); check('pipeline 路由接上：lora 七個階段，沒有產物時第一段待做', q.j.ok === true && q.j.stages.length === 7 && q.j.stages[0].state === '待做' && q.j.live === null, q.j);
  q = await t.req('GET', '/api/pipeline?kind=bad'); check('pipeline 未知種類回 400', q.s === 400 && q.j.ok === false, q.j);
  q = await t.req('GET', '/api/advice?kind=lora&name=none'); check('advice 沒有資產：證據不足，不猜', q.j.ok === true && q.j.suggestions.length === 0 && q.j.insufficient[0].rule === 'eval', q.j);
  check('info 回報 fap 沒授權（資料只在記憶體）', r.j.storage.ok === false && /記憶體/.test(r.j.storage.message), r.j.storage);
  // 版面偏好
  r = await t.req('GET', '/api/prefs'); check('預設版面', r.j.layout.panes.left[0] === 'assets');
  r = await t.req('POST', '/api/prefs', { layout: { panes: { left: ['train'], right: ['assets'] }, split: 0.9 } }); check('偏好存起來並正規化', r.j.layout.split === 0.8 && r.j.layout.panes.left[0] === 'train' && t.prefs().layout.split === 0.8, r.j);
  r = await t.req('POST', '/api/prefs', { reset: true }); check('還原版面', r.j.layout.split === 0.45 && r.j.layout.panes.left.length === 6);
  // trainer 往返
  r = await t.req('POST', '/api/trainer/snapshot', { name: 'my-trainer' }); check('快照存成資產', r.j.ok && r.j.name === 'my-trainer', r.j);
  r = await t.req('POST', '/api/trainer/snapshot', { name: 'my-trainer' }); check('同名不覆蓋', r.s === 409);
  r = await t.req('POST', '/api/trainer/snapshot', { name: '../x' }); check('不合法名稱被拒', r.s === 400);
  r = await t.req('GET', '/api/assets'); const tg = r.j.groups.find((g) => g.kind === 'trainer');
  check('資產清單依 kind 分組，標為「我的」', r.j.groups.length === 7 && tg.items.length === 1 && tg.items[0].origin === 'mine', r.j.groups);
  r = await t.req('GET', '/api/asset?kind=trainer&name=my-trainer'); check('資產詳情含驗證', r.j.verify.ok && r.j.files.some((f) => f.path === 'weights/domains.json'), r.j);
  r = await t.req('GET', '/api/asset-file?kind=trainer&name=my-trainer&path=data%2Fsolutions.json'); check('檔案預覽', r.j.text === '[{"q":1}]', r.j);
  r = await t.req('GET', '/api/datasets'); check('資料集列出 data/ 檔案', r.j.files.some((f) => f.path === 'data/solutions.json'), r.j);
  r = await t.req('POST', '/api/trainer/apply', { name: 'my-trainer' }); check('套用先 dry-run（未確認不改動）', r.j.applied === false && t.otImported().o.dry_run === true);
  r = await t.req('POST', '/api/trainer/apply', { name: 'my-trainer', confirmed: true }); check('確認後才真的匯入', r.j.applied === true && t.otImported().o.dry_run === false && t.otImported().b.payload.domains[0].id === 'd1');
  // 匯出
  r = await t.req('POST', '/api/export', { kind: 'trainer', name: 'my-trainer' }); check('匯出 .fatrain', r.j.ok && r.j.filename === 'my-trainer.fatrain' && t.downloads.length === 1 && t.downloads[0].b.length === r.j.bytes, r.j);
  const exported = t.downloads[0].b;
  r = await t.req('POST', '/api/export', { kind: 'trainer', name: 'nope' }); check('匯出不存在的資產 404', r.s === 404);
  // 匯入：先 inspect 再確認；刪除後重新匯入
  r = await t.req('POST', '/api/asset/delete', { kind: 'trainer', name: 'my-trainer' }); check('刪除要先確認', r.s === 400 && r.j.needsConfirm);
  r = await t.req('POST', '/api/asset/delete', { kind: 'trainer', name: 'my-trainer', confirmed: true }); check('確認後刪除', r.j.ok && !(await t.storage.loadManifest('trainer', 'my-trainer')));
  t.setPicked(null); r = await t.req('POST', '/api/import/pick'); check('取消選檔', r.j.cancelled);
  t.setPicked({ name: 'my-trainer.fatrain', bytes: exported }); r = await t.req('POST', '/api/import/pick');
  check('先 inspect 摘要，沒有寫入', r.j.needsConfirm && r.j.summary.name === 'my-trainer' && r.j.plan.action === 'create' && !(await t.storage.loadManifest('trainer', 'my-trainer')), r.j);
  const pid = r.j.pendingId;
  r = await t.req('POST', '/api/import/confirm', { pendingId: 'wrong' }); check('錯的 pendingId 被拒', r.s === 409);
  r = await t.req('POST', '/api/import/confirm', { pendingId: pid }); check('確認後寫入', r.j.ok && !!(await t.storage.loadManifest('trainer', 'my-trainer')) && t.pushes.some((p) => p.type === 'asset_changed'), r.j);
  r = await t.req('GET', '/api/assets'); check('匯入的標為 imported', r.j.groups.find((g) => g.kind === 'trainer').items[0].origin === 'imported');
  t.setPicked({ name: 'bad.fatrain', bytes: enc('not a zip at all') }); r = await t.req('POST', '/api/import/pick'); check('壞檔明確拒絕', r.s === 409 && r.j.error, r.j);
  // 竄改的包（改一個位元組）
  const tam = exported.slice(); tam[tam.length >> 1] ^= 0xff; t.setPicked({ name: 't.fatrain', bytes: tam }); r = await t.req('POST', '/api/import/pick'); check('竄改的包被拒', r.s === 409, r.j);
  // 後端／訓練
  r = await t.req('GET', '/api/backends?kind=lora'); check('後端轉呼叫主行程並附選擇結果', r.j.backends[0].reason === '找不到 Python' && r.j.selection.reason === '沒有可用的後端', r.j);
  r = await t.req('POST', '/api/train/start', { name: 'a', cfg: {} }); check('缺訓練資料檔被拒', r.s === 400);
  r = await t.req('POST', '/api/train/start', { name: 'a/b', cfg: { trainFile: 'x' } }); check('不合法名稱被拒', r.s === 400);
  r = await t.req('POST', '/api/train/start', { name: 'run1', cfg: { trainFile: 'bad' } }); check('主行程拒絕時回具體原因', r.s === 409 && /cpu-py 不可用/.test(r.j.error));
  r = await t.req('POST', '/api/train/start', { name: 'run1', cfg: { trainFile: '/d/t.jsonl' } }); check('啟動訓練並預設輸出資料夾', r.j.ok && r.j.outputDir === '/ud/studio/runs/run1', r.j);
  const call = t.calls.filter((c) => c[0] === 'studio_train_start').pop(); check('把 cfg 轉給主行程', call[1].cfg.trainFile === '/d/t.jsonl' && call[1].cfg.base === 'Qwen/Qwen3-0.6B');
  r = await t.req('POST', '/api/train/pause', {}); check('暫停', r.s === 200);
  r = await t.req('GET', '/api/log'); check('紀錄有項目', r.j.log.length >= 5 && r.j.log.some((x) => /開始訓練/.test(x.text)));
  // 尚未實作的分頁要說原因
  r = await t.req('GET', '/api/teacher'); check('老師已實作；沒有線上 AI 時明說不能跑與原因', r.j.implemented === true && r.j.canRun === false && /線上 AI/.test(r.j.whyNot) && r.j.tools.length === 7, r.j);
  r = await t.req('GET', '/api/eval'); check('評量已實作；沒接模組時各種類標不可用', r.j.implemented === true && r.j.kinds.length === 6 && !r.j.kinds.some((k) => k.kind === 'llm') && r.j.kinds.every((k) => k.available === (k.kind === 'lora' ? true : false)), r.j.kinds);
  r = await t.req('GET', '/api/nope'); check('未知路由 404', r.s === 404);
  // ===== 第二輪：資料匯入與清洗、老師領取、LoRA 登錄 =====
  const md = (n) => '# 離線訓練工作室說明 ' + n + '\n\n這份文件說明如何安裝並啟動離線訓練工作室，需要先準備好基底模型與訓練資料，然後依步驟執行，最後匯出訓練包到另一台電腦繼續訓練。\n\n## 匯出\n\n匯出時會把資產切成二十 MB 的分片，並且記錄每個檔案的雜湊，匯入時先檢查摘要再確認，避免覆蓋掉使用者原本的資料。聯絡信箱 someone@example.com 不該留下。\n';
  t.setPickFiles(null); r = await t.req('POST', '/api/ingest/pick', { source: 'wiki' }); check('取消選檔', r.j.cancelled);
  r = await t.req('POST', '/api/ingest/pick', { source: 'nope' }); check('未知來源被拒', r.s === 400);
  t.setPickFiles([{ path: 'a.md', content: md(1) }, { path: 'b.md', content: md(2) + '額外一段不同的內容，用來避免被近似去重吃掉：資料匯入先清洗再切塊，授權不明的來源預設不進內建。' }, { path: 'x.png', content: '' }]);
  r = await t.req('POST', '/api/ingest/pick', { source: 'wiki', contextWindowTokens: 2048 });
  check('wiki 匯入產生語料塊與請求單', r.j.has && r.j.stats.chunks >= 1 && r.j.requests.pending >= 1, r.j);
  check('個資被遮掉', r.j.stats.redactions.email >= 1 && !JSON.stringify(r.j.preview).includes('someone@example.com'), r.j.stats);
  check('非文字檔記錄略過原因', r.j.skippedTotal >= 1 && r.j.skipped[0].reason.length > 3, r.j.skipped);
  check('切塊大小依 contextWindowTokens', r.j.sizing.contextWindowTokens === 2048);
  const first = r.j.preview[0].id;
  r = await t.req('POST', '/api/ingest/rules', {}); check('規則樣本（不用 AI）新增若干列', r.j.added >= 1 && r.j.invalid.length === 0, r.j);
  const before = r.j.requests.pending;
  r = await t.req('POST', '/api/ingest/drop', { chunkId: first }); check('逐塊拒絕會一併拿掉請求單', r.j.requests.pending < before && r.j.rejectedTotal >= 1, r.j.requests);
  // 重新匯入，確保有足夠請求單給老師領取
  t.setPickFiles([{ path: 'a.md', content: md(1) }, { path: 'b.md', content: md(2) + '額外一段不同的內容，用來避免被近似去重吃掉：資料匯入先清洗再切塊，授權不明的來源預設不進內建。' }]);
  r = await t.req('POST', '/api/ingest/pick', { source: 'wiki', contextWindowTokens: 2048 });
  r = await t.req('POST', '/api/ingest/rules', {});
  r = await t.req('POST', '/api/teacher/claim', { limit: 2 }); check('老師領取', r.j.requests.length >= 1 && r.j.requests.every((q) => q.status === 'claimed'), r.j);
  const rq = r.j.requests[0];
  r = await t.req('POST', '/api/teacher/submit', { id: rq.id, row: { stage: 'qa', messages: [{ role: 'user', content: '怎麼匯出？' }], completion: '完全無關的火星文字雲朵彩虹獨角獸' } }); check('超出語料塊的答案被驗證擋下並退回待領', r.s === 422 && r.j.problems.length >= 1, r.j);
  r = await t.req('POST', '/api/teacher/claim', { limit: 1 }); const rq2 = r.j.requests[0];
  const chunk2 = srvChunk(t, rq2.chunk_id);
  r = await t.req('POST', '/api/teacher/submit', { id: rq2.id, row: { stage: 'qa', messages: [{ role: 'user', content: '這份文件說明什麼？' }], completion: chunk2.text.replace(/\s+/g, ' ').slice(0, 120) } }); check('有根據的答案通過驗證收進樣本', r.j.accepted === true && r.j.samples >= 1, r.j);
  r = await t.req('POST', '/api/teacher/submit', { id: rq2.id, row: {} }); check('已完成的請求單不能再交', r.s === 409);
  r = await t.req('GET', '/api/teacher'); check('老師分頁顯示請求單佇列', r.j.implemented === true && r.j.queue && r.j.queue.done === 1, r.j);
  r = await t.req('POST', '/api/ingest/save', { name: 'corpus-wiki' }); check('存成資料資產', r.j.ok, r.j);
  r = await t.req('POST', '/api/ingest/save', { name: 'corpus-wiki' }); check('同名不覆蓋', r.s === 409);
  r = await t.req('POST', '/api/ingest/load', { name: 'corpus-wiki' }); check('重新載入資料資產', r.j.has && r.j.stats.chunks >= 1 && r.j.samples >= 1, r.j);
  t.setPickFiles([{ path: 'notes.json', content: '{"not":"aidoc"}' }]); r = await t.req('POST', '/api/ingest/pick', { source: 'aidoc' }); check('aidoc 來源不認得的 JSON 有明確結果', r.s === 200 || r.s === 409, r.j);
  t.setPickFiles([{ path: 'book.txt', content: '第一章\n\n' + '這是使用者自己提供的書本內容，用來測試書本來源的匯入流程與頁碼記錄。'.repeat(8) }]); r = await t.req('POST', '/api/ingest/pick', { source: 'book', title: '測試書' });
  check('書本來源標為使用者提供、不進內建', r.j.has && r.j.preview[0].builtin_allowed === false && r.j.preview[0].user_supplied === true, r.j.preview && r.j.preview[0]);
  // LoRA 登錄
  const mkw = (n) => new Uint8Array(n).fill(7);
  const mkLora = async (name, o) => { const files = { 'weights/lora.bin': mkw(o.size || 1000) }; const m = Asset.createManifest({ kind: 'lora', name, files, base: o.base || 'Qwen/Qwen3-0.6B', compat: { base: o.base || 'Qwen/Qwen3-0.6B', rank: o.rank || 16, alpha: 32, prompt_format_version: o.pfv === undefined ? 1 : o.pfv }, owner: 'user', eval: o.eval, extra: { lora: { domains: o.domains || ['doc_knowledge'], size: o.size || 1000 } } }); await t.storage.saveAsset({ manifest: m, files }, { replace: true }); };
  await mkLora('good', { eval: { groups: { doc_knowledge: { adapter: 0.8, base: 0.5 } } } }); await mkLora('wrongbase', { base: 'Other/Model', eval: { groups: { a: { adapter: 1, base: 0 } } } }); await mkLora('noeval', {}); await mkLora('lose', { eval: { groups: { doc_knowledge: { adapter: 0.2, base: 0.5 } } }, domains: ['colu'] });
  r = await t.req('GET', '/api/lora'); const E = Object.fromEntries(r.j.entries.map((e) => [e.id, e]));
  check('登錄表列出四個 adapter（資料資產不算）', r.j.entries.length === 4 && !E['corpus-wiki'], r.j.entries.map((e) => e.id));
  check('基底不同的標 reject 並說具體原因', E.wrongbase.compat.level === 'reject' && /基底模型不同/.test(E.wrongbase.compat.reasons[0].message), E.wrongbase.compat);
  check('評量判定：贏、輸、未知', E.good.verdict.known && E.good.verdict.lose.length === 0 && E.lose.verdict.lose.length === 1 && !E.noeval.verdict.known, E);
  check('明說套用到推論的阻礙', /1\.22\.0-2/.test(r.j.applyBlocker), r.j.applyBlocker);
  r = await t.req('POST', '/api/lora/select', { domains: ['doc_knowledge'] }); check('按需選用只選相容且評量贏的', r.j.plan.length === 1 && r.j.plan[0].id === 'good' && r.j.skipped.some((x) => x.id === 'wrongbase'), r.j);
  r = await t.req('POST', '/api/lora/select', { ids: ['wrongbase'] }); check('手動也不能繞過不相容', r.j.plan.length === 0, r.j);
  r = await t.req('POST', '/api/lora/select', { ids: ['noeval'] }); check('手動可選沒評量的', r.j.plan.length === 1 && r.j.plan[0].id === 'noeval', r.j);
  r = await t.req('POST', '/api/lora/load', { domains: ['doc_knowledge'] }); check('載入到記憶體並誠實說尚未套用', r.j.active.join() === 'good' && r.j.handles[0].bytes === 1000 && r.j.applied === false && /1.22.0-2/.test(r.j.applyNote), r.j);
  { // 套用器接點：桌面版 h.loraApply／h.loraClear（主程式接到原生推論的 lora_apply）；回 ok:false 時要如實顯示原因，不報已套用
    const seen = []; t.h.loraApply = async (hs) => { seen.push(hs.map((x) => ({ id: x.id, n: x.bytes && x.bytes.length }))); return { ok: false, error: '需要更新執行包到 1.22.0-2' }; }; t.h.loraClear = async () => { seen.push('clear'); return { ok: true }; };
    r = await t.req('POST', '/api/lora/load', { domains: ['doc_knowledge'] }); check('套用器回失敗：applied=false 且原因原樣顯示', r.j.applied === false && /更新執行包/.test(r.j.applyNote) && seen[0][0].id === 'good' && seen[0][0].n === 1000, { j: r.j, seen });
    t.h.loraApply = async () => ({ ok: true, note: '已套用到原生推論' });
    r = await t.req('POST', '/api/lora/load', { domains: ['doc_knowledge'] }); check('套用器回成功：applied=true', r.j.applied === true && /已套用/.test(r.j.applyNote), r.j);
    r = await t.req('POST', '/api/lora/load', { domains: ['no_such_domain'] }); check('沒有選到 adapter：通知原生端回到基底', r.j.active.length === 0 && seen.includes('clear') && /基底/.test(r.j.applyNote), { j: r.j, seen });
    seen.length = 0; r = await t.req('POST', '/api/lora/unload', {}); check('卸載時一併清掉原生端的 adapter', seen.includes('clear'), seen);
    delete t.h.loraApply; delete t.h.loraClear;
    r = await t.req('POST', '/api/lora/load', { domains: ['doc_knowledge'] });
  }
  r = await t.req('GET', '/api/lora'); check('登錄表顯示已載入', r.j.entries.find((e) => e.id === 'good').loaded === true && r.j.loaded.length === 1);
  r = await t.req('POST', '/api/lora/enable', { id: 'good', on: false }); r = await t.req('GET', '/api/lora'); check('停用會卸載並記住', !r.j.entries.find((e) => e.id === 'good').enabled && r.j.loaded.length === 0 && t.prefs().loraEnabled.good === false);
  r = await t.req('POST', '/api/lora/load', { domains: ['doc_knowledge'] }); check('停用的不會被載入', r.j.active.length === 0);
  { // 槽位管理（DESIGN.lora-training.md §14）：槽容量 16；釘選、手動卸載、替換（成功、套用失敗還原）
    await mkLora('pa', { domains: ['slotA'], eval: { groups: { g: { adapter: 0.9, base: 0.5 } } } }); await mkLora('pb', { domains: ['slotB'], eval: { groups: { g: { adapter: 0.9, base: 0.5 } } } });
    r = await t.req('POST', '/api/lora/load', { domains: ['slotA'] }); check('槽位：載入 pa', r.j.active.join() === 'pa', r.j);
    r = await t.req('GET', '/api/lora/status'); check('status：槽容量 16、已用 16、剩 0、slots 只有 pa', r.j.slotCapacity === 16 && r.j.usedRank === 16 && r.j.freeRank === 0 && r.j.slots.length === 1 && r.j.slots[0].id === 'pa', r.j);
    check('status：registered 含 model card（版本、描述、相容、釘選）', r.j.registered.some((c) => c.id === 'pa' && c.compat === 'ok' && c.pinned === false && 'version' in c && 'description' in c), r.j.registered[0]);
    r = await t.req('POST', '/api/lora/pin', { id: 'pa' }); check('釘選 pa', r.s === 200 && r.j.pinned === true, r.j);
    r = await t.req('POST', '/api/lora/unload', { id: 'pa' }); check('釘選的手動卸載 409 並說明', r.s === 409 && /釘選/.test(r.j.error), r.j);
    r = await t.req('POST', '/api/lora/replace', { outId: 'pa', inId: 'pb' }); check('釘選的替換 409（不強制）', r.s === 409 && /釘選/.test(r.j.error), r.j);
    r = await t.req('POST', '/api/lora/unpin', { id: 'pa' }); check('解除釘選', r.s === 200 && r.j.pinned === false, r.j);
    t.h.loraApply = async () => ({ ok: false, error: '主程序拒絕' });
    r = await t.req('POST', '/api/lora/replace', { outId: 'pa', inId: 'pb' }); check('套用失敗：409、rolledBack、舊的（pa）還在', r.s === 409 && r.j.rolledBack === true && r.j.active.join() === 'pa' && /主程序拒絕/.test(r.j.error), r.j);
    delete t.h.loraApply;
    r = await t.req('POST', '/api/lora/replace', { outId: 'pa', inId: 'pb' }); check('替換成功：pb 上線、pa 下線', r.s === 200 && r.j.active.join() === 'pb', r.j);
    r = await t.req('GET', '/api/lora/status'); check('替換結束後 status.replacing 為 null', r.j.replacing === null, r.j.replacing);
    r = await t.req('POST', '/api/lora/replace', { outId: 'nope', inId: 'pb' }); check('替換：不存在的 outId 回 404', r.s === 404, r.j);
    r = await t.req('POST', '/api/lora/pin', { id: 'nope' }); check('釘選：不存在的 id 回 404', r.s === 404, r.j);
    r = await t.req('POST', '/api/lora/unload', { id: 'pb' }); check('手動卸載：未釘選可卸', r.s === 200 && r.j.status.usedRank === 0, r.j);
    r = await t.req('POST', '/api/lora/unload', { id: 'nope' }); check('手動卸載：不存在的 id 回 404', r.s === 404);
  }
  r = await t.req('POST', '/api/lora/enable', { id: 'zzz', on: true }); check('不存在的 adapter 404', r.s === 404);
  await t.storage.deleteAsset('lora', 'noeval'); r = await t.req('GET', '/api/lora'); check('資產刪除後登錄表同步', !r.j.entries.find((e) => e.id === 'noeval'));
  // 網頁版
  const w = mk(false);
  r = await w.req('GET', '/api/backends?kind=lora'); check('網頁版後端全灰並說原因', r.j.desktop === false && r.j.backends.every((b) => !b.available && b.reason.length > 10), r.j);
  r = await w.req('POST', '/api/train/start', { name: 'a', cfg: { trainFile: 'x' } }); check('網頁版不能訓練並指向匯出訓練包', r.s === 400 && /匯出訓練包/.test(r.j.error), r.j);
  r = await w.req('POST', '/api/bench/start', {}); check('網頁版不能跑基準', r.s === 400 && /桌面版/.test(r.j.error));
  // 網頁版頁內訓練（h.webTrain）：沒接上時誠實說明；接上後 wasm-web 可用、可開始／狀態／暫停／匯出／匯入
  r = await w.req('GET', '/api/backends?kind=lora'); check('網頁版沒接頁內宿主時 wasm-web 列出並說原因', r.j.webTrain === false && r.j.backends.find((b) => b.id === 'wasm-web' && !b.available && /h\.webTrain/.test(b.reason)), r.j.backends);
  const wlog = []; let wpicked = null; const WT = {
    probe: async () => ({ available: true, reason: '', device: { name: 'WebAssembly 處理器' }, fingerprint: { backend: 'wasm-web' } }),
    start: async (p) => { wlog.push(['start', p]); return p.cfg.fail ? { ok: false, error: '沒有可用資料' } : { ok: true, jobId: 'web1_x' }; },
    status: (id) => ({ ok: true, jobId: id, state: 'running', step: 3, total: 10, loss: 1.5 }),
    pause: async (id) => { wlog.push(['pause', id]); return { ok: true, step: 3, checkpoint: true }; },
    stop: async (id) => { wlog.push(['stop', id]); return { ok: true }; },
    exportCheckpoint: async (name) => (name === 'ck' ? { ok: true, name: 'ck.fackpt', bytes: new Uint8Array([1, 2, 3]) } : { ok: false, error: '沒有檢查點' }),
    importCheckpoint: async (bytes, name) => ({ ok: true, name, step: 7, produced_by: { backend: 'cpu-py' } }),
  };
  const w2 = mk(false); w2.h.webTrain = WT; w2.h.pickFile = async () => wpicked;
  r = await w2.req('GET', '/api/info'); check('info 帶 webTrain 旗標', r.j.webTrain === true && r.j.desktop === false, r.j.webTrain);
  r = await w2.req('GET', '/api/backends?kind=lora'); check('網頁版接上宿主：wasm-web 可用且排最前、webTrain 旗標', r.j.webTrain === true && r.j.backends[0].id === 'wasm-web' && r.j.backends[0].available && r.j.note === '', r.j.backends.map((b) => b.id + b.available));
  // cudaweb：渲染行程的執行期狀態取代主行程的「沒有 GPU 上下文」說明
  const cw1 = mk(true, { studio_probe: () => ({ ok: true, backends: [{ id: 'cudaweb', available: false, reason: '此執行環境沒有 GPU 運算核心' }] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  cw1.h.cudawebEnvProbe = async () => ({ deviceReady: true, profile: 'test', webgl2: { available: true }, last: { layer: 'T1' } });
  r = await cw1.req('GET', '/api/backends?kind=lora'); const cwE = r.j.backends.find((b) => b.id === 'cudaweb');
  check('渲染行程有 WebGPU：cudaweb 可用、層級 T1、原因寫明', !!cwE && cwE.available === true && cwE.layer === 'T1' && /WebGPU（T1）/.test(cwE.reason) && cwE.source === 'renderer', cwE);
  const cw2 = mk(true, { studio_probe: () => ({ ok: true, backends: [{ id: 'cudaweb', available: false, reason: 'x' }] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  cw2.h.cudawebEnvProbe = async () => { throw new Error('取不到執行期'); };
  r = await cw2.req('GET', '/api/backends?kind=lora'); const cwF = r.j.backends.find((b) => b.id === 'cudaweb');
  check('執行期取不到：cudaweb 不可用且原因含具體錯誤', !!cwF && cwF.available === false && /取不到執行期/.test(cwF.reason), cwF);
  // llm_full：cudaweb 路由（假的 GPU）與 cpu-py 路由（假的主行程）
  const LFT = 'trainText';
  const LFdata = '{"text":"你好世界"}\n{"messages":[{"role":"user","content":"嗨"},{"role":"assistant","content":"你好"}]}\n';
  const lf0 = mk(true, { studio_probe: () => ({ ok: true, backends: [] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  r = await lf0.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', trainText: LFdata, steps: 2, cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('llm_full：沒有 WebGPU 裝置時 cudaweb 拒絕並寫原因', r.s === 409 && /cudaweb 不可用/.test(r.j.error), r.j);
  r = await lf0.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', steps: 2 });
  check('llm_full：沒有資料時拒絕', r.s === 400 && /請提供訓練資料/.test(r.j.error), r.j);
  r = await lf0.req('POST', '/api/llmfull/start', { name: '../x', backend: 'cudaweb', trainText: LFdata });
  check('llm_full：名稱不合法被擋', r.s === 400, r.j);
  // 假的 GPU：每步損失遞減、回傳快照
  const gpuSt = {};
  const fakeG = { nn: {}, device: {}, fullParamStep: async ({ state }) => { state.t = (state.t || 0) + 1; return { loss: 5 - state.t * 0.1, gradNorm: 1, ms: 3 }; },
    makeResidentState: (dev, c, init) => ({ P: { emb: Float32Array.from([1, 2]) }, M: { emb: new Float32Array(2) }, V: { emb: new Float32Array(2) }, t: 0 }),
    readResident: async (dev, S) => ({ t: S.t, P: S.P, M: S.M, V: S.V }), loadResident: (dev, S, snap) => { S.t = snap.t; } };
  const lf1 = mk(true, { studio_probe: () => ({ ok: true, backends: [] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  lf1.h.llmFullGpu = async () => fakeG;
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', trainText: LFdata, steps: 3, cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('llm_full cudaweb：開始回報列數與步數', r.s === 200 && r.j.started && r.j.steps === 3 && r.j.rows >= 1, r.j);
  for (let i = 0; i < 50 && lf1.h && (await lf1.req('GET', '/api/llmfull/status')).j.state === 'running'; i++) await new Promise((res) => setTimeout(res, 10));
  r = await lf1.req('GET', '/api/llmfull/status');
  check('llm_full cudaweb：每步有損失與毫秒、完成後有檢查點步數', r.j.state === 'done' && r.j.records.length === 3 && r.j.records.every((x) => typeof x.ms === 'number') && r.j.ckpt && r.j.ckpt.step === 3, r.j);
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', trainText: LFdata, steps: 2, resume: true, cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('llm_full cudaweb：續訓從記憶中的檢查點接續', r.s === 200 && r.j.resumed === true, r.j);
  for (let i = 0; i < 50 && (await lf1.req('GET', '/api/llmfull/status')).j.state === 'running'; i++) await new Promise((res) => setTimeout(res, 10));
  r = await lf1.req('GET', '/api/llmfull/status');
  check('llm_full cudaweb：續訓步號接續為 4、5', r.j.records.map((x) => x.step).join() === '4,5' && r.j.ckpt.step === 5, r.j.records);
  // P2：窗口直接給（body.rows）、讀取位置進檢查點、續訓核對讀取器位置與 next_batch
  const ROWS4 = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]];
  const dsAt = (w) => ({ epoch: 0, k: 0, lineOffset: 0, carry: [], windows: w, epochWindows: w, skipped: 0, sig: 'x' });
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', rows: [[1, 2, 3]], steps: 1, cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('P2 rows：長度不符的窗口被拒絕（400）', r.s === 400 && /長度/.test(r.j.error), r.j);
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', rows: ROWS4, steps: 2, dataState: dsAt(2), cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('P2 rows：直接給窗口可開始（200），不需要 trainText', r.s === 200 && r.j.started && r.j.rows === 3, r.j);
  for (let i = 0; i < 50 && (await lf1.req('GET', '/api/llmfull/status')).j.state === 'running'; i++) await new Promise((res) => setTimeout(res, 10));
  r = await lf1.req('GET', '/api/llmfull/status');
  check('P2 讀取位置：完成的檢查點帶著 data_state（原樣回傳）', r.j.state === 'done' && r.j.ckpt && r.j.ckpt.data_state && r.j.ckpt.data_state.windows === 2, r.j.ckpt);
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', rows: ROWS4, steps: 1, resume: true, dataStart: dsAt(1), dataState: dsAt(3), cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('P2 續訓：讀取器窗口與檢查點 next_batch 不一致 → 409 並寫明', r.s === 409 && /不一致/.test(r.j.error), r.j);
  r = await lf1.req('POST', '/api/llmfull/start', { name: 'lf1', backend: 'cudaweb', rows: ROWS4, steps: 1, resume: true, dataStart: dsAt(2), dataState: dsAt(3), cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('P2 續訓：讀取器窗口與 next_batch 一致 → 接續（200）', r.s === 200 && r.j.resumed === true, r.j);
  for (let i = 0; i < 50 && (await lf1.req('GET', '/api/llmfull/status')).j.state === 'running'; i++) await new Promise((res) => setTimeout(res, 10));
  r = await lf1.req('GET', '/api/llmfull/status');
  check('P2 續訓：檢查點更新為新的讀取位置', r.j.state === 'done' && r.j.ckpt.data_state && r.j.ckpt.data_state.windows === 3, r.j.ckpt);
  // cpu-py：主行程假的 start／status
  const lf2 = mk(true, { studio_probe: () => ({ ok: true, backends: [] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }), studio_llmfull_start: (p) => ({ ok: true, jobId: 'pj1', rowsSeen: p.rows.length }), studio_llmfull_status: () => ({ ok: true, state: 'done', records: [{ step: 1, loss: 4.2, ms: 12 }], ckpt: { step: 1 } }) });
  r = await lf2.req('POST', '/api/llmfull/start', { name: 'lf2', backend: 'cpu-py', trainText: LFdata, steps: 1, cfg: { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 } });
  check('llm_full cpu-py：交給主行程並回 jobId', r.s === 200 && r.j.jobId === 'pj1' && r.j.backend === 'cpu-py', r.j);
  r = await lf2.req('GET', '/api/llmfull/status');
  check('llm_full cpu-py：狀態取自主行程的每步紀錄', r.j.state === 'done' && r.j.records[0].ms === 12, r.j);
  // 自動後端：試跑 cudaweb（假 GPU）成功、cpu-py 試跑失敗（主行程沒有 studio_llmfull_start）→ 選 cudaweb 並寫明原因；同設定第二次走快取；手動指定不經自動
  const AUTO_CFG = { V: 258, d: 8, L: 1, H: 2, kvH: 1, F: 16, T: 4 };
  const lf4 = mk(true, { studio_probe: () => ({ ok: true, backends: [] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  lf4.h.llmFullGpu = async () => Object.assign({ info: 'test-gpu' }, fakeG);
  const waitIdle = async (w) => { for (let i = 0; i < 400; i++) { const st = (await w.req('GET', '/api/llmfull/status')).j.state; if (st !== 'running' && st !== 'selecting') return; await new Promise((res) => setTimeout(res, 10)); } };
  r = await lf4.req('POST', '/api/llmfull/start', { name: 'au1', backend: 'auto', trainText: LFdata, steps: 2, cfg: AUTO_CFG });
  check('自動：試跑後開始訓練（後端由自動決定）', r.s === 200 && r.j.backend === 'cudaweb' && r.j.started === true, r.j);
  await waitIdle(lf4);
  r = await lf4.req('GET', '/api/llmfull/status');
  check('自動：選擇結果寫明模式、後端、原因（cpu-py 試跑失敗的具體原因）', r.j.selection && r.j.selection.mode === 'auto' && r.j.selection.backend === 'cudaweb' && r.j.selection.cached === false && r.j.selection.trials.cudaweb.ok === true && r.j.selection.trials.cpuPy.ok === false && /cpu-py 試跑失敗/.test(r.j.selection.reason), r.j.selection);
  r = await lf4.req('POST', '/api/llmfull/start', { name: 'au1', backend: 'auto', trainText: LFdata, steps: 2, cfg: AUTO_CFG });
  await waitIdle(lf4);
  r = await lf4.req('GET', '/api/llmfull/status');
  check('自動：同規模同 GPU 第二次走快取，不重跑試跑', r.j.selection && r.j.selection.cached === true, r.j.selection);
  r = await lf4.req('POST', '/api/llmfull/start', { name: 'au2', backend: 'cudaweb', trainText: LFdata, steps: 1, cfg: AUTO_CFG });
  await waitIdle(lf4);
  r = await lf4.req('GET', '/api/llmfull/status');
  check('手動指定 cudaweb：選擇結果為手動，不經自動試跑', r.j.selection && r.j.selection.mode === 'manual' && r.j.backend === 'cudaweb', r.j.selection);
  const lf5 = mk(true, { studio_probe: () => ({ ok: true, backends: [] }), studio_select: () => ({ ok: false, chosen: null, reason: 'x' }) });
  r = await lf5.req('POST', '/api/llmfull/start', { name: 'au3', backend: 'auto', trainText: LFdata, steps: 2, cfg: AUTO_CFG });
  check('自動：沒有 WebGPU 且 cpu-py 也失敗 → 退回 cpu-py 並寫出兩邊原因', r.s === 409 || r.j.backend === 'cpu-py', r.j);
  r = await lf5.req('GET', '/api/llmfull/status');
  check('自動：沒有 WebGPU 時選擇結果寫明 cudaweb 不可用的原因', r.j.selection && r.j.selection.backend === 'cpu-py' && /cudaweb 不可用/.test(r.j.selection.reason), r.j.selection);
  // 協作開關：預設關；沒有 cudaweb 開不了且寫原因；有 cudaweb 可以開並持久保存（prefs.heteroCoop）
  r = await lf5.req('GET', '/api/hetero/coop');
  check('協作開關：預設關閉、說明標明實驗功能', r.j.prefs.enabled === false && /實驗功能/.test(r.j.note), r.j);
  r = await lf5.req('POST', '/api/hetero/coop', { enabled: true });
  check('協作開關：沒有 cudaweb 時開不了，寫出原因', r.s === 409 && /cudaweb 不可用/.test(r.j.error) && lf5.h.prefsGet().heteroCoop === undefined, r.j);
  r = await lf4.req('POST', '/api/hetero/coop', { enabled: true, mode: 'auto', cudawebShare: 0.62 });
  check('協作開關：有 cudaweb 可開，比例對齊 0.05 並持久保存', r.s === 200 && r.j.prefs.enabled === true && r.j.prefs.cudawebShare === 0.6 && lf4.h.prefsGet().heteroCoop.enabled === true, r.j);
  r = await lf4.req('GET', '/api/hetero/coop');
  check('協作開關：重讀保留設定與可否開啟的狀態', r.j.prefs.mode === 'auto' && r.j.canEnable.ok === true, r.j);
  r = await w2.req('POST', '/api/train/start', { name: 'ck', backend: 'wasm-web', cfg: { steps: 10, fromAsset: 'lora/a' } }); check('網頁版開始訓練走 h.webTrain', r.j.ok && r.j.web && r.j.jobId === 'web1_x' && wlog[0][1].cfg.steps === 10, r.j);
  r = await w2.req('POST', '/api/train/start', { name: 'bad name/..', backend: 'wasm-web' }); check('名稱不合法被擋', r.s === 400);
  r = await w2.req('POST', '/api/train/start', { name: 'f', backend: 'wasm-web', cfg: { fail: 1 } }); check('宿主回失敗時 409 並帶原因', r.s === 409 && /沒有可用資料/.test(r.j.error), r.j);
  r = await w2.req('POST', '/api/train/start', { name: 'ck', backend: 'wasm-web', cfg: { steps: 10 } });
  r = await w2.req('GET', '/api/train/status'); check('狀態走 h.webTrain', r.j.state === 'running' && r.j.step === 3, r.j);
  r = await w2.req('POST', '/api/train/pause', {}); check('暫停走 h.webTrain 並回步數', r.j.ok && r.j.step === 3 && wlog.some((x) => x[0] === 'pause'), r.j);
  r = await w2.req('POST', '/api/train/checkpoint/export', { name: 'ck' }); check('匯出檢查點交給 download', r.j.ok && r.j.name === 'ck.fackpt' && w2.downloads.length === 1 && w2.downloads[0].n === 'ck.fackpt', r.j);
  r = await w2.req('POST', '/api/train/checkpoint/export', { name: 'none' }); check('沒有檢查點時 404', r.s === 404);
  wpicked = { name: 'from-desktop.fackpt', bytes: new Uint8Array([9]) }; r = await w2.req('POST', '/api/train/checkpoint/import', {}); check('匯入檢查點（檔名當預設名稱）', r.j.ok && r.j.name === 'from-desktop' && r.j.step === 7, r.j);
  wpicked = null; r = await w2.req('POST', '/api/train/checkpoint/import', {}); check('取消挑選不報錯', r.j.cancelled === true);
  r = await w2.req('POST', '/api/train/stop', {}); check('停止走 h.webTrain', r.j.ok && wlog.some((x) => x[0] === 'stop'));
  r = await w2.req('POST', '/api/bench/start', {}); check('網頁版仍不能跑桌面基準', r.s === 400);
  // 桌面版：選 wasm-web 且有宿主時也走頁內；不選則仍走原本的子行程
  const dw = mk(true, { studio_train_start: () => ({ ok: true, jobId: 'job_desktop' }) }); dw.h.webTrain = WT;
  r = await dw.req('POST', '/api/train/start', { name: 'd1', backend: 'wasm-web', cfg: { steps: 5 } }); check('桌面版選 wasm-web 走頁內宿主', r.j.web === true && r.j.jobId === 'web1_x', r.j);
  const dw3 = mk(true, { studio_probe: () => ({ ok: true, kind: 'lora', backends: [{ id: 'cpu-py', available: true, reason: '' }, { id: 'wasm-web', available: false, reason: '由渲染行程執行' }] }), studio_select: () => ({ ok: true, chosen: 'cpu-py', order: ['cpu-py'] }) }); dw3.h.webTrain = WT;
  r = await dw3.req('GET', '/api/backends?kind=lora'); check('桌面版清單：wasm-web 用頁內宿主的探測取代，並帶 webTrain 旗標', r.j.desktop === true && r.j.webTrain === true && r.j.backends.find((b) => b.id === 'wasm-web').available === true && r.j.backends.find((b) => b.id === 'cpu-py').available, r.j.backends);
  const dw2 = mk(true, { studio_train_start: () => ({ ok: true, jobId: 'job_desktop' }) }); dw2.h.webTrain = WT;
  r = await dw2.req('POST', '/api/train/start', { name: 'd2', backend: 'cpu-py', cfg: { trainFile: 'x.jsonl', outputDir: '/o' } }); check('桌面版選 cpu-py 仍走子行程', r.j.jobId === 'job_desktop' && !r.j.web, r.j);
  // exportCaps 接上主行程偵測（DESIGN §20.3 第 2 項）：流程 API 讀取前會問一次（節流），工具找到也不宣稱可用（執行器未寫）
  const dx = mk(true, { studio_export_tools: () => ({ ok: true, tools: { optimum: { found: true }, onnxruntime: { found: true }, llamaCpp: { found: true } } }) });
  r = await dx.req('GET', '/api/pipeline?kind=lora&name=none'); check('流程 API 會向主行程問匯出工具', dx.calls.some((c) => c[0] === 'studio_export_tools'), dx.calls.map((c) => c[0]));
  check('工具全找到時匯出仍不可用（回應不含 onnx／gguf 可用旗標）', !JSON.stringify(r.j).includes('"onnxExport":true') && !JSON.stringify(r.j).includes('"ggufExport":true'), r.j);
  const nCalls = dx.calls.filter((c) => c[0] === 'studio_export_tools').length;
  await dx.req('GET', '/api/pipeline?kind=lora&name=none'); check('節流：30 秒內不重問', dx.calls.filter((c) => c[0] === 'studio_export_tools').length === nCalls);
  // 資料集逐筆編輯（DESIGN §22.2 第 3 項）：讀分頁、修改、刪除（要確認）、新增；寫回後資產的雜湊核對仍通過；壞檔與非 data/ 路徑拒絕
  const de = mk(false);
  const dsFiles = { 'data/train.jsonl': enc('{"q":1}\n{"q":2}\n{"q":3}\n') };
  const dsMan = Asset.createManifest({ kind: 'trainer', name: 'ds1', files: dsFiles, counts: {}, owner: 'user', created: '2026-11-12T00:00:00.000Z' });
  await de.storage.saveAsset({ manifest: dsMan, files: dsFiles }, { replace: true });
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds1&path=data%2Ftrain.jsonl'); check('逐筆：讀取 3 筆、可編輯、不 evalStale', r.j.ok && r.j.editable === true && r.j.total === 3 && r.j.items[2].index === 2 && r.j.evalStale === false, r.j);
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds1&path=data%2Fnope.jsonl'); check('逐筆：沒有的檔案 404', r.s === 404);
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds1&path=manifest.json'); check('逐筆：非 data/ 路徑拒絕', r.s === 400);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'update', index: 1, row: { q: 9 } });
  check('逐筆：修改第 2 筆成功', r.j.ok && r.j.total === 3, r.j);
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds1&path=data%2Ftrain.jsonl&offset=1&limit=1'); check('逐筆：修改後讀回是新內容', r.j.items[0].preview === '{"q":9}', r.j);
  r = await de.req('GET', '/api/asset?kind=trainer&name=ds1'); check('逐筆：寫回後資產雜湊核對仍通過', r.j.verify.ok === true, r.j.verify);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'delete', index: 0 });
  check('逐筆：刪除沒確認 → 400 並要求確認', r.s === 400 && r.j.needsConfirm === true, r.j);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'delete', index: 0, confirmed: true });
  check('逐筆：確認後刪除第 1 筆（剩 2 筆）', r.j.ok && r.j.total === 2, r.j);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'add', row: { q: 'new' } });
  check('逐筆：新增接在尾端（3 筆）', r.j.ok && r.j.total === 3, r.j);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'update', index: 7, row: { q: 1 } });
  check('逐筆：索引越界 400', r.s === 400, r.j);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds1', path: 'data/train.jsonl', op: 'update', index: 0, row: 'str' });
  check('逐筆：內容不是物件 400', r.s === 400, r.j);
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds1&path=data%2Ftrain.jsonl&offset=0&limit=10');
  check('逐筆：最後內容正確（9、new）', r.j.total === 3 && r.j.items[0].preview === '{"q":9}' && r.j.items[2].preview === '{"q":"new"}', r.j);
  const dsBad = { 'data/broken.jsonl': enc('{"q":1}\n{oops\n') };
  await de.storage.saveAsset({ manifest: Asset.createManifest({ kind: 'trainer', name: 'ds2', files: dsBad, counts: {}, owner: 'user', created: '2026-11-12T00:00:00.000Z' }), files: dsBad }, { replace: true });
  r = await de.req('GET', '/api/dataset/rows?kind=trainer&name=ds2&path=data%2Fbroken.jsonl'); check('逐筆：壞行的檔案不給編，寫第 2 行', r.j.editable === false && /第 2 行/.test(r.j.reason), r.j);
  r = await de.req('POST', '/api/dataset/edit', { kind: 'trainer', name: 'ds2', path: 'data/broken.jsonl', op: 'add', row: { q: 2 } }); check('逐筆：壞檔的寫入也拒絕（409）', r.s === 409, r.j);
    // LoRA（第三輪）：資料資產列在 dataOnly、訓練秩與槽寬分開、版本與限制、評量格式（card）、原生套用狀態、版本比較、匯入說明
    {
      const f4 = { 'weights/lora.bin': mkw(1000) };
      const evalCard = { split_legal_rate: { base: 0, tuned: 1, n: 60 } };
      const man = (name, base, ver, lim) => Asset.createManifest({ kind: 'lora', name, files: f4, base, compat: { base, rank: 16, alpha: 8, prompt_format_version: 1 }, owner: 'user', eval: evalCard, counts: { weight_bytes: 1000 }, extra: { lora: { domains: ['decompose'], trained_rank: 4, version: ver, description: '拆題', known_limits: lim, size: 1000 } } });
      await t.storage.saveAsset({ manifest: man('dec4', 'Qwen/Qwen3-0.6B', '1.0.0', ['範圍外退步：self_validate 負例 2→0']), files: f4 }, { replace: true });
      r = await t.req('GET', '/api/lora'); check('資料資產列在 dataOnly（不靜默消失）', (r.j.dataOnly || []).indexOf('corpus-wiki') >= 0, r.j.dataOnly);
      r = await t.req('GET', '/api/lora/status'); const reg4 = (r.j.registered || []).find((x) => x.id === 'dec4');
      check('訓練秩 4、槽寬 16、版本與限制', !!reg4 && reg4.rank === 4 && reg4.slotRank === 16 && reg4.version === '1.0.0' && reg4.limits.length === 1 && reg4.compat === 'ok', reg4);
      check('model card 的評量格式算出贏', !!reg4 && !!reg4.evalMetrics && reg4.evalMetrics.split_legal_rate.tuned === 1 && reg4.eval && reg4.eval.win.indexOf('split_legal_rate') >= 0, reg4 && reg4.eval);
      check('沒有原生橋接時狀態誠實標示不可用', !!r.j.native && r.j.native.available === false, r.j.native);
      t.h.loraStatus = async () => ({ ok: true, last: { ok: true, id: 'dec4', applied: ['dec4'], items: [{ id: 'dec4', applied: true }] } });
      r = await t.req('GET', '/api/lora/status'); check('原生套用狀態（主行程）回傳到畫面', !!r.j.native && r.j.native.last.applied.join() === 'dec4', r.j.native);
      delete t.h.loraStatus;
      r = await t.req('GET', '/api/lora/compare?a=dec4&b=good'); check('版本比較：版本與限制有差異', !!r.j.diff && r.j.diff.same === false && r.j.diff.rows.some((x) => x.field === '版本' && x.changed), r.j);
      r = await t.req('GET', '/api/lora/compare?a=dec4&b=nope'); check('版本比較：不存在回 404', r.s === 404, r.s);
      const incoming = man('dec4', 'Qwen/Qwen3-0.6B', '2.0.0', ['範圍外退步：self_validate 負例 2→0', '新增的限制：y']);
      t.setPicked({ name: 'dec4.fatrain', bytes: Fatrain.exportAsset({ manifest: incoming, files: f4 }, {}).bytes });
      r = await t.req('POST', '/api/import/pick');
      check('匯入 LoRA：同名版本差異與新增的限制', !!r.j.loraReport && r.j.loraReport.ok === true && r.j.loraReport.versionDiff && r.j.loraReport.versionDiff.same === false && r.j.loraReport.versionDiff.limitsAdded.join() === '新增的限制：y', r.j.loraReport);
      t.setPicked({ name: 'badbase.fatrain', bytes: Fatrain.exportAsset({ manifest: man('badbase', 'Other/Model', '1.0.0', []), files: f4 }, {}).bytes });
      r = await t.req('POST', '/api/import/pick');
      check('匯入 LoRA：基底不同 → 說明為 reject 並寫原因', !!r.j.loraReport && r.j.loraReport.ok === false && /基底模型不同/.test(r.j.loraReport.error || ''), r.j.loraReport || r.j);
    }
    // 聊天每輪路由用的登錄表存取器（不需要 HTTP 監聽）
{ const C2 = require('../../host/studio_server_core.js').createServer({}); check('createServer 回傳 registry()（聊天路由取得登錄表）', typeof C2.registry === 'function' && typeof C2.route === 'function'); }
    // 工具清單雜湊：主程式給了就進相容性環境（env.tool_catalog_sha256）；給不出來就照實說「算不出」，不假裝比對過
    { const H = (c) => c.repeat(64); const Fa = require('../../core/fatrain_core.js');
      void Fa;
      const t2 = mk(true); t2.h.toolCatalogSha256 = async () => H('e');
      let rr = await t2.req('GET', '/api/lora'); check('主程式給工具雜湊 → env 帶上', rr.j.env.tool_catalog_sha256 === H('e'), rr.j.env);
      const t3 = mk(true); t3.h.toolCatalogSha256 = async () => { throw new Error('boom'); };
      rr = await t3.req('GET', '/api/lora'); check('工具雜湊算失敗 → env 留空、不拋錯', rr.s === 200 && rr.j.env.tool_catalog_sha256 === undefined, rr.j && rr.j.env);
      const t4 = mk(true); rr = await t4.req('GET', '/api/lora'); check('沒提供工具雜湊函式 → env 沒有此欄', rr.j.env.tool_catalog_sha256 === undefined, rr.j.env);
    }
console.log(ok + ' passed, ' + bad.length + ' failed', bad); process.exit(bad.length ? 1 : 0);
})();
