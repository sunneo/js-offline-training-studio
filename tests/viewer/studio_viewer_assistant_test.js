'use strict';
// AI 助理對話框（viewer/studio-viewer.template.html）的靜態檢查：預設收合、沒有核心或沒有 AI 時的降級說明、線上要同意才送、
// 只讀檔案前 8 KB、確認只填表單不開始訓練、引導入口原有行為不變。真實操作由真桌面版評估驗證（本測試不啟動瀏覽器）。
// 用法：node tests/viewer/studio_viewer_assistant_test.js
const fs = require('fs'), path = require('path');
const T = fs.readFileSync(path.join(__dirname, '../../viewer/studio-viewer.template.html'), 'utf8');
let ok = 0, bad = 0;
const check = (n, c) => { if (c) ok++; else { bad++; console.log('FAIL ' + n); } };

const start = T.indexOf('function assistantPanel(){');
const end = T.indexOf('function initHome(){', start);
const block = start >= 0 && end > start ? T.slice(start, end) : '';

check('助理函式存在，且出現在 initHome 之前', start >= 0 && end > start);
check('首頁的引導入口後面加上助理對話框（引導入口仍只建一次）', /hm\.appendChild\(guidedEntryPanel\(\)\);hm\.appendChild\(assistantPanel\(\)\);/.test(T) && (T.match(/guidedEntryPanel\(\)/g) || []).length === 2);
check('預設收合：內容區 display:none，按鈕 aria-expanded 為 false', /id:'gdAIBody',style:'display:none'/.test(block) && /'aria-expanded':'false'/.test(block));
check('收合按鈕會切換內容區與 aria-expanded', /tog\.onclick=function\(\)\{var open=body\.style\.display==='none';/.test(block) && /setAttribute\('aria-expanded',String\(open\)\)/.test(block));
check('沒有助理核心（window.FaGuideAssistant）時顯示說明，不拋錯', /window\.FaGuideAssistant/.test(block) && /助理核心未載入/.test(block) && /if\(!CA\)\{/.test(block));
check('沒有接上 AI（window.FaGuideAskAI 缺）時明說「沒有接上 AI，用規則判斷」', /window\.FaGuideAskAI/.test(block) && /沒有接上 AI，用規則判斷/.test(block));
check('線上模式：有預覽區（將送出的內容）與「同意送出」勾選，沒勾就不呼叫 AI', /id:'gdAIPreview'/.test(block) && /同意送出/.test(block) && /id:'gdAIConsent'/.test(block) && /online&&!consent\.checked/.test(block));
check('逐字預覽：預覽來自核心的 outboundFor（與送出的字串同一套流程），線上模式才顯示；文字改動也會重算', /CA\.outboundFor\(sendArgs\(txt\.value\)\)/.test(block) && /if\(!rOn\.checked\)\{prev\.style\.display='none'/.test(block) && /txt\.addEventListener\('input',refreshPreview\)/.test(block));
check('逐字預覽：送出前先算一次預覽，送出的每一段都與預覽逐字比對，不同就不送出', /pv=await CA\.outboundFor\(args\)/.test(block) && /if\(!pv\[i\]\|\|pv\[i\]!==p\)/.test(block) && /throw new Error\('預覽與送出內容不同'\)/.test(block));
check('逐字預覽：隱私說明寫明「原樣送出、只有這些」，離線不送出', /原樣送給線上 AI，只有這些，不含其他資料/.test(block) && /離線模式不送出任何內容/.test(block));
check('離線模式有說明資料不離開本機', /離線（資料不離開本機）/.test(block));
check('大檔不整個讀：文字檔最多讀 2 MB（超過標為抽樣並截到最後一個換行），側寫的前段 8 KB，圖片只量尺寸', /LIM=2097152/.test(block) && /f\.slice\(0,Math\.min\(f\.size,LIM\)\)/.test(block) && /base\.sampled=true/.test(block) && /lastIndexOf\('\\n'\)/.test(block) && /imgSize\(f\)/.test(block));
check('側寫：讀完的檔案交給 FaProfileReport.build，報告顯示在對話框，警告與錯誤會列為風險提示', /FaProfileReport\.build\(out\)/.test(block) && /風險提示：/.test(block) && /\(警告\|錯誤\)/.test(block));
check('選檔案或資料夾：資料夾用 webkitdirectory，一次最多 200 個', /webkitdirectory:true/.test(block) && /slice\(0,200\)/.test(block));
check('確認與換一個按鈕只在有提議時顯示，並送「好」與「換一個」', /setButtons\(!!r\.proposal\)/.test(block) && /go\('好'\)/.test(block) && /go\('換一個'\)/.test(block));
check('確認只呼叫 FaGuidedApply 填表單，不呼叫開始訓練的 API', /window\.FaGuidedApply\(r\.apply\.sel\)/.test(block) && !/\/api\/llmfull\/start/.test(block) && !/\/api\/diffusion\/start/.test(block));
check('助理的輸入只送給核心的 assistantTurn，不直接送 AI 以外的端點', /CA\.assistantTurn\(/.test(block) && !/api\(/.test(block));
check('引導入口有填表單的入口 window.FaGuidedApply 與取能力的 window.FaGuidedCaps（只填，不開始）', /window\.FaGuidedApply=function\(sel\)\{/.test(T) && /window\.FaGuidedCaps=function\(\)\{return S\.caps\}/.test(T) && /go\(3\)/.test(T));
check('引導入口既有的步驟與按鈕文字沒有改（主題、方向、資料、開始）', /\{n:1,t:'主題'\},\{n:2,t:'方向'\},\{n:3,t:'資料'\},\{n:4,t:'開始'\}/.test(T));
check('貼路徑：輸入框與「讀取這個資料夾」按鈕，讀到的檔案走跟選檔案一樣的路徑；沒有 FaGuideScan 時說明改用選資料夾', /id:'gdAIPath'/.test(block) && /function readPath\(\)/.test(block) && /window\.FaGuideScan\(p\)/.test(block) && /readFiles\(files\)/.test(block) && /改按「選資料夾」/.test(block));
check('一鍵續訓之前的進度：引導入口的狀態文字會算預估剩餘時間（只在執行中、有步數時）', /var GRUN=null/.test(T) && /function etaText\(s,rs\)/.test(T) && /state!=='running'/.test(T) && /GRUN=\{t0:Date\.now\(\)/.test(T));
check('錯誤訊息：三次都是同樣的失敗只說一次（不重複三行）', /AI 三次都失敗/.test(block) && /tr\.every\(function\(t\)/.test(block));
check('一鍵續訓：同樣的設定加上 resume:true、名稱不變；結束後才出現（gdResume）；續訓時不顯示舊的預估時間', /function resumeRun\(\)/.test(T) && /Object\.assign\(\{\},GLAST\.body,\{resume:true\}\)/.test(T) && /id:'gdResume'/.test(T) && /GRUN=null;msg\.textContent='續訓送出中/.test(T));
check('訓練後指引：結束後說明結果與怎麼用，不假裝能試用或匯出（只說目前還不能）；開始與續訓共用同一個狀態迴圈', /function usageText\(s,nm\)/.test(T) && /目前引導入口還不能直接試用或匯出它/.test(T) && /async function watch\(tok,t0\)/.test(T) && /afterRun\(s\);return/.test(T));
check('訓練日誌：虛擬列表（固定行高、只渲染可見範圍＋緩衝、requestAnimationFrame 節流、往上捲暫停並有「回到最新」）；摘要列固定在上方；舊的整頁列出只留在匯出', /function LogView\(height\)/.test(T) && /requestAnimationFrame\(flush\)/.test(T) && /回到最新/.test(T) && /ROW=18,BUF=12/.test(T) && /stat\.style\.cssText='position:sticky;top:0/.test(T) && /匯出日誌（下載）/.test(T) && /window\.FaLogView=LogView/.test(T) && /window\.FaLastTrainView=\{/.test(T));
check('損失圖：canvas 依像素欄取 min／max（成本只跟解析度有關）；ResizeObserver＋devicePixelRatio；同位置增量重畫（dirty 範圍）；y 範圍改變才整張重畫；多張圖共用 rAF；懸停用像素欄反查', /function LossPlot\(height\)/.test(T) && /new ResizeObserver/.test(T) && /devicePixelRatio/.test(T) && /function drawRange\(lo,hi\)/.test(T) && /if\(nmin!==yMin\|\|nmax!==yMax\)/.test(T) && /function plotSchedule\(p\)/.test(T) && /Math\.floor\(\(e\.clientX-r\.left-PAD\)\/colPx\(\)\)/.test(T) && /contain:layout paint size/.test(T));
check('助理文字不把 AI 之外的英文縮寫夾進中文句（說明句）', !/說明[^'\n]*\bLLM\b/.test(block));

// 每一段行內腳本都要能編譯（只編譯、不執行）
const scripts = [...T.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
let compiled = 0, compileErr = null;
scripts.forEach((s) => { try { new Function(s); compiled++; } catch (e) { compileErr = compileErr || e; } });
check('行內腳本都能編譯（語法檢查）' + (compileErr ? '：' + compileErr.message : ''), scripts.length > 0 && compiled === scripts.length);

console.log(ok + ' passed, ' + bad + ' failed');
process.exit(bad ? 1 : 0);
