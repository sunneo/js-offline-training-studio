// 主畫面＝引導入口、其他功能收進「更多工具」的接線檢查（靜態；真實操作由真 Electron 評估驗證）。用法：node tests/viewer/studio_viewer_home_test.js
const fs = require('fs'), path = require('path');
const T = fs.readFileSync(path.join(__dirname, '../../viewer/studio-viewer.template.html'), 'utf8');
const Lay = require(path.join(__dirname, '../../core/studio_layout_core.js'));
let ok = 0, bad = 0; const check = (n, c) => { if (c) ok++; else { bad++; console.log('FAIL ' + n); } };
check('預設是引導入口（啟動時 initHome，不再直接 render 兩個窗格）', /catch\(e\)\{\}initHome\(\)\}\)\(\);/.test(T) && /var VIEW='guided'/.test(T));
check('引導入口放在 #home，並且只建一次（切換工具不丟狀態）', /hm\.appendChild\(guidedEntryPanel\(\)\)/.test(T) && (T.match(/guidedEntryPanel\(\)/g) || []).length === 2);
check('訓練分頁裡不再重複放引導入口（舊精靈只在進階模式）', !/body\.appendChild\(guidedEntryPanel\(\)\)/.test(T));
check('有「更多工具」與「回到引導訓練」按鈕，更多工具是有鍵盤操作的選單', /id="bMore"/.test(T) && /id="bHome"/.test(T) && /role:'menuitem'/.test(T) && /ArrowDown/.test(T) && /Escape/.test(T));
// 十個分頁都要找得到入口：九個直接開，訓練分頁走「進階模式（全部設定）」
const m = /var MORE=\[(.*?)\];\r?\nfunction buildMore/s.exec(T);
const ids = m ? [...m[1].matchAll(/\['([^']+)','(\w+)'(,1)?\]/g)].map((x) => x[2]) : [];
Lay.IDS.forEach((id) => check('更多工具涵蓋分頁 ' + id, ids.indexOf(id) >= 0));
check('進階模式（全部設定）帶舊的精靈與全部設定', /\['進階模式（全部設定）','train',1\]/.test(T) && /window\.__faTrainMode/.test(T));
check('點工具沿用現有分頁機制（openTab、activate、max 成單獨一欄）', /Lay\.openTab\(L,id\)/.test(T) && /Lay\.activate\(N,id\)/.test(T) && /N\.max=side/.test(T));
check('模型類型警告只在真的沒接上才顯示，且是小提示不是橫幅', /var bad=MT_MISSING\|\|!MTYPES\.length/.test(T) && /\.gd-hint\{[^}]*font-size:12px/.test(T));
check('新增樣式文字不小於 12px', !/\.(gd|gd-[\w-]+|gd-card [\w.-]+)\{[^}]*font-size:(?:[0-9]|1[01])px/.test(T));
check('選單項目用人話命名（沒有 Close／英文縮寫混入）', ids.length === 10 && !/data-tool[^>]*Close/.test(T));
check('畫圖畫面有 step2draw、step3draw、step4draw，並從三個步驟分流', /function step2draw\(\)/.test(T) && /function step3draw\(\)/.test(T) && /function step4draw\(\)/.test(T) && /if\(S\.topic==='draw'\)return step2draw\(\)/.test(T) && /if\(S\.topic==='draw'\)return step3draw\(\)/.test(T) && /if\(S\.topic==='draw'\)return step4draw\(\)/.test(T));
check('畫圖開始呼叫擴散開始與狀態路由，取樣圖與訓練圖用小畫布顯示', /\/api\/diffusion\/start/.test(T) && /\/api\/diffusion\/status/.test(T) && /id:'gdSamples'/.test(T) && /createImageBitmap/.test(T));
check('畫圖資料：圖片資料夾用整個資料夾選取，圖縮成 8×8 彩色、最多 64 張，同名文字檔與 jsonl／csv 對照表給描述', /webkitdirectory/.test(T) && /out\.length<64/.test(T) && /parseCaptionTable/.test(T) && /pairCaptions/.test(T) && /\.txt/.test(T));
check('畫圖畫面：訓練後有文字輸入框、引導係數滑桿、畫圖按鈕，呼叫取樣路由；沒文字會退回並說明', /id:'gdPrompt'/.test(T) && /id:'gdGuide'/.test(T) && /id:'gdDraw'/.test(T) && /\/api\/diffusion\/sample/.test(T) && /退回|不依文字/.test(T) && /id:'gdNoText'/.test(T));
check('畫圖畫面不再有「還不能依文字畫」警語', !/還不能依文字畫/.test(T));
check('畫圖「已開始」訊息用實際送出的步數（body.steps），不用方案計畫的步數', T.indexOf("'；步數 '+body.steps+'；圖 '")>=0 && T.indexOf("'；步數 '+p.draw.steps+'；圖 '")<0);
console.log(ok + ' passed, ' + bad + ' failed'); process.exit(bad ? 1 : 0);
