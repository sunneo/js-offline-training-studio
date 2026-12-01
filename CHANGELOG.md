# 變更記錄

## 擴散「GPU 移植版」選項（2026-12-01）

- 新後端 `js-gpu`（WebGPU，f32，js-gpgpu 1.10.0 的 `ops/pixart_gpu.js`）：**實驗、預設關**（不指定後端仍是 `js-port`；頁面卡片標「實驗，預設關」）。需要渲染行程的 WebGPU 裝置；沒有裝置或曾經失敗過，就照 CPU 移植版跑完並在狀態與頁面標示「GPU 失敗後永久退回」與原因；GPU 在訓練中失敗（更新階段之前）永久退回 CPU（記進偏好 `diffusionGpuBroken`，能力旗標 `jsGpu` 變 false）；更新階段才失敗則狀態不一致，直接報錯停止。檢查點與續訓沿用 v2（同一個 tr 結構，GPU 狀態本來就在主機端）。
- 效能（誠實）：目前 GPU 版每步約 1850 ms，CPU 移植版約 6–10 ms（Intel Xe-LPG，D16／2 區塊／批次 2；見 js-gpgpu CHANGELOG 1.10.0），所以此選項只是通過對拍的功能版，不是加速。

## 擴散 JS 移植版的檢查點與續訓（2026-12-01）

- js-port 後端現在可存檢查點（自動每 10%、`ckptAt`、最終 `fin_`）與續訓：檔案由主行程寫到 `diffusion-ckpt/<名稱>-js/`（`studio_diffusion_ckpt_write／read`）。v2 檢查點另帶 `exact.f64`（權重、AdamW 一階與二階矩、EMA 的 Float64 原值），所以 JS 內「2 步存檔＋續 1 步」與「一次跑 3 步」的權重、m、v、EMA 與衰減步數計數逐位相同（`tests/core/diffusion_port_core_test.js`、`tests/host/diffusion_route_test.js`）；f32 檔仍供 python 與其他後端互讀。EMA 衰減依步數計數，續訓時還原。
- 瀏覽器端沒有 Node crypto 時，sha256 改用 asset_core 的純 JS 版（`DCo.setSha`）。
- 測試不再寫死 Python 3.10：找有 torch 的 python，沒有就略過並說明；`studio_host.test.js` 的假 cp 補 `execFile`（仍有 4 項既有失敗：六種後端清單含 cudaweb 的預期、匯出環境的 Windows 路徑）。

## 擴散（畫圖）切換到 diffusers 移植版（2026-12-01）

- 產品的擴散路徑改為**移植自 diffusers v0.35.2**（Apache-2.0）的 PixArtTransformer2DModel、DDPMScheduler、DDIMScheduler、EMAModel 與官方訓練範例的迴圈：`core/diffusion_port_core.js`（接線，呼叫 js-gpgpu ≥ 1.8.0 的 `ops/pixart_*.js`）；cpu-py 後端是 `python/diffusion_port_job.py`（呼叫 `python/vendor/diffusers_port`，diffusers 0.35.2 原樣）。
- 後端：`js-port`（JS 移植版，處理器）與 `cpu-py`（Python，diffusers）。顯示卡（WGSL）整模型版未完成，`cudaweb` 要求回 409 並說明；頁面與能力查詢標示目前引擎與裝置。JS 移植版暫時沒有檢查點存檔與續訓（缺口，請用 cpu-py）。
- 檢查點 v2（`kind: diffusion`、`version: 2`、`rng.algo: step-seeded`）：張量鍵名是 diffusers 的 state_dict 鍵名（另有 `text_emb.weight`、`text_null_emb`）；`params／opt_m／opt_v／ema` 四個 fa-f32 檔；指紋欄位換成 PixArt 設定（family、source、H、W、C、patch、d、heads、L、T、pred、lr、batch、ema、clip…）。版本 1（舊的自設計模型）可讀，但明確拒絕續訓到移植版（`legacy/` 內保留舊載入器）。`python/diffusion_ckpt_v2.py` 與 JS 的 `packCkpt／restoreInto` 雙向互通（`tests/host/diffusion_port_job_test.js`）。
- 驗收（實測，見測試）：
  - `tests/core/diffusion_port_oracle_test.js`：python vendored 版（float64）以種子產生權重後匯出，JS 載入，三種預測目標、批次 2、空 caption 的前向、損失、全部參數的一步梯度、一步 AdamW 逐元素一致（容差 1e-6，最大誤差約 2.3e-7）；突變測試（一個權重放大 1%）必須失敗。
  - `tests/core/diffusion_port_init_test.js`：初始化的 80 個張量名稱、形狀與 diffusers 完全相同，分布通過 Kolmogorov–Smirnov 檢定（聯合 α≈1e-3）並對 python 版統計量；沒有 adaLN 零初始化（diffusers 的這個類別沒有）；位置表對 diffusers 最大誤差 3e-8。
- 搬到 `legacy/`：`core/diffusion_core.js`、`training/dit_device.js`、`python/diffusion_cpu.py`、`python/diffusion_make_expected.py`（檔頭標「舊實作，非移植，不作為對外主張，預設不用」）；舊測試改名 `tests/legacy/*.legacy.*`（不在測試執行器內）。產品與頁面不再引用 legacy。`python/diffusion_ckpt.py`（版本 1 的 python 讀寫）留在原處，因為實驗腳本 `python/diffusion_port.py` 還在用。
- 與 diffusers 的偏離清單見 js-gpgpu CHANGELOG 1.8.0（位元組詞元取代文字編碼器、可學習空嵌入、初始化亂數、T＝100、CPU 引擎）。

## 標示（2026-12-01）

- `training/dit_device.js`、`core/diffusion_core.js`：自設計的最小 DiT（RMSNorm、SwiGLU、時間向量加到 token），**舊實作，非移植，不作為對外主張，預設不用**。移植版在 js-gpgpu（`ops/pixart_cpu.js`、`ops/pixart_load.js`，來源 diffusers v0.35.2）。搬到 legacy/ 待接線後再做。

## 未發布（工作中）

- `training/dit_device.js`：參數、Adam 的 m、v 改為顯示卡常駐（`residentCreate`），跨步保留在裝置緩衝區；整步（前向、損失、反向、AdamW 核心）在同一批次，每步只回讀損失與 ε̂；`residentToHost` 才回讀參數與狀態（存檢查點、取樣、比對）。嵌入表的梯度與條件向量改在裝置上算（矩陣乘），不再由主機散回。舊呼叫方式（沒有 `state`）仍可用。
- 驗證（實測）：
  - 假裝置 node 測試：`diffusion_device_ckpt_test` 14 項通過（含常駐 3 步＝舊路徑 3 步逐位相同；常駐 2 步＋存檔＋讀回＋第 3 步＝不中斷 3 步逐位相同）；`diffusion_cond_parity_test` 55 項通過。假裝置的 WGSL 由 CPU 參考執行，所以逐位相同只證明主機端流程，不證明 GPU 的逐位結果。
  - 真 Chrome（Intel Xe-LPG，WebGPU）對 PyTorch CPU（float64），同種子同資料 6 步：Adam 第 1、2 步損失相對誤差 5e-8、3e-7，第 3 到 6 步 3.6e-4 到 6.1e-4（Adam 對近零梯度放大浮點誤差；SGD 對照 6 步 ≤ 7e-8）。
  - 每步時間（Intel Xe-LPG，同一頁、K＝2 到 6 的中位數，兩次重複合併）：改版前約 236 毫秒，常駐約 33 毫秒。第 1 步含管線建立，不計入。CPU 每步時間未量。

## 1.0.0（規劃版本，尚未發布）

- 骨架建立：目錄結構、授權、package.json、README、THIRD-PARTY-NOTICES。
- 程式尚未搬入。
