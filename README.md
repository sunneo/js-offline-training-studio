# js-offline-training-studio

離線訓練工作室（應用產品），建在 [js-gpgpu](https://github.com/sunneo/js-gpgpu) 之上。

**狀態**：只有目錄與授權骨架。程式還在 FloatingAssistant repo（`renderer/src/studio/`），搬移尚未進行。

## 範圍（規劃）

- 核心（core）：資產、評量、老師迴圈、流程、LoRA 管理、資料匯入與清洗。
- 宿主端（host）：桌面版主行程端的研究子行程與檔案存取，經注入取得 fs、process、os。
- 網頁版（web）：瀏覽器內的 worker、IndexedDB 交換空間、網頁版 LoRA。**網頁版保留**（使用者決定）。
- 檢視器（viewer）：工作室 UI。
- 訓練（training）：`train_fused`、`train_step_device`、`full_param_*`、`llm_full_*` 等訓練程式（使用者決定歸 studio，見 DESIGN.gpgpu.md §13 的「已採用的解讀」）。
- Python（python）：研究用子行程腳本，由宿主注入執行方式。

## 依賴

- `js-gpgpu` 版本範圍：`^1.0.0`（見 package.json）。只能經 js-gpgpu 的公開入口取用，不得依賴其內部檔案。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
