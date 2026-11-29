# js-offline-training-studio

離線訓練工作室：用自己的訓練資料，從頭打造自己的模型；附參考用的訓練程式與推理程式（支援 cudaweb 與 js-gpgpu）。建在 [js-gpgpu](https://github.com/sunneo/js-gpgpu) 之上。

**狀態**：程式已搬入（2026-11-29，見 `MANIFEST.tsv`）。CPU 路徑的「從頭訓練 → 檢查點 → 推理」已在乾淨 clone 實跑（見下方「實測」）。cudaweb 路徑尚未在本 repo 實跑。留在 FloatingAssistant 的檔案見 [NOT_MOVED.md](NOT_MOVED.md)。

## 範圍

- 核心（core）：資產、評量、老師迴圈、流程、LoRA 管理、資料匯入與清洗。
- 宿主端（host）：研究子行程與檔案存取，經注入取得 fs、process、os。
- 網頁版（web）：瀏覽器內的 worker、IndexedDB 交換空間、網頁版 LoRA。
- 檢視器（viewer）：工作室 UI。
- 訓練（training）：`train_fused`、`train_step_device`、`full_param_*` 等訓練程式。
- Python（python）：研究用子行程腳本（`llm_scratch.py` 是從零建立小型 LLM 的主程式；`infer_ckpt.py` 是推理參考）。
- 不含音樂與簡報功能（留在 FloatingAssistant）。

## 依賴

- `js-gpgpu`：版本範圍 `^1.0.0`（見 package.json）。只能經 js-gpgpu 的公開入口取用，不得依賴其內部檔案。
- Python 路徑需要：`numpy`、`tokenizers`、`torch`（CPU 版即可）、`onnxruntime`（只有匯出與檢查才需要）。

## 從零訓練你的模型

以下指令在本 repo 根目錄執行。`<工作資料夾>` 換成你要的路徑。

### 1. 資料格式

- 語料：純文字（UTF-8）。`prep` 會做語料清理，並以「區塊」切出留出集（不逐行切）。
- 內建範例語料：`python/llm_scratch_builtin_zh.txt`（用 `--builtin` 直接使用）。
- 指令微調（SFT）資料：JSON Lines（`python/llm_scratch_sft_zh.jsonl` 為範例）。

### 2. 準備語料與分詞器

```powershell
python python/llm_scratch.py prep --builtin --out <工作資料夾>\data
python python/llm_scratch.py tokenizer --data <工作資料夾>\data --out <工作資料夾>\tok --vocab 1024
```

輸出：`<工作資料夾>\tok\tokenizer.json`，以及 `tokenizer_report.json`（含留出集的壓縮率與往返檢查）。

### 3. 訓練（預訓練）

```powershell
python python/llm_scratch.py pretrain --data <工作資料夾>\data --tok <工作資料夾>\tok\tokenizer.json --out <工作資料夾>\model --preset tiny --steps 40 --batch 4 --seq 64 --eval-every 20 --log-every 10 --sample-tokens 16 --device cpu --threads 4
```

正式訓練請加大 `--steps`（預設 1500）與 `--preset`（`mini`、`small`）。輸出的 JSON 行最後一行是結果（留出損失前後、困惑度、參數量）。

### 4. 檢查點

`pretrain` 的 `--out` 資料夾會包含：

- `ckpt.pt`：權重與設定（推理用）
- `config.json`、`pretrain_meta.json`：設定與訓練紀錄
- `samples_before.jsonl`、`samples_after.jsonl`：訓練前後的生成樣本

### 5. 推理

```powershell
python python/infer_ckpt.py --model <工作資料夾>\model --tok <工作資料夾>\tok\tokenizer.json --prompt "從前" --max-new 24
```

以貪婪解碼從檢查點生成，輸出一行 JSON。

## 實測

- **CPU 路徑（2026-11-29，乾淨 clone `ac96525`，Python 3.10，numpy 2.2、tokenizers 0.23、torch 2.14 CPU）**：
  - `prep --builtin`：46 行保留，留出集 20 行。
  - `tokenizer --vocab 1024`：實得詞彙 737，往返檢查全部通過。
  - `pretrain --preset tiny --steps 40`：留出損失 6.632 → 5.907，困惑度 759 → 368，參數 2,235,328，約 9 秒。
  - `infer_ckpt.py`：從 `ckpt.pt` 貪婪生成 24 個新 token，成功。輸出重複，屬預期（只訓練 40 步，這次只驗證管線，不評品質）。
- **cudaweb 路徑**：尚未在本 repo 實跑（需要瀏覽器 WebGPU）。
- **js-gpgpu 依賴**：CPU 的 Python 路徑沒有用到 js-gpgpu，所以這次實跑沒有覆蓋 js-gpgpu 的安裝。

## 測試

```powershell
node tests/run.js            # 全部
node tests/run.js core       # 單一目錄（core、host、web、viewer、training）
```

判定：每個測試檔的結束碼為 0 即通過。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
