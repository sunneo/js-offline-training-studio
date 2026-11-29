# 第三方元件與授權說明（骨架）

本 repo 的原始碼採用 MIT License（見 LICENSE）。以下元件不是本專案撰寫，各自保有自己的授權。

## 將來會用到（尚未搬入）

| 元件 | 用途 | 授權 | 狀態 |
|---|---|---|---|
| Qwen3（基底模型，訓練與推論） | LLM 訓練與匯出 | **未查證，待補** | 不在此填寫未驗證的授權名稱；與 js-gpgpu 的 `extensions/qwen3/` 相同議題 |
| transformers.js（若網頁版使用） | 離線模型 | Apache-2.0（FloatingAssistant repo 的 THIRD-PARTY-NOTICES 整理時的了解） | 未搬入，未核對 |
| onnxruntime-web／onnxruntime-node（若使用） | 推論執行環境 | 未查證 | 未搬入 |

## 其他

- 訓練資料（`fixtures/`）：來源與授權未查證，搬入前要逐檔標示。
- Python 相依（`python/` 與 `lora-train/requirements.txt`）：授權未查證。

**注意**：授權資訊是整理時的了解，一律以各專案官方聲明為準。
