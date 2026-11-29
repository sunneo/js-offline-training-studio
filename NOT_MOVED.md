# 留在 FA、不搬入獨立 repo 的檔（stays-in-FA）

決定（使用者 2026-11-29，經管理者轉達）：獨立 studio 聚焦「從頭訓練＋參考訓練與推理」，不帶音樂與簡報功能。下列檔案留在 FloatingAssistant（`renderer/src/studio/`），MANIFEST.tsv 對應列標為 `stays-in-FA`。

## 留在 FA 的實作檔（依賴 FA 的 music／deck／tts／algo／uml／judge／lora-train／scripts，或依賴這些檔）

- `host/music_train_core.js`（→ FA：音樂訓練，依賴 `music/music_compose.js`、`music/midi_core.js`）

## 留在 FA 的測試檔

- `tests/core/music_train_core.test.js`（依賴 music）
- `tests/core/domain_spec_core.test.js`（依賴 `uml/py_paradigms_core.js`）
- `tests/host/builtin_assets_core.test.js`（依賴 `scripts/domain-seed-counts.js`）
- `tests/host/domain_e2e.test.js`（依賴 `algo/matrix_synth_core.js`、`judge-runner.js`）
- `tests/host/sym_studio.test.js`（依賴 `judge-runner.js`）
- `tests/host/tool_catalog_equal.test.js`（依賴 `lora-train/tool_snapshot.js`）
- `tests/viewer/studio_howto_deck.test.js`（依賴 `deck/deck_core.js`、`tts/pronunciation.js`）

## 留在 FA 的 FA 專屬測試（檢查 FA 宿主檔、FA 的 lora-train／scripts／wiki，或 D:\wiki）

- `tests/host/cpu_py_integration.test.js`（讀 lora-train/）
- `tests/host/ingest.test.js`（讀 D:\wiki 與 scripts/_aidoc_rows.py）
- `tests/host/lora_builtin_visible.test.js`（讀 floating-assistant.js）
- `tests/host/lora_plan.test.js`（讀 floating-assistant.js；FA 基準即 FAIL）
- `tests/host/lora_route_wiring.test.js`（讀 floating-assistant.js；FA 基準即 FAIL）
- `tests/host/model_types_core.test.js`（讀 floating-assistant.js 與 scripts/embed-code-ui.js）
- `tests/host/offline_training_studio_slash.test.js`（讀 FA 桌面版根目錄）
- `tests/host/studio_embed.test.js`（讀 FA 的嵌入產物；FA 基準即 FAIL）

