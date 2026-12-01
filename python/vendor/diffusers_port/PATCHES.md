# diffusers_port：移植清單與改動（逐項）

來源：huggingface/diffusers **v0.35.2**（Apache-2.0；授權全文見同目錄 `LICENSE`，與 pip 安裝的 `diffusers-0.35.2.dist-info/LICENSE` 相同）。
本目錄的檔案由 `make_vendor.py` 從來源機械式產生，產生規則就是本檔列出的改寫；不要手改原檔，要改就改 `make_vendor.py` 或 `base.py` 並寫進本檔。

## 1. 原樣複製的檔案（只改 import，其餘逐字相同）

| 本目錄檔案 | 來源（diffusers 內路徑） | 用途 | 改寫行數 |
|---|---|---|---|
| `dit_transformer_2d.py` | `models/transformers/dit_transformer_2d.py` | 類別條件 DiT | 6 |
| `pixart_transformer_2d.py` | `models/transformers/pixart_transformer_2d.py` | 文字條件（交叉注意力） | 8 |
| `attention.py` | `models/attention.py` | BasicTransformerBlock | 3 |
| `attention_processor.py` | `models/attention_processor.py` | Attention、AttnProcessor2_0 等 | 4 |
| `normalization.py` | `models/normalization.py` | AdaLayerNormZero、AdaLayerNormSingle | 1 |
| `embeddings.py` | `models/embeddings.py` | PatchEmbed、時間步與標籤嵌入 | 1 |
| `activations.py` | `models/activations.py` | GELU（tanh 近似） | 2 |
| `modeling_outputs.py` | `models/modeling_outputs.py` | Transformer2DModelOutput | 1 |
| `scheduling_utils.py` | `schedulers/scheduling_utils.py` | SchedulerMixin | 1 |
| `scheduling_ddpm.py` | `schedulers/scheduling_ddpm.py` | DDPMScheduler（add_noise、step） | 3 |
| `scheduling_ddim.py` | `schedulers/scheduling_ddim.py` | DDIMScheduler（η＝0 取樣） | 3 |

每個檔案的檔頭有一行「以下為 diffusers 0.35.2 的原檔」的註記，之後才是原檔內容（原檔的版權與 Apache-2.0 檔頭保留）。

### 改寫規則（`make_vendor.py` 的 `RULES`，只作用於 import 行）

| 原 import | 改成 | 原因 |
|---|---|---|
| `from ...configuration_utils import …`、`from ...utils import …`、`from ..utils.X import …`、`from ..utils import …`、`from ..image_processor import …`、`from ..configuration_utils import …`、`from ..modeling_utils import …` | `from .base import …` | 這些是 diffusers 的內部基底（配置、工具、影像處理、模型基底），改由本目錄的 `base.py` 提供最小實作；不依賴 huggingface_hub |
| `from ..modeling_outputs import …` | `from .modeling_outputs import …` | 同目錄的兄弟模組 |
| `from ..attention import …`、`from ..embeddings import …`、`from ..normalization import …`、`from ..activations import …`、`from ..attention_processor import …`、`from ..scheduling_utils import …` | `from .<同名> import …` | 同目錄的兄弟模組 |

沒有刪除任何程式、沒有改任何函式本體、沒有改任何數值常數。

## 2. 抽出的檔案：`ema.py`

- 來源：`training_utils.py` 的 `class EMAModel`（從該類別起到檔尾）。其餘（UNet、pipelines 相依的部分）不複製。
- 檔頭補上 `contextlib`、`copy`、`typing` 與 `torch` 的 import（原來這些在 training_utils.py 的檔頭，抽出後需要）。
- **唯一的邏輯改動**：`EMAModel.step` 裡的 `is_transformers_available() and transformers.integrations.deepspeed.is_deepspeed_zero3_enabled()` 改成 `False`。理由：本專案不用 DeepSpeed ZeRO-3，pip 版在未啟用 transformers／ZeRO-3 時的結果同樣是 False。兩處（第 170 與 192 行附近）都改了。

## 3. 本專案自寫的基底：`base.py`（不是 diffusers 原檔）

只提供上面原樣檔案需要的名稱，不是 diffusers 的程式碼。與 diffusers 0.35.2 的差異：

| 名稱 | diffusers 0.35.2 | 本目錄 `base.py` |
|---|---|---|
| `register_to_config` / `ConfigMixin` | 完整配置系統（FrozenDict、存讀、huggingface_hub） | 包住 `__init__`，把呼叫參數（含預設值）存成 `Config`（可用屬性與鍵取值）；無存讀（存讀改用 `torch.save` 的 state_dict） |
| `ModelMixin` | 含 `from_pretrained`／`save_pretrained` | 只是 `torch.nn.Module` |
| `BaseOutput` | OrderedDict 的 dataclass 基底 | 同用法（屬性與鍵皆可取值），沒有 `to_dict` 等附帶方法 |
| `randn_tensor` | 同用法 | 同語意（generator 為 list 時逐個產生後串接） |
| `logging` | diffusers 自己的 logging | Python `logging.getLogger` |
| `deprecate` | 發出警告 | 不做任何事（不干擾訓練輸出） |
| `is_torch_version`、`is_torch_xla_version`、`is_torch_npu_available`、`is_xformers_available`、`is_torch_xla_available`、`is_spmd` | 偵測環境 | 依 torch 版本比較；其他一律 False（本專案只跑 CPU 與 torch） |
| `maybe_allow_in_graph` | 包 torch.compile 的圖允許標記 | 原樣返回（不編譯） |
| `IPAdapterMaskProcessor` | IP-Adapter 遮罩處理 | 佔位，呼叫即丟 `NotImplementedError`（本專案不走 IP-Adapter 分支） |
| `SchedulerMixin`、`KarrasDiffusionSchedulers`、`PushToHubMixin` | 完整 | 空殼（排程器的 `_compatibles` 不使用） |

## 4. 驗證（逐位對拍）

- 測試：`tests/python/diffusers_port_equiv_test.py`（oracle＝pip 安裝的 diffusers 0.35.2，torch 2.9.1+cpu，`ai-temp\diffusers-env`）。
- 同種子、同輸入，state_dict 完全相同的兩個模型，比較 `torch.equal`（逐位）：
  - DiT 前向、損失、一步梯度（全部參數）
  - PixArt 前向、損失、一步梯度（全部參數）
  - DDPM 的 `alphas_cumprod`、`add_noise`（線性與 squaredcos_cap_v2）
  - DDIM 時間表與逐步取樣（ε、sample、v_prediction 三種）
  - EMA 一步更新
- 結果：17 項全部逐位相同（見測試輸出，2026-12-01）。
- 注意：DiT 的 `CombinedTimestepLabelEmbeddings` 在訓練模式會用全域亂數決定是否丟棄類別（dropout）。測試對兩邊用同一組亂數（`torch.manual_seed(7)`）。本專案的文字條件路徑（PixArt）沒有這個內部 dropout，但若之後用 DiT，訓練迴圈要自己控制亂數。
- 續訓測試：`tests/python/diffusion_port_resume_test.py`（500＋500 與一次 1000 步的檢查點 sha256 相同；改 seed 後續訓被拒絕）。結果見 `ai-temp\diffusion\port_resume_test.log`。

## 5. 沒有移植的部分（明確排除）

- pipelines（DiTPipeline、PixArtAlphaPipeline 等）、VAE、UNet、LoRA、其他模型與排程器（Euler、DPM 等）。
- `attention.py` 的 GEGLU、SwiGLU、JointTransformerBlock 等本路徑不走的類別（檔案仍在，只是沒有用到；未刪以保持原樣）。
- 文字編碼器：本專案用 13 詞的條件詞元表（`diffusion_port.py`），不屬於 diffusers 或 PixArt，不作為移植來源的主張。

## 6. 更新方式

```
python make_vendor.py --src <新版 diffusers 的 site-packages\diffusers> --version <版本>
```
更新後重跑 `tests/python/diffusers_port_equiv_test.py`，17 項都要逐位相同，才可以換版本。
