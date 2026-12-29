# ComfyUI 模型目錄

所有 ComfyUI 模型只放在一個資料夾：`D:\comfyui_extra\models`。ComfyUI 自己的 `ComfyUI\models` 保持沒有權重檔。ComfyUI 透過 `D:\ComfyUI_windows_portable\ComfyUI\extra_model_paths.yaml` 載入該資料夾（`is_default: true`，新下載也落在這裡）。

這個資料夾必須在 NVMe SSD 上：每次 H3 出片前後都重啟 ComfyUI，檔案快取被擠掉時，約 43 GB 模型要從磁碟重讀。2026-12-29 冷讀實測同一支 5 秒 512x640 I2VA（同 seed、清過檔案快取）：傳統硬碟（E 槽）375–378 秒、NVMe（D 槽）105–110 秒，解碼後的畫面完全相同。

## 規則

- 第一層是 ComfyUI 的資料夾鍵（`diffusion_models`、`text_encoders`、`vae`、`loras`、`controlnet` 等），第二層是模型家族（`qwen/`、`sdxl/`、`minimax/` 等）。
- 兩個以上家族共用的檔案直接放在資料夾鍵底下，例如 `text_encoders/t5xxl_fp16.safetensors`、`vae/qwen_image_vae.safetensors`、`clip_vision/*`、`upscale_models/*`。
- `unet` 與 `clip` 是 ComfyUI 的舊別名，分別等同 `diffusion_models` 與 `text_encoders`。新檔一律放後者，yaml 也只對應後者。
- `vae_approx` 不分家族：ComfyUI 預覽以檔名前綴在該資料夾第一層尋找 `taesd_*`。
- 內容相同的檔案只留一份（用 SHA-256 確認），否則同一個模型會被當成兩份載入。

## 家族資料夾

| 家族資料夾 | 內容 |
|---|---|
| `krea2/` | Krea 2 Turbo 擴散模型與 Qwen3-VL 4B GGUF 文字編碼器（`diffusion_models`、`text_encoders`） |
| `flux3/` | FLUX 3 Image Klein 擴散模型、文字編碼器、prompt upsampler、`flux2-vae`、Klein LoRA |
| `minimax/` | MiniMax H3：FastH3、Ref2VA GGUF、Eros Max、文字編碼器、影音 VAE、latent upscaler、turbo LoRA |
| `anima/` `z_image/` `qwen/` `omnigen2/` `framepack/` `hidream/` | 各自的擴散模型、文字編碼器、LoRA |
| `flux/` | FLUX.1：擴散模型、`ae.safetensors`、controlnet、style model、LoRA |
| `wan/` `ltxv/` `hunyuan/` | 影片模型的擴散模型、文字編碼器、VAE、LoRA、upscaler |
| `sdxl/` `sd3.5/` `sd1.5/` | checkpoint、controlnet、ipadapter、LoRA、`diffusion_models/sdxl/` 的 UNet |

## workflow 與程式如何引用

- ComfyUI 在 Windows 上以反斜線列出子資料夾模型，下拉選單的驗證是字串完全相等，所以 workflow JSON 與送給 ComfyUI 的值寫成 `minimax\fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors`。
- `AssetRegistry` 的需求用 `/` 分隔（容器內是 Linux），`target_dir` 是資料夾鍵，`name` 是其下的路徑；實際檔案是 `COMFYUI_MODELS_ROOT / target_dir / name`，檔案不存在或大小不符就回報 `missing` 或 `corrupt`。`comfy_model_name()` 把 `/` 換成 ComfyUI 接受的 `\`。
- `COMFYUI_MODELS_ROOT` 是唯一的路徑設定：主機在 `media_overload.env` 設 `D:/comfyui_extra/models`，`docker-compose.yml` 把同一資料夾唯讀掛到 `/comfyui_models` 並覆寫該環境變數。沒設定時所有資產回報 `missing`，不會去別處找。

## 新增模型

1. 放進 `D:\comfyui_extra\models\<資料夾鍵>\<家族>\`，只被單一家族使用就放家族資料夾，共用才放外層。
2. 資料夾鍵若在 yaml 沒有對應，先加到 `extra_model_paths.yaml`。
3. workflow 用 `<家族>\<檔名>` 引用；要檢查就在 `workflow_config.yaml` 或 `minimax_h3.py` 宣告 `required_assets` 並更新 [model_sources.md](model_sources.md)。
4. 重啟 ComfyUI 後，確認值出現在對應載入節點的 `/object_info` 下拉清單。
