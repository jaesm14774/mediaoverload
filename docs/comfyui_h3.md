# MiniMax H3 工作流

Krea 生圖、修圖與 H3 影片共用同一個 ComfyUI HTTP 服務。應用程式不啟動 GPU 子程序；ComfyUI 負責模型載入、顯存管理、推論及原生音畫輸出。

| 模式 | 工作流 | 輸入契約 |
|---|---|---|
| T2VA | `minimax_h3_t2va` | 只有文字，不接收首尾圖 |
| I2VA | `minimax_h3_i2va` | 已生成或審查通過的首圖 |
| FL2VA | `minimax_h3_fl2va` | 首圖與尾圖 |
| L2VA | `minimax_h3_l2va` | 只有尾圖 |
| Ref2VA | `minimax_h3_ref2va` | 有序圖片與可選參考影片，不接收參考音軌 |

目前使用中的工作流是 Krea 2、MiniMax H3，以及替 H3 準備關鍵畫格的 FLUX Klein。停用的工作流（Anima、Nova、Nova／Z-Image 混合、SDXL tile 放大）放在 `configs/workflow/legacy/`，runtime 不讀這個資料夾；pipeline 也沒有獨立的 image upscale 階段。

各工作流都是 ComfyUI API node graph。資產、預設值與 conditioning recipes 放在 `configs/workflow/workflow_config.yaml`。`comfy.render_h3` 以同一個 ComfyAdapter 提交；策略、故事規劃、候選圖選擇、人工審查、編輯、QA 與發布仍使用既有技能圖。

## 程式位置

所有與 ComfyUI 打交道的程式都在 `agentic/src/agentic/tools/comfyui/`：

| 檔案 | 負責 |
|---|---|
| `process.py` | ComfyUI 位址（`COMFYUI_HOST`／`COMFYUI_PORT`）、add-on 協定、重啟、`render_alone`（一次渲染獨佔一個程序） |
| `client.py` | HTTP／websocket 傳輸、送件與換模型重啟、上傳下載、節點檢查、`AgenticMediaGenerator` |
| `node_manager.py`、`diagnostics.py` | workflow 節點改寫、拒收原因與圖檢查 |
| `adapter.py` | 工具使用的入口：建立 generator、改寫節點 |
| `workflow_assets.py`、`workflow_tool.py` | workflow 清單與資產檢查、生圖與修圖 |
| `h3.py`、`nvidia_vfx.py`、`matte.py` | H3 影片、NVIDIA VFX 後處理、BiRefNet 去背 |
| `custom_nodes/mediaoverload_guard/` | 複製進 ComfyUI 執行的 add-on；在 pipeline 端 import 不做任何事 |

與 ComfyUI 無關的影音處理（轉檔、串接、編碼）走 `tools/ffmpeg_adapter.py`。

## 服務與模型

設定 `COMFYUI_HOST`、`COMFYUI_PORT` 與 `COMFYUI_MODELS_ROOT`，或從既有入口傳入對應參數。`COMFYUI_MODELS_ROOT` 必須是 ComfyUI 實際載入模型的資料夾（主機上是 `extra_model_paths.yaml` 的 `base_path`，容器內是唯讀掛載位置）；H3 模型都在其下的 `minimax/` 家族資料夾，分類規則見 [model-layout.md](model-layout.md)。

ComfyUI 需要原生 H3 conditioning／audio-video 節點及新版 ComfyUI-GGUF 的 `UnetLoaderGGUFDynamicVRAM`、`CLIPLoaderGGUFDynamicVRAM`。執行前只查詢本次 workflow graph 使用的節點型別；缺少節點時直接回報，不切換其他 loader 或模型。

T2VA、I2VA、FL2VA 與 L2VA 使用 FastVideo 的 FastH3 8 步蒸餾：INT8 ConvRot diffusion、NVFP4 AWQ Qwen3-VL 32B text encoder（Ada 顯卡以模擬運算執行）、`BlockSparseAttention` VSA（保留 10%）與 video shift 10／audio shift 3，由 `BasicScheduler` 固定跑 8 步。蒸餾模型只在訓練步數有效，因此這四種模式拒絕自訂 `steps` 與 `model_profile`。Ref2VA 使用其專用 Q4 GGUF diffusion，外掛 lightx2v 的 8 步 turbo LoRA（`LoraLoaderModelOnly`，強度 1，video shift 6／audio shift 3，`BasicScheduler` simple、euler 取樣），因此同樣只接受 8 步；仍以 `q4`／`q2` profile 選擇 Qwen3-VL 32B text encoder 的量化版本。video VAE 使用 FP16、audio VAE 使用 ComfyUI 的 fused FP32 權重。資產大小與相對目錄由 `agentic/src/agentic/assets/minimax_h3.py` 宣告。

低顯存服務應保留動態顯存管理。這些是 ComfyUI 服務的啟動設定，應依已安裝版本與硬體驗證，不由排程程式啟動或修改另一個 GPU 環境。

本機 RTX 4060 8GB（128GB RAM）實測：FastH3 5 秒 608x352 片段暖機後約 72 秒（原 16 步 Q4 GGUF 約 290 秒）、15 秒片段約 277 秒，VRAM 峰值約 7.3GB、系統 RAM 峰值約 69GB。首次載入需額外數十秒；盲測品質與原版互有勝負。Ref2VA 15 秒（362 幀）、512x640、3 張參考圖、q2 text encoder：原 16 步約 75 分鐘（取樣約 73 分鐘），改用 8 步 turbo LoRA 後 33 分 34 秒（取樣約 32 分鐘，約快 2.3 倍）。這是單次實測，未做同輸入的 16 步畫質對照，也未測 q4 text encoder 搭配 LoRA。

## 一個 ComfyUI 程序只裝一組模型

原因：本機（RTX 4060 8GB、Windows）反覆藍屏，2026-11-09 至 11-27 共 7 份 dump 皆為 `dxgmms2.sys` 的 VidMm page-in use-after-free（`ExpandLargePagePte`，與 [ComfyUI#16246](https://github.com/Comfy-Org/ComfyUI/issues/16246) 同堆疊）。對照執行紀錄，觸發點是「大模型在動態顯存下載入、而先前的大模型仍常駐於同一個程序」，方向不固定：Krea2 之後載入 H3（11-09、11-23、11-26）、H3 之後載入 Krea2（11-27 受控重現，基準第 1 次迭代即藍屏，ComfyUI log 停在 `Requested to load Krea2` 後約 3 秒）、同一程序連續約 15 次 H3 之後（11-20）、以及只有圖片工作的 Krea2 節點內（11-21，當時沒有任何 H3 渲染）。

受控重現（`Krea2 → H3 → Krea2 …` 交替、每步 fsync 日誌）：不重啟的基準在第 1 次迭代藍屏；H3 前後各重啟的版本連續 40 次迭代、80 次模型切換沒有藍屏。過去不重啟時約每 12 至 15 次 H3 渲染一次藍屏，80 次乾淨切換純靠運氣的機率低於 1%，所以這是強的支持證據，但基準只有 1 次樣本、也只在本機這一張卡上驗證；關掉 dynamic VRAM 或 Comfy compiler 也能避開，但 H3 渲染會慢 5 至 10 倍，因此不採用。

因此換模型一定先換程序，由 ComfyUI add-on（`agentic/src/agentic/tools/comfyui/custom_nodes/mediaoverload_guard`）把關。流程端送出的 prompt 帶 `mediaoverload_pipeline` 標記（`POST /prompt` 內文的頂層鍵，ComfyUI 忽略未知鍵），只有帶標記的才會被擋；ComfyUI 網頁介面送出的一律放行，在網頁手動換模型由使用者自己決定（有藍屏風險），但網頁載入了什麼仍會被記下，流程端下一次送件時會先重啟：

- 一組模型是指 workflow 裡出現的權重檔名（`.safetensors`、`.gguf` 等，換 LoRA 也算）加上節點型別集合，因為有些節點不指名檔案就自己載模型（NVIDIA VFX）。
- 程序已經接過一組模型後，帶標記而不同組的 `POST /prompt` 回 409 拒收。檢查與入列在同一把鎖裡，兩個流程端不會擠進同一個新程序。
- 流程端收到拒收後等佇列清空、重啟 ComfyUI、重接 websocket 再送一次。重啟失敗就什麼都不送：裝著舊模型的程序會一直拒收。
- 佇列裡還有工作時，重啟要求（含網頁介面的 Restart）一律拒絕，不會切掉別人的渲染。流程端重啟前要求佇列連續空 5 秒，給剛渲染完的一方取回結果的緩衝。
- ComfyUI 沒裝 add-on 時流程端不送任何工作。
- 顯存不足的重試是重啟 ComfyUI 後用同一組參數再送一次，不呼叫 `/free`。
- 在網頁介面手動換模型不會被擋；想避開藍屏風險時，自己先按 Manager 的 Restart。

代價：每次換模型多一次重啟（實測 31.3 秒，另加 5 秒空佇列等待與重新載入模型）。

## 重啟

重啟經 ComfyUI-Manager 的 `POST /v2/manager/reboot`，等新程序回應 `/system_stats` 才繼續；Manager 拒絕、程序未重啟或逾時未回來都直接失敗，不在舊程序上渲染。因此 ComfyUI 必須以 `--enable-manager` 啟動，且 Manager 允許 reboot（監聽 loopback，或 Manager 設定 `network_mode = personal_cloud`，安全等級為 normal 以下）。Manager 會自動拿掉 `--windows-standalone-build`，其餘啟動參數保留（依 ComfyUI-Manager 4.2.2 原始碼）。「舊程序已關閉」以連續多次探測失敗判定，單次斷線不算重啟完成。ComfyUI 是與其他專案共用的，送出重啟前或出圖前連不上，可能只是別人正在重啟它：等待最多 3 分鐘，仍沒回應才報 `ComfyUI is not reachable`；重啟請求本身被拒絕連線時，回到「等佇列清空」再送一次。代價是 ComfyUI 真的沒開時，要等滿 3 分鐘才看到錯誤。

除了換模型的閘門，`comfy.render_h3` 與 `comfy.subject_matte` 經 `render_alone` 在開始前與結束後（成功或失敗都做）各重啟一次，讓每次 H3 與去背都獨自活在乾淨程序裡，連續 H3 之間也一樣（11-20 的情形）。渲染失敗時回報渲染本身的錯誤，重啟也失敗則附在同一個例外上；渲染成功但事後重啟失敗，整次呼叫算失敗。

Manager 以 `os.execv` 重啟，Windows 上每次都讓新程序繼承的檔案 handle 表多 576 bytes，第 114 次超過上限而以 `OSError: [Errno 12] Not enough space` 失敗，舊程序之後再也無法重啟（2026-12-05）。add-on 改成開一個不繼承 handle 的新程序並立刻結束舊程序（和 execv 一樣不做 Python 收尾），同時去掉每次啟動重複疊加的 `PATH` 與 `PYTORCH_CUDA_ALLOC_CONF`。

## 安裝 ComfyUI add-on

```powershell
Copy-Item -Recurse -Force .\agentic\src\agentic\tools\comfyui\custom_nodes\mediaoverload_guard D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\
```

複製後關掉 ComfyUI 再重新啟動（冷啟動）。add-on 有改動時同樣要重新複製並重啟。`GET /mediaoverload/guard` 會回目前程序裝著哪一組模型。

## 未涵蓋

- 用不含副檔名的名稱（例如模型 repo id）挑模型的 loader 換模型時看不出差別；目前 `configs/workflow` 沒有這種 loader。
- 同一個 prompt 內部的換載不受閘門保護：H3 與 Klein 本身就會在一個 prompt 裡先後載入文字編碼器與擴散模型。把好幾個生圖模型串在同一個 prompt 的 Nova／Z-Image 混合工作流已停用，從 ComfyUI 網頁手動送出的任何工作（含換模型）都不受保護。
- 同一組模型在同一程序連續生圖不重啟；11-21 的 Krea2 節點內藍屏不一定被任何規則涵蓋。
- 上游 comfy-aimdo 的缺陷尚未修好（ComfyUI#16246 未結），不能保證零藍屏。
- 閘門的 GPU 實測樣本小：2026-12-05 只靠閘門換模型跑 6 輪（Krea2 → H3，第 3、6 輪中間插 Klein），14 次切換每次都在新程序裡、沒有藍屏。6 次 H3 在沒有任何保護時也多半不會藍屏，所以這只證明閘門在顯示卡上照設計運作；Klein → Krea2 與 H3 → Klein 方向沒跑到。
- 兩個來源同時工作時，若一方在另一方重啟的約半分鐘內送件，送件端最多等 90 秒；取回大型結果超過 5 秒仍可能被另一方的重啟打斷而失敗。

## 輸入與交付

H3 使用 24 FPS、有效 CFG 1、8 步；FastH3 模式為 res_multistep、video shift 10／audio shift 3，Ref2VA 為 euler、video shift 6／audio shift 3。影片模式會依官方欄位組裝場景、環境音與配樂方向；I2VA／FL2VA／L2VA 另標明圖片在時間軸上的位置。長影片先用場景草稿製作錨點圖，再由 vision model 讀取實際首尾錨點寫出 H3 場景 prompt。此流程不含插幀或超解析度。使用者指定的 seed 保留在請求紀錄；Ref2VA 另保留模型 profile。

模型原生長寬對齊 32、幀數對齊 17k+5；交付沿用請求的長寬與幀數，必要時在完整生成時間線取樣，保留首尾錨點及音訊。長寬不是 32 的倍數時（16:9 的 640x360 實際渲染 640x352），交付直接把畫面拉回請求尺寸、像素維持正方形，不補黑邊也不裁切：ComfyUI 本來就把首幀直接拉伸到渲染尺寸，拉回去即還原首幀比例，續段接尾幀不會逐段累積變形；沒有首幀的片段則是垂直拉長約 2.3%。尾幀條件不同，ComfyUI 是置中裁切：FL2VA／L2VA 給定的 16:9 尾圖上下各被裁掉約 4 px，交付時的結尾畫面比尾圖垂直拉長約 2.3%。Flow 產生的影片比例可能與畫布不同，由 Flow 轉接器先等比縮放、補邊到畫布尺寸再交付。既有的 2x 播放、canvas、QA 與包裝節點仍在上層技能圖處理。

原生故事片（`native_h3_story`、`native_h3_fl2va_story`、`native_h3_l2va_story`、`native_h3_loop_story`）的審核靜態圖用 `krea2_turbo_hires`：先照影片 canvas 構圖，lanczos 放大 2 倍，再以 denoise 0.25 重繪一次，交出約 1MP 的圖；H3 節點把它縮回 canvas，影片尺寸不變。2026-12-11 在 RTX 4060 8GB 以一次被拒的 512×640 候選組實測：直接畫 1024×1280 會改變畫面內容（6 張裡主要道具幾乎都不見）；先小後大保住原構圖與道具。重繪強度越高雲層的粉彩斑塊越明顯（0.25 仍看得到一些），0.2 偏糊；各強度只比過一兩張。每張約 18 秒變成 40–55 秒；FL2VA 的 FLUX Klein 結尾圖跟著開場圖尺寸。連載、長片與其他策略的開場圖、Ref2VA 的參考圖仍是 canvas 尺寸。

圖片與影片參考素材經 ComfyUI `/upload/image` 上傳；參考影片由 `LoadVideo`／`GetVideoComponents` 只取影像，不接入其音軌。非法條件、無效 prompt、缺檔或損壞素材會在提交 GPU 前拒絕。

每次工作保留 `comfy_h3_request_*.json`、`comfy_h3_summary.json`、原生 MP4 及交付影片。summary 包含條件檔 SHA256、模型 profile、實際長寬／幀數／FPS 與音軌 metadata。

產生影片在最終交付前會經 NVIDIA VFX 後製：3x ULTRA 放大、2x MEDIUM 補幀，並保留原始音軌及片長。此階段在 canvas／播放速度調整之後、技術 QA 之前執行；設定與 ComfyUI 安裝方式見 [NVIDIA VFX 後製](comfyui_nvidia_vfx_postprocess.md)。

## 驗證

```powershell
python -m pytest agentic/tests/test_comfy_h3.py agentic/tests/test_comfy_restart.py agentic/tests/test_comfy_model_gate.py agentic/tests/test_comfyui_restart_hook.py agentic/tests/test_h3_modes.py agentic/tests/test_h3_prompt_delivery.py -q
python scripts/run_h3_modes_e2e.py --models-root <COMFYUI_MODELS_ROOT，例如 D:\comfyui_extra\models> --output-root <驗收輸出目錄> --mode t2va --smoke
```

受控 GPU 驗收與本機契約測試分開記錄；本機通過不代表 LLM、Discord、發布或自然排程已驗收。行為契約見 [H3 驗收](comfyui_h3_acceptance.md)。
