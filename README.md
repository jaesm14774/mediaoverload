# MediaOverload

依角色設定、新聞題材與使用者約束，完成圖片與影片生成、剪輯、技術 QA、Discord 人工審核與多平台社群發布。生圖（Krea 2）、修圖（FLUX Klein）與影片（MiniMax H3）共用同一個 ComfyUI HTTP 服務，應用程式不另外啟動 GPU 子程序。

```text
選題／角色／風格 → ComfyUI 生成 → 編輯與技術 QA → Discord 人工審核 → 社群發布
```

## 環境與安裝

需要 Python 3.11 以上，並從此 repo 的 checkout 執行（設定檔與工作流由 `configs/` 提供）：

```powershell
python -m pip install -r requirements.txt
# 開發與測試工具（pytest、pytest-xdist、ruff）
python -m pip install -e "./agentic[dev]"
```

Python 依賴只在 [agentic/pyproject.toml](agentic/pyproject.toml) 宣告，根目錄 [requirements.txt](requirements.txt) 安裝同一套套件。

### 系統相依與外部服務

- **FFmpeg / ffprobe**：必須可從 `PATH` 執行。
- **中文字型**：Linux 與容器環境需安裝 `fonts-noto-cjk`（見 [Dockerfile](Dockerfile)），供字卡與文字渲染使用。
- **Chrome 與 Playwright**：`--notebook` 的 HTML 逐幀渲染與 Chrome CDP 社群發文會驅動 Chrome；容器建置時以 `playwright install --with-deps chrome` 安裝，Windows 可使用本機 Chrome。
- **ComfyUI 服務**：須安裝本 repo 內的 `mediaoverload_guard` add-on（位於 `agentic/src/agentic/tools/comfyui/custom_nodes/mediaoverload_guard`）並以 `--enable-manager` 啟動 ComfyUI。未安裝 add-on 時流程端會拒絕送件；換模型家族時由流程端透過 ComfyUI-Manager 自動重啟（見 [MiniMax H3 工作流](docs/comfyui_h3.md)）。
- **MySQL 與外部憑證**：角色群組、新聞選取、Run Log 與連載帳本使用 MySQL；LLM、Discord 審核與各社群平台需要各自憑證。機敏設定不納入版本控制。

### 環境變數設定

將 [media_overload.env.example](media_overload.env.example) 複製為 `media_overload.env`（已列入 `.gitignore`）並填入實際值。常用設定如下：

| 設定 | 用途 |
|---|---|
| `COMFYUI_HOST`, `COMFYUI_PORT`, `COMFYUI_MODELS_ROOT` | ComfyUI 連線位址與唯一模型根目錄（見 [ComfyUI 模型目錄](docs/model-layout.md)） |
| `media_prompt_mysql_database` | AIMediaPrompt 的模板庫，`media_prompt` 策略的模板來源；唯讀，沿用 `mysql_*` 帳號，預設 `aimediaprompt`（見 [Media prompt](docs/media-prompt.md)） |
| `AGENTIC_LLM_MODE` | 預設 `llm`；`template` 僅供不連 LLM 的基礎流程回退，新聞故事、字卡、輪播、連載、貼圖表情與文案撰寫皆需要 `llm` |
| `AGENTIC_TEXT_MODEL_PROVIDER`, `AGENTIC_TEXT_MODEL` | 文字 LLM 主供應商與型號（備援鏈見 [文字 LLM 供應商](docs/llm-providers.md)） |
| `AGENTIC_VISION_MODEL_PROVIDER`, `AGENTIC_VISION_MODEL` | 視覺模型供應商與型號 |
| `AGENTIC_LLM_REQUEST_TIMEOUT_SECONDS`, `AGENTIC_LLM_TOTAL_TIMEOUT_SECONDS` | 單次與整次呼叫的 LLM 逾時秒數 |
| `mysql_*`, `run_log_mysql_*`, `serial_video_mysql_*` | 角色／新聞庫、Run Log 與連載帳本的 MySQL 連線 |
| `discord_review_*` | Discord 審核機器人、頻道、授權審核者 ID 與逾時 |

## 常用入口

### 1. 手動角色生成（`run_media_interface.py`）

```powershell
# 查看所有選項
python run_media_interface.py --help

# 角色生成：走 Discord 審核，但禁止實際發布到社群平台
python run_media_interface.py --character kirby --prompt "Kirby接住滑落的星星" --generation-type text2image2video --dry-run-publish

# 固定模板系列輪播：同場景、同種子換同群組角色（頁數由 routing.yaml 決定），只生成不審不發
python run_media_interface.py --character kirby --generation-type series_carousel --prompt "卡比蓋著星星被睡著" --no-publish --no-review

# 超高品質手機直式靜態圖（4:5、9:16 或 1:2，大畫布，不產生影片；見 docs/masterwork.md）
python run_media_interface.py --character kirby --generation-type masterwork --prompt "卡比在暴風雨中守住最後一盞燈" --no-publish --no-review

# 角色身在真實大場景裡的靜態圖（1440×1800，一次畫完；見 docs/grand-scene.md）
python run_media_interface.py --character kirby --generation-type grand_scene --prompt "聖誕夜的火車站" --no-publish --no-review

# 抽一個接受過的模板，換成我們的角色來演（影片用 media_prompt_video；見 docs/media-prompt.md）
python run_media_interface.py --character kirby --generation-type media_prompt --no-publish

# 連載短片（須經 Discord 審核與設定發布，不支援 --no-publish / --no-review）
python run_media_interface.py --character kirby --generation-type serial_video
```

`--dry-run-publish` 只禁止社群派送，生成與 Discord 審核仍會呼叫外部服務。

### 2. 排程服務

```powershell
# 本機執行（設定由 media_overload.env 的 SCHEDULER_* 控制，00:00 至 05:00 自動跳過）
python scheduler/scheduler.py

# Docker Compose 啟動
docker compose up -d
```

不要為了測試而重啟正在執行生成工作的排程程序；長時間執行的排程須等目前工作完成後再重新載入程式。

### 3. 底層與獨立 CLI

安裝 `agentic` 套件後可直接使用下列指令（未加 `--execute` 的 `agentic` 只輸出執行計畫）：

```powershell
# 只產生執行計畫
agentic --goal "A hero catches a falling seed" --media-type image

# 不需 GPU 或 LLM 的本機圖片剪輯
agentic --goal "Pan across the source image" --media-type image_sequence_edit --edit-input "D:/media/source.png" --edit-input-root "D:/media" --duration-seconds 2 --width 320 --height 320 --execute
```

套件另提供 `agentic-edit`（依輸入素材、`EditPlan` 或 `DramaPlan` 渲染本機剪輯）與 `threads-token`（本機重新授權或續期 Threads token，見 [重新授權指南](docs/social-tokens-reauthorize.md)）。

### 4. 本機維運腳本

| 指令 | 用途 |
|---|---|
| `python scripts/style_picker.py` | 開啟 <http://127.0.0.1:8766> 勾選模型的隨機風格池（預設 `--model krea2`），按「儲存並套用」後寫回 `configs/styles/<model>.yaml` |
| `python scripts/strategy_acceptance.py` | 統計 `logs/runs/` 中各策略的人工接受率 |
| `python scripts/cleanup_media.py` | 預覽已結束連載與已發布資料夾的可清理媒體檔，加 `--delete` 才實際刪除 |
| `python scripts/chrome_cdp_bridge.py` | 在 Windows 主機啟動橋接服務，讓 Docker 內的排程透過本機已登入 Chrome 發布到 X 與 Facebook 個人檔案 |

## 核心機制摘要

- **新聞選題與視覺分工**：新聞驅動模式從 MySQL 挑選近期熱門事件，並有三分之一機率依歷年新聞標題自動偵測當季節慶主題；融合故事、誤闖真實世界、無縫循環與連載則採隨機輕快題材作靈感（規則見 [新聞抽取](docs/news-selection.md)）。風格只控制媒材、筆觸、色調與光線，場景與動作由當次需求與新聞決定，角色外觀由選中角色資料決定。
- **模型分池的風格目錄**：所有風格集中在 [configs/styles/catalog.json](configs/styles/catalog.json)，每個生圖模型以 `configs/styles/<model>.yaml` 的 `enabled` 清單決定隨機抽取池（單圖、影片與連載共用；連載抽一次後存檔固定）。角色 YAML 只以 `generation.creative_profile.style.model` 指定模型，不再各自列風格；新增模型只需新增對應的 `<model>.yaml`。
- **Discord 審核與重新生成**：手動角色生成與排程的每個 Discord 審核階段（首圖、尾圖、參考圖、錨點組與最終成品）都有「重新生成」按鈕。按下後會停止本輪後續生成與發布，立即建立新 run 從頭重跑並重新送審，舊素材與審核紀錄會保留；若初次執行指定了 `--seed`，重跑時會取消固定 seed 以便重新取樣。Accept 繼續、Reject 停止，成品階段的 Edit 可修改文案。已送出的舊審核訊息不會更新按鈕。

## 設定與產物

| 路徑 | 責任 |
|---|---|
| `media_overload.env` | 本機環境變數與憑證（範本見 [media_overload.env.example](media_overload.env.example)，不納入版控） |
| `configs/characters/*.yaml` | 角色、群組、畫布／風格、策略權重與社群發布設定 |
| `configs/routing.yaml` | 策略候選、權重、各階工作流與數量政策 |
| `configs/styles/` | `catalog.json` 全域風格庫與 `<model>.yaml` 各模型啟用池 |
| `configs/workflow/` | 使用中的 ComfyUI 工作流與 `workflow_config.yaml`（名稱以檔名 stem 為準；`legacy/` 不會被讀取） |
| `configs/storyboards/` | 故事與時間線契約 |
| `configs/social_media/` | 各平台憑證範本、Discord 設定與 Chrome CDP profile（機敏檔案不納入版控） |
| `agentic/src/agentic/` | 應用協調、計畫、技能、模型與服務轉接 |
| `output/<character>/` | 角色流程的圖片、影片、編輯、QA 與 review 產物（可由角色設定或 `--output-dir` 覆寫） |
| `agentic/output/` | 直接使用 `agentic` CLI 且未指定 `--output-dir` 的預設輸出目錄 |
| `logs/runs/<run_id>/` | 角色流程的 manifest、事件、node、LLM 與 lifecycle 紀錄 |
| `agentic/logs/agentic_portfolio.jsonl` | 直接執行 `agentic` CLI 的輕量 workflow 摘要 |
| MySQL `run_log_mysql_database` | 跨 run 的策略、prompt、Discord 審核結論與發布帳本（見 [Run Log](docs/run-log.md)） |
| MySQL `serial_video_mysql_database` | 連載短片的系列、分集、片段審核與發布帳本（見 [連載短片](docs/serial-video.md)） |
| `.tmp-tests/` | 測試暫存目錄，不作為正式流程輸入 |

策略語意以 [strategies.py](agentic/src/agentic/runtime/strategies.py) 為準，已啟用候選與權重以 [configs/routing.yaml](configs/routing.yaml) 和角色 YAML 為準。影片的模型型號與 conditioning 由工作流描述，新增同類模型通常只需新增工作流與候選設定。

## 深入文件

完整分類索引（`architecture`、`guide`、`reference`、`plans`）統一維護於 **[docs/README.md](docs/README.md)**。以下列出最常查詢的入口：

### 環境、模型與 LLM

- [ComfyUI 模型目錄](docs/model-layout.md)：唯一模型資料夾、家族分類與引用規則
- [MiniMax H3 工作流](docs/comfyui_h3.md)：H3 輸入契約、換模型重啟規則與 `mediaoverload_guard` 安裝
- [Krea2 工作流操作](docs/krea2_comfyui_best_practice.md)：Krea 2 Turbo 生圖配方與資產設定
- [文字 LLM 供應商與備援鏈](docs/llm-providers.md)：主模型、備援順序與 token 統計
- [模型來源與 ComfyUI 資產清單](docs/model_sources.md)：公開來源與必要資產對照

### 策略與提示詞

- [新聞抽取](docs/news-selection.md)：熱門事件分群、節慶主題與靈感抽法
- [圖片提示指南](docs/image_prompt_guide.md)：構圖、尺度、風格附錄與雙角色規則
- [H3 提示契約](docs/minimax_h3_prompting.md)：影片與 Ref2VA 提示格式
- [Story Card 編輯指南](docs/story_card_editorial_guide.md)：繁中故事字卡寫作與排版規則
- [連載短片](docs/serial-video.md)：Story-first 審核流程、線索帳本與 MySQL 結構

### 審核、發布與維運

- [Run Log](docs/run-log.md)：跨 run 審核與發布查詢
- [Instagram 與 Threads token 續期](docs/social-tokens.md)與[重新授權指南](docs/social-tokens-reauthorize.md)
- [Chrome CDP 社群發布架構](docs/browser-cdp-architecture.md)與[X／Facebook 個人檔案發文指南](docs/browser-cdp-publishing-guide.md)
- [審核通過後換成高解析度影片](docs/post-approval-media.md)

## 驗證與 CI

```powershell
python -m ruff check agentic/src agentic/tests scripts scheduler run_media_interface.py --config agentic/pyproject.toml
python -m pytest agentic/tests -m "not integration" -q -n auto --dist worksteal
python -m pytest agentic/tests/integration --collect-only -q
```

- 本機非 `integration` 測試涵蓋真實 Pillow、FFmpeg / ffprobe、本機 HTTP 假 server，以及連線真實 MySQL 的 Run Log 與連載行為測試（讀取 `media_overload.env` 中的 MySQL 設定）。
- 測試不使用 mock：外部服務以本機假 server 或注入替身代替，ruff 的 `TID251` 規則禁止 import `unittest.mock` 與 `mock`。
- 需要正式環境 GPU、ComfyUI、真實 LLM 或社群憑證的測試標為 `integration`，必須另行安排受控驗收。
- [.github/workflows/ci.yml](.github/workflows/ci.yml) 在每次 PR 與 `main` push 時啟動 MySQL 8.0 service，安裝 `ffmpeg` 與 `fonts-noto-cjk`，執行 `ruff` 與非 `integration` 測試。不在 CI 範圍內的外部邊界不宣稱已完成正式環境驗收。
