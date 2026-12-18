# MediaOverload

依角色設定、使用者目標與約束，完成媒體生成、編輯、技術 QA、人工審查與社群發布。圖片與 H3 影片共用 ComfyUI 生成服務；應用程式透過 HTTP 提交工作流。

## 安裝

從此 repo 的 checkout 執行，使用 Python 3.11 以上：

```powershell
python -m pip install -r requirements.txt
# 開發與測試工具
python -m pip install -e "./agentic[dev]"
```

Python 依賴只在 [agentic/pyproject.toml](agentic/pyproject.toml) 宣告；根目錄 requirements 安裝同一套件。FFmpeg / ffprobe 必須可從 PATH 執行。設定與工作流仍由 repo 的 `configs/` 提供，因此此套件從 checkout 使用。

生成前需設定模型服務、LLM 與必要憑證。角色群組與新聞選取使用 MySQL；Discord 審片與各社群平台需要各自憑證。機敏設定不納入版本控制。

新聞模式預設從最近 7 天符合條件的最新 5,000 篇中，以標題為主、關鍵字為輔分群；缺少關鍵字的文章仍可依標題參與。事件群組計算近 6／24 小時篇數、來源數，以及相對同期總新聞量和前 24 小時的升溫；輸出的新聞仍保留一篇可追溯報導作為具體角度。PTT 近 48 小時貼文、看板、留言與推噓只作旁證；若最新擷取時間超過 24 小時或無法判斷，輿情訊號不計分。熱門候選須有臺灣關聯、具體活動／異動／結果，且通過來源與敏感內容門檻；合格事件依證據強弱加權抽選，沒有合格事件時標記 `regular_fallback` 並回到一般新聞。另有三分之一的機率改走節慶主題：比對近期與往年同期的新聞標題找出這一季的主題，不依賴固定節日清單，並要求畫面看得出那個節慶（規則見 [新聞抽取](docs/news-selection.md)）。視覺風格只定義媒材、筆觸、色彩、光線與構圖；場景、物件與動作由本次需求和新聞決定，角色外觀由選中的角色資料決定。

| 設定 | 用途 |
|---|---|
| `COMFYUI_HOST`, `COMFYUI_PORT`, `COMFYUI_MODELS_ROOT` | ComfyUI 連線與本機資產 |
| `AGENTIC_LLM_MODE` | 角色流程預設 `llm`；`template` 不提供新聞故事、字卡或漫畫寫作 |
| `AGENTIC_TEXT_MODEL_PROVIDER`, `AGENTIC_TEXT_MODEL` | 文字模型供應商與型號 |
| `AGENTIC_VISION_MODEL_PROVIDER`, `AGENTIC_VISION_MODEL` | 視覺模型供應商與型號 |
| `AGENTIC_LLM_REQUEST_TIMEOUT_SECONDS` | 單次 LLM 請求逾時 |

## 使用入口

風格勾選頁：執行 `python scripts/style_picker.py`，開啟 <http://127.0.0.1:8766>。提供 288 種匯入風格與 6 種原有角色風格；取消不要的項目後按「儲存並套用」，下一次 random 生成只會使用保留的風格。風格定義集中在 `configs/styles/catalog.json`，每個模型用 `configs/styles/<model>.yaml` 篩出自己擅長的風格池（`enabled` 清單供單圖、影片與連載系列隨機抽取；連載系列抽一次後存檔固定）；角色 YAML 只用 `generation.creative_profile.style.model` 指定模型，不再列風格。新增模型只要多一個 `<model>.yaml`。

```powershell
# 查看角色介面所有選項
python run_media_interface.py --help

# 角色生成；仍會走 Discord 審片，禁止社群實際發布
python run_media_interface.py --character kirby --prompt "Kirby接住滑落的星星" --generation-type text2image2video --dry-run-publish

# 只產生執行計畫
agentic --goal "A hero catches a falling seed" --media-type image

# 不需 GPU 或 LLM 的本機圖片編輯
agentic --goal "Pan across the source image" --media-type image_sequence_edit --edit-input "D:/media/source.png" --edit-input-root "D:/media" --duration-seconds 2 --width 320 --height 320 --execute

# 固定模板系列輪播：同一個場景、同一個種子，只換同群組的角色（頁數由 routing.yaml 的 image_count 決定）；只生成、不發布
python run_media_interface.py --character kirby --generation-type series_carousel --prompt "卡比蓋著星星被睡著" --no-publish --no-review
```

`--dry-run-publish` 只禁止社群派送，生成與 Discord 審查仍會使用外部服務。未加 `--execute` 的 `agentic` 指令只輸出計畫。排程器入口為 `scheduler/scheduler.py`；不要為了測試重啟正在執行的生成工作。

手動角色生成與排程的每個 Discord 審核階段都有「重新生成」按鈕，包含首圖、尾圖、參考圖、錨點組與最終成品。按下後會停止本輪的後續生成與發布，立即建立新 run，從頭重跑完整流程並重新送審；舊素材與審核紀錄仍保留。Accept 繼續、Reject 停止，成品階段的 Edit 仍可修改文案。若初次執行指定了 `--seed`，重新生成時會取消固定 seed，讓新一輪重新取樣。已送出的舊審核訊息不會更新按鈕；長時間執行的排程服務須在目前工作完成後重新載入程式。

## 設定與產物

| 路徑 | 責任 |
|---|---|
| `configs/characters/*.yaml` | 角色、群組、生成、發布設定 |
| `configs/routing.yaml` | 策略候選、權重、各階工作流與數量政策 |
| `configs/workflow/` | 模型工作流與資產 metadata；名稱以檔案 stem 為準 |
| `configs/storyboards/` | 目前故事與時間線契約 |
| `agentic/src/agentic/` | 應用協調、計畫、技能、模型與服務轉接 |
| `output/<character>/` | 角色流程的圖片、影片、編輯、QA 與 review 產物；可由角色設定或 `--output-dir` 改寫 |
| `agentic/output/` | 直接使用 Agentic CLI 且未指定 `--output-dir` 時的輸出根目錄 |
| `logs/runs/<run_id>/` | 角色流程的 manifest、事件、node、LLM 與 lifecycle 記錄；直接 Agentic CLI 預設只印結果並保存 portfolio 摘要 |
| `agentic/logs/agentic_portfolio.jsonl` | runtime 的輕量 workflow 摘要 |
| MySQL `run_log_mysql_database` | 每次 run 的策略、prompt、Discord 審核結論與發布紀錄；欄位與查詢見 [Run Log](docs/run-log.md) |
| `.tmp-tests/` | 測試與建置暫存，不作為正式流程輸入 |

策略語意以 [strategies.py](agentic/src/agentic/runtime/strategies.py) 為準；已啟用候選以 routing YAML 為準。影片的模型型號與 conditioning 由工作流描述，新增同類模型通常只需新工作流與候選設定。

## 架構與維護

- [文件索引](docs/README.md)：依 architecture、guide、reference、plans 分類。
- [社群 token 失效或 Meta 後台卡住](docs/social-tokens-reauthorize.md)：本機重新授權與驗證。
- [ComfyUI H3 工作流與輸入契約](docs/comfyui_h3.md)
- [H3 提示契約](docs/minimax_h3_prompting.md)
- [Krea2 工作流操作](docs/krea2_comfyui_best_practice.md)
- [模型來源與 ComfyUI 資產清單](docs/model_sources.md)
- [圖片提示指南](docs/image_prompt_guide.md)
- [Story Card 編輯指南](docs/story_card_editorial_guide.md)
- [Game Sprite 輸出契約](docs/game_sprite.md)
- [連載影片策略與操作](docs/serial-video.md)
- [Chrome CDP 社群發布架構](docs/browser-cdp-architecture.md)
- [X 與 Facebook 個人檔案發文指南](docs/browser-cdp-publishing-guide.md)
- [新聞融合故事策略](docs/news-fusion-story.md)
- [誤闖真實世界策略](docs/real-world-intruder.md)
- [影片參考分析](docs/reference_video_remix.md)

## 驗證

```powershell
python -m ruff check agentic/src agentic/tests scripts scheduler run_media_interface.py --config agentic/pyproject.toml
python -m pytest agentic/tests -m "not integration" -q -n auto --dist worksteal
python -m pytest agentic/tests/integration --collect-only -q
```

本機測試包含真實 Pillow、FFmpeg、ffprobe 與本機 HTTP provider 契約，以及模型邊界的明確替身。測試不用 mock：外部服務以本機假 server 或注入的替身代替，ruff 的 `TID251` 規則禁止 import `unittest.mock`。計畫測試驗證真實 manifests、技能與工具可連接，但不代表 GPU 已生成。需要真實 DB、LLM、GPU、ComfyUI 或社群憑證的測試標為 `integration`，必須另行安排受控驗收。

[.github/workflows/ci.yml](.github/workflows/ci.yml) 在每次 PR 與 main push 執行前兩條命令（ruff 與非 integration 測試）；integration 測試與 GPU、ComfyUI、真實 LLM 的驗收不在 CI 內，也不宣稱已完成正式環境驗收。
