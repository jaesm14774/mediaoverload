# 新增一個生成策略

一個策略就是一種玩法。玩法放在自己的模組，策略的特性寫在 `runtime/strategies.py`。可以對照 `media_prompt`（靜態圖）與 `media_prompt_video`（一張首幀加一支短片）。

以下路徑都在 `agentic/src/agentic/` 之下，`configs/` 除外。

## 自己的玩法

| 檔案 | 內容 |
|---|---|
| `runtime/prompt_tasks/<name>.py` | 寫手的提示詞、答案檢查，以及 `publish_brief()`：告訴文案寫手成品裡發生了什麼 |
| `skills/<name>.py` | 執行步驟，與 `register_<name>_skills()` |
| `runtime/planning/<name>.py` | 把步驟排成執行圖，含需要的審核節點 |

## 要登記的地方

| 檔案 | 登記什麼 |
|---|---|
| `runtime/strategies.py` | `GENERATION_STRATEGIES` 一筆，列出它的特性 |
| `runtime/planner.py` | `PLAN_BUILDERS` 一行 |
| `app/main.py` | `build_runtime` 裡的註冊清單一行 |
| `app/character_publishing.py` | `PUBLISH_BRIEFS` 一行；沒登記時文案只看得到這次的原始提示詞 |
| `configs/routing.yaml` | `strategy_candidates`、`workflow_stage_candidates`，需要時加 `count_policies` |
| `configs/characters/<角色>.yaml` | `generation_type_weights` 的權重 |
| `app/character_payload.py` | 只有策略需要讀角色卡裡自己的設定區塊，或要先擲骰決定內容時才加，可參考 `media_prompt` 那一段 |

工作流程的候選寫在 `routing.yaml` 的 `workflow_stage_candidates`；少了整筆，執行時會直接報錯並指出缺哪一個策略。角色卡的 `keyframe_workflow_name` 之類設定優先於這份候選，規劃器接受哪些鍵看它的 `constraint_keys`。改了 `routing.yaml` 卻沒生效時，先查角色卡。

## 常用特性

全部欄位與說明在 `GenerationStrategy`。最常用的是：

| 欄位 | 效果 |
|---|---|
| `image_only` | 使用靜態圖畫布，不發 YouTube；沒設就當影片，套用最短秒數 |
| `news_random_inspiration`、`news_categories` | 新聞改成隨機抽一則適合的，可限定類別 |
| `writes_own_scene` | 場景由策略自己的寫手決定，不先產生通用場景 |
| `single_protagonist` | 抽到雙角色時只留主要角色 |
| `caption_omits_news` | 貼文不提新聞事件 |
| `skipped_platforms` | 永遠不發的平台 |

需要新的特性時先考慮加一個欄位。`character_payload.py` 和 `generation_routing.py` 仍有一些比對策略名稱的舊規則，各自只服務少數策略，不必照著加。

## 可以直接用的零件

- `runtime/prompt_tasks/story_parts.py`：這次抽到的角色、文字清理、角色沒有的身體部位、影片拍不出來的字詞、分段時間檢查。
- `skills/shared.py`：輸出資料夾、讀取前一步的圖片、把分段寫成 H3 鏡頭。
- `runtime/contracts.py` 的 `h3_video_length()`：秒數換成 H3 能算的影格數。
- `runtime/planning/common.py` 的 `PlanningContext`：挑工作流程、畫布尺寸、影片收尾與技術檢查。

兩個以上策略要用的零件放在這些地方，不要從另一個策略的模組 import。唯一的例外是 `grand_scene`：它和 `masterwork` 共用同一個寫手 `write_takes()`。

## 驗證

```powershell
python -m pytest agentic/tests/test_strategy_contracts.py -q
```

這組測試會替目錄裡的每個策略（`serial_video` 除外）建立完整執行圖。漏了規劃器、技能註冊或整筆工作流程都會失敗，也會抓出 Kirby 權重表裡抽不到的策略。它抓不到 `workflow_stage_candidates` 少寫其中一個階段，也抓不到 `publish_brief` 漏登記，這兩項要自己確認。之後實際跑一次並看成品：

```powershell
python run_media_interface.py --character kirby --generation-type <name> --no-publish
```
