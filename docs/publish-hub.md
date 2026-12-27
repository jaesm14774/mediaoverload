# 發文中心（publish hub）

在手機或網頁跟助理說要發什麼、發到哪些平台與社團，這台電腦在 Discord 核准後發出。
清單、排隊中的貼文和素材放在 Cloudflare；社群帳號的憑證只在這台電腦。

## 兩端

| 位置 | 內容 | 做什麼 |
|---|---|---|
| `cloudflare/publish-hub/`（Worker） | D1：社團清單、貼文與結果；R2：素材；KV：OAuth 授權 | 給助理 MCP 工具，給電腦領工作的 API。它不發文。 |
| `agentic/src/agentic/app/publish_hub.py`（這台電腦） | 社群憑證、登入中的 Chrome | 領貼文、下載素材、送 Discord、發文、回寫結果 |

## 助理能做的事

MCP 端點是 Worker 的 `/mcp`。

- `find_groups`：用講的字找社團；沒有名稱包含這些字時回整份清單，讓助理依意思挑。
- `refresh_groups`：剛加入新社團時，請電腦重讀。
- `create_upload`、`list_upload`：拿一個 24 小時有效的上傳連結。手機開網頁選檔，或直接 `PUT` 檔案；單檔上限 100 MB，一則最多 10 個檔案。雲端素材 30 天後自動刪除（`lifecycle.json`）；貼文紀錄保留。排超過 30 天還沒發的貼文會因素材消失而回報 `interrupted`。
- `create_post`：排一則貼文。目標是 `facebook_profile`、`facebook`（粉專）、`instagram_graph`、`threads`、`twitter`、`youtube`、`fbgroup:<社團 id>`。未知目標、不在清單的社團、沒有素材或沒文案會當場拒絕。
- `post_status`：每個目標的結果與貼文網址，以及電腦上次報到時間。

## 誰進得來

- 助理用 OAuth 連接：授權頁要輸入發文中心密碼（`PUBLISH_HUB_OWNER_PASSWORD`）。社團清單含私人性質的社團，沒有授權讀不到。
- 電腦用另一把密鑰（`PUBLISH_HUB_RUNNER_KEY`）呼叫 `/runner/*`。
- 上傳連結本身就是憑證，只能放檔案進那一次上傳。
- 排進去的貼文都要在 Discord 按接受才會發。

## 社團清單

清單就是登入帳號「已加入的社團」，由電腦讀 `facebook.com/groups/joins/` 取得，不用手填。
每 24 小時或收到 `refresh_groups` 時更新，以數字 id 為準，改名會跟著更新。
讀到的數量和頁面標示的總數不同時整份不更新，避免漏掉社團。讀取走 Chrome bridge 的 `GET /groups`，
和發文共用同一個鎖，不會打斷正在打字的貼文。

## 一則貼文的流程與保證

1. 電腦每 60 秒向 Worker 領一則，狀態改成 `claimed`。還沒開始的 `claimed` 貼文下次仍會給（回應遺失、下載失敗、電腦重開）。開始前向 Worker 改成 `running`，只有一個 runner 改得成（不論在哪個資料夾或哪台電腦），`running` 的貼文不再發給任何人。同一個資料夾同時只有一個 runner 在處理（檔案鎖）。Chrome 不可用時不領。
2. 素材下載到 `output/publish_jobs/inbox/<id>/`，先寫 `runs/<id>/result.json`（`in_progress`）。有這個檔的 id 永遠不再跑。
3. 連同列出各平台完整文案的 `review.md` 送到 Discord；社團顯示完整名稱與網址。只有按下接受才發，拒絕、逾時（30 分鐘）或 Discord 沒設定都是 `not_approved`。
4. 一次發一個目標。社團排最後；工作含 `facebook_profile` 而它沒發出去時，社團目標一律略過（社團貼文要先發過個人主頁才計收益）；每則社團貼文和上一則瀏覽器 FB 貼文至少相隔 `PUBLISH_GROUP_GAP_SECONDS`（預設 300 秒），跨貼文也算。
5. 結果回寫 Worker 並在 Discord 通知。回寫失敗下一輪再送。中途當機或出錯的貼文回報 `interrupted`，不重發。

每個目標都被略過時整則是 `skipped`。目標狀態：`published`、`submitted`（社團收下但還沒在社團裡看到，可能等管理員審核）、`skipped`、`unconfirmed`（結果不明，不重試）、`failed`。
一次只處理一則，等 Discord 回覆時後面的貼文排隊。

FB 個人、社團與 X 走 Chrome CDP（見 [browser-cdp-architecture.md](browser-cdp-architecture.md)）。
安裝、部署與日常操作見 [publish-hub-guide.md](publish-hub-guide.md)。
