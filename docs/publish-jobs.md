# 發文工作（publish jobs）

一份寫好的貼文，在 Discord 核准後，只發到它指定的平台與社團。生成流程不參與；
這條路徑讓外部（例如雲端助理）交一份成品過來，由這台電腦用本機金鑰發出。

入口：`python -m agentic.app.publish_jobs`（`agentic/src/agentic/app/publish_jobs.py`）。

## 一份工作

一個資料夾就是一份工作，資料夾名稱就是工作 id（英數、`.`、`_`、`-`）。裡面放 `job.json` 與素材：

```json
{
  "account": "kirby",
  "media": ["card.png"],
  "caption": "預設文案",
  "hashtags": "#AI",
  "targets": ["facebook_profile", "facebook", "instagram_graph", "threads", "twitter", "youtube", "fbgroup:ai-art"],
  "captions": {"twitter": "X 短版", "fbgroup:ai-art": "社團版"},
  "params": {"youtube": {"youtube_title": "標題"}}
}
```

- `account`：用哪個角色設定（`configs/characters/<account>.yaml`）的平台設定與憑證資料夾。工作明確點名的平台不看 `enabled`，因為那個開關屬於自動流程。
- `media`：相對路徑只能在工作資料夾內；絕對路徑只能在 output 或 `discord_review_allowed_roots` 之下。至少一個素材，因為 Discord 核准要看得到東西。
- `targets`：`facebook_profile`（FB 個人）、`facebook`（粉專）、`instagram_graph`、`threads`、`twitter`（X）、`youtube`，以及 `fbgroup:<社團>`。
- `fbgroup:<社團>` 只能指本機社團清單裡的社團，可用 `short`、`name` 或 id 指定。清單是 `configs/social_media/facebook_groups.json`（不進 git，格式見 `facebook_groups.json.example`，與 AIMediaPrompt 的 `daily_groups.json` 相同），也可用 `PUBLISH_GROUPS_FILE` 指到別的檔。
- `captions`：個別平台的文案，沒寫的用 `caption`。`params`：傳給該平台發布器的選項。

## 流程與保證

1. 工作一開始就寫下 `output/publish_jobs/runs/<id>/result.json`（`in_progress`）。有這個檔的 id 永遠不會再跑，所以中途當機也不會重發；要重送就換一個資料夾名稱。
2. 驗證與解析目標；寫錯（未知平台、不在清單的社團、缺憑證、素材越界、沒文案）就標成 `invalid`，不送 Discord、不發文。
3. 素材複製到 `runs/<id>/media/`，連同列出各平台完整文案的 `review.md` 送到 Discord 審核頻道。只有按下接受才發；拒絕、逾時或 Discord 沒設定都標成 `not_approved`，什麼都不發。
4. 核准後沿用 `publish.process_media` 與 `publish.social`，一次發一個目標。社團一律排在最後；每則社團貼文前，若剛發過 FB 個人或其他社團，等 `PUBLISH_GROUP_GAP_SECONDS`（預設 300 秒），避免被當洗版。
5. 每個目標的結果（`published` / `submitted` / `skipped` / `unconfirmed` / `failed`、貼文網址）寫進 `result.json`，並在 Discord 發一則結果通知。`submitted` 是社團已收下但還沒在社團裡看到（可能在等管理員審核），算成功。結果不明（`unconfirmed`）的不會重試。

FB 個人、社團與 X 走 Chrome CDP（見 [browser-cdp-architecture.md](browser-cdp-architecture.md)）；社團的平台鍵是 `fbgroup_<id>`，收據各自獨立。

## 工作怎麼送到這台電腦

金鑰只在這台電腦，送工作的一方不需要任何新的密鑰：

- 收件夾：`watch` 每隔一段時間掃 `output/publish_jobs/inbox/<id>/`（可用 `--inbox` 指到同步資料夾）。跑完會把 `result.json` 也放回該工作資料夾。
- git 分支：`watch --git-branch publish-jobs` 會 `git fetch origin publish-jobs`，把分支上 `jobs/<id>/` 裡還沒跑過的工作複製進收件夾。這台電腦只讀、不推。這個 repo 是公開的，分支上的工作（含被拒絕的草稿）任何人都看得到。

## 指令

```
python -m agentic.app.publish_jobs groups
python -m agentic.app.publish_jobs run <工作資料夾> --dry-run
python -m agentic.app.publish_jobs run <工作資料夾>
python -m agentic.app.publish_jobs watch --git-branch publish-jobs --interval 120
```

在 repo 根目錄執行；會讀 `media_overload.env`（Discord 審核用的 `discord_review_bot_token`、`discord_review_channel_id`）。
建議設 `BROWSER_CDP_BRIDGE_URL=http://127.0.0.1:9225`，讓所有 Chrome 發文都經過同一個 bridge 排隊。
