# Facebook 個人檔案與社團的發文排程

本頁記錄一篇貼文怎麼發到 Facebook 個人檔案和社團，以及發出前必過的原創與優惠關卡。入口是 [scripts/fb_distribute.py](../scripts/fb_distribute.py)，實際送出走 [browser-cdp-architecture.md](browser-cdp-architecture.md) 的 `facebook_profile` 與 `facebook_group`。

## 發文設定

- 社團清單：`configs/social_media/facebook_groups.yaml`（已排除於 Git），格式見 [facebook_groups.yaml.example](../configs/social_media/facebook_groups.yaml.example)。每個社團寫數字 id、名稱和收哪幾條內容線（`prompt`、`counterintuitive`、`news`）。沒流量的社團改成 `enabled: false` 並寫 `disabled_reason`，排程會跳過並列出原因。
- 一篇貼文一個 YAML，範例在 [configs/social_media/posts/](../configs/social_media/posts/example_prompt_post.yaml)：`line`、中文 `hook`、`body`、作者的 `personal_note`、`hashtags`、`media`、英文 `prompt_en`、每個社團的 `openings`，優惠貼文另有 `deal`。
- 語氣檔：[configs/voice/style.yaml](../configs/voice/style.yaml)。

## 排程規則

[group_distribution.py](../agentic/src/agentic/runtime/group_distribution.py)：

- 個人檔案先發，社團依序往後排，每則至少間隔 `--spacing-hours`（預設 3 小時）。
- 每個社團都要有自己的開頭，開頭不能和鉤子或別的社團相同；缺了就拒絕排程，不會一字不差地複製到多個社團。
- 同一個社團 24 小時內最多一則，依 `output/fb_distribution/ledger.json` 的上次發文時間往後推。
- 文案第一行必須是中文；拉丁字母超過一半就拒絕，英文 prompt 由 [prompt_card.py](../agentic/src/agentic/tools/prompt_card.py) 畫成最後一張圖（1080×1350）。

## 原創關卡

[voice_refine.py](../agentic/src/agentic/runtime/voice_refine.py)：

- `draft_messages` 要模型寫至少兩個角度不同的版本，`critique_messages` 用固定清單逐版評分、挑一版重寫，並留「【我的看法】」給作者填。
- `final_check` 在排程前執行：第一行不超過語氣檔的字數、貼文裡有作者自己的看法（`personal_note`，至少 `min_note_chars` 字）、沒有語氣檔列出的套話。任何一項不過就不排程。

## 優惠關卡

[deal_gates.py](../agentic/src/agentic/runtime/deal_gates.py)，`deal` 存在時排程前執行：

1. 來源必須是 https 且在 `official_domains` 底下。
2. 折扣至少 50%（`deal_price` 對 `list_price`）。
3. 來源和每個連結都實際打開（`open_links` 跟著轉址），回 2xx 且停在官方網域或原網域。
4. 截止時間還沒到。
5. 通過後在貼文最後加上驗證時間；過期的貼文用 `mark_expired` 在開頭標「【已過期】」。

## 每日 Reel

[daily_reel.py](../agentic/src/agentic/runtime/daily_reel.py)：`check_reel` 要求長度 15 到 30 秒、從 0 秒開始有至少 1 秒的結論字卡；`reel_due` 在當天還沒有 Reel 時回傳 true。影片產生流程尚未呼叫這個檢查。

## 執行

- `plan`：只印出排程、跳過的社團和媒體數，不連 Chrome。
- `publish-due`：每次只處理一則已到時間、還沒發過的項目。沒有 `--submit` 只填入編輯器、不送出，也不寫入 ledger；加 `--submit` 才實際發出並記錄。
