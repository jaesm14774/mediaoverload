# 發文中心：安裝與操作

架構與保證見 [publish-hub.md](publish-hub.md)。以下指令在 repo 根目錄用 PowerShell 執行。

## 第一次部署

Cloudflare 上要有 `wrangler.jsonc` 列的 D1、R2 bucket 與 KV namespace。換帳號時先建立，再把 id 填回該檔。

```powershell
npm ci --prefix cloudflare/publish-hub
```

```powershell
npx --prefix cloudflare/publish-hub wrangler login
```

```powershell
.\agentic\.venv\Scripts\python.exe scripts\deploy_publish_hub.py
```

部署腳本會建表、套用素材 30 天刪除規則、部署、產生兩把密鑰並寫進 `media_overload.env`（`PUBLISH_HUB_URL`、`PUBLISH_HUB_RUNNER_KEY`、
`PUBLISH_HUB_OWNER_PASSWORD`），最後印出連接器網址。帳號第一次使用 Workers 時，需先在 Cloudflare 後台註冊 `workers.dev` 子網域。

## 把助理接上

在 claude.ai 的 Settings → Connectors 新增自訂連接器，網址填部署腳本印出的 `.../mcp`。
授權頁輸入 `PUBLISH_HUB_OWNER_PASSWORD`。之後手機與網頁的對話都能用。

## 讓電腦自動領貼文

需要 `media_overload.env` 裡有 `discord_review_bot_token`、`discord_review_channel_id`，且自動化 Chrome 已登入 FB 與 X
（登入方式見 [browser-cdp-publishing-guide.md](browser-cdp-publishing-guide.md)）。

註冊前先把這個資料夾更新到含發文中心的版本，並關掉正在跑的舊版 Chrome bridge（連接埠 9225）。註冊完 runner 會立刻啟動，所以放最後做。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_publish_hub_task.ps1
```

登入 Windows 時自動啟動；Chrome bridge 沒開會自己開。紀錄在 `logs/publish_hub.log`。
已經在跑的舊版 bridge 沒有 `GET /groups`，更新程式後要關掉重開一次。

手動執行：

```powershell
.\agentic\.venv\Scripts\python.exe -m agentic.app.publish_hub sync-groups
```

```powershell
.\agentic\.venv\Scripts\python.exe -m agentic.app.publish_hub watch --once
```

## 日常

跟助理說要發什麼、發到哪（社團名稱講大概即可）→ 傳素材 → 到 Discord 按接受。
問「剛剛那則發了嗎」可以查每個目標的結果與網址。電腦關機時貼文排著，開機後處理。

## 測試

`agentic/tests/test_publish_hub.py` 用 `wrangler dev` 跑真的 Worker（本機 D1、R2、KV），先在
`cloudflare/publish-hub` 執行過 `npm ci`，否則略過。需要 Node 22.12 以上。
