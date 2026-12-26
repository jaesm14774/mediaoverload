# 使用 Chrome 發文到 X 與 Facebook 個人檔案

本指南說明如何讓 MediaOverload 使用已登入的 Chrome 發文。`twitter` 代表 X；`facebook_profile` 代表 Facebook 個人動態時報。粉絲專頁使用 `facebook`，不在本流程中。

## 1. 啟用要發布的平台

在 `configs/characters/<角色名稱>.yaml` 的 `social_media.platforms` 啟用目標平台：

```yaml
social_media:
  platforms:
    twitter:
      mode: browser_cdp
      enabled: true

    facebook_profile:
      enabled: true
```

角色設定中的 `enabled: true` 讓平台可供發布；Kirby 目前把 `facebook_profile` 設為 `false`，下面範例中的個人檔案目標要先改回 `true` 才會發出。命令列上的平台參數只會縮小本次目標，不會啟用設定裡關閉的平台。X 使用 Chrome 登入狀態，不需要填 Twitter API 金鑰。

## 2. 啟動專用 Chrome 與 bridge

在 Windows PowerShell 開一個視窗，將 `$RepoRoot` 設為 MediaOverload 專案根目錄，啟動後保持這個視窗開啟：

```powershell
$RepoRoot = 'C:\path\to\mediaoverload'
Set-Location $RepoRoot
.\agentic\.venv\Scripts\python.exe scripts\chrome_cdp_bridge.py --launch-chrome
```

例如本機 checkout 位於 `C:\Users\jaesm14774\Desktop\self_project\mediaoverload`，將上面的路徑換成該位置即可。`--launch-chrome` 會啟動專用 Chrome 和 bridge；預設使用獨立的 `configs/social_media/chrome_cdp_profile`，不會使用一般 Chrome 的登入資料。

第一次使用或登入失效時，在另一個 PowerShell 視窗重新設定 repo 路徑後執行：

```powershell
$RepoRoot = 'C:\path\to\mediaoverload'
Set-Location $RepoRoot
.\agentic\.venv\Scripts\python.exe scripts\chrome_cdp_bridge.py --show-chrome
```

在跳出的專用 Chrome 視窗登入 X 和 Facebook 個人帳號，完成平台要求的驗證後，把視窗收回：

```powershell
.\agentic\.venv\Scripts\python.exe scripts\chrome_cdp_bridge.py --hide-chrome
```

預檢會開啟兩個平台的發文編輯框、填入測試文字並確認發佈按鈕可用；它不會送出貼文：

```powershell
.\agentic\.venv\Scripts\python.exe scripts\chrome_cdp_bridge.py --check
```

若要連同圖片或影片一起預檢，可重複使用 `--check-media`：

```powershell
.\agentic\.venv\Scripts\python.exe scripts\chrome_cdp_bridge.py --check `
  --check-media 'output\kirby\ready\post.mp4'
```

直接在 Windows 執行 `run_media_interface.py` 時，runtime 預設連本機 Chrome CDP `127.0.0.1:9222`。Docker 排程器則透過 `BROWSER_CDP_BRIDGE_URL=http://host.docker.internal:9225` 使用主機 bridge；這個設定已放在 [docker-compose.yml](../docker-compose.yml)。

## 3. 生成成品後發文

從 repo 根目錄執行角色流程，重複指定要發布的平台：

```powershell
.\agentic\.venv\Scripts\python.exe run_media_interface.py `
  --character 'kirby' `
  --generation-type 'text2image2video' `
  --prompt 'Kirby catches a falling star' `
  --publish-platform 'twitter' `
  --publish-platform 'facebook_profile'
```

把 `kirby`、生成策略和提示詞換成這次要用的角色與內容。角色 YAML 必須先啟用兩個平台。流程完成生成與必要的技術檢查後，會送出 Discord 最終發文審核；只有按下 Accept 才會派送。`--dry-run-publish` 會阻止實際送出；不要用它執行正式發布。

## 4. 發布已準備好的圖片或影片

若成品已存在於 repo 的輸出資料夾，可略過生成，直接建立 Discord 發文審核：

```powershell
.\agentic\.venv\Scripts\agentic.exe `
  --goal 'Publish this finished video' `
  --media-type publish_review `
  --media-path 'output\kirby\ready\post.mp4' `
  --output-dir 'output\kirby\ready' `
  --character kirby `
  --platform twitter `
  --platform facebook_profile `
  --execute
```

將檔案路徑、角色和目標文字換成實際資料。此流程會先送 Discord 審核，核准後才發布；同一份角色設定仍須啟用所指定的平台。`--output-dir` 要設成素材所在的資料夾（或它的上層），審核只接受輸出目錄內的檔案。圖片可將 `.mp4` 路徑換成圖片路徑；多張時重複 `--media-path`，並在 Discord 選單勾選要發布的圖。

## 5. 發布後確認

- 在 Discord 審核訊息確認 X 版短文案與其他平台長文案，再按 Accept。
- Facebook 個人檔案沿用帳號目前的貼文分享對象；發文前先在 Facebook 確認目前對象符合需求。
- X 文案會依 280 加權字上限處理，最多發布 4 個媒體檔。
- 若結果是 `unconfirmed`，先到 X 或 Facebook 個人頁確認貼文是否已出現，再手動補發；不要直接重跑整個發布流程，以免重複發文。
- 登入失效或遇到平台驗證時，使用 `--show-chrome` 親自處理。失敗截圖會放在 `logs/browser_cdp/`。

## 6. 發到 Facebook 社團

社團不在角色流程內，需要自己呼叫發布器（帳號必須已加入該社團）。先用 `submit=False` 預檢，確認後再改成 `True`：

```powershell
.\agentic\.venv\Scripts\python.exe -c "from agentic.tools.browser_cdp import publish_via_browser; print(publish_via_browser('facebook_group', caption='hello', media_paths=['output/kirby/ready/post.png'], group_id='123456789012345', submit=False))"
```

Facebook 回覆帶貼文連結或編號時（目前的圖片貼文），收據 `verified` 是 `false`：這只代表已收到，請到社團確認貼文可見（或在審核佇列）後再算完成。回覆沒有貼文編號時（目前的影片貼文），發布器會打開貼文確認發文帳號看得到，成功時 `verified` 是 `true`，但仍不代表管理員已核准；看不到就回報 `unconfirmed` 並附上要檢查的連結，不要直接重發。

系統邊界與收據判定見 [Chrome CDP 社群發布架構](browser-cdp-architecture.md)。
