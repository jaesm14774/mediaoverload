# Browser CDP 社群發布（Facebook 個人帳號與 X / Twitter）

`facebook_profile` 與 `twitter`（`mode: browser_cdp`）透過本機真實 Google Chrome 的 Chrome DevTools Protocol（CDP）自動發布貼文與媒體，不依賴 Facebook Graph API 個人權限或付費 X API。`facebook`（粉絲專頁 Graph API）維持獨立不變。

## 元件與邊界

- [browser_cdp.py](../agentic/src/agentic/tools/browser_cdp.py)：Playwright `connect_over_cdp` 發佈流程、`BrowserCdpConfig`、未登入／風控快敗與失敗截圖，以及透過 `bridge_url` 轉發。
- [social_native.py](../agentic/src/agentic/tools/social_native.py)：`FacebookProfilePlatform`（`facebook_profile`）與 `TwitterPlatform`（`mode: browser_cdp`）將發佈結果寫入 `last_publish_receipt`。
- [chrome_cdp_bridge.py](../scripts/chrome_cdp_bridge.py)：執行於 Windows 主機的 HTTP bridge（預設 `127.0.0.1:9225`，Docker Desktop 容器可經 `host.docker.internal` 連入），把容器路徑 `/app/output/...` 轉成本機 `output/` 實體路徑、限制只能讀 `output/` 內檔案，只接受 `Content-Type: application/json` 的發佈請求。

## 發佈結果的判定

- 只有平台確認後才產生 `verified: true` 的 receipt：
  - Facebook：攔截建立貼文的 GraphQL 回應（`ComposerStoryCreateMutation`）取得貼文連結或 ID。
  - X：到自己的個人頁找出本次送出後才建立（由推文 ID 內的時間判斷）且文字相符的推文。
- 已按下發佈但拿不到確認（含 bridge 連線中斷或逾時）時，receipt 狀態為 `unconfirmed`；連載集數的該平台會被擋下、不再重送。先到帳號上確認，沒發出去就手動補發。
- Facebook 沿用帳號目前的「貼文分享對象」，不會代為更改；receipt 的 `visibility` 只有在對象是「所有人」時為 `public`。
- X 一次最多 4 個媒體檔。

## X 版文字

X 的上限是 280 加權字（中日韓文字、全形標點與 emoji 算 2），長文平台的文案放不下，所以 X 有自己的一版。長度規則集中在 [platform_limits.py](../agentic/src/agentic/runtime/platform_limits.py)。

- 生成：發布目標含 `twitter` 時，文案模型另寫一版完整句子的短文（hashtag 前最多 230 加權字）。缺少或超長會連同實際字數退回模型重寫；所有模型都寫不出合格版本時，和其他文案錯誤一樣，這次發布失敗、任何平台都不送出。
- 審核：Discord 在審核訊息前另發一則「X 版」訊息，內容就是 X 會貼出的全文（放不下的尾端 hashtag 先拿掉）。Edit 視窗多一個 X 版欄位；超過 280 的修改不套用並提示字數。改長文不會連動改 X 版。
- 發布：核准後只有 X 使用這一版，其他平台使用核准的長文。
- 送出前仍保留一道加權截斷，只處理沒經過上述流程的文字。
- 介面語言支援繁體中文與英文；實機驗證過的是繁體中文介面。

## 不打擾使用中的螢幕

- 自動化 Chrome 是一般（非無頭）的 Chrome，啟動在桌面範圍外且不取得焦點；它仍照常渲染，工作列上看得到圖示。
- 每次發布都沿用同一個分頁，不開新分頁也不關閉分頁；完成後停在 `about:blank`。`unconfirmed` 的情況保留原頁面（到下一次發布為止），讓還在上傳的貼文有機會完成。
- 編輯框的每個步驟之間停頓約 3 秒（`action_delay_seconds`）。這只是避免連續猛操作，不保證平台不會限制自動化發文。
- 需要登入或處理驗證時，用 `--show-chrome` 把視窗叫到畫面上，完成後用 `--hide-chrome` 收回。
- 這個 Chrome 只給自動化使用：每次發布都會把它的第一個分頁導到別的網址，分頁裡沒送出的內容會丟失。
- 要求全部平台送達的連載自動續集（`--serial-require-delivery-receipts`），在 Chrome 或 bridge 沒開、登入失效時會把該集判為失敗。

## 安全限制

- Chrome 136+ 禁止預設 User Data Dir 開啟 `--remote-debugging-port`，因此必須使用獨立的 `--user-data-dir`（預設 `configs/social_media/chrome_cdp_profile`，已列入 `.gitignore`）。
- 沒設 `BROWSER_CDP_BRIDGE_TOKEN` 時，bridge 只能綁在本機位址，且只回應本機與 `host.docker.internal` 的請求。
- `chrome_cdp_profile` 內是登入中的瀏覽器資料，已排除於 git 與 Docker image。
- `safe_poc` 模式與 `--dry-run-publish` 會阻擋 `facebook_profile` 與 `twitter` 的實際瀏覽器送出。
- 遇登入頁、2FA 或帳號檢查點時立即中止並於 `logs/browser_cdp/` 留存截圖，不嘗試自動繞過驗證。

## Windows 主機啟動方式

1. 啟動 Bridge 與專用 Chrome（已在執行就沿用）。排程器要發布時，這個程序必須開著：

```powershell
python scripts/chrome_cdp_bridge.py --launch-chrome
```

第一次使用或登入失效時，把視窗叫出來登入 Facebook 與 X（登入狀態保存在 `chrome_cdp_profile`），再收回：

```powershell
python scripts/chrome_cdp_bridge.py --show-chrome
```

```powershell
python scripts/chrome_cdp_bridge.py --hide-chrome
```

2. 檢查設定是否可用。兩邊的編輯框會填入測試文字（可加 `--check-media` 附上圖片或影片）並確認發佈鍵可按，**不會送出**：

```powershell
python scripts/chrome_cdp_bridge.py --check
```

3. 在角色 YAML 啟用平台（範例見 [platforms.yaml.example](../configs/social_media/platforms.yaml.example)）：`facebook_profile` 與 `twitter`（`mode: browser_cdp`）。角色 YAML 不寫連線位址：Docker 內的排程器由 [docker-compose.yml](../docker-compose.yml) 的 `BROWSER_CDP_BRIDGE_URL` 走 bridge（選配 `BROWSER_CDP_BRIDGE_TOKEN`）；直接在 Windows 執行時沒有這個變數，會直接連本機的自動化 Chrome（`127.0.0.1:9222`）。

也可以先用 `--list-chrome-profiles` 與 `--clone-chrome-profile --chrome-profile "Default"`（需先關閉所有 Chrome 視窗）複製既有 Profile；Chrome 對非預設資料夾使用不同的加密金鑰，複製過來的 Cookie 不保證有效，以 `--check` 的結果為準。
