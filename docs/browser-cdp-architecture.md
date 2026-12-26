# Chrome CDP 社群發布架構

本頁記錄透過本機 Chrome 發布至 X（設定名稱 `twitter`）和 Facebook 個人檔案（設定名稱 `facebook_profile`）的目前實作。Facebook 粉絲專頁使用 `facebook` 和 Graph API，是另一條發布路徑。Kirby 角色設定目前關閉 `facebook_profile`，只發粉絲專頁。

同一支瀏覽器發布器另支援 `facebook_group`（以數字群組 id 發到帳號已加入的社團）。角色設定與排程流程不會呼叫它；發文中心（[publish-hub.md](publish-hub.md)）經 `PublishingService` 以平台鍵 `fbgroup_<id>` 呼叫，每個社團的收據各自獨立，送出但還沒在社團裡看到的貼文仍算送出成功。另有只讀的 `list_joined_facebook_groups`（bridge 的 `GET /groups`）列出帳號已加入的社團，與發文共用同一個鎖。

## 執行路徑

- [browser_cdp.py](../agentic/src/agentic/tools/browser_cdp.py) 使用 Playwright `connect_over_cdp` 操作已登入的 Chrome，並在送出後查找平台確認。
- [social_native.py](../agentic/src/agentic/tools/social_native.py) 提供 `TwitterPlatform` 的 `mode: browser_cdp` 和 `FacebookProfilePlatform`，並把發布結果存入 `last_publish_receipt`。
- [chrome_cdp_bridge.py](../scripts/chrome_cdp_bridge.py) 在 Windows 主機啟動 HTTP bridge，預設監聽 `127.0.0.1:9225`，再連本機 Chrome CDP `127.0.0.1:9222`。Docker Desktop 容器透過 `host.docker.internal:9225` 連入；[docker-compose.yml](../docker-compose.yml) 為排程器設定 `BROWSER_CDP_BRIDGE_URL`。
- Windows 上直接執行發文流程時，若沒有設定 `BROWSER_CDP_BRIDGE_URL`，runtime 直接連 `127.0.0.1:9222`，不經 HTTP bridge。

Bridge 只接受 JSON 發文請求，並限制媒體路徑在 repo 的 `output/` 目錄內。未設定 `BROWSER_CDP_BRIDGE_TOKEN` 時，bridge 綁定本機位址；Docker Desktop 由主機轉接使用，不需要對區域網路開放。

## 平台確認與收據

- Facebook 個人檔案：發文框可能是對話框，也可能是直接載入 `/post/create` 的整頁表單，兩種都接受。程式攔截建立貼文的 `ComposerStoryCreateMutation` 回應，解析貼文連結或 ID 作為平台確認。收據記錄個人帳號當下的分享對象；發布流程不會修改該設定。
- Facebook 社團：只接受 5–20 位 ASCII 數字的 `group_id`，落到別的數字社團或離開 `/groups/` 就在輸入前停止。建立回應帶貼文連結或 ID 時只證明已送出（社團可能有管理員審核），收據為 `verified: false`、`visibility: group`。社團影片的回應沒有貼文 ID，只有 `story_id`：發布器從中解出貼文編號，等發文框關閉後打開該貼文，只在這個社團的貼文對話框裡看到文案開頭才算成功（`verified: true`），看不到就回報 `unconfirmed` 並附上連結。拿不到回應或回應無法辨識也回報 `unconfirmed`，不可自動重送。
- X：程式在送出前讀取使用者個人頁既有貼文，送出後只接受新出現、時間符合本次發布且文字相符的貼文作為確認。
- 個人檔案與 X 只有取得平台確認才會建立 `verified: true` 的成功收據。已按下發佈但無法確認時會回報 `unconfirmed`。連載流程會阻止再次派送該集、該平台；先到平台個人頁確認是否已發出，再決定是否手動補發。

## 文案與媒體限制

X 使用獨立的短文案，平台上限為 280 加權字，並最多附上 4 個媒體檔。發布審核流程會一併產生及審核 X 版文案；X 使用該版本，其他平台使用長版文案。加權計算與截斷規則位於 [platform_limits.py](../agentic/src/agentic/runtime/platform_limits.py)。

## 執行限制

- Chrome 136 起必須以專用 `--user-data-dir` 啟動 remote debugging。預設資料夾為 `configs/social_media/chrome_cdp_profile`，已排除於 Git 與 Docker image。
- `safe_poc` 和 `--dry-run-publish` 會阻止 `facebook_profile`、`twitter` 的實際瀏覽器送出。
- 未登入、2FA 或帳號檢查點會讓流程停止，並嘗試在 `logs/browser_cdp/` 留下截圖；程式不會代替使用者完成驗證。
- CDP 使用的第一個 Chrome 分頁由自動化流程操作，發布後通常回到 `about:blank`。不要在該分頁留未送出的內容。
