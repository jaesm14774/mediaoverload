# Instagram 與 Threads 的 token 續期

兩者都是 Meta 的長效 token，效期 60 天。續期實作在 `agentic/src/agentic/tools/meta_token.py`，Instagram 的本機授權在 `instagram_oauth.py`。

## 憑證來源

| 平台 | 檔案（`configs/social_media/credentials/<角色>/`） | token 欄位 |
|---|---|---|
| Instagram | `instagram_graph.env` | `IG_GRAPH_ACCESS_TOKEN` |
| Threads | `threads.env` | `THREADS_ACCESS_TOKEN` |

token 只從這個檔案讀，不讀環境變數。手動換掉檔案裡的 token，執行中的排程下一次發布就會用新的，不必重啟。

到期時間記在 `<token 欄位>_EXPIRES_AT`（Unix 秒），由程式在續期時寫入，不用手填。

## 何時續期

只有在該平台發布、登入的那一刻檢查：

- 沒有到期時間，或剩餘不到 30 天：向 Meta 續期，成功就把新 token 與到期時間寫回檔案。
- 剩餘超過 30 天：不動。

Meta 只續「產生超過 24 小時且尚未過期」的 token。續期被拒時會寫一行 warning，沿用現有 token 發布（新 token 寫不進檔案時也一樣）；剛貼上的 token 因此照常可用，下一次發布再試。

## 仍需要人處理的情況

- token 已過期：發布失敗，錯誤訊息是 Meta 的 `Session has expired`。已過期的 token 不能續，要[重新授權](social-tokens-reauthorize.md)。
- 改了帳號密碼，或 Meta 基於安全原因重置登入：token 立即失效（訊息是 `session has been invalidated`），續期擋不住，要重新授權。
- 平台停用或超過 60 天沒有發布：沒有機會續期，同樣要重新授權。

官方契約：[Instagram](https://developers.facebook.com/docs/instagram-platform/reference/refresh_access_token)、[Threads](https://developers.facebook.com/docs/threads/get-started/long-lived-tokens)。
