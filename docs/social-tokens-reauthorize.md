# 重新授權 Instagram 與 Threads

只有 token 已經失效時才需要（發布錯誤是 `OAuthException` code 190）。平常的續期是自動的，見 [social-tokens.md](social-tokens.md)。

## Instagram

不需要後台的 token 產生器，在本機走官方的 Business Login。

先到 Meta App 後台的 Instagram → API setup with Instagram login → Business login settings 做一次設定：

- 在 OAuth redirect URIs 加入一個 https 網址。用 `https://localhost/`（Meta 接受，2026-12-13 實測完成授權），授權碼不會送到任何網站。
- 記下同一頁的 Instagram App ID 與 Instagram App Secret（不是 Meta App 的那組）。

然後執行：

```powershell
python -m agentic.tools.instagram_oauth authorize
```

依序輸入 App ID、redirect URI、App Secret（不顯示、不儲存）。瀏覽器開啟授權頁，用要發文的 Instagram 帳號同意；導向的頁面打不開沒關係，把網址列整串貼回終端機。成功後 token、到期時間與帳號 ID 會寫進 `configs/social_media/credentials/kirby/instagram_graph.env`（其他角色用 `--credentials` 指定）。授權碼只能用一次，一小時內有效。

### 後台頁面卡住或 token 不對時

| 症狀 | 原因 | 做法 |
|---|---|---|
| App 後台產生 token 的彈出頁到最後一步沒有回應（網址是 `developers.facebook.com/instagram/token_generator/oauth/?code=…`） | 產生器本身卡住；授權已通過，但頁面沒給出 token | 不用等它修好，直接跑上面的 `authorize`。它走同一套官方 OAuth，不經過那個頁面 |
| 登入回 `Invalid OAuth access token - Cannot parse access token`，token 開頭是 `EA` | 貼到的是 Facebook 的 token | Instagram 的 token 開頭是 `IG` |

那個網址裡的 `code` 不要拿來用，也不要貼給別人。

### 驗證

在專案根目錄執行，印出 `OK` 與帳號 ID 就是能登入：

```powershell
& "C:\ProgramData\anaconda3\python.exe" -c "from agentic.tools.social_native import InstagramGraphPlatform as P; print('OK', P('configs/social_media/credentials/kirby').ig_user_id)"
```

`instagram_graph.env` 應有約 60 天後的 `IG_GRAPH_ACCESS_TOKEN_EXPIRES_AT`。

## Threads

```powershell
python -m agentic.tools.threads_oauth authorize
```

想立刻續期並看到到期時間：

```powershell
python -m agentic.tools.threads_oauth refresh
```
