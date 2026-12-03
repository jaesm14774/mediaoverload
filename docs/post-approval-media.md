# 審核通過後換成高解析度影片

審核者在 Discord 看的是低解析度草稿（例如 Google Flow 的 360p）。按下 Accept 之後，由操作者提供的指令產生高解析度版本，之後的文案、平台影片處理與發佈只使用這個版本。實作在 `agentic/src/agentic/runtime/post_approval.py`，由 `review.assets.select`（`skills/agent_social.py`）呼叫。

## 適用範圍

- 只適用於 `--media-type publish_review`；搭配其他 media type 或 `--serial-mode` 時 CLI 直接拒絕。
- 沒有給 `--post-approval-command` 時，發佈的就是審核過的原檔。

## 指令契約

```powershell
agentic --media-type publish_review --media-path <草稿影片> --goal "<主題>" --character kirby --platform <平台> --dry-run-publish --execute --post-approval-command <程式> <參數>
```

- `--post-approval-command` 以 argv 清單直接執行，不經 shell。系統在最後加上 `--input <核准的影片> --output <要建立的檔案>`。
- 指令自己的參數不能以 `-` 開頭（會被主 CLI 當成自己的選項），需要選項時寫進腳本裡。主 CLI 接受選項的前綴縮寫，所以放在指令後面的 `--dry-run` 會被當成 `--dry-run-publish`，不會傳給指令。
- 時限預設 1800 秒，可用 `--post-approval-timeout-seconds` 調整。逾時只終止直接啟動的程式，它另外開的子程序可能繼續執行。
- 指令內容會寫進執行計畫與摘要檔，不要把密鑰放在參數裡。

## 通過條件

只有 Discord 明確核准且剛好選中一支影片時才會執行指令。產出的檔案必須同時符合：

- 像素總數高於草稿，長寬比誤差在 1% 以內。
- 長度差在 0.1 秒以內。
- 草稿有音軌時，產出也要有音軌。
- 內容不是草稿的原樣複製，且草稿檔沒有被改動。

## 失敗行為

指令無法啟動、非零退出、逾時、沒有產出，或任一通過條件不符，`review.assets.select` 回傳 `failed`，不發佈任何平台，也不會退回發佈草稿或重開一次 Discord 審核。審核逾時而改用自動挑選的結果同樣不會執行指令，也不會發佈。

## 紀錄

每次執行在輸出目錄的 `post_approval/run_*/` 建立新資料夾，放升級後的影片與 `command.log`。`publish_review_summary.json` 的 `dependency_outputs.review-select.post_approval` 記錄兩個檔案的路徑、SHA-256、影片規格與實際指令。

## Reels 交付

Instagram 與 Facebook 的 Reels 檔案符合交付規格（9:16、單邊不超過 1920、H.264 或 HEVC 的 MP4、23–60 fps、音訊 AAC 48 kHz）時原樣送出；不符合的才轉成 720×1280，這時高於此尺寸的替換檔在這兩個平台會被縮小。
