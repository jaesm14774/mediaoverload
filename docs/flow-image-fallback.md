# Flow 生圖退回 Krea2

`scripts/flow_gflow.py` 代替操作者回應 Flow 流程的生成要求。圖片先用 gflow（Nano Banana 3）生成。

- gflow 沒有交出圖片（當日額度、逾時等）時，改由本機 `configs/workflow/krea2_turbo.json` 生成，並在 handoff 目錄留下 `image_backend.krea`。
- 標記在最後一次 Krea2 生成後 6 小時內有效，期間不再嘗試 gflow；過期後回到 gflow。
- gflow 回傳設定錯誤（exit 11，例如瀏覽器 profile 被鎖）時不退回，要求保持 pending。
- Krea2 也失敗時，要求保持 pending，由操作者決定。
- 用 Krea2 生成的圖會印出 `BACKEND krea2-turbo`，回報時要寫 Krea2。

影片沒有退回路徑，也不自動重試。
