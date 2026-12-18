# 原生故事片的手帳影片（`--notebook`）

把 `native_h3_story` 渲染好的影片放進一本由程式畫出來的手帳：封面、每個故事節拍一頁，頁與頁之間翻頁，最後一頁寫上結論蓋章收尾；角色跳高時會超出相片框、壓到紙面上，撞開標題字。**預設關閉**，只有明確指定才會做：

```powershell
python run_media_interface.py --character kirby --generation-type native_h3_story --news-driven --notebook --no-publish
```

其他策略帶 `--notebook` 會直接報錯。排程器不帶這個參數，行為不變。

## 流程位置

H3 → 畫布 → 剪輯節奏 → NVIDIA VFX → **`native-h3-notebook`** → QA → 預覽 GIF → 打包。QA、預覽、打包、Discord 審核與發佈讀到的都是手帳影片；QA 以手帳的 24 fps 檢查。

節點（skill `media.video.notebook`，`skills/notebook.py`）依序做四件事：

1. **手帳文字**（一次 LLM 呼叫，`runtime/prompt_tasks/notebook.py`）：依分鏡 `native_shots` 與新聞寫繁體中文的封面名稱、副標、每頁的標題／旁註／驚呼、結論與印章。缺頁、非中文或超長會被退回重寫，沒有模板備援。
2. **工作片**（工具 `media.conform_clip`，`tools/ffmpeg_adapter.py`）：把成片轉成 24 fps、寬不超過 720、帶立體聲，去背與成片讀同一支。
3. **去背**（工具 `comfy.subject_matte`，`tools/comfyui/matte.py`）：用 ComfyUI 內建的 `LoadBackgroundRemovalModel` + `RemoveBackground` 對給它的影片產生同尺寸、同幀率、逐格對齊的灰階遮罩影片（每批 96 格）。去背前後各重啟一次 ComfyUI：前一次讓 NVIDIA VFX 用過的模型不再常駐，後一次不讓 BiRefNet 留給下一個大模型，兩者都是為了避開並存載入造成的藍屏（見 [comfyui_h3.md](comfyui_h3.md)）。
4. **成片**（工具 `media.notebook_film`，`tools/notebook_adapter.py` + `notebook_layout.py` + `notebook_web/notebook.html`）：720×1280、24 fps、立體聲。

模型：`<COMFYUI_MODELS_ROOT>/background_removal/birefnet/birefnet.safetensors`（來源 `Comfy-Org/BiRefNet`，MIT，444 MB）。

## 版面怎麼決定

全部由分鏡與遮罩推得，沒有手調座標：

- **章節切點**：每個節拍的起始秒數（`0-3` 或 `0s-3s`），依剪輯節奏的 `pacing_segments` 換算到成品時間軸。節拍讀不出秒數，或流程沒有交出節奏時間軸，節點在寫文字與去背之前就失敗。
- **前景**：遮罩中面積佔畫面 1% 到 55% 的連通區塊；太小是雜訊，太大視為背景。BiRefNet 取的是顯著前景，所以配角或大型道具也可能一起破框。
- **身體**：前景扣掉寬度不到畫面約 1.6% 的細部（觸角、鬍鬚這類）。裁切線、躍起頁、彈出音效和喊字位置都只看身體；剪出的貼紙仍是整個前景，細部掃過紙面照樣看得到。
- **相片裁切**：只裁上緣，落在畫面高度 12% 到 35% 之間，依身體頂端位置的分布決定。前景超出上緣累積至少 4 格（中間斷開不超過 2 格）才剪出來；已經被原片上緣切到的前景不拉出來（否則頭是平的）。
- **躍起頁**：某一拍裡有角色的身體越過照片上緣，而且比**同一頁**裡身體偏低時的位置（取當頁身體頂端的第 90 百分位）高出畫面高度 10% 以上，才算真的跳出來；別頁是近景、身體本來就高，不會讓它被當成躍起。只有這種頁用裁切過的相片、剪出貼紙外框，並定格在身體最高點 0.75 秒，定格時貼紙會彈一下；每個躍起頁在身體跳出的那一刻響一次彈出音效，喊字寫在跳起角色的另一側。角色一直壓在照片上緣、只是小幅晃動，不算。
- **其他頁**：相片放整個畫面，影片不停、不剪外框；喊字固定寫在右側。
- **封面**：整支片中完整落在畫面內、面積最大的前景剪下來當貼紙；找不到時放一張相片。
- **結尾**：沒有另外的總結頁，原片每一段只播一次。最後一頁在片子還在跑的時候寫上結論、蓋章；章蓋在相片右下角，不壓相片下方的說明與手寫筆記。手帳自己加的定格最長不到 1 秒（原片本身靜止的段落不在此限）。
- **聲音**：連續播放的片段沿用原片聲音，定格與翻頁處是程式合成的翻頁、彈出、提示與蓋章聲。

## 環境

- 需要系統 Chrome（見 [html-frame-overlay.md](html-frame-overlay.md)）。`Dockerfile` 以 `playwright install --with-deps chrome` 安裝，映像需重新建置才會生效。
- 手寫字體在 Windows 是標楷體；Linux 容器沒有，改用 `fonts-noto-cjk` 的明體，兩邊成品字體不同。

## 驗收

`agentic/tests/test_native_h3_notebook.py`：真 Chrome、真 ffmpeg 在合成片上跑一支主角跳起的完整成片步驟，主角不跳的情況與跳躍判定、版面規則直接用遮罩驗證，LLM 與去背在公開邊界注入。設定 `MEDIAOVERLOAD_REAL_COMFY=1` 會用真的 ComfyUI 驗證去背工具與假件的相同契約。
