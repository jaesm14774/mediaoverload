# HTML frame 疊圖

把一張決定性的 HTML 頁面（code as frame）逐幀渲染成透明 RGBA 幀。疊圖 adapter 是獨立工具；渲染器另外被 [native-h3-notebook.md](native-h3-notebook.md) 的手帳影片使用。研究背景與實測見 [cinecode-study.md](cinecode-study.md)。

## 頁面合約

`HtmlFrameRenderer`（`agentic/src/agentic/tools/frame_renderer.py`）要求頁面：

- `window.PARAMS`：頁面腳本執行前注入，含 `width`、`height`、`fps` 與呼叫端自己的欄位。
- `window.READY`：Promise，字型與資源載完後 resolve 成 `{frames: N}`（正整數）。
- `window.renderFrame(i)`：只依 `i` 與 `PARAMS` 畫第 `i` 幀。不可用 `Date`、`Math.random`、CSS transition 或 animation，也不可帶跨幀狀態。
- 背景透明（`body` 背景 transparent）才會得到可疊的圖。

開啟頁面時依序驗證：有 `READY` 且在期限內 resolve、`frames` 合法、有 `renderFrame`、同一幀（中間插別幀）重畫結果逐位元相同。任何一項不過就丟 `FrameRenderError`，訊息帶頁面自己的 JS 錯誤，讓作者能直接修；不會產出閃爍的影片。

## 渲染

- 系統 Chrome（Playwright `channel="chrome"`，不下載瀏覽器），固定 `--disable-gpu`（Chrome 改用 SwiftShader 軟體渲染，不經 GPU 繪圖；本機實測 1080×1920 下不慢於 GPU）。
- 每幀：`renderFrame(i)` 後 `screenshot(omit_background=True)`，Canvas 與 DOM 頁面走同一條路。
- 頁面的幀數少於影片時，最後一幀凍結保持。
- Playwright 的 sync API 綁定啟動它的執行緒，而 `FFmpegAdapter` 從寫入執行緒拉幀，所以瀏覽器固定在渲染器私有的單一工作執行緒上，任何執行緒都能呼叫 `render()`。

## 疊圖

`HtmlOverlayAdapter.compose(video_path, page_path, output_path, params)`（`tools/html_overlay_adapter.py`）：探測來源影片的尺寸、fps、長度，用同尺寸同 fps 開頁面，把 RGBA 幀餵給 `FFmpegAdapter.overlay_rgba_frames`，輸出保留來源的長度、畫布與音訊，並以 `MotionGraphicsAdapter.verify_contract` 驗證。

## 依賴與限制

- 依賴 `playwright`（已加入 `agentic/pyproject.toml`，根目錄 `requirements.txt` 由它安裝）與本機 Chrome；沒有 Chrome 時 `FrameRenderError` 訊息含 browser，測試會 skip。
- `Dockerfile` 以 `playwright install --with-deps chrome` 安裝 Chrome；映像重新建置後容器內才能渲染。
- 離開 `with` 後再呼叫 `__exit__` 無害，再要幀會被拒絕；渲染器關閉時 Chrome 與 Playwright 一併結束。
- 驗收見 `agentic/tests/test_html_frame_overlay.py`（真 Chrome、真 ffmpeg）。
- 未驗證：與 ComfyUI 並行運作的穩定性、Docker 內的 Chrome（映像尚未重建）、H3 對程式畫文字的保形度。
