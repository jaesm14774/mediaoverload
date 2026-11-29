# cinecode 研究：Code as Frame

研究日期 2026-11-29。對象：[sarpstar/cinecode](https://github.com/sarpstar/cinecode)（MIT）。目標：評估能否把「用程式碼畫任意 frame」加進 MediaOverload，與 ComfyUI/H3 互補。本頁屬 plans：只列研究事實與尚未落地的方案，落地後把事實移進 architecture 並刪除本頁。

## 一、cinecode 是什麼（已讀原始碼與文件）

- 一套給 Claude Code / Cursor 用的 skill：人與強模型在長對話裡（官方估一支 30–60 秒片需 100–250 步）寫一個 `film.html`，Headless Chrome 逐幀渲染，ffmpeg 編碼成 MP4。流程含訪談、人工關卡、獨立審片代理、`guard.py` hook。
- 核心可取的只有 **frame 合約**：頁面提供 `window.READY`（Promise，回 `{frames, fps, width, height, renderer}`）、`renderFrame(i)`、`captureFrame(i)`；每幀是 `f(t, seed)` 的純函式，無跨幀狀態，所以可亂序、可平行、可重現。`capture.mjs --verify` 以「同一幀中間插別幀再畫一次、比 hash」驗證決定性。
- `templates/quick/HELPERS.md` 是它的繪圖引擎：2.5D 攝影機、`text/label`（變動字重、換行、字緣預留）、`rng/lazy/noise1`（種子化）、`MOTION`（spring、stagger、overshoot）、轉場、種子化 grain。所有畫面都是 Canvas 2D / three.js / fragment shader。**它不走 DOM**：`captureFrame` 回的是 canvas 的 data URL。
- 範例圖（官方 `docs/media/stills`）：圖解、排版、版畫風的畫面很強（稜鏡色散、線雕火車）；程序化 3D 有機物（浪、點雲狗）是技術展示等級，不像拍出來的。
- 授權乾淨：MIT；風格配方來自 lemo-opuscar（MIT）；字型 OFL 等；取樣庫 CC0。three.js 以 CDN 釘版本在渲染時載入，不是 vendored。

### 風險與不確定

- 專案很年輕：2026-11-03 建立、2026-11-12 最後推送、9 個 commit、單一作者，3.2k star。成熟度未經時間驗證。
- README 自承「整部片在 Windows 上做完尚未試過」；本機是 Windows。
- 它的品質靠強模型逐步寫碼＋人工審。MediaOverload 排程用的是免費鏈（主模型 gpt-6-luna，備援 groq／gemini／cloudflare），**免費模型無人值守寫 frame 頁**的結果見第六節（合約幾乎都過，版面常出問題）。
- 獨立審片代理、jury、`make.py` 的各種 gate 是 LLM QA 閘門，與本專案「不做 LLM QA gating」的決定衝突，不採用。

## 二、MediaOverload 側與本方案相關的兩個接縫

現況細節以 architecture 頁為準，這裡只列方案依賴的事實。

- 疊圖接縫：`FFmpegAdapter.overlay_rgba_frames` 吃 RGBA 幀迭代器，`MotionGraphicsAdapter`（PIL）與 `SketchInsetAdapter` 都用它。code-as-frame 渲染器就是第三個 RGBA 幀來源。專案目前沒有 headless 瀏覽器或 Node 依賴，文字只用 PIL。
- 首尾幀注入：H3 的 `image_path` 是首幀、`last_image_path` 是末幀，任何節點輸出的檔案都能當來源（`real_world_intruder` 的關鍵幀到 i2va 即是）。
- 先例：[Pixelle-Video 研究](pixelle-video-study.md)已記錄 Pixelle 用 Playwright 渲染 HTML 模板疊標題與字幕，是同方向的做法。
- 新增 strategy 要碰多處硬編碼名單（strategies、planner、routing、contracts 與其測試），所以第一刀不建 strategy。

## 三、本機實測（2026-11-29，Windows 11，自寫頁面，未執行 cinecode 任何程式）

為避免執行第三方程式，spike 用自己寫的、符合同一 frame 合約的頁面，搭配本機已裝的 Playwright（Python）與系統 Chrome（`channel="chrome"`，不下載瀏覽器）。

| 項目 | 結果 |
|---|---|
| Chrome / Node / ffmpeg | Chrome 158、Node 22.17、ffmpeg 2021 essentials 都在 |
| 繁中字型 | 系統有 NotoSansTC、msjh，頁面 `READY` 內 `document.fonts.check` 為 true，繁中標題與數字渲染正確 |
| 決定性 | 同一幀（中間插別幀）重畫，PNG hash 相同 |
| 1080×1920 Canvas 2D 抓 48 幀 | 0.8 s（約 60 fps），每幀約 82 KB |
| 透明背景 | canvas 角落 alpha = 0，可直接當 overlay |
| DOM 路徑（動畫） | `renderFrame(i)` 以 `i` 設 transform/opacity（關掉 CSS transition，因其依牆鐘時間），逐幀 `screenshot(omit_background=True)`：48 幀 3.0 s（約 16 fps），同幀 hash 相同，角落 alpha = 0，f0 與 f30 內容不同；CSS 自動換行、圓角、半透明底可用。**若依賴 CSS 動畫或 transition 而不由 `i` 驅動，則不決定性（未測，不採用）** |
| 接縫 | 48 幀 RGBA 經**現有** `overlay_rgba_frames` 疊到 2 s 合成片，1.5 s 完成，輸出長度 2.0 s，抽幀目視正確 |
| GPU（預設） | Chrome 預設走 RTX 4060（ANGLE/D3D11）；Canvas 48 幀 0.82 s（58 fps） |
| GPU（`--disable-gpu`） | renderer 為 SwiftShader（軟體），Canvas 48 幀 0.80 s（60 fps）、DOM 48 幀 3.1 s（15 fps），hash 仍相同；此尺寸下軟體渲染不慢於 GPU |

重現方式（要點）：

```python
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
    p = b.new_page(viewport={"width": 1080, "height": 1920})
    p.goto(page_url); p.evaluate("window.READY")           # page_url：頁面的 file:// 位址
    def shot(i):
        p.evaluate(f"window.renderFrame({i})")
        return p.screenshot(omit_background=True, type="png")
    first = shot(24); shot(0)
    assert first == shot(24)                                # 決定性：中間插別幀
```

頁面側：`renderFrame(i)` 只依 `i` 與種子設定畫面，不用 `Date`、`Math.random`、CSS transition。

**未測**：Chrome 與 ComfyUI 同時運作時的穩定性與 VRAM（`--disable-gpu` 已測可用且不慢，但沒有和 ComfyUI 並行跑過）；H3 對程式畫出的文字／幾何的保形度；Docker 內的 Chrome；three.js 離線化。

## 四、整合方案

### 取什麼、不取什麼

- 取：frame 合約、決定性驗證、`HELPERS.md` 的繪圖與動態詞彙、文字重疊與對比檢查的想法。
- 不取：skill 的訪談與關卡流程、`guard.py` 與 hooks、`make.py` 的 gate、審片代理、`capture.mjs` 本身。
- 渲染器：用 Playwright（已採用，見第五節）（Apache-2.0，已裝在全域 Python，但**不在** `agentic/pyproject.toml`）。理由：專案準則要求用成熟套件，不重寫 CDP；`capture.mjs` 的 resume/多 worker 功能我們用不到。代價：成為第一個瀏覽器依賴，要加進 pyproject 並決定部署（Dockerfile 存在，未讀）。
- 支援兩條路徑：Canvas（`captureFrame` data URL，快）與 DOM（`screenshot`，排版強）。cinecode 只有前者，而「任意 frame」的長版排版需求 DOM 更省力。

### 用途排序（風險由低到高）

1. **影片上疊字、數據、圖解**：取代或擴充 PIL `motion_graphics`，直接走現有接縫。H3 與 Krea2 畫不好精準文字與數字，這是最大的補位。
2. **整段程式渲染的片段**：標題卡、數據解說、片尾，與 H3 片段 concat。
3. **story_card 頁面改用 HTML 渲染**：排版與字型更自由；現有 PIL 版運作中，不急。
4. **程式畫的關鍵幀當 i2va/fl2va 首尾幀**：H3 很可能讓文字與幾何變形，**未測**；若變形，精準文字一律放用途 1，不放這裡。

### 誰來寫 frame 程式碼（待你決定）

- A. **模板＋JSON 計畫層**（排程可用）：免費 LLM 只填參數，頁面模板由人或 Claude 事先寫好並測過決定性。與 `MotionGraphicsPlan.from_dict` 同一模式，風險低，但「任意」受限於模板庫。
- B. **自由寫碼層**（Claude 驅動）：在 Claude Code 對話裡，用 cinecode 當創作工具包寫一次性頁面，成品經 `flow_handoff` 風格交回管線。真正「任意 frame」，但不是無人值守。

建議順序：先 A 的最小切片，B 作為並行的 skill；A 能否讓免費 LLM 直接寫頁面，用第一個實驗量。

### 專案約束

- **GPU**：已知 dxgmms2 BSOD 與大模型共用 8 GB 的問題。排程路徑預設 `--disable-gpu`（實測 Canvas 與 DOM 在 1080×1920 下夠快、結果決定性），並只在 ComfyUI 閒置時渲染；WebGL/three.js 只在 ComfyUI 停止時用。與 ComfyUI 並行的穩定性仍需實測。
- **字型**：頁面用 `@font-face` 載本機 NotoSansTC 檔案並在 `READY` 前等載入，否則離線時不決定。cinecode 的字型流程是 Fontsource＋土耳其字母檢查，不適用。
- **測試**：照 AGENTS.md，BDD 以 `User Given/When/Then` 開頭，用真 Chrome 與真 ffmpeg，不用 mock；以決定性（同幀 hash）與疊圖後可見結果為斷言，不斷言內部呼叫。

## 五、第一刀（已完成）

獨立的 frame 渲染器與疊圖 adapter 已實作，**沒有接到任何 strategy，現有輸出不變**。事實已移到 [html-frame-overlay.md](html-frame-overlay.md)。是否、何時接到哪個 strategy（例如 `real_world_intruder` 已有貼紙小圖，疊標題會改變成品樣貌）是產品決定，另議。

實測：1080×1920、10 秒（240 幀）的片疊一張標題頁，全程 5.7 秒（Chrome `--disable-gpu`，同時背景還有另一個 Chrome 在跑）。

## 六、免費 LLM 寫 frame 頁面的實驗（2026-11-29）

**目前文字鏈**：主模型是 experiential gpt-6-luna，備援依序為 groq、gemini、cloudflare 的 gpt-oss-120b 與 gemini-3.5-flash-lite（見 [llm-providers.md](llm-providers.md)）。排程平常用主模型，備援在主模型失敗時才無人值守地接手。

做法：自擬的 5 則新聞（財經、天氣、體育、科技、夜市），請四個模型各寫一張 540×960 的標題疊圖頁；先給 frame 合約與設計要求，頁面以 `HtmlFrameRenderer` 開啟（合約＋決定性），再做機械檢查：無外部資源、標題與數字原文出現在頁面原始碼、最終幀覆蓋率 2–60%、內容框在安全區內（左右上 8%、下 18%）、有動畫。失敗時把拒絕原因回饋，修一輪。腳本、每次的頁面與重新評分都在本機 `output/code_frame_lab/`（未納版控）。

通過數（5 則新聞）。「寬鬆」把內容框只超出安全線約 2% 以內（約 10 px）的視為通過；「嚴格」不容許：

| 模型 | 第一次（嚴格／寬鬆） | 修一輪後（嚴格／寬鬆） | 平均單次呼叫 |
|---|---|---|---|
| experiential gpt-6-luna（主模型） | 1／3 | 4／4 | 14 s |
| gemini-3.5-flash-lite | 1／4 | 3／5 | 4 s |
| groq openai/gpt-oss-120b | 0／0 | 1／1 | 13 s |
| cloudflare gpt-oss-120b | 0／0 | 1／1 | 29 s |

38 次嘗試的失敗型態（重新評分後；有 4 次頁面當時沒有存檔，無法重評）：

| 型態 | 次數 | 說明 |
|---|---|---|
| 通過（嚴格） | 9 | |
| 寬鬆通過（超出安全線 ≤2%） | 6 | luna、gemini 為主 |
| 內容框貼到畫面邊（文字被裁、溢出面板） | 14 | 幾乎全是 gpt-oss，看縮圖可確認字被裁在面板邊 |
| 覆蓋超過 60% | 2 | 面板過大 |
| 超出安全區較多 | 2 | |
| 違反 frame 合約（JS 錯誤） | 1 | |
| 原文未逐字出現在頁面原始碼 | 3 | luna；頁面未存檔，**無法判斷是真的改字還是字串被拆開的假陽性** |
| 引用外部資源 | 1 | gemini；頁面未存檔 |

結論：

- **頁面能不能跑、是不是決定性，免費模型幾乎都做得到**（38 次裡合約違規只有 1 次）。
- **主模型 luna 修一輪後 4/5，但備援的 gpt-oss 只有 1/5**，且失敗是肉眼可見的版面崩壞（文字被裁、溢出）。排程在備援接手時，自由寫頁面的品質會直接崩掉，沒有人在場。
- 機械檢查有盲點：gemini 一張頁面的「80 毫米」與下方小字重疊，卻因內容框在安全區內而通過。這類版面問題需要更嚴的檢查或人眼。
- 渲染器的拒絕訊息能被模型讀懂並修正（luna 1/5 到 4/5，寬鬆標準 3/5 到 4/5）。
- 因此 **A 層（模板加參數）仍是排程的正解**，理由是備援會在無人值守時接手，而模板把文字長度與版面界限收在程式裡，免費模型只填標題、數字、顏色。自由寫碼留給 Claude 驅動的 skill（B 層）。
- 限制：只有 5 則新聞、每格 1 次取樣、單一頁面類型；通過標準是我定的機械檢查，沒有逐張人眼驗收（縮圖只看過一遍）；結果只代表趨勢。

## 七、待做實驗

1. 做第一個 A 層模板（標題＋數字卡），用同樣的 5 則新聞量：免費模型只填參數時的通過率，與文字過長時的處理。
2. Chrome（`--disable-gpu` 與預設）與 ComfyUI/H3 同時運作的穩定性與 VRAM。
3. 程式畫的文字幀經 H3 i2va 後的保形度（只在 ComfyUI 空閒時測）。
4. 其餘用途：整段程式渲染片段、story_card HTML 化。
