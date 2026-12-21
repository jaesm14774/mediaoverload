# 剪輯節奏（Editorial Pacing）

成片在包裝階段（canvas 之後、NVIDIA VFX 之前）依畫面動態量自動調整各段播放倍率，讓影片有快有慢，而不是原片倍率照單全收。H3 原生、長片串接、短片、圖轉影片、動態貼圖、誤闖真實世界、Game Sprite 等會產出影片的路線共用同一個節點 `media.video.editorial_pacing`。

## 規則

- 以 FFmpeg 每秒 4 張、64×36 灰階取樣，算相鄰畫面差的平均值，作為「動態量」。影片切成約 1 秒一窗（至少 2 窗、至多 15 窗）。
- 倍率由動態量直接連續決定：最忙的一窗維持 1.0×，沒有動作的一窗最快 1.8×。動態量以「該片最高值」和固定參考值 0.04 兩者較大者為基準，所以：
  - 整支都很安靜的片段會被整體加速，不會拿自己的高峰當基準而維持原速。
  - 整支都在動作的片段維持原速，不會被硬拉出對比。
  - 動態量低於 0.002 視為畫面凍結，維持 1.0×（原檔直接複製，不重新編碼）。
- 相鄰倍率差小於 0.1 的視窗合併成一段。倍率範圍為 0.5–2.0×。
- 每段獨立 `trim`＋`setpts`；低於 1.0× 的段落用 `minterpolate` 補幀；音訊用 `atempo` 同步，音畫差不得超過 32 ms。
- 接合後的影像維持來源影片的固定影格率。FFmpeg 的 `concat` 以每段影音中較長者決定下一段起點，有聲片的接點可能空出一格，由接合後的 `fps` 濾鏡補上重複幀；缺這一步時，後面的 NVIDIA 插幀會把缺口放大，serial 影片過不了 48 fps 的技術 QA。

## 時長下限

最終長度不得低於 `min(10 秒, 目標長度)`。若加速後短於下限，整條時間線的倍率乘上同一個係數，使總長剛好達標：快慢比例（節奏）保留，代價是動作段會降到 1.0× 以下。任何一段都不會低於 0.5×，所以過短的安靜來源（約 8 秒以下）可能仍低於下限。

因此：

- 來源有餘裕（例如 15 秒片）時，成片會明顯縮短，並維持快慢對比。
- 來源剛好約 10 秒時，總長無法縮短，節奏只剩快慢對比：沉悶段較快，動作段略慢。要讓 10 秒片真的整體加速，需要先降低下限或產出更長的來源，這是下限本身的決定，不在本節點內調整。

## 程式位置

- 倍率與下限調整：`agentic/src/agentic/editorial_pacing.py`
- 取樣、分段與 FFmpeg 渲染：`agentic/src/agentic/tools/ffmpeg_adapter.py`（`analyze_editorial_pacing`、`apply_editorial_pacing`）
- 套下限並呼叫兩者的技能：`agentic/src/agentic/skills/agent_primitives.py`（`apply_editorial_pacing`）
- 驗收：`agentic/tests/test_editorial_pacing.py`、`agentic/tests/test_ffmpeg_adapter.py`
