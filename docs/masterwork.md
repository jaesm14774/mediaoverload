# Masterwork：超高品質手機直式靜態圖

一個點子寫成四種不同構圖的電影級場景，以收藏級畫風在大畫布上畫出四張靜態圖，交給 Discord 審核挑選。追求氣勢、光影、層次與材質，不走可愛路線；不產生影片，也不沿用任何影片畫布。

```powershell
python run_media_interface.py --character kirby --generation-type masterwork --prompt "卡比在暴風雨中守住最後一盞燈" --no-publish --no-review
```

`--prompt` 可以省略：這時抽一則新聞當地點、節慶或物件的跳板（不報導新聞、不做事實查核）；沒抽到新聞就由寫手自己發想。

## 尺寸

角色設定 `generation.masterwork.creative_profile` 有自己的畫布與畫風，不使用整輪抽到的 `canvas` / `still_canvas`。渲染固定走 `krea2_turbo_hires`：先在設定尺寸（約 1MP，Krea2 的原生解析度）構圖，放大 2 倍再以 denoise 0.25 重繪。

| 比例 | 構圖尺寸 | 成品尺寸 | 權重 |
|---|---|---|---|
| 4:5 | 896×1120 | 1792×2240 | 3 |
| 9:16 | 720×1280 | 1440×2560 | 2 |

要改比例權重或尺寸，改 `configs/characters/<name>.yaml`。角色沒有 `generation.masterwork.creative_profile` 時，這個策略直接報錯。

## 流程

1. **寫手（`masterwork-write`）** 寫一句共同的 `concept`，再寫四個場景，依序是：英雄低角度、巨物尺度、倒影、近距氛圍。每個場景要寫出前中後景、一條由下往上帶視線的線、光源方向與顏色、三色配色，以及至少三種材質。角色可以穿上那個世界的盔甲或長袍。下列情況整次停止，沒有模板備援：場景少於 60 個英文字、沒寫出角色名、兩個場景幾乎一樣、出現品質口號（masterpiece、8k 等）、可愛用語（cute、chibi 等）、以 No／Without／Never／Avoid 開頭的句子、或角色描述裡沒有的部位。
2. **渲染（`render-masterwork`）**：每個場景畫一張。提示詞是角色身分、場景、缺少部位的說明，加上所選畫風的媒材與色盤；不再附加其他策略用的「角色要小、世界要大」條款。
3. **審核與發佈**：四張都進最終審核，勾選的才發佈；勾多張時發成同比例的輪播。文案依 `concept` 與四個場景撰寫。

## 畫風池

`configs/styles/krea2_masterwork.yaml`：浮世繪、林布蘭式明暗、水墨、濕畫水彩、油畫與厚塗、場景繪景、電影感 3D、裝飾插畫與暗黑奇幻等 20 種。增刪直接改這個檔案。

## 角色與抽選

- 一律單一主角（`SINGLE_PROTAGONIST_GENERATION_TYPES`）。
- 隨機抽選：Kirby 的 `generation.generation_type_weights.masterwork`。
- `routing.yaml`：固定 4 張（`count_policies.masterwork`），審核最多挑 4 張。

## 大圖的交付（所有靜態圖適用）

- **寬度上限 1440**：發佈前轉 JPEG 時只限制寬度，直式大圖的高度照比例保留（1792×2240 交付 1440×1800，1440×2560 原樣）。
- **Instagram 的 9:16**：Instagram 動態貼文不收比 4:5 更高的圖，所以只有 Instagram 拿到一張 4:5 版本：整張原圖置中，兩側用原圖的模糊放大版補滿，不裁切。其他平台拿原本的 9:16。
- **Discord 審核**：多張大圖超過單則訊息上限時，審核看到的是縮小的 JPEG 預覽，原檔不變，發佈用原檔。

## 還沒驗證的事

- 開發環境沒有 GPU 與 LLM，只驗證了流程與提示詞契約，還沒實際出圖。
- 成品 4MP 左右的重繪在 RTX 4060 8GB 上的時間與是否需要 tiled VAE decode，要第一次實跑才知道。
- 寫手的字詞拒絕規則可能讓某些模型多重試幾次。
