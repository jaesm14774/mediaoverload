# 文件索引

每份文件只回答一種問題。新增或調整文件前先判斷歸屬，不要把「現在是什麼」和「接下來要做什麼」混寫在同一篇。

| 欄位 | 回答 | 內容 |
|---|---|---|
| architecture | 現在是什麼 | 目前真實生效的實作、邊界與契約；只寫已落地的事實 |
| guide | 怎麼做 | 操作與調校流程 |
| reference | 查什麼 | 穩定的清單與驗收契約 |
| plans | 接下來做什麼 | 研究、方案與尚未落地的計畫；落地後把事實移進 architecture |

## architecture

- [model-layout.md](model-layout.md)：ComfyUI 模型的唯一資料夾、家族分類與引用方式
- [comfyui_h3.md](comfyui_h3.md)：H3 工作流與輸入契約、換模型重啟規則與 ComfyUI add-on
- [minimax_h3_prompting.md](minimax_h3_prompting.md)：H3 提示契約
- [news-selection.md](news-selection.md)：新聞怎麼抽、熱門事件分群與節慶主題
- [serial-video.md](serial-video.md)：連載短片的狀態、審核與 MySQL
- [native-h3-story.md](native-h3-story.md)：原生故事片策略（能力造成轉折、結尾留下改變）與舊版為何沒有記憶點
- [native-h3-mode-stories.md](native-h3-mode-stories.md)：首尾幀（前後對照）、尾幀（最後才揭曉）、參考圖（新聞小電影）三個原生故事策略
- [news-fusion-story.md](news-fusion-story.md)：新聞融合故事策略
- [real-world-intruder.md](real-world-intruder.md)：誤闖真實世界策略
- [native-h3-notebook.md](native-h3-notebook.md)：`--notebook` 把原生故事片做成手帳影片與角色破框
- [html-frame-overlay.md](html-frame-overlay.md)：HTML frame 渲染器與疊圖 adapter（code as frame）
- [editorial-pacing.md](editorial-pacing.md)：依動態量自動調整各段播放倍率
- [game_sprite.md](game_sprite.md)：Game Sprite（用新聞現創技能的影片策略）
- [masterwork.md](masterwork.md)：超高品質手機直式靜態圖策略，以及大圖的發佈與審核交付
- [grand-scene.md](grand-scene.md)：角色身在真實大場景裡的靜態圖策略
- [media-prompt.md](media-prompt.md)：從 AIMediaPrompt 模板庫抽點子、換成我們的角色的圖片與影片策略
- [run-log.md](run-log.md)：Run Log 營運帳本
- [llm-providers.md](llm-providers.md)：文字 LLM 供應商、備援鏈與 token 帳
- [social-tokens.md](social-tokens.md)：Instagram 與 Threads token 的自動續期
- [flow-image-fallback.md](flow-image-fallback.md)：Flow 生圖失敗時退回本機 Krea2
- [browser-cdp-architecture.md](browser-cdp-architecture.md)：Chrome CDP 發布路徑、平台確認與安全邊界
- [post-approval-media.md](post-approval-media.md)：Discord 通過後換成高解析度影片再發佈的契約
- [publish-hub.md](publish-hub.md)：發文中心，助理在雲端排貼文，電腦經 Discord 核准後發到指定平台與 FB 社團

## guide

- [adding-a-strategy.md](adding-a-strategy.md)：新增一個生成策略要動哪些檔案、特性寫在哪裡、怎麼驗證
- [publish-hub-guide.md](publish-hub-guide.md)：部署發文中心、接上助理、讓電腦自動領貼文
- [krea2_comfyui_best_practice.md](krea2_comfyui_best_practice.md)：Krea2 工作流操作
- [image_prompt_guide.md](image_prompt_guide.md)：圖片提示指南
- [story_card_editorial_guide.md](story_card_editorial_guide.md)：Story Card 編輯指南
- [reference_video_remix.md](reference_video_remix.md)：影片參考分析
- [comfyui_nvidia_vfx_postprocess.md](comfyui_nvidia_vfx_postprocess.md)：NVIDIA VFX 後處理設定
- [browser-cdp-publishing-guide.md](browser-cdp-publishing-guide.md)：啟動 Chrome、登入帳號及發布到 X 與 Facebook 個人檔案
- [social-tokens-reauthorize.md](social-tokens-reauthorize.md)：Instagram 與 Threads token 失效後重新授權

## reference

- [model_sources.md](model_sources.md)：模型來源與 ComfyUI 資產清單
- [comfyui_h3_acceptance.md](comfyui_h3_acceptance.md)：H3 驗收契約
- [nvidia_vfx_postprocess_acceptance.md](nvidia_vfx_postprocess_acceptance.md)：NVIDIA VFX 驗收契約

## plans

- [comfyui-model-swap-scheduling.md](comfyui-model-swap-scheduling.md)：換模型排程研究與方案
- [pixelle-video-study.md](pixelle-video-study.md)：Pixelle-Video 研究，素材導向流程與非 H3 輸出的音訊後製
- [cinecode-study.md](cinecode-study.md)：cinecode 研究，Code as Frame 的整合方案與本機 spike 實測
- [manju-laoli-study.md](manju-laoli-study.md)：漫剧老李研究，serial_video 的劇情缺口與非二次元角色的寫死點
- [h3-ref2va-speed.md](h3-ref2va-speed.md)：Ref2VA 加速方案，尚未下載與測試

`oauth/` 是 OAuth 申請用的靜態頁面（隱私權與條款），不屬於上述文件。
