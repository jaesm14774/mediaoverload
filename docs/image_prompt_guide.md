# Image Prompt Guide

## Acceptance scenario

User Given a creator submits a text2img request in a selected visual medium When MediaOverload expands the image prompt Then the final prompt preserves the requested subject, action, and style while specifying a clear focal hierarchy, purposeful use of space, useful foreground, midground, and background depth, directional light, and observable material cues without relying on generic quality slogans.

User Given a creator requests a defined cast, action, or framing with a selected visual style When MediaOverload composes the renderer prompt Then the scene contract stays authoritative, style changes only the rendering treatment, optional style composition applies only when framing is unspecified, and the prompt describes one decisive image with concrete viewpoint, light, and medium-specific surface cues.

User Given a video strategy generates a still image or opening keyframe When MediaOverload composes both prompts Then the still follows the scene-first cast, framing, light, and material contract while temporal movement stays in the video prompt.

User Given the canvas is drawn at random for every run When any style a run can draw is read Then none of its fields names an orientation, an aspect ratio, or calls the picture a poster, and the writer contracts never list canvas shapes.

User Given an opening-frame scene whose framing the story already chose When the frame prompt reaches the text-only renderer Then the style adds its medium, surface and palette only, never its composition or its exclusion list, and every sentence the renderer receives states what the picture shows instead of what it leaves out.

User Given a creator requests a text2img image set When MediaOverload expands and renders the request Then it creates four to six self-contained prompts that keep the same requested subject, action, and style while changing the visual presentation enough to read as distinct compositions, and renders one image for each prompt.

User Given a bare news-driven text2img run with no scene of the creator's own When MediaOverload plans the candidates Then the six prompts are six different picture ideas for the one thing the news reports, each a different relation between the character and that object or place, with at least two close and large so the face carries the cuteness and at least two wide with rich small detail, each composed to fill the canvas shape it will be rendered on, and the run stops with an error if the prompt writer is unavailable.

User Given an image-to-video strategy creates multiple opening-frame candidates When MediaOverload prepares and renders those candidates Then each frame uses its own composition prompt for the same cast and story state, the single downstream motion prompt remains independent, and the existing review selects among the rendered frames.

User Given a video request includes a negative prompt When distinct opening-frame prompts are expanded and rendered Then every candidate retains that negative prompt alongside its own composition.

User Given a creator submits an image brief that offers one picture-making idea (a quiet feeling, an earnest character among unbothered others, an object whose steam or trail can become scenery, or a fitting graphic medium) When MediaOverload writes the scene prompt Then the prompt is built on that one mechanism so the picture reads in one second, shows emotion through physical light, body and objects, and keeps one plain moment when the brief offers none.

User Given a brief whose joke is an earnest character among unbothered others When MediaOverload writes the scene prompt Then only that character may fill up to half the frame and every other character stays smaller.

本指南提供可重複使用的構圖與提示原則。參考素材裡的「直接複製」、解析度口號與品牌／工作室風格不會自動變成 runtime 指示。creative 欄位遵守 English-only contract；解說使用繁體中文，英文範本可交給影像模型。

## 1. 使用範圍與驗收

這些機制是創作參考，不能替代目前模型的成品驗收。對實際生成結果檢查：主要機制是否可見、構圖是否可讀、角色與材質是否正確，以及是否有生成瑕疵。模型或工作流改變後須重新看圖，不沿用以前的品質分數。

## 2. 提示詞原則

### 2.0 角色小、世界大（收集資料夾實測結論）

對照「收集」資料夾與實際生成，差距主要來自五件事，皆已用 `krea2_turbo` 同 seed 對照驗證：

1. **風格池**：原本從 137 種風格等機率抽，其中含攝影、HDR、自拍、油畫人像；收集的成品全是手繪／水彩／粉彩／厚塗插畫與少量「照片＋手繪小角色」。預設風格池只保留這類（目前清單見 `configs/styles/krea2.yaml`；盲測落選的塔羅金框與剪紙拼貼已移出）。
2. **尺度**：舊 prompt 先寫長角色外貌，成品變成角色佔滿畫面的貼紙式特寫。單一場景路線（`IMAGE_PROMPT_CONTRACT`）仍要求世界是主角、角色約佔畫面高度 1/5–1/3。新聞驅動路線已不再釘死尺度：2026-12-09 同一批對照發現，收集裡真正「可愛暴擊」的作品多半是角色在大型物件裡的大臉近景（豆莢、冰盒、掛衣架、蛋糕），舊的「一律四分之一、只准一個物件」讓六張變成空白紙上的六個小姿勢；現在每組要求至少兩張近景大臉、至少兩張細節廣角。
3. **構圖變體**：舊變體是 eye-level、low-angle、over-the-shoulder 等相機鏡頭語言，適合照片，不適合插畫。現在改成版面概念：小角色在大世界、單一對角路徑、角色棲息在大型熟悉物件、柔邊留白小圖、窗框／門框取景、俯視桌面。
4. **負面條件無效**：`krea2_turbo` 以 `ConditioningZeroOut` 當 negative、cfg 為 1，所有 `avoid` 與 negative prompt 都不會影響畫面。限制必須用正向句寫：只出現被點名的角色、各一次；招牌、傳單、螢幕畫成抽象色塊或圖示。

5. **風格附錄只給媒材與色調**（2026-12-19）：送進文字渲染器的最終 prompt 已經帶著寫手決定的構圖，風格的 `composition` 與 `Avoid:` 清單不再附在後面（`include_visual_style_profile(image_generation=True)`、native H3 首幀 prompt）；附在最後的 `composition` 曾壓過「角色小、世界大」的版面（六張首幀全變成角色占滿畫面加一圈聚光），`Avoid:` 與句首 `No …` 清單則會把被排除的詞（crowd、concert）直接送進正向 prompt。寫手回傳句首為 No／Avoid／Exclude／Do not／Must not 的句子時（「Without looking back…」這類正常敘述不算），`_validate_image_prompt_set` 會退回重寫；角色本身的「has no mouth」這類描述不受影響。
6. **風格不寫畫布形狀**：畫布每次 run 隨機抽（橫 16:9、直 4:5、方 1:1），所以風格欄位不得出現 vertical／horizontal／poster 等字（`test_canvas_neutral_prompts.py` 掃描所有 enabled 風格）。`cinematic_painterly` 原本寫「vertical poster composition」「flame shapes」，橫幅畫布抽中它時 prompt 與畫布相反。2026-12-19 同一個 native H3 首幀（Sailor Waddle Dee 站在空舞台，三個版面 × 兩個 seed）對照：原樣送出時「斜向光弧」在六張裡有三張被畫成火焰（附錄的「swirling clouds, mist or flame shapes」加上附在最後的 composition），改成現行附錄後六張都沒有火焰。光弧本身 Krea2 畫不出來：不論附錄，它都變成煙霧、聚光束或腳下的光圈，所以 prompt 不要把「一道弧形的光」當成要讀懂的主體。該風格已改為「glowing epic painting」並移除這些字。
7. **概念**：收集作品多半是一個可愛比喻（Kirby 躺在甜甜圈裡、排在壽司盒中），不是逐字報導。新聞場景要把角色放進故事的關鍵物件，例如躺在拿鐵杯裡、縮在外套裡、當成行動電源裡的膠囊；實測真實 LLM 在加入這條規則後，三則新聞都改寫成這種比喻構圖，之前則是「站在桌上指著招牌」的字面場景。

簡單仍然是層級清楚，不是背景空白：保留紙張肌理、前中後景、光線與少量環境線索，只在去背素材或明確要求隔離主體時使用純色底。

### 2.0.1 機制：Krea2 實測（2026-11-18，AIMediaPrompt 範本 × 本機 krea2_turbo）

做法：把 AIMediaPrompt 十七個範本範例原文直接送 Krea2（一輪，單 seed），再用專案角色（Kirby、King Dedede、Waddle Dee）、4:5 畫布、兩個 seed、並附上 `IMAGE_PROMPT_QUALITY_CLAUSE`，做「現行契約寫法」對「借鑒範本結構」的同題對照（三題、各兩 seed）。對照圖是人工目視，prompt 是我手寫的，不是免費模型輸出。

Krea2 擅長：

- 有強烈圖像辨識度的插畫：浮世繪木刻、蠟筆塗鴉、白底細線 Q 版、設計稿加色票。
- 名畫構圖惡搞（角色放進〈吶喊〉的構圖）、一個轉化機制（香煙煙霧變水墨山水）。
- 柔光情緒（一束光只落在角色身上）、微距工藝質感。
- 長達七千字、分段標籤的 prompt 仍會被遵守；超短英文字樣（三個字內，如 `'NAP RESULTS'`、`THANK YOU`）三次全對。

Krea2 不擅長或沒有幫助：

- 中文字幕、日期數字表（月曆、起承轉結漫畫格）會亂碼。
- `Masterpiece, 8K, ray tracing, SSS` 之類口號沒有增益，單 seed 下反而讓質感變糊。
- 把 `NOT 3D, NOT digital smooth` 寫進正向 prompt：同 seed 下畫面沒有可見差異，不需要。

AIMediaPrompt 範本對 Krea2 的適用度（範例原文、單 seed、1024×1024；目視判斷）：

| 適合（借結構） | 普通（不特別借） | 跳過 |
|---|---|---|
| IP 和洋折衷設計稿（分段標籤＋色票）、IP×名畫、Kirby×浮世繪、荒謬職場白領（白底細線＋旁人無感＋短英文標題）、金光雲朵擁抱、情書紙飛機（軌跡幾何＋留白）、春節香煙（煙變水墨）、童玩被窩守護隊（蠟筆媒材＋有作用的小細節）、便利袋大逃脫、花開御守（微距工藝） | 迷你劫匪存錢筒、中元普渡、童話散落、端午龍舟（畫面可以但擁擠、字幕亂碼） | Kirby God-Level 寫實口號版（糊）、Q 版日曆（數字亂碼）、愚人節四格（中文格內字亂碼） |

勝出的結構（借結構，不借原文；上輪「逐字貼風格」輸給「重寫」）：

1. 一個機制撐起畫面：柔光口袋加幾個有作用的小細節（例如多出一個被「蓋好被子」的小物，證明有人在守著）；嚴肅的角色對上無感的旁人；物件吐出的蒸氣／煙／火花／軌跡變成另一個地方的風景並引導視線；或選定一種圖像媒材／名畫構圖。
2. 情緒用物理表達：光只落在誰身上、身體怎麼塌、物件怎麼被對待，不寫形容詞。
3. 小細節都有工作：交代尺度、證明等待、完成笑點。
4. 位置要寫（左下三分之一、上方三分之二），留白本身是構圖的一部分。

同題對照結果：現行寫法在「麵包店最後一晚」「Dedede 認真開會」「Kirby 雨天喝茶」都畫得通順但平；借鑒機制的寫法在三題、兩個 seed 都更讀得出情緒、笑點或驚喜。其中只有「嚴肅對無感」會打破角色佔 1/5–1/3 的尺度規則（笑點在臉上，所以 Dedede 約佔半個畫面），因此契約只對這一種機制放寬到半個畫面，且旁人必須是已點名的角色；其餘機制仍維持小角色大世界。

適用範圍：`IMAGE_PROMPT_CONTRACT` 只管單一場景 prompt：使用者自帶場景的 image、以及影片的 opening keyframe 靜態圖；它保留「角色小、世界大」的尺度原則，同時明確要求交代視點、焦點位置、前中後景、光源方向、媒材筆觸，以及小尺度下依然清晰可辨的角色臉部。新聞驅動 text2img 不經過它：goal scene 由 `NEWS_IMAGE_THING_CONTRACT` 寫出，六張最終 prompt 由 `IMAGE_MOMENT_SET_CONTRACT`（一個關鍵事實、六個不同的東西與關係）改寫且標記 `self_contained`，機制不會直接進入六張。影片 opening keyframe 現在也會收到機制與半幅例外，該邊界未實測（H3 是否能接上蒸氣變風景的首幀、半幅角色）。`IMAGE_PROMPT_QUALITY_CLAUSE` 不再無條件強制把角色縮小簡化，而是保留各張 prompt 自己的構圖尺度，要求所有角色在任何尺度下臉部與輪廓都清晰可辨。

寫手端：`IMAGE_PROMPT_CONTRACT` 的 Concept 與 Scale 已寫入以上機制與例外。

真實免費模型寫手的對照（四則新聞 × 三次，舊契約與新契約各 12 條 prompt，同 seed、同 clause 渲染，圖在 `output/prompt_lab/r4/`，盲測頁 `blind_ab.html`）：

- 試過兩版契約，使用者看完圖後選「只加機制」的版本，已採用；另一版多了「沒點名旁人就改選別機制」與「每個角色臉朝向觀眾或焦點物件」兩條限制，已拿掉。圖在 `output/prompt_lab/r4/`：`ab_old_*` 是舊契約、`ab_new_*` 是採用版、`ab_new2_*` 是被拿掉限制的那一版。
- 採用版的特徵：蒸氣變風景、柔光口袋、排隊與開會時有旁人、故事感較強；代價是有些角色偏大或背對鏡頭，未點名的路人／同事較多（採用版 6/12、舊契約 4/12），樣本小，使用者接受這個取捨。
- 被拿掉限制的那一版確實消除了背對鏡頭，但使用者不喜歡它的整體畫面；以後若要再收緊「只畫已點名角色」，要先對照這批圖。
- JSON 殘渣寫進 prompt 字串：舊契約 2/12、採用版 1/12、另一版 0/12，是既有問題，不是新契約造成，本次未另外處理。
- 評價依據是使用者目視，不是自動評分。

簡短英文字樣是可用的槓桿，但生產環境仍維持「不寫字」：影片路徑未測，中文觀眾也不會看英文字樣；要開放前需先測影片路徑。

### 2.0.2 收集的「精緻感」與「可愛暴擊」怎麼做（2026-12-09，手寫 prompt 直接打本機 Krea2 的實測）

對 253 個收集檔案逐張看，再用手寫 prompt 打 Krea2（四種畫布大小、八則新聞），八張全部接近收集水準。歸納成每張圖都有的六件事：

1. **一個點子＝角色和一個大型物件的關係**：住進去（豆莢、冰盒、禮盒）、被它抱著（手掌、衣架）、疊成一排（壽司盒、杯裡的冰淇淋）、或縮成一點站在它畫成的世界裡。不是「角色在做新聞裡的事」。
2. **媒材寫到可見的表面**：蠟筆在奶油紙上、水彩加彩色鉛筆、不透明水彩的筆觸、厚塗星空、粗黑線加半色調網點；每張只用一種，並寫出三個色名。
3. **角色描述一次，但要具體**：Krea2 不認識 Spinni 這類冷門角色（畫成一般老鼠）；外觀要明寫（圓形粉紅、黑色橢圓眼加高光、腮紅、紅色小腳）。真實流程的外觀來自資料庫的 `role_description`。
4. **尺寸隨點子變**：可愛暴擊是角色臉佔半個畫面以上的近景；世界感是細節很多的廣角。兩種都要有，不是一律縮小。
5. **細節屬於那個東西**：豆莢的細毛與水珠、冰盒的霜與標籤色塊、衣架的針腳；分前景、中景、背景，單一光源有可見效果。
6. **畫布要被填滿**：空白紙加一個小角色（舊流程 16:9 的樣子）就是「不精緻」；寫手必須知道畫布形狀。

實測：正式畫布 512×640 與 1024×1280 的質感差異不大（細毛、筆觸都在），所以精緻感的差距主因是 prompt，不是解析度。例外是遠景小角色：角色只佔畫面一小塊時，512×640 的臉和道具會糊掉（2026-12-11），原生故事片的靜態圖因此改為先構圖再放大重繪（見 [comfyui_h3.md](comfyui_h3.md)）。

靜圖畫布：`image`、`text2img2img`、`series_carousel`（規劃時的 media type 是 `carousel`；2026-12-18 前名稱對不上，輪播實際用的是影片畫布 512×640）、`sticker_pack` 用角色 `generation.creative_profile.still_canvas`（kirby 約 1MP，三種比例，與 `canvas` 各自獨立抽）；沒設定 `still_canvas` 的角色沿用 `canvas`。影片與連載一律用較小的 `canvas`，VRAM 用量不變。`masterwork` 與 `grand_scene` 例外，各用自己的大尺寸畫布；`masterwork` 另有自己的畫風池，`grand_scene` 用共用的 `krea2`（見 [masterwork.md](masterwork.md)、[grand-scene.md](grand-scene.md)）。這只適用角色工作流程；直接執行 `python -m agentic.app.main` 時靜圖仍用 `canvas`。

已知限制（2026-12-09 十則新聞對照）：抽象新聞（股價、費率）靠日常物件才讀得懂；「搜救犬退役」這類有兩個關鍵事實的新聞，寫手可能只抓「全數過關」而丟掉狗；16:9 畫布容易讓近景被裁得擁擠。

#### 雙角色

使用者盲測（同 8 則新聞、同配對，各 48 張）：舊寫法接受 14 張，新寫法 22 張。新寫法要求兩個角色共用同一件東西、身體相觸或相疊、頭距不超過一個頭寬、一個行動一個用不同表情回應；舊的「依本性行動、回應改變下一步」是劇情因果，單張圖畫不出來。

配對池的真實動物多數只有分類說明、沒有長相（`anime.anime_roles` 的 Creature 組），畫圖模型會把牠畫成主角的複製品，所以寫手要自己把體型、顏色和一個認得出的特徵寫進畫面。

#### 角色放在最前面

新聞組圖的寫手會花兩百多字描述那件東西和世界；角色外觀接在最後面時，Krea2 常漏畫角色或把第二個角色畫成主角的複製品。同 prompt、同 seed 只把外觀移到最前面，雙角色 24 張裡兩個都畫對的由約 10 張增到 22 張（作者目測，非使用者投票）。所以組圖一律用 `include_role_description` 把角色放在 prompt 開頭。

#### 角色身體（本機 Krea2 同 prompt 換描述實測）

- 畫錯身體的主因在資料庫的外觀描述，不在動作句子。Magolor 的「blue suit」會長出腿腳（6 張 4 張）；改寫成下襬收成圓底、浮在影子上方的長袍後 0/6，描述裡保留「no feet」字樣也是 0/6。影片策略靠「no feet／no mouth」字樣決定禁用詞，改描述時必須保留。
- Waddle Dee 的小嘴沒有可靠解法：改情緒詞、改正面描述、改短描述都仍會出現；把描述改得太短（cream face）還會在童書畫風變成長鳥嘴的小雞。
- Waddle Dee 的偏色來自 tan／honey 字樣；只換成 orange、orange-yellow 腳、tall dark oval eyes 而保留句型，形狀不變、多數回到橘色。

### 2.0.3 2026-12-20 新收藏歸納的風格、打光與構圖技巧（尚未經 Krea2 實測）

2026-12-20 全面重整本機共用風格收藏（303 件素材）時，歸納出五組既有風格池尚未涵蓋的表面／打光技法，已同步新增至 `configs/styles/catalog.json`（order 303–307）並加入 `configs/styles/krea2.yaml`（皆遵守畫布中性與正向詞規範；**尚未以本機 `krea2_turbo` 實測出圖驗收**，正式評價須待看圖後確認）：

1. **低多邊形霧面折面（`faceted_low_poly`）**：角色與雲海／峽谷／草地統一用霧面三角折面拼成，靠硬折邊的暖光／冷影色溫差與少量幾何稜鏡星芒建立立體感，避開平滑塑膠 3D 味。
2. **無描邊塊面水粉＋斑駁樹影（`lineless_gouache_sunlight`）**：全圖去黑線，以多角形平筆水粉色塊表現花葉與器物，並用銳利的葉影與日光切塊（crisp dappled leaf shadows）製造清爽空間層次。
3. **暖頂光 × 水面冷反光（`sunlit_water_gouache`）**：扁筆厚塗水紋搭配頂部暖陽光、主體底面與下緣吃進強烈青藍水面反光（turquoise-cyan underside bounce light），水珠上點綴少量星芒高光並以前景濕腳印定錨。
4. **網點帆布紋高光平塗（`stippled_pastel_gouache`）**：無描邊低飽和粉彩平塗，在受光弧面疊加細碎帆布／海綿網點顆粒高光與奶油光澤，適合甜點與圓潤擬物近景。
5. **細鋼筆平行排線＋礦物淡彩（`ink_hatch_mineral_wash`）**：均勻細黑墨輪廓與岩石暗部密集平行排線，覆蓋青瓷、霧藍、赭黃礦物淡彩於泛黃古紙紋上，兼具手繪線條精度與山水留白空氣感。

同批素材亦補入六種可泛用的繪畫／構圖機制（寫手與後續實驗可借鏡，同樣未經本機 Krea2 實測）：

- **媒材反差混搭**：主角維持俐落封閉黑線與清楚表情，地形與雲朵改用粗蠟筆或粉彩掃塗，兼顧角色辨識度與手工繪本觸感。
- **霧面玻璃雙層景深**：前景暖光水氣中呈現主角互動，背景霧面玻璃後露出一個淡色張望剪影，自然建立三層景深與隱藏笑點。
- **前景窘境＋背後半透明放空大頭疊影**：前景下方小隻全身陷入實體尷尬（被夾住、卡住），正後方浮現半透明淡化的巨大正面放空臉，一秒讀懂「身體受困＋靈魂出竅」。
- **疊羅漢高塔與頂部垂吊懸空**：四五個角色垂直疊高（最底壓扁、最頂得意配斜飛星軌），或單一垂直繫帶（絲帶、黑墨、藤蔓）從畫面上緣垂入大片乾淨純色底，吊著角色懸在偏下中央。
- **無格線三連拍與斜切雙區秘密**：素底不畫漫畫框線、由上到下三拍逐格放大失控；或用一條銳利斜線把門外暖光與暗處微光偷玩切成冷暖雙區。
- **純色連續單線＋畫外真實手筆**：飽和純色底上由一條不斷的白線同時構成地平線與極簡角色，畫面上緣伸入真實握筆人手即興改寫障礙（偏向原創無固定配色角色，故未放入 Kirby 風格池）。

### 2.0.4 2026-12-26 依收藏重排畫風後補上的十二種（尚未經 Krea2 實測）

2026-12-26 把本機風格收藏（316 張圖）改成只按畫風分類，逐類對照 `catalog.json`；找不到對應表面特徵的才新增（order 325–336），並加入 `krea2.yaml`。描述只寫媒材、表面、光與色，不綁角色；**尚未以本機 `krea2_turbo` 出圖驗收**，不合用就從 `enabled` 移除。

| id | 辨識特徵 |
|---|---|
| `lineless_grain_flat` | 色塊直接相接，整張均勻紙顆粒 |
| `dry_ink_spot_colour` | 粗細不一的乾筆墨線，兩三個平塗色，素紙底 |
| `thin_line_pastel_flat` | 同色相細線加淡色平塗，大片留白 |
| `faded_screentone_print` | 低對比褪色油墨、彩色細線、網點陰影 |
| `limited_palette_ink_comic` | 四個平塗墨色，最深的墨同時當線條與陰影 |
| `prismatic_foil_gloss` | 鏡面金屬與稜光箔片反射 |
| `soft_cel_film_still` | 手繪賽璐璐被底片拍下的顆粒與褪色 |
| `morning_window_soft_paint` | 低角度晨光、霧面圓潤造型、葉形影子 |
| `azurite_silk_scroll` | 深色絹布上的石青礦物彩與金屑 |
| `raden_nacre_lacquer` | 黑漆底的貝殼切片鑲嵌與金線（`gilded_black_mirror` 是金光繪畫，沒有鑲嵌） |
| `luminous_leaded_glass` | 背光穿透不規則玻璃片（`stained-glass-flat-art` 偏平面分割圖案，沒有玻璃厚度與波紋） |
| `solid_ground_graphic_shadow` | 單一飽和底色上的近黑造型與亮邊 |

### 2.1 一個 visual thesis

先問：「觀眾在一秒內應該讀到哪一個關係？」例如：

- 小角色被巨大容器保護；
- 普通咖啡杯的功能失控；
- 紙飛機的軌跡畫出一個心；
- 葉片的天然葉脈支撐整個微型村落。

提示詞要把主體、主機制、情緒／結果綁在同一個畫面關係中。不要用
「可愛、夢幻、震撼、精緻」代替畫面語意。

### 2.2 把抽象情緒翻成可見物理

不要只寫 lonely、cozy、funny。改寫成：

- lonely → tiny subject inside a large cool architectural field, one localized
  warm light on the face;
- cozy → body nested inside a soft oversized container, one prop being tucked
  in, stable warm light pocket;
- funny → ordinary object performing its own function incorrectly, with a
  serious framing and one visible consequence;
- affectionate → a large simple trajectory or gesture that remains readable
  against negative space.

### 2.3 具體化瞬間，而不是物件清單

靜態 image 也需要一個 decisive visual state。使用「剛發生／正在承受／
已經造成結果」的瞬間，讓物件之間有接觸、拉力、壓縮、流動、遮蔽或
附著關係。這個方法同時適用於 I2V opening keyframe；時間軸留給 video
prompt，不要把多個後續鏡頭塞進首幀。

### 2.4 先寫幾何，再寫風格

下列關係若是笑點，就必須明寫：

- relative scale：the environment fills 95% of the frame; the hero occupies 5%;
- containment：the miniature village is cut inside one intact leaf;
- attachment：the city rests physically on the character's paws;
- layer order：six separated matte paper planes recede behind one silhouette;
- layout orientation：upper 50% photo, lower 50% drawing, not only split poster;
- cause-and-effect direction：the character pulls the claw upward; the cable bows
  and the machine loses control.

「大型、微型、剖面、雙欄」等名詞本身不夠；要寫出誰包住誰、誰支撐誰、
哪一邊在上、力往哪裡走。

### 2.5 一個 medium contract

先選一個主要媒材，再用可觀察的表面線索證明它：

- crayon：paper tooth、wax streaks、irregular charcoal outline；
- brocade charm：woven threads、embroidered piping、translucent washi；
- clay diorama：matte painted clay、layered soil、ambient occlusion；
- macro leaf art：leaf cells、natural veins、backlit translucency、edge droplets；
- documentary object comedy：glazed ceramic、wet liquid reflections、fluorescent office light。

不要同時堆 watercolor + glossy 3D + photorealistic oil + paper cut。若要
做混合媒材，必須寫清楚 transition boundary，以及每個區域保留哪一套
材料規則。

### 2.6 用留白和 focal path 控制可讀性

主笑點越簡單，越需要留白、視線路徑與尺寸層級。用物理線索帶視線：
心形軌跡、咖啡液對角線、葉脈、拱門透視、方塊剖面邊緣、布料的拉力。
細節只在主路徑讀完之後補上；不要讓每一個角落都變成同等強度的
spectacle。

### 2.7 次要細節要有工作

每個 secondary detail 至少要做到一件事：交代尺度、支持材料、放大情緒、
或完成笑點結果。例如便利袋底部的 spilled milk tea 與 rolling boba
不是裝飾，而是「擠壓逃脫已造成後果」的證據。無法支持主讀的細節刪除。

### 2.8 Negative constraints 要針對失敗模式

泛用的 high quality 不如具體的：

- no duplicate protagonist；
- no extra characters unless multiplicity is the declared mechanism；
- no readable pseudo-text；
- no disconnected floating cutouts；
- no material outside the declared medium；
- no layout inversion；
- no static setup when the prompt's joke is a reversal。

Avoid list 應短而有因果，避免塞滿互相矛盾的風格形容詞。

## 3. 可直接套用的 English prompt formula

~~~text
Use case: <illustration-story|stylized-concept|photorealistic-natural|ads-marketing>
Asset type: <final still|opening keyframe|poster|diorama|character design sheet>
Primary request: <one visual thesis in one sentence>
Scene/backdrop: <where the scene is and what establishes scale>
Subject: <identity, silhouette, expression, and role>
Action or visual state: <one decisive visible moment and its physical consequence>
Environment: <one dominant force, prop, architecture, or contained world>
Composition/framing: <orientation, relative scale, focal path, and negative space>
Lighting/mood: <localized light versus broad light; emotion shown physically>
Color palette: <controlled palette with one accent hierarchy>
Materials/textures: <one medium plus observable surface cues>
Constraints: <count, attachment, containment, layer order, exact layout, text policy>
Avoid: <short list of likely visual failures>
~~~

對靜態圖，Action or visual state 可以是靜止姿態，但仍要交代它和主機制
的關係。對 image-to-video，這一欄只描述首幀的動作 onset；後續
anticipation、contact、reaction、settle 應寫入 video prompt。

## 4. 已通過案例的可泛化配方

下列配方可泛化，不複製某一張圖的角色、標誌或品牌。

### A. Craft object + miniature center

~~~text
Make one ordinary craft object extraordinary through its silhouette first:
a three-dimensional flower-bud charm, not a flat pouch. Place one tiny subject
inside the center so scale is undeniable. Use backlighting through a translucent
inner layer to reveal construction. Anchor the fantasy with real craft hardware
such as a braided cord and bell. Name woven thread, embroidery, paper fiber, and
dew only after the object structure is clear.
~~~

保留的是：輪廓新穎、內外層關係、中心尺度錨點、可觸摸材料；不是固定
牡丹、特定角色或祈文。

### B. Minimal gesture + oversized negative-space shape

~~~text
Keep the thrower tiny in the lower edge of a vertical picture-book frame. Make
the trajectory itself the main subject: a paper plane leaves a dotted heart
path that is already visibly halfway through its loop. Use a quiet sunset wash,
few clouds, generous negative space, and one clear direction from the thrower to
the plane. The path must be a graphic shape, not a field of random floating
icons.
~~~

保留的是：大圖形軌跡、微小行為者、留白與單一方向；若文字不是重點，
不要依賴紙飛機上的字來完成情緒。

### C. Serious framing + one ordinary function failure

~~~text
Photograph one ordinary office object as if it were a serious corporate
documentary. Give it one readable expressive face, then make its native function
fail physically in one direction: liquid overflows, spreads, and reaches nearby
surfaces. Keep the office lighting and depth of field believable so the cartoon
expression is the only absurd layer. The failure must be visible in the object
and its immediate consequence, not added as unrelated explosions.
~~~

保留的是：正經攝影語法與單一功能失控的衝突；不要把辦公室變成第二個
主角，也不要用很多同時爆炸的小笑點。

### D. Declared multiplicity + pressure evidence

~~~text
Declare multiplicity as the joke, then cap the count. One translucent container
is stretched nearly to its limit; the main face is compressed at the opening,
while a small number of copies perform different micro-actions. Show pressure
through stretched plastic, a side tear, bent handles, facial compression, and
ground-level spill debris. Keep the main face dominant and make every copy's
pose distinct enough to read.
~~~

保留的是：容器壓力、有限複數、主次層級、地面後果；不能把「很多角色」
當成預設配置，必須由 request 明確啟用。

### E. Coherent cutaway + value-separated zones

~~~text
Use one clean floating cube as the only world boundary. State the surface level,
the geological cutaway, and each underground chamber. Separate each zone by
material and light temperature while keeping all props physically supported by
the cube. Use isometric framing so the viewer can discover the top world and the
hidden world in one glance. Every detail must belong to a specific layer.
~~~

保留的是：一個容器邊界、地質連接、區域色溫／材質區隔、可探索但不散亂；
不是固定海島、寶箱或水晶。

### F. Host material as the credibility anchor

~~~text
Preserve the complete outer silhouette of one natural host object. Carve a
miniature narrative into it, and route every fine element back into a visible
structural vein or support. Use transmitted light, surface cells, and edge
droplets to prove thin organic material at macro scale. Reject any isolated
floating fragment or a second host object.
~~~

保留的是：宿主輪廓、結構支撐、背光證據與微距尺度；不要把葉雕寫成
一般 3D 小模型貼在葉片上。

### G. Design sheet with restrained callouts

~~~text
Center one hero silhouette in a restrained design-sheet layout. Use a small
number of peripheral callout boxes to prove fabric, ornament, palette, and
construction logic. Connect callouts with thin, consistent guide lines. Let one
proportion mismatch create the charm, while keeping the main figure readable.
Treat the callouts as visual swatches and close-ups unless exact text is
explicitly required.
~~~

保留的是：主輪廓、少量 callout、導線系統與比例反差；不要讓 callout
變成一張文字密集的資訊圖。

## 5. 防錯規則

這些規則不是負面評分清單，而是下一輪 prompt 的早期檢查：

- 反向劫持若是笑點，首幀必須同時顯示 opposing vectors、
  cable slack/strain、機器失控方向；「被夾起來」不是「帶走夾爪」。
- split poster 必須明寫 upper/lower 或 left/right、各自比例、
  共用姿態與 crop；layout orientation 錯了就是機制失敗。
- 若宣稱 strict paper-cut，角色、燈具、景物都必須在同一種
  matte paper vocabulary；金屬、玻璃、立體塑膠會破壞材料 contract。
- 文化職能若重要，要放進可辨識道具與動作；宏偉背景不能代替
  guardian role。
- 若需要 warm/cool tension，暖光要真的落在主體，不只是背景
  有一個粉紅色角色。
- 測量笑點依賴儀器規格時，要讓量測系統本身可辨識；若不需要
  文字，就改用明確 gauge、needle、droplet count 等無字視覺證據。
- 95/5 scale joke 要真的接近 95/5；宏偉背景不能只寫在描述，
  必須指定主體佔比、位置與可讀對比。
- sketch-to-reality 的「忠實」包含錯誤比例與笨拙受力，不能
  把塗鴉美化成普通可愛模型。

## 6. Runtime integration

`krea2_turbo` 工作流只接收文字提示，沒有 conditioning image 輸入；因此 runtime 把範本中的畫面主張、角色關係、視角、光線與媒材線索轉成提示規則。場景與選角先建立，風格只處理渲染；風格內的構圖提示僅在請求沒有指定構圖時採用，且只給寫手參考：送進渲染器的最終 prompt 只附風格的媒材與色調，不附構圖與 `Avoid:`。

- `agentic/src/agentic/runtime/prompting.py`
  - 定義 `IMAGE_PROMPT_CONTRACT` 與 `IMAGE_PROMPT_QUALITY_CLAUSE`。
  - `build_goal_brief()` 在 `image` 的 template fallback 加入畫面品質要求，並將參考風格附在場景描述之後。
- `agentic/src/agentic/runtime/prompt_tasks/scenes.py`
  - `expand_goal()` 與 `compose_prompt()` 的 image 請求都使用相同 contract；影片請求只把此 contract 套用到 opening keyframe，時間動作仍留在 video prompt。必要角色會被提示在同一畫面形成可見互動，風格不能新增角色或道具。
  - LLM 產生的 image prompt 與 `expand_goal()` 的 template fallback 都會附上精簡品質要求。
- 一般 text2img 會先展開 4–6 份完整 prompt，每份保留相同題材、角色和動作，改變構圖、視角、景深或焦點路徑，再由 `media.image.render_batch` 每份渲染一張。每個變體會檢查必須出現的主體名稱；LLM 不可用時使用六種明確構圖方向的模板。
- 新聞驅動、沒有使用者自訂場景的 text2img 改走「六個不同的點子」（`IMAGE_MOMENT_SET_CONTRACT`）：第一個 LLM 呼叫只寫出文章的關鍵事實（關鍵字、數字或物件）和它變成的一個可觸摸的東西（`NEWS_IMAGE_THING_CONTRACT`，不寫構圖與尺度）；第二個呼叫為同一個關鍵事實寫六張圖，每張把它變成不同的東西（被它抱著、裝在裡面、穿戴、騎乘、疊成一排、或在它畫成的世界裡縮成一點），不得重複東西或關係，至少兩張角色大於畫面高度一半（臉與腮紅負責可愛）、至少兩張是細節豐富的廣角，每張依實際畫布形狀（呼叫端把 `Canvas: WxH (aspect)` 傳給寫手）填滿整個畫面；抽象事實（價格、指數、規則）改用人們最常聯想到的日常物件。每張 prompt 依序寫：媒材與三個色名、東西與關係與尺寸、姿勢與表情、前中後景各自屬於那個東西的細節、單一光源。這條路線沒有模板 fallback，LLM 不可用時直接報錯。
- Text2Image2Video、啟用首幀審核的 Text2Video，以及 Native H3 Story／FL2VA（首幀）與 L2VA（末幀）在產生多張候選時，會用同一個 `agent.image.prompt_variants` 為候選各寫一份構圖 prompt，再交給 `media.image.render_batch`。變體維持相同角色、場景與凍結起始狀態；既有影片 prompt 繼續單獨描述後續動作。審核重試會沿用這個首幀流程並套用審核意見。
- FL2VA 首幀與 L2VA 末幀的變體用 `HELD_PICTURE_VARIANT_GUIDANCE`：物件大小、狀態與角色位置照寫手的描述，只換視角與遠近景，不套「角色很小、世界很大」的構圖。Ref2VA 的角色圖與物件圖是參考素材，提示固定、不經過變體寫手。
- 貼圖寫手（`sticker_expressions`，`sticker_pack` 與 `animated_sticker` 共用）在新聞驅動時讀的是報導的事件（第一階段 `source_anchors` 的 visual_mapping 加標題），不讀第一階段那段為單張插畫寫、夾帶畫風與留白規則的場景 prompt；沒有新聞時才用 prompt 本身。寫手先選出一個「主題物件」（新聞的核心東西，1–6 個英文字）：縮成拇指大小時光看輪廓就認得的單一物件；場所、場景，或要靠文字標示才看得懂的東西都不算，新聞講的是場所時，改取場所裡最會被拿起或指著的那樣東西（2026-12 以「narrow training lane」與化石標本為主題的兩包被要求重做，通過的是「Santa suit」「rain puddle」）。每張貼圖都是角色和這個物件之間不同的一個有趣或可愛的片刻，情緒從那個片刻來；物件與身體的位置、大小、互動方式每張都要不同，物件可以畫得比角色大。每張的 `body` 必須用同樣的字點名主題物件，沒點名就退回重寫。整表 prompt 開頭點名這個物件，各格描述排在角色身份描述之前（避免身份裡的眼睛描述把每格拉回同一張臉），白色描邊包住角色和它玩的物件，只清掉背景場景。
- `sticker_pack` 的張數是 4、6、8、9、12 時只生成一張整表圖，讓同一包貼圖維持同一個角色與畫風；畫布依格數調整（例如 8 張是 2×4 的橫圖），每格是正方形，總像素約維持原本的預算；目前沒有切格，成品就是整張表。其他張數逐張生成。`animated_sticker` 要拿單張圖做動畫，一律逐張生成。
- `agentic/src/agentic/skills/comfy_image.py`、與 `agentic/src/agentic/skills/agent_primitives.py`
  - 所有 runtime 的文字生圖入口（含影片首幀、原生 H3 keyframe 與 story-card 小插畫）會把精簡品質要求附在實際靜態圖 prompt；品質要求不強迫三層景深或單一光源，`sticker_pack`、`animated_sticker` 保留各自的素材規格，影片 motion prompt 維持獨立。
- `agentic/src/agentic/runtime/illustration_style.py`
  - 一般圖片不再無條件追加通用 storybook 風格段落；只有貼圖隔離主體保留其去背輪廓與背景規格。媒材與情緒由當次 brief 和選定風格決定。

提示規則讓畫面要求更具體，但成品仍需實際生成並人工檢視；不以提示詞本身宣稱視覺品質已達標。

## 7. 每次生成前後的最小檢查

### Before generation

1. 一句話寫出 visual thesis。
2. 指定主體數量與是否允許複數。
3. 指定主機制的物理關係：壓縮、附著、穿透、流動、支撐、軌跡或色溫。
4. 指定畫面方向、相對尺寸、focal path 與留白。
5. 選一個媒材，列出 3–5 個可觀察表面線索。
6. 對文字、圖表、多欄、層數與 exact copy 寫出明確 contract。

### After generation

1. 不看 prompt，先用縮圖判斷主體與主機制是否一秒可讀。
2. 再放大檢查材料是否一致、幾何是否閉合、是否有 duplicate／pseudo-text。
3. 逐項對照 constraints；缺少核心機制就淘汰，不用「很漂亮」補分。
4. 每張圖都問兩件事：用的是哪個機制，合不合這則 brief；有沒有意外之喜（比 brief 多給了一個畫面）。只是普通、讀不出機制的就跳過，不留；有驚喜的，記下它的結構（不是原文）當下次借鑒。這是人工審查步驟，不做成執行期 LLM 評分關卡。
5. 需要 retry 時只改最弱的一個 dimension，保留已成功的 style signature。
6. 若進入 90+ gate，保留 prompt、PNG、各 reviewer 分數與採用理由；
   未通過者不得寫入 guide。
