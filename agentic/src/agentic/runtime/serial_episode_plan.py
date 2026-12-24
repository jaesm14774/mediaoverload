"""Readable episode, scene and shot planning for serial video."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from agentic.runtime.serial_ledger import (
    MAX_OPEN_THREADS,
    SERIES_MAX_EPISODES,
    count_open_threads,
    is_final_episode,
)


SERIAL_EPISODE_PLAN_SYSTEM_PROMPT = """你是短片連續劇編劇。已核准的系列故事與角色卡是依據；本集方向只補充重點，不可更換主角或推翻設定。

用繁體中文寫出本集的故事與畫面安排，不輸出 JSON、資料表或程式碼。一集只講一件事：主角想要一樣東西，做法引出觀眾沒料到的結果，最後留下看得見的改變。"""


# What counts as motion on screen, and how motion and stillness share an episode. The story writer and the
# episode planner are held to the same words.
BIG_MOVEMENT_RULE = (
    "看得見主角整個身體自己發力的動作：身體離開原地，或把別的東西推動、舉起、甩開、變形。"
    "站在原地操作開關、把手或儀器，被外力帶著走，平平地滑行或飄移，都不算"
)
PACING_RULE = (
    "動靜安排：哪裡動、哪裡停，由本集發生的事決定，不套固定順序。整集至少有一個大動作和一段停住的演戲；"
    f"大動作是{BIG_MOVEMENT_RULE}。每個大動作都要和本集前面做過的不同。"
    "停住的演戲接在造成它的動作之後，約兩秒，腳步站穩，由眼神和表情演出主角對結果的反應；影片開頭不停。"
)
OPENING_RULE = (
    "開場規則：影片第一秒，主角已經在對本集想要的東西動手，那樣東西就在他身邊、一眼看得見。"
)
TURN_LABELS = ("想要", "觀眾以為", "轉折", "留下的改變")
TURN_RULE = (
    "每一集都有四步。「想要」：主角這一集要對眼前哪樣東西做成什麼事。「觀眾以為」：看到開頭的人會猜的結果。"
    "「轉折」：約在本集三分之二處，由主角的能力造成；故事沒有寫能力時，由主角特有的做法造成。"
    "結果和觀眾以為的不同，但看畫面就懂為什麼會這樣，而且不是把同一個動作再做一次或做得更用力。"
    "「留下的改變」：最後一格裡看得見、下一集也還在的不同。"
    "把主角換成別的角色，轉折還成立，就重想。"
)
ATTEMPT_RULE = (
    "看得懂規則：主角用自己的身體或能力直接對想要的東西動手，不隔著機關、控制器或畫面外的事。"
    "他想要的東西從頭到尾留在畫面裡，和他的相對位置前後一致，每個節拍結束時看得出成了還是沒成。"
    "關掉聲音、沒看過說明的人，兩秒內說得出主角在做什麼。"
)
EMOTION_COHERENCE_RULE = (
    "表情規則：主角的表情對應當下畫面裡正在發生的事。麻煩還在發生時，他是驚訝、著急或專注；麻煩看得見地結束了，才會鬆一口氣或開心。"
)
COLD_OPEN_RULE = (
    "冷開場規則：每一集都會單獨發布，看的人可能沒看過前面的集數。第一個節拍除了從上一集最後的畫面接續，"
    "還要讓只看這一個節拍的人單靠畫面就看得出三件事：主角現在想做什麼、眼前擋著什麼、為什麼不能晚一點做。"
    "不靠字幕、旁白或前情，第一秒就看得出有事正在發生。"
)
# The story marks one episode's route step as its setback; the episode after it answers with a new approach.
_SETBACK_MARK = re.compile(r"[（(]\s*受挫集\s*[）)]")
SETBACK_RULE = (
    "受挫規則：本集是受挫集。本集中段必須讓主角照自己的弱點行事，因此付出走向寫明的看得見的代價，"
    "結尾狀態卡要寫出他失去了什麼。"
)
NEW_APPROACH_RULE = "換做法規則：上一集是受挫集。本集第一個節拍就要讓主角用和之前不同的做法。"
LEDGER_HEADER = "線索帳本的格式（程式會逐行檢查，只能寫以下條列，不可寫其他文字）："
LEDGER_ADD_MAIN = "- 新增 主線｜（只有第一集需要）觀眾想知道答案的長期問題，系列結束前不會被回答"
LEDGER_ADD = "- 新增｜本集埋下的新線索，一行一條，最多一兩條"
LEDGER_ADVANCE = "- 推進 T編號｜這條開放中的線索在本集往前走了什麼（要引用上面列出的編號，例如 T1）"
LEDGER_PAY = "- 回收 T編號｜本集揭曉的線索（一集最多一條，主線不可回收）"
LEDGER_PAY_ALL = "- 回收 T編號｜每一條開放中的線索各寫一行，包含主線；最終集必須全部回收，不能再新增線索"
LEDGER_PRESENT = "- 出場｜第一個節拍就在畫面上的常駐角色名字（不含主角），用「、」分隔；沒有常駐角色出場就不要寫這一行"
LEDGER_NEXT_GOAL = "- 下集目標｜這一集結尾留給下一集的未完成目標（必須剛好一行）"


def ledger_format(episode_number: int, *, has_roster: bool, open_threads: int) -> str:
    """Ledger section format; ids are assigned by the program, so only earlier episodes' threads can be cited."""
    if episode_number == 1:
        lines = [
            LEDGER_HEADER,
            LEDGER_ADD_MAIN,
            LEDGER_ADD,
            LEDGER_PRESENT,
            LEDGER_NEXT_GOAL,
            "第一集還沒有任何線索編號，不要寫「推進」或「回收」；新增的線索由程式在本集被接受後編號。",
        ]
    elif is_final_episode(episode_number):
        lines = [
            LEDGER_HEADER,
            LEDGER_PAY_ALL,
            LEDGER_PRESENT,
            "- 下集目標｜寫「無：全劇完結」（必須剛好一行）",
            "只能引用上面列出的編號。",
        ]
    else:
        lines = [
            LEDGER_HEADER,
            LEDGER_ADD_MAIN,
            LEDGER_ADD,
            LEDGER_ADVANCE,
            LEDGER_PAY,
            LEDGER_PRESENT,
            LEDGER_NEXT_GOAL,
            "本集新增的線索還沒有編號，不能在本集推進或回收；只能引用上面列出的編號。",
        ]
    if not has_roster:
        lines.remove(LEDGER_PRESENT)
    if LEDGER_ADD in lines:
        room = MAX_OPEN_THREADS - open_threads
        position = lines.index(LEDGER_ADD)
        if room <= 0:
            lines[position] = f"開放中的線索已滿 {MAX_OPEN_THREADS} 條，本集不可新增線索，只能推進或回收。"
        else:
            lines[position] = (
                f"- 新增｜本集埋下的新線索，一行一條，最多 {min(room, 2)} 條"
                f"（開放中的線索已有 {open_threads} 條，上限 {MAX_OPEN_THREADS} 條）"
            )
    return "\n".join(lines)


_ROUTE_STEP = re.compile(r"^[\s*\-#>]*第\s*(\d+)\s*集([^：:\n]{0,12})[：:]\s*\**\s*(.+?)\s*$", re.MULTILINE)


def episode_route(story_text: str, episode_number: int) -> tuple[str, list[str]]:
    """The approved story's own step for this episode, and its steps for the episodes after it.

    The story writes one "第 N 集：…" line per episode; a story without them gives ("", []).
    """
    steps: dict[int, str] = {}
    for match in _ROUTE_STEP.finditer(str(story_text or "")):
        number, qualifier, step = match.groups()
        if _SETBACK_MARK.search(qualifier):
            step = f"（受挫集）{step}"
        steps.setdefault(int(number), step)
    number = int(episode_number)
    later = [f"第 {n} 集：{steps[n]}" for n in sorted(steps) if n > number]
    return steps.get(number, ""), later


class EpisodeTurnMissing(ValueError):
    """The outline does not say what the episode wants, leads the viewer to expect, turns and leaves changed."""


def require_episode_turn(outline_text: str) -> None:
    """An outline without its four turn lines has no surprise to film, so it never reaches the creator."""
    missing = [
        label
        for label in TURN_LABELS
        if not re.search(rf"^[ \t>*\-•]*{label}[ \t*]*[：:][ \t*]*[^\s*]", str(outline_text or ""), re.MULTILINE)
    ]
    if missing:
        raise EpisodeTurnMissing(f"大綱第二段開頭缺少這幾行，或沒有內容：{'、'.join(missing)}。請補上，其他部分照格式重寫。")


def observe_episode_ending_state(
    client: object,
    ending_frame_path: str | Path,
    *,
    approved_state_text: str = "",
) -> str:
    """Inspect Episode N-1's real rendered ending frame so Episode N's outline matches visual reality."""
    frame = Path(ending_frame_path)
    if not frame.is_file():
        return ""
    system_prompt = (
        "你是連續劇視覺連續性審核員。請只根據附上的上一集實際結尾畫面，用 3 到 5 句簡潔繁體中文客觀描述畫面中「真的看得到」的事實："
        "1. 主角的位置、姿勢、表情與手持／身上狀態；"
        "2. 關鍵道具是否出現在畫面中、外觀顏色與位置在哪裡（如果畫面裡沒看到該道具，必須明確寫出「畫面中未見該道具」）；"
        "3. 周圍空間架構、可辨識地標、採光色溫，以及畫面裡是否有任何正在進行中的失控、漏水、動態變化或威脅。"
        "絕不腦補畫面裡沒有的東西，不輸出 JSON 或標題。"
    )
    user_parts = ["請檢視這張上一集實際成片的結尾影格並回報畫面事實。"]
    if str(approved_state_text or "").strip():
        user_parts.append(
            "供對照的文字狀態卡（若與實際畫面有落差，一律以實際畫面為準）：\n"
            + str(approved_state_text).strip()
        )
    return str(
        client.generate_text(  # type: ignore[attr-defined]
            system_prompt,
            "\n\n".join(user_parts),
            step_name="serial_observe_episode_ending",
            model="vision",
            images=[str(frame)],
            language_contract="請使用自然、客觀的繁體中文。",
        )
        or ""
    ).strip()


def build_serial_episode_outline_prompts(
    *,
    approved_story: str,
    approved_character: str,
    episode_number: int,
    episode_topic: str,
    episode_direction: str = "",
    approved_story_state: str = "",
    observed_ending_state: str = "",
    series_recap: str = "",
    ledger_text: str = "",
    roster_text: str = "",
    beat_count: int = 2,
    complexity: str = "simple",
    rejected_outline: str = "",
    rejection_notes: str = "",
) -> tuple[str, str]:
    story = str(approved_story or "").strip()
    character = str(approved_character or "").strip()
    topic = str(episode_topic or "").strip()
    number = int(episode_number)
    normalized_complexity = str(complexity or "").strip().lower()
    if normalized_complexity not in {"simple", "cinematic"}:
        raise ValueError("Serial story complexity must be simple or cinematic.")
    if not story or not character:
        raise ValueError("Episode planning requires an approved story and character card.")
    if number < 1:
        raise ValueError("Episode number must be positive.")
    if not topic:
        raise ValueError("Episode planning requires a human-readable episode topic.")
    if int(beat_count) < 1:
        raise ValueError("An episode needs at least one beat.")
    beats = int(beat_count)
    recap = str(series_recap or "").strip()
    ledger = str(ledger_text or "").strip()
    roster = str(roster_text or "").strip()
    current_state = str(approved_story_state or "").strip()
    final = is_final_episode(number)
    prompt_parts = [
        "以下是已核准的完整系列故事，必須保留它的主線與角色設定：",
        story,
        "",
        "以下是已核准的主角身分卡，維持角色的外觀、性格與行為：",
        character,
        f"\n本次規劃第 {number} 集，集名／主題：{topic}",
        "本集創作者方向：",
        str(episode_direction or "").strip() or "（沒有額外方向，請依系列故事自然推進本集。）",
        "",
        (
            f"本集是全劇最後一集（全劇共 {SERIES_MAX_EPISODES} 集，總長不到五分鐘）：把線索帳本裡開放中的主線和所有線索都在本集演完，給主角一個明確、讓人滿足的結果。"
            if final
            else f"只演第 {number} 集（全劇共 {SERIES_MAX_EPISODES} 集，總長不到五分鐘）：已核准故事中的路線只當背景；本集只演它自己的部分，之後的集數是未來，不得提前演出，也不得完成長期懸念或主角的最終目標。"
        ),
    ]
    route_step, later_steps = episode_route(story, number)
    if route_step:
        prompt_parts.extend(
            ["", "故事給本集的走向（本集就演這一步，演到為止；其中提到的常駐角色要出場）：", route_step]
        )
    if later_steps:
        prompt_parts.extend(
            ["", "之後集數的走向（還沒發生，不得提前演出，也不得在本集解開它們的懸念）：", *later_steps]
        )
    if normalized_complexity == "simple":
        prompt_parts.extend(
            [
                "",
                f"本集複雜度：simple。這是約 {beats * 15} 秒的無聲影片，分成{_chinese_number(beats)}個節拍，每個節拍是一支 15 秒影片。只講一件事，不加支線、反派或背景路人。",
                "劇情只靠動作、表情和看得見的東西，不靠文字、對白或聲音，也不使用真實的國家、地名、機構、品牌或人物。",
                "整集在同一個地方演完。主角約佔畫面高度三成五到四成五，五官看得清楚，周圍留有動作空間。第一個節拍就讓這個地方的一兩樣陳設、本集會用到的東西和出場的常駐角色入鏡，後面的節拍從上一個節拍的最後一格接下去。中途才出現的東西，只能是主角自己的動作做出來的。有常駐角色出場，就在每個節拍都留在畫面裡互動。",
                PACING_RULE,
            ]
        )
    else:
        prompt_parts.extend(
            [
                "",
                "本集複雜度：cinematic。可以安排較多因果轉折、情感變化或場景，但每一個轉折都要服務同一條主線，並讓觀眾能理解角色為何這樣做。",
            ]
        )
    prompt_parts.extend(
        [
            "",
            (
                "結局規則：這是最終集，結尾是主線被解開後的明確收束畫面，不留鉤子，也不留下一集的目標。"
                if final
                else "連續劇規則：結尾必須留下鉤子，也就是一個新的、尚未回答的小問題或意外畫面，讓人想看下一集；本集不得解開長期懸念。本集仍要有自己的小結果，不能只丟問題。"
            ),
        ]
    )
    if recap:
        prompt_parts.extend(
            [
                "",
                "已播出的集數與每集交給下一集的目標（本集必須從最後一集交出的目標接續，不得重演已演過的差事、場景或動作）：",
                recap,
            ]
        )
    if ledger and number > 1:
        prompt_parts.extend(["", "目前系列還欠觀眾的線索（以編號引用）：", ledger])
    if roster:
        prompt_parts.extend(
            [
                "",
                "本集可用的常駐角色班底（不必全員出場：只有本集的小目標需要的角色才出場，不需要的不要硬塞進來；出場的角色要在第一個節拍入鏡，並且每個節拍都有自己推進故事的動作，與主角互動，不是站在旁邊看；「出場」只列真的出場的角色）：",
                roster,
            ]
        )
    if number > 1:
        prompt_parts.extend(
            [
                "",
                "因果與跨集視覺銜接規則（狀態零跳躍）：本集一句話必須用「因此」或「但是」連到上一集交出的目標；不可用「同時」「另一邊」硬接。"
                "第一個節拍從上一集最後一格的姿勢、手上的東西、地點和還沒解決的狀態開始，本集要發生的變化由主角在畫面裡親手啟動。"
                "本集至少推進一條開放中的線索（用線索編號）。",
            ]
        )
    else:
        prompt_parts.extend(
            ["", "這是系列的第一集：用本集埋下觀眾想知道答案的長期問題（寫成「新增 主線｜…」），並埋下一兩個之後可以回收的小線索。"]
        )
    prompt_parts.extend(["", TURN_RULE, "", OPENING_RULE, "", ATTEMPT_RULE, "", EMOTION_COHERENCE_RULE])
    if number > 1:
        prompt_parts.extend(["", COLD_OPEN_RULE])
    if _SETBACK_MARK.search(route_step):
        prompt_parts.extend(["", SETBACK_RULE])
    if _SETBACK_MARK.search(episode_route(story, number - 1)[0]):
        prompt_parts.extend(["", NEW_APPROACH_RULE])
    if current_state:
        prompt_parts.extend(
            [
                "",
                "這是上一集經創作者接受後保存的正式連續狀態；它描述已核准發生的事，優先於模型記憶或草稿摘要：",
                current_state,
                "新一集必須從此狀態出發；除非本集故事明確造成改變，否則不得重置人物位置、身體／情緒狀態、角色知情內容、關係、線索、道具持有人／位置／狀況或場景變化。",
            ]
        )
    observed = str(observed_ending_state or "").strip()
    if observed:
        prompt_parts.extend(
            [
                "",
                "上一集實際成片結尾畫面（視覺檢核，本集必須真實銜接，不可違背畫面事實）：",
                observed,
                "若上方文字狀態卡與此實際畫面有細節差異，本集開場必須以實際畫面為準，先自然承接此畫面再推進到本集新場景與目標，並在節拍中延續核心道具已出現的顏色與圖案外型，絕不憑空假裝畫面中不存在的物件已在手邊或中途換掉道具造型。",
            ]
        )
    if str(rejected_outline or "").strip():
        prompt_parts.extend(
            [
                "",
                "創作者退回了本集的上一版大綱。這次換一個想要、轉折和動作都不同的寫法，不要修改舊稿交回。",
                f"退回的理由：{str(rejection_notes or '').strip() or '（沒有寫理由）'}",
                "被退回的大綱：",
                str(rejected_outline).strip(),
            ]
        )
    if normalized_complexity == "simple":
        ending = "解決主線並收尾" if final else "推進新局面並留下鉤子"
        beat_names = {
            2: f"承接局勢與推進、{ending}",
            3: f"承接局勢、轉折、{ending}",
            4: f"承接局勢、考驗、轉折、{ending}",
        }.get(beats, f"依序推進的 {beats} 個節拍，最後一個節拍{'收尾' if final else '以鉤子收尾'}")
        next_goal = "寫「無：全劇完結」" if final else "留給下一集的未完成目標（也就是鉤子）"
        prompt_parts.extend(
            [
                "",
                (
                    "請輸出四部分：\n"
                    "一、本集一句話：主角想要什麼、遇到什麼麻煩、怎麼收尾。長期問題只寫在線索帳本，不要寫進這一句，也不要寫進節拍。\n"
                    f"二、{_chinese_number(beats)}個節拍（{beat_names}）。開頭先寫四行，每行一句，標籤照寫：「想要：」「觀眾以為：」「轉折：」「留下的改變：」。"
                    "接著寫節拍，每個節拍兩到三句、約 50 字，寫主角做了什麼動作、看得見的結果和他的表情，轉折寫在它發生的那個節拍裡。"
                    "每個節拍結束時，主角和出場的常駐角色都完整留在畫面內、分開站、看得見臉，因為下一支影片會從這一格接下去；寫出這一格實際的樣子。\n"
                    f"三、本集結尾狀態卡，逐項寫人物位置／身體與情緒狀態／新知道的事、關係變化、線索狀態、重要道具持有人／位置／狀況、場景變化，以及{next_goal}。寫本集結尾後會延續的狀態，沒有變化寫「不變」，沒有相關內容寫「無」。\n"
                    "四、線索帳本（格式見下）。\n"
                    "不用輸出 JSON、分鏡術語或鏡頭運動。"
                ),
            ]
        )
    else:
        prompt_parts.extend(
            [
                "",
                "請依照以下順序完成本集規劃：",
                "一、本集在全系列中的目的，以及它如何承接上集並推進主線。",
                "二、開頭先寫四行，每行一句，標籤照寫：「想要：」「觀眾以為：」「轉折：」「留下的改變：」；再按因果順序列出本集劇情節點：開場狀態、目標、阻礙如何升級、角色作出的選擇、高潮轉折、結尾狀態。",
                f"三、依劇情節點拆成場景，再把場景拆成恰好 {beats} 個鏡頭，每個鏡頭對應一支影片（15 秒），劇情節點要依序分配到這 {beats} 個鏡頭裡，最後一個鏡頭收在本集的小結果與鉤子；不可多於或少於 {beats} 個鏡頭。",
                f"四、每個鏡頭依序列出目的、開場狀態、角色動作節拍、表情轉折、道具變化、構圖、結尾狀態。鏡頭固定，不要推近、旋轉、搖鏡、特寫切換或升降；不安排無關路人。整集採滿版構圖、主角夠大（約佔畫面高度三成五到四成五、表情清楚立體）並保留足夠動作空間。每個鏡頭都由主角自己發力的大動作推著往前，停住的演戲只接在它之後。{PACING_RULE}每個鏡頭的結尾狀態，主角必須完整留在畫面內、看得見臉且周圍留有空間，每個出場的常駐角色也必須完整留在畫面內、分站主角旁、看得見臉，不被畫面邊緣切到，不得離開畫面、飄走或退到背景，因為下一支影片只能接續上一支的最後一格，最後一格裡看不清楚的角色之後無法再畫回來；結尾狀態寫該鏡頭最後一格實際的樣子：動作中就寫動作中的位置，停住演戲就寫表情和身體姿態，不寫「面向鏡頭」。描述要具體到能交給影片生成流程，並指出必要時人物、位置、道具或情緒如何延續。",
                "五、本集結尾狀態卡：寫出人物位置／身體與情緒狀態／新知道的事、關係變化、線索狀態、重要道具持有人／位置／狀況、場景變化，以及留給下一集的未完成目標。沒有變化寫「不變」，沒有相關內容寫「無」。",
                "六、線索帳本（格式見下）。",
                "故事內容要完整推進本集的事件，鏡頭清單不可取代劇情；不確定集數時以最自然的篇幅規劃，不為增加集數重複事件。",
            ]
        )
    prompt_parts.extend(["", ledger_format(number, has_roster=bool(roster), open_threads=count_open_threads(ledger))])
    return SERIAL_EPISODE_PLAN_SYSTEM_PROMPT, "\n".join(prompt_parts)


def episode_summary(outline_text: str) -> str:
    """The outline's opening one-liner: what the episode showed, for later recaps."""
    first_section = re.split(
        r"\n[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?二[、.．]",
        str(outline_text or ""),
        maxsplit=1,
    )[0]
    lines = [line.strip() for line in first_section.splitlines() if line.strip()]
    return " ".join(lines[1:] if len(lines) > 1 else lines)


def build_ledger_repair_prompt(
    *,
    outline_text: str,
    episode_number: int,
    ledger_text: str,
    roster_text: str,
    error: str,
) -> str:
    """Ask for the ledger section alone, so a rejected ledger never costs the story that was already written."""
    parts = [
        "以下是已經寫好的本集大綱，故事部分已定案，不要改：",
        str(outline_text).strip(),
        "",
        f"它的線索帳本被檢查退回：{error}",
    ]
    if int(episode_number) > 1 and str(ledger_text or "").strip():
        parts.extend(["", "目前系列還欠觀眾的線索（以編號引用）：", str(ledger_text).strip()])
    if str(roster_text or "").strip():
        parts.extend(["", "可以回歸的常駐角色（出場只能寫這些名字，一字不差）：", str(roster_text).strip()])
    parts.extend(
        [
            "",
            "請依上面的故事重寫線索帳本，只輸出線索帳本這一段（標題寫「線索帳本」），不要輸出大綱的其他部分。",
            "",
            ledger_format(
                int(episode_number),
                has_roster=bool(str(roster_text or "").strip()),
                open_threads=count_open_threads(ledger_text),
            ),
        ]
    )
    return "\n".join(parts)


_BOOKKEEPING_HEADING = re.compile(r"線索帳本|結尾狀態卡|本集結束後的連續狀態")
_SECTION_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+|(?:\*\*)?(?:[一二三四五六七八九十]+[、.．]|線索帳本|本集結尾狀態卡|結尾狀態卡|本集結束後的連續狀態))"
)
# Ledger entries are written with the bar the format prescribes; a story line such as
# 「出場：Dede 從樹後跳出來」 is story, not bookkeeping.
_LEDGER_ENTRY = re.compile(r"^[ \t]*[-*•]?[ \t]*(?:新增|推進|回收|下集目標|出場)(?:[ \t]+(?:主線|T\d+))?[ \t]*[｜|]")


def episode_story_text(outline_text: str) -> str:
    """The outline without the end-state card and thread ledger; those are for review, not for the video planner."""
    kept: list[str] = []
    skipping = False
    for line in str(outline_text or "").splitlines():
        if _SECTION_HEADING.match(line):
            skipping = _BOOKKEEPING_HEADING.search(line) is not None
        if skipping or _LEDGER_ENTRY.match(line):
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _chinese_number(value: int) -> str:
    return {1: "一", 2: "兩", 3: "三", 4: "四", 5: "五", 6: "六"}.get(value, str(value))


def serial_episode_outline_artifact_path(
    output_root: Path,
    series_id: str,
    episode_number: int,
    outline_id: str,
) -> Path:
    raw_series_id = str(series_id or "").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_series_id).strip(".-_") or "series"
    slug = slug[:48]
    identity = hashlib.sha256(raw_series_id.encode("utf-8")).hexdigest()[:10]
    outline = re.sub(r"[^A-Fa-f0-9]", "", str(outline_id or ""))
    if len(outline) != 32:
        raise ValueError("An episode outline ID must contain 32 hexadecimal characters.")
    number = int(episode_number)
    if number < 1:
        raise ValueError("Episode number must be positive.")
    return (
        Path(output_root)
        / "serial_series"
        / f"{slug}-{identity}"
        / "episodes"
        / f"episode-{number}-{outline}.md"
    )
