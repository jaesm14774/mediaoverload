import pytest

from agentic.runtime.serial_episode_plan import (
    build_serial_episode_outline_prompts,
    episode_route,
)
from agentic.runtime.serial_ledger import SERIES_MAX_EPISODES


class TextModel:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages = []
        self.options = {}

    def chat_completion(self, messages, **kwargs):
        self.messages = messages
        self.options = kwargs
        return self.response


def test_user_given_an_approved_story_and_character_when_planning_an_episode_then_the_outline_covers_arc_scenes_and_shot_states():
    """User Given the approved series story, character and episode direction When planning an episode Then the prompt requests causal episode beats followed by readable scenes and shots with opening, action, prop and ending states."""
    _, prompt = build_serial_episode_outline_prompts(
        approved_story="A seal post carrier returns a lost cloud to its ocean home.",
        approved_character="Tide is a brave, absent-minded blue-gray seal with a red satchel.",
        episode_number=2,
        episode_topic="The broken lighthouse signal",
        episode_direction="Tide discovers the lantern is being blocked by salt crystals.",
        complexity="cinematic",
    )

    assert "returns a lost cloud" in prompt
    assert "red satchel" in prompt
    assert "第 2 集" in prompt
    assert "開場狀態" in prompt
    assert "道具變化" in prompt
    assert "結尾狀態" in prompt



def test_user_given_a_cinematic_episode_when_planning_shots_then_the_camera_is_locked_and_the_shots_mix_movement_with_held_moments():
    """User Given a cinematic episode When its shot list is requested Then the camera is fixed with no slow push-in, the shots follow the shared pacing rule instead of being continuous big action throughout, and sleeping never counts."""
    from agentic.runtime.serial_episode_plan import PACING_RULE

    _, prompt = build_serial_episode_outline_prompts(
        approved_story="A seal post carrier returns a lost cloud to its ocean home.",
        approved_character="Tide is a blue-gray seal.",
        episode_number=1,
        episode_topic="The broken lighthouse signal",
        episode_direction="Tide finds the blocked lantern.",
        complexity="cinematic",
    )

    assert "鏡頭固定" in prompt
    assert "不要推近" in prompt
    assert "緩慢推近" not in prompt
    assert PACING_RULE in prompt
    assert "連續、大幅度的肢體動作" not in prompt
    assert "睡覺" in prompt


def test_user_given_a_later_episode_that_is_posted_on_its_own_when_planning_it_then_the_first_beat_must_read_without_the_earlier_episodes():
    """User Given episode two or later at either complexity When it is planned Then a viewer who saw nothing before must read from the first beat alone what the protagonist wants, what blocks it and why it cannot wait, still in motion; the first episode gets no such rule."""
    for complexity in ("simple", "cinematic"):
        later = _simple_outline_prompt(episode_number=2, complexity=complexity)
        first = _simple_outline_prompt(episode_number=1, complexity=complexity)

        assert "冷開場規則" in later
        assert "主角現在想做什麼" in later and "眼前擋著什麼" in later and "不能晚一點" in later
        assert "第一秒就看得出有事正在發生" in later
        assert "冷開場規則" not in first


@pytest.mark.parametrize(
    "setback_line",
    ["第 5 集：主角衝過去被彈開，弄濕了地圖（受挫集）", "第 5 集（受挫集）：主角衝過去被彈開，弄濕了地圖", "第 5 集：主角衝過去被彈開 (受挫集)"],
)
def test_user_given_a_route_that_marks_a_setback_episode_when_it_and_the_next_one_are_planned_then_the_cost_and_the_new_approach_are_required(setback_line):
    """User Given an approved route that marks one episode as the setback, before or after the colon When that episode and the one after are planned Then the first must show the weakness causing the written cost, the second must open with a different way, and other episodes carry neither rule."""
    story = f"第 4 集：主角找到線頭\n{setback_line}\n第 6 集：主角改成先看再走\n第 7 集：主角到家"
    prompts = {n: _simple_outline_prompt(approved_story=story, episode_number=n) for n in (4, 5, 6, 7)}

    assert "受挫規則" in prompts[5] and "看得見的代價" in prompts[5]
    assert "換做法規則" in prompts[6] and "和之前不同的做法" in prompts[6]
    for number, prompt in prompts.items():
        assert ("受挫規則" in prompt) == (number == 5)
        assert ("換做法規則" in prompt) == (number == 6)


def _simple_outline_prompt(**overrides) -> str:
    arguments = dict(
        approved_story="Kirby wonders where the star candy comes from.",
        approved_character="Kirby is a round pink creature with red feet.",
        episode_number=3,
        episode_topic="The humming cave",
        episode_direction="Kirby follows a hum into a cave.",
        complexity="simple",
    )
    arguments.update(overrides)
    _, prompt = build_serial_episode_outline_prompts(**arguments)
    return prompt


@pytest.mark.parametrize(("beats", "count_word"), [(2, "兩個節拍"), (3, "三個節拍")])
def test_user_given_a_short_episode_when_planning_then_there_is_one_beat_for_every_fifteen_second_clip_and_the_last_one_is_a_hook(beats, count_word):
    """User Given an episode that renders as two or three fifteen-second clips When the outline is planned Then it asks for exactly one short visible beat per clip, ends on an unanswered hook instead of a final resolution, and does not ask for a second per-beat picture list that repeats the beats."""
    prompt = _simple_outline_prompt(beat_count=beats)

    assert count_word in prompt
    assert "每個節拍對應一支 15 秒影片" in prompt
    assert "約 50 字" in prompt
    assert "鉤子" in prompt
    assert "不得解開長期懸念" in prompt
    assert "請輸出四部分" in prompt
    assert "每個節拍一個簡單畫面提示" not in prompt


def test_user_given_the_final_episode_of_a_five_minute_series_when_planning_then_the_outline_closes_the_story_instead_of_hooking_a_next_episode():
    """User Given the seventh and last episode of a series that stays under five minutes When the outline is planned Then it must finish the main thread, end on a resolution with no hook and no next goal, while earlier episodes still end on a hook."""
    final = _simple_outline_prompt(episode_number=SERIES_MAX_EPISODES, beat_count=3)
    earlier = _simple_outline_prompt(episode_number=SERIES_MAX_EPISODES - 1, beat_count=3)

    assert "最後一集" in final and "演完" in final
    assert "不留鉤子" in final
    assert "無：全劇完結" in final
    assert "最後一集" not in earlier
    assert "必須留下鉤子" in earlier
    assert "不得解開長期懸念" in earlier


def test_user_given_a_story_that_h3_must_film_when_planning_then_the_plot_never_depends_on_text_screens_or_real_places():
    """User Given that H3 renders pictures and cannot show readable notes or phone screens When an episode is planned Then the plot is told in visible actions and big recognisable props, never in text, notes, posters, phone messages or dialogue, and real places and people are left out."""
    prompt = _simple_outline_prompt(episode_number=1, beat_count=3)

    for unfilmable in ("字條", "海報", "手機", "對白"):
        assert unfilmable in prompt
    assert "不要靠文字" in prompt
    assert "真實的國家、地名、機構、品牌或人物" in prompt


def test_user_given_a_short_episode_when_planning_then_the_events_decide_when_it_moves_and_when_it_holds():
    """User Given a short episode where a good plot needs both When the outline is planned Then it follows the shared pacing rule instead of demanding two or three big moves in every beat from the first second, and sleeping, breathing or drifting counts as neither movement nor a held moment."""
    from agentic.runtime.serial_episode_plan import PACING_RULE

    prompt = _simple_outline_prompt(episode_number=1, beat_count=4)

    assert PACING_RULE in prompt
    assert "2 到 3 個連續" not in prompt
    assert "每個節拍（包含開場）都從第一秒就開始動" not in prompt
    assert "所有角色仍在做動作" not in prompt
    for static_action in ("睡覺", "呼吸", "發光", "靜靜漂浮"):
        assert static_action in prompt


def test_user_given_recurring_characters_when_planning_an_episode_then_only_those_the_episode_needs_appear_and_they_act_in_every_beat():
    """User Given a series with recurring characters When an episode is planned Then the roster is offered as an available cast, not a mandatory line-up: whoever the episode's goal needs appears from the first beat and acts in every beat, and the others stay out instead of standing in as extras."""
    prompt = _simple_outline_prompt(
        episode_number=1, roster_text="- Dede：頭上有葉子的橘色小圓人\n- Pupo：背郵包的企鵝"
    )

    assert "Dede" in prompt and "Pupo" in prompt
    assert "不必全員出場" in prompt
    assert "每個常駐角色都要在第一個節拍入鏡" not in prompt
    assert "出場的角色要在第一個節拍入鏡" in prompt
    assert "每個節拍都有自己推進故事的動作" in prompt
    assert "可以回歸" not in prompt


def test_user_given_clips_that_continue_from_each_others_last_frame_when_planning_then_the_protagonist_stays_fully_in_frame_with_room_to_move():
    """User Given that every clip continues from the previous clip's last frame When the episode is planned in either mode Then every beat must end with the protagonist fully inside the frame with a visible face and open room around them so the next clip never clips or crowds them."""
    simple = _simple_outline_prompt(episode_number=1, beat_count=2)
    _, cinematic = build_serial_episode_outline_prompts(
        approved_story="A seal post carrier returns a lost cloud to its ocean home.",
        approved_character="Tide is a blue-gray seal.",
        episode_number=1,
        episode_topic="The broken lighthouse signal",
        episode_direction="Tide finds the blocked lantern.",
        complexity="cinematic",
    )

    for prompt in (simple, cinematic):
        assert "主角必須完整留在畫面內、看得見臉" in prompt
        assert "每個出場的常駐角色也必須完整留在畫面內、分站主角旁、看得見臉" in prompt
        assert "不得離開畫面" in prompt


def test_user_given_aired_episodes_when_planning_the_next_one_then_the_recap_the_ledger_and_the_cast_are_in_the_prompt_and_the_episode_must_follow_causally():
    """User Given the recap of aired episodes, the open threads and the recurring cast When the next outline is planned Then all three are shown and the writer must link the episode to the last one with therefore or but and advance an open thread by its id."""
    prompt = _simple_outline_prompt(
        series_recap="第 2 集《港口》：Kirby 在碼頭追一頂被風吹走的帽子｜交給下一集：找出帽子的主人",
        ledger_text="目前開放中的線索：\n- T1 主線｜信到底是寫給誰的（第 1 集埋下，第 2 集最後被碰到）",
        roster_text="- 小明：戴草帽的青年",
    )

    assert "找出帽子的主人" in prompt
    assert "T1 主線" in prompt
    assert "小明" in prompt
    assert "因此" in prompt and "但是" in prompt
    assert "推進" in prompt and "線索編號" in prompt


def test_user_given_a_new_episode_when_the_outline_is_requested_then_the_ledger_section_has_a_strict_machine_readable_format():
    """User Given any episode When its outline is requested Then the prompt specifies the ledger section entries (新增, 推進, 回收, 下集目標, 出場) so the outline can be checked without a model."""
    prompt = _simple_outline_prompt(roster_text="- 小明：戴草帽")

    for entry in ("新增 主線｜", "推進 T", "回收 T", "下集目標｜", "出場｜"):
        assert entry in prompt
    assert "線索帳本" in prompt


def test_user_given_the_first_episode_when_the_outline_is_requested_then_it_is_never_taught_to_cite_a_thread_id():
    """User Given a brand-new series with no threads yet When the first outline is requested Then the ledger format only offers 新增 / 出場 / 下集目標 and says no thread id exists, so the writer cannot cite one that the program would reject."""
    prompt = _simple_outline_prompt(episode_number=1, ledger_text="目前開放中的線索：（尚無線索）")

    assert "新增 主線｜" in prompt
    assert "下集目標｜" in prompt
    for forbidden in ("推進 T", "回收 T", "T1"):
        assert forbidden not in prompt
    assert "沒有任何線索編號" in prompt


def test_user_given_a_later_episode_when_the_outline_is_requested_then_threads_added_in_that_same_outline_are_not_citable():
    """User Given an episode after the first When the ledger format is shown Then it states that a thread added in this outline has no id yet and cannot be advanced or paid in the same episode."""
    prompt = _simple_outline_prompt(
        episode_number=2,
        ledger_text="目前開放中的線索：\n- T1 主線｜信到底是寫給誰的（第 1 集埋下，第 1 集最後被碰到）",
    )

    assert "推進 T" in prompt and "回收 T" in prompt
    assert "本集新增的線索還沒有編號" in prompt


REAL_OUTLINE = """一、本集一句話：
卡比撿到發亮小鑰匙，舉給德迪看，鑰匙被風吹進空心木。

新增｜空心木的開口處有微弱光暈  
出場｜Dede  

二、四個節拍：
開場：卡比在草地廣場撿到發亮小鑰匙，舉給德迪看
問題：風把鑰匙吹進空心木
升級：卡比趴在空心木口往裡看
解決並留下鉤子：鑰匙卡在木頭深處，卡比決定明天再來

三、本集結尾狀態卡，逐項寫人物位置：
Lolo：不在場內，不變，不變，不變，不變

四、線索帳本（格式見下）：
- 新增 主線｜這把小鑰匙到底能打開哪扇門？
- 出場｜Dede
- 下集目標｜卡比必須回到空心木旁

五、每個節拍一個簡單畫面提示：
開場：卡比在草地舉起鑰匙
"""


def test_user_given_an_approved_outline_when_the_video_is_planned_then_only_the_story_reaches_the_video_planner():
    """User Given an approved outline that also carries a state card and a thread ledger When the episode video is planned Then the planner is given the story and beats only, never the bookkeeping the creator reviews separately."""
    from agentic.runtime.serial_episode_plan import episode_story_text

    story = episode_story_text(REAL_OUTLINE)

    assert "卡比在草地廣場撿到發亮小鑰匙" in story
    assert "風把鑰匙吹進空心木" in story
    assert "卡比在草地舉起鑰匙" in story
    for bookkeeping in ("線索帳本", "下集目標", "新增 主線", "新增｜", "出場｜", "狀態卡", "不變，不變"):
        assert bookkeeping not in story


def test_user_given_a_rewritten_ledger_with_a_plain_title_when_the_video_is_planned_then_the_title_is_not_left_behind():
    """User Given an outline whose rewritten ledger carries a plain title without a section number When the video is planned Then neither the ledger entries nor its title reach the planner."""
    from agentic.runtime.serial_episode_plan import episode_story_text

    outline = (
        "一、本集一句話\n卡比撿到鑰匙。\n\n二、四個節拍\n開場：卡比撿起鑰匙\n\n"
        "線索帳本\n- 新增 主線｜鑰匙能開哪扇門\n- 下集目標｜找鎖\n"
    )

    story = episode_story_text(outline)

    assert "開場：卡比撿起鑰匙" in story
    assert "線索帳本" not in story
    assert "下集目標" not in story


def test_user_given_a_story_beat_that_starts_like_a_ledger_word_when_the_video_is_planned_then_the_beat_is_kept():
    """User Given a beat or picture line that merely starts with 出場 or 新增 When the video is planned Then that story line still reaches the planner, because only real ledger entries are bookkeeping."""
    from agentic.runtime.serial_episode_plan import episode_story_text

    outline = (
        "一、本集一句話\n卡比撿到鑰匙。\n\n二、四個節拍\n"
        "出場：Dede 從樹後跳出來\n新增：一把鑰匙掉在草地上\n"
        "\n四、線索帳本\n- 出場｜Dede\n- 下集目標｜找鎖\n"
    )

    story = episode_story_text(outline)

    assert "出場：Dede 從樹後跳出來" in story
    assert "新增：一把鑰匙掉在草地上" in story
    assert "下集目標" not in story


def test_user_given_an_end_state_card_without_a_section_number_when_the_video_is_planned_then_the_card_does_not_reach_the_planner():
    """User Given an outline whose end-state card has a bold title and no section number When the video is planned Then the card is still kept out of the planner text."""
    from agentic.runtime.serial_episode_plan import episode_story_text

    outline = (
        "一、本集一句話\n卡比撿到鑰匙。\n\n二、四個節拍\n開場：卡比撿起鑰匙\n\n"
        "**結尾狀態卡**\n卡比：站在草地，不變，不變\n\n五、畫面提示\n開場：草地上的卡比\n"
    )

    story = episode_story_text(outline)

    assert "開場：卡比撿起鑰匙" in story
    assert "開場：草地上的卡比" in story
    assert "站在草地，不變" not in story


def test_user_given_text_without_outline_sections_when_it_is_planned_then_it_is_left_unchanged():
    """User Given a plain one-line premise with no outline sections When the story text is taken Then it is returned as written."""
    from agentic.runtime.serial_episode_plan import episode_story_text

    assert episode_story_text("卡比追著氣球跑") == "卡比追著氣球跑"


def test_user_given_a_one_minute_episode_when_planning_then_the_story_is_readable_from_what_is_seen_alone():
    """User Given an episode rendered as clips that continue from each other's last frame When the outline is planned Then the one-liner states only the visible want, trouble and result, the episode plays in one small part of the set with every prop and companion beside the protagonist from the first beat, and a prop stays where it was left."""
    prompt = _simple_outline_prompt(episode_number=1, ledger_text="")

    assert "想要什麼、遇到什麼麻煩、怎麼收尾" in prompt
    assert "長期問題只寫在線索帳本" in prompt
    assert "第一個節拍就要讓看得出是什麼地方的" in prompt
    assert "一小塊地方" in prompt
    assert "前後一致" in prompt
    assert "每個節拍都留在畫面裡" in prompt


def test_user_given_a_one_minute_episode_when_planning_then_one_small_reversal_is_allowed_but_the_goal_is_not_completed():
    """User Given a simple episode When it is planned Then one small reversal is allowed so the story is not flat, while the series goal still stays open."""
    prompt = _simple_outline_prompt()

    assert "一個小反轉" in prompt
    assert "不得解開長期懸念" in prompt


def test_user_given_a_series_route_when_planning_one_episode_then_only_that_episodes_part_is_performed():
    """User Given the whole route in the approved story When episode 3 is planned Then the prompt restricts the writer to episode 3's part and treats later episodes as future, so episode 1 can never act out the story's later events."""
    prompt = _simple_outline_prompt(episode_number=3)

    assert "只演第 3 集" in prompt
    assert "之後的集數是未來" in prompt


def test_user_given_a_cinematic_episode_when_planning_then_the_series_rules_still_apply():
    """User Given a cinematic episode When it is planned Then the hook, recap and own-episode-only rules apply there too, not only to simple episodes."""
    prompt = _simple_outline_prompt(
        complexity="cinematic",
        series_recap="第 1 集《信》：Kirby 送信｜交給下一集：找收信人",
    )

    assert "鉤子" in prompt
    assert "找收信人" in prompt
    assert "只演第 3 集" in prompt


def test_user_given_an_approved_outline_when_it_is_summarised_for_later_episodes_then_only_its_one_line_story_is_kept():
    """User Given an approved outline with beats and a state card When later episodes need to know what it did Then the summary is the one-line story, not the beats."""
    from agentic.runtime.serial_episode_plan import episode_summary

    outline = (
        "一、本集一句話與系列位置\nKirby 把一封信送到朋友家門口，系列從此開始。\n\n"
        "二、四個節拍\n- 開始：背起背包\n- 問題：信掉進河裡\n"
    )

    summary = episode_summary(outline)

    assert "把一封信送到朋友家門口" in summary
    assert "信掉進河裡" not in summary


def test_user_given_a_cinematic_episode_that_renders_as_four_clips_when_planning_then_the_outline_has_exactly_one_shot_per_clip_so_the_ending_is_never_cut_off():
    """User Given a cinematic episode that renders as four clips When its outline is planned Then it asks for exactly four shots, one per clip, so the result and hook the story ends on are filmed instead of silently dropped."""
    _, prompt = build_serial_episode_outline_prompts(
        approved_story="A seal post carrier returns a lost cloud to its ocean home.",
        approved_character="Tide is a blue-gray seal.",
        episode_number=1,
        episode_topic="The broken lighthouse signal",
        episode_direction="Tide finds the blocked lantern.",
        complexity="cinematic",
        beat_count=4,
    )

    assert "恰好 4 個鏡頭" in prompt
    assert "每個鏡頭對應一支影片" in prompt


def test_user_given_a_ten_second_clip_when_an_episode_is_planned_then_the_action_stays_close_and_may_end_on_a_held_reaction():
    """User Given that travelling across a wide set rendered small, blurry, drifting characters When an episode is planned in either mode Then the action is played in one small part of the set with the character large, gliding and in-place tidying do not count as a big move, the cast stays visible for the next clip, every ten-second beat still carries one big move of the protagonist's own, and a beat may end on a held reaction instead of having to keep moving."""
    simple = _simple_outline_prompt(episode_number=1, beat_count=4)
    _, cinematic = build_serial_episode_outline_prompts(
        approved_story="A seal post carrier returns a lost cloud to its ocean home.",
        approved_character="Tide is a blue-gray seal.",
        episode_number=1,
        episode_topic="The broken lighthouse signal",
        episode_direction="Tide finds the blocked lantern.",
        complexity="cinematic",
        beat_count=4,
    )

    for prompt in (simple, cinematic):
        assert "一小塊地方" in prompt
        assert "滑行" in prompt and "原地整理" in prompt
        assert "看得見臉" in prompt
        assert "不可站定、停步或擺姿勢" not in prompt
        assert "停住演戲就寫表情和身體姿態" in prompt
    assert "每個節拍都由主角自己發力的大動作" in simple
    assert "每個鏡頭都由主角自己發力的大動作" in cinematic


ROUTE_STORY = """《找回那盞燈》
長期懸念：誰把燈籠帶走了。
前三集走向
第 1 集：廟會廣場／Kirby 追著紅線／發現空鉤子／燈籠只剩一半
第 2 集：矮屋簷／Kirby 與阿滿婆翻過屋頂／找到小貓的腳印／腳印通向河邊
第 3 集：河邊／Kirby 跳過石頭／撿到紙燈碎片／碎片會發光
第 4 到 6 集的里程碑
第 4 集：Kirby 發現小貓不是第一個拿走燈的
第 5 集：小豆說出誰把燈借走
第 6 集：Kirby 追到借燈的人，但燈已被拆開
第 7 集（最終集）：燈被拼回，掛回最高鉤，懸念解開
"""


def test_user_given_a_story_with_a_route_for_every_episode_when_an_episode_is_planned_then_it_gets_its_own_step_and_never_plays_a_later_one():
    """User Given a story that writes a step for each of the seven episodes When episode 2 is planned Then the prompt shows episode 2's own step as the one to play and lists the later steps as future that must not be played, and an episode the story has no step for plans as before."""
    this_step, later_steps = episode_route(ROUTE_STORY, 2)
    prompt = _simple_outline_prompt(approved_story=ROUTE_STORY, episode_number=2)

    assert "阿滿婆" in this_step and "燈被拼回" not in this_step
    assert any("燈被拼回" in step for step in later_steps) and not any("廟會廣場" in step for step in later_steps)
    assert "故事給本集的走向" in prompt
    assert "不得提前演出" in prompt
    assert episode_route("A story about a letter.", 2) == ("", [])


def test_user_given_a_series_without_recurring_characters_when_an_episode_is_planned_then_the_ledger_never_offers_an_on_screen_line():
    """User Given a series that registered no recurring character When an episode is planned and when a rejected ledger is repaired Then the ledger format has no on-screen line to fill, so the writer cannot invent a character the series does not have and loop on the rejection; with a roster the line is offered."""
    from agentic.runtime.serial_episode_plan import build_ledger_repair_prompt

    without = _simple_outline_prompt(episode_number=2, roster_text="")
    with_roster = _simple_outline_prompt(episode_number=2, roster_text="- 小明：戴草帽")
    repair = build_ledger_repair_prompt(
        outline_text="一、本集一句話\nx", episode_number=2, ledger_text="", roster_text="", error="出場角色「山羊」不在名單中"
    )

    assert "- 出場｜" not in without and "- 出場｜" in with_roster
    assert "- 出場｜" not in repair


def test_user_given_a_ledger_that_is_already_full_when_an_episode_is_planned_then_the_writer_is_told_it_cannot_add_threads():
    """User Given a series whose ledger already holds the most open threads allowed When the next episode and its ledger repair are planned Then the format offers no way to add a thread and says the ledger is full, so the writer cannot add one and loop on the rejection until the series dies; with room left the add line is offered."""
    from agentic.runtime.serial_episode_plan import build_ledger_repair_prompt
    from agentic.runtime.serial_ledger import MAX_OPEN_THREADS, Thread, render_ledger

    def ledger_with(count: int) -> str:
        threads = [Thread(id=f"T{i}", text=f"線索{i}", main=(i == 1), planted=1, touched=1) for i in range(1, count + 1)]
        return render_ledger(threads, next_episode_number=2)

    full = _simple_outline_prompt(episode_number=2, ledger_text=ledger_with(MAX_OPEN_THREADS))
    roomy = _simple_outline_prompt(episode_number=2, ledger_text=ledger_with(2))
    repair = build_ledger_repair_prompt(
        outline_text="一、本集一句話\nx", episode_number=2, ledger_text=ledger_with(MAX_OPEN_THREADS),
        roster_text="", error="開放中的線索最多 6 條",
    )

    assert "- 新增｜" not in full and "- 新增｜" in roomy
    assert "不可新增線索" in full
    assert "- 新增｜" not in repair and "不可新增線索" in repair


def test_user_given_any_protagonist_when_an_episode_is_planned_then_the_planner_is_not_told_the_medium_and_no_prop_family_is_handed_over():
    """User Given a human, an object or a creature as protagonist When an episode outline is requested Then the writer is asked for large, colourful, recognisable props without a list of example props, and no sentence calls the series a drawn animation."""
    for complexity in ("simple", "cinematic"):
        system_prompt, prompt = build_serial_episode_outline_prompts(
            approved_story="一位茶館老闆想把最後一壺茶送到對岸。",
            approved_character="李老闆，灰色圍裙，習慣先檢查再出發。",
            episode_number=1, episode_topic="最後一壺茶", beat_count=3, complexity=complexity,
        )

        assert "動畫" not in system_prompt + prompt
        if complexity == "simple":
            assert "一眼認得的道具" in prompt
            assert not any(word in prompt for word in ("球、鑰匙", "果凍", "氣球"))


def test_user_given_any_protagonist_when_the_video_direction_locks_the_look_then_it_names_no_painting_medium():
    """User Given a serial series in any visual style When the shared look lock is sent to the video writer Then it keeps colours and rendering style steady without claiming the frame is painted."""
    from agentic.runtime.prompt_tasks.scenes import SERIAL_VIDEO_DIRECTION

    assert "painted" not in SERIAL_VIDEO_DIRECTION.casefold()
    assert "same colours" in SERIAL_VIDEO_DIRECTION


def test_user_given_an_outline_with_markdown_section_headings_when_its_recap_summary_is_extracted_then_only_the_opening_one_liner_is_kept():
    """User Given an approved episode outline whose headings use markdown hashes or bold markers When episode_summary extracts the recap line Then only the opening one-liner is returned and the beats, state card, and ledger are never dumped into later episode recaps."""
    from agentic.runtime.serial_episode_plan import episode_summary

    outline = (
        "## 一、本集一句話\n"
        "Kirby 追著紅火箭衝進旗門區，結果捲出大雪球把火箭彈向跳台。\n\n"
        "## 二、兩個節拍\n"
        "### 節拍一（15秒）\n"
        "Kirby 猛追火箭。\n\n"
        "## 四、線索帳本\n"
        "- 推進 T1｜還沒騎上火箭\n"
    )

    summary = episode_summary(outline)

    assert summary == "Kirby 追著紅火箭衝進旗門區，結果捲出大雪球把火箭彈向跳台。"
    assert "節拍一" not in summary and "線索帳本" not in summary


def test_user_given_prior_episode_rendered_ending_observation_when_next_episode_outline_is_built_then_visual_reality_reaches_the_writer():
    """User Given a vision observation of what Episode N-1 actually rendered at its ending When Episode N's outline prompt is built Then the real rendered visual facts reach the writer so Episode N stays visually and causally connected."""
    _, prompt = build_serial_episode_outline_prompts(
        approved_story=ROUTE_STORY,
        approved_character="Kirby，粉紅圓球，聰明好奇。",
        episode_number=2,
        episode_topic="翻過屋簷找線索",
        approved_story_state="- 人物位置：Kirby 站在廟會廣場空鉤子下。",
        observed_ending_state="Kirby 站在石階旁，手中握著半截發亮紅繩，遠處屋頂出現發光紙燈。",
        complexity="simple",
    )

    assert "上一集實際成片結尾畫面" in prompt
    assert "手中握著半截發亮紅繩" in prompt
    assert "不可違背畫面事實" in prompt


def test_user_given_a_real_ending_frame_when_observing_ending_state_then_prompt_client_calls_vision_model_with_that_frame(tmp_path):
    """User Given a real Episode N-1 ending frame file When observe_episode_ending_state inspects it Then PromptClient invokes the vision model with that image path and returns the factual observation."""
    from types import SimpleNamespace
    from agentic.runtime.llm_client import PromptClient
    from agentic.runtime.serial_episode_plan import observe_episode_ending_state

    frame = tmp_path / "ep1_tail.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")
    calls: list[dict] = []

    class FakeVision:
        model = "fake-vision"

        def chat_completion(self, messages, **kwargs):
            calls.append({"messages": messages, "kwargs": kwargs})
            return "Kirby 站在雪道入口，畫面中未見該道具。"

    client = PromptClient(mode="llm", manager=SimpleNamespace(text_model=FakeVision(), vision_model=FakeVision()))
    observed = observe_episode_ending_state(client, frame, approved_state_text="- 人物位置：坡頂")

    assert observed == "Kirby 站在雪道入口，畫面中未見該道具。"
    assert calls[0]["kwargs"]["images"] == [str(frame)]


def test_user_given_an_episode_outline_prompt_when_built_then_each_clip_uses_one_stable_spatial_stage_and_continuous_object_positions():
    """User Given a serial episode outline request When the prompt is built Then each 15-second clip plays on one stable spatial stage with continuous relative positions and no concrete prop blacklists."""
    prompt = _simple_outline_prompt(episode_number=2)

    assert "單一穩定空間舞台" in prompt
    assert "相對位置" in prompt
    for concrete_blacklist in ("透明容器", "散落文件", "小零件", "摺紙", "螢幕光點"):
        assert concrete_blacklist not in prompt


def test_user_given_any_episode_when_outline_prompt_is_built_then_expressions_match_visible_state_and_sequels_prevent_state_jumps():
    """User Given any episode outline request When the prompt is built Then character expressions must match the dominant visible state (no smiling while an active hazard/leak is unresolved), the core target must stay visibly affected in frame, and Episode 2+ starts without state jumps from the previous episode's ending frame."""
    ep1 = _simple_outline_prompt(episode_number=1)
    ep2 = _simple_outline_prompt(episode_number=2)

    for prompt in (ep1, ep2):
        assert "表情對齊規則" in prompt
        assert "失控" in prompt and "嚴禁安排開心" in prompt
        assert "核心目標" in prompt and "消失在畫面外" in prompt

    assert "狀態零跳躍" in ep2
    assert "提前打開" in ep2
