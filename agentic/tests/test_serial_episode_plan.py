import pytest

from agentic.runtime.serial_episode_plan import (
    build_serial_episode_outline_prompts,
    episode_route,
)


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


def test_user_given_the_first_episode_when_the_outline_is_requested_then_it_is_never_taught_to_cite_a_thread_id():
    """User Given a brand-new series with no threads yet When the first outline is requested Then the ledger format only offers 新增 / 出場 / 下集目標 and says no thread id exists, so the writer cannot cite one that the program would reject."""
    prompt = _simple_outline_prompt(episode_number=1, ledger_text="目前開放中的線索：（尚無線索）")

    assert "新增 主線｜" in prompt
    assert "下集目標｜" in prompt
    for forbidden in ("推進 T", "回收 T", "T1"):
        assert forbidden not in prompt
    assert "沒有任何線索編號" in prompt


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
