import pytest

from agentic.runtime.serial_episode_plan import (
    EpisodeTurnMissing,
    build_ledger_repair_prompt,
    build_serial_episode_outline_prompts,
    episode_route,
    episode_story_text,
    episode_summary,
    require_episode_turn,
)
from agentic.runtime.serial_ledger import MAX_OPEN_THREADS, Thread, render_ledger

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
    story = episode_story_text(REAL_OUTLINE)

    assert "卡比在草地廣場撿到發亮小鑰匙" in story
    assert "風把鑰匙吹進空心木" in story
    assert "卡比在草地舉起鑰匙" in story
    for bookkeeping in ("線索帳本", "下集目標", "新增 主線", "新增｜", "出場｜", "狀態卡", "不變，不變"):
        assert bookkeeping not in story



def test_user_given_a_story_beat_that_starts_like_a_ledger_word_when_the_video_is_planned_then_the_beat_is_kept():
    """User Given a beat or picture line that merely starts with 出場 or 新增 When the video is planned Then that story line still reaches the planner, because only real ledger entries are bookkeeping."""
    outline = (
        "一、本集一句話\n卡比撿到鑰匙。\n\n二、四個節拍\n"
        "出場：Dede 從樹後跳出來\n新增：一把鑰匙掉在草地上\n"
        "\n四、線索帳本\n- 出場｜Dede\n- 下集目標｜找鎖\n"
    )

    story = episode_story_text(outline)

    assert "出場：Dede 從樹後跳出來" in story
    assert "新增：一把鑰匙掉在草地上" in story
    assert "下集目標" not in story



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
    """User Given a story that writes a step for each of the seven episodes When episode 2 is planned Then episode 2's own step is the one to play and later steps are only future, and a story without steps gives none."""
    this_step, later_steps = episode_route(ROUTE_STORY, 2)

    assert "阿滿婆" in this_step and "燈被拼回" not in this_step
    assert any("燈被拼回" in step for step in later_steps) and not any("廟會廣場" in step for step in later_steps)
    assert episode_route("A story about a letter.", 2) == ("", [])


def test_user_given_an_outline_with_markdown_section_headings_when_its_recap_summary_is_extracted_then_only_the_opening_one_liner_is_kept():
    """User Given an approved episode outline whose headings use markdown hashes or bold markers When episode_summary extracts the recap line Then only the opening one-liner is returned and the beats, state card, and ledger are never dumped into later episode recaps."""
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


def test_user_given_a_series_mid_run_when_the_next_outline_and_a_ledger_repair_are_requested_then_the_story_route_ledger_and_cast_reach_the_writer():
    """User Given an approved route, a full thread ledger and a recurring cast When episode 2's outline and its ledger repair are requested Then the writer receives this episode's step, the open threads and the cast, and the repair carries the rejected outline and the reason."""
    threads = [Thread(id=f"T{i}", text=f"線索{i}", main=(i == 1), planted=1, touched=1) for i in range(1, MAX_OPEN_THREADS + 1)]
    ledger = render_ledger(threads, next_episode_number=2)
    roster = "- 阿滿婆：戴花頭巾的老奶奶"

    for complexity in ("simple", "cinematic"):
        _, prompt = build_serial_episode_outline_prompts(
            approved_story=ROUTE_STORY, approved_character="Kirby，粉紅色圓球，紅腳。", episode_number=2,
            episode_topic="屋頂上的腳印", ledger_text=ledger, roster_text=roster, complexity=complexity,
        )
        assert "阿滿婆翻過屋頂" in prompt
        assert "T1" in prompt and f"T{MAX_OPEN_THREADS}" in prompt
        assert "阿滿婆" in prompt
    repair = build_ledger_repair_prompt(
        outline_text="一、本集一句話\n卡比撿到鑰匙。", episode_number=2, ledger_text=ledger, roster_text=roster,
        error="出場角色「山羊」不在名單中",
    )
    assert "卡比撿到鑰匙。" in repair and "山羊" in repair



TURN_LINES = (
    "- **想要**：Nubb 想把鐘拿下來\n- **觀眾以為**：他會把繩子拉斷\n"
    "- **轉折**：Nubb 鼓成氣球，連鐘一起飄起來\n- **留下的改變**：鐘套在他頭上拿不下來\n"
)


def test_user_given_an_outline_that_never_says_what_turns_when_it_is_checked_then_the_missing_part_is_named():
    """User Given an outline with a goal and an ending but no turn When it is checked Then it is refused naming the missing part, and the same outline with its turn written passes."""
    without_turn = "\n".join(line for line in TURN_LINES.splitlines() if "轉折" not in line)

    with pytest.raises(EpisodeTurnMissing, match="轉折"):
        require_episode_turn(f"一、本集一句話\n拿鐘。\n\n二、兩個節拍\n{without_turn}")
    require_episode_turn(f"一、本集一句話\n拿鐘。\n\n二、兩個節拍\n{TURN_LINES}")


def test_user_given_an_outline_the_creator_rejected_with_a_reason_when_the_episode_is_planned_again_then_the_writer_gets_the_refused_outline_and_the_reason():
    """User Given the creator rejected this episode's previous outline and said why When it is planned again Then the writer sees that outline and the reason."""
    _, prompt = build_serial_episode_outline_prompts(
        approved_story=ROUTE_STORY, approved_character="Nubb，苔綠色圓球。", episode_number=2, episode_topic="屋頂上的腳印",
        rejected_outline="Nubb 在屋頂坐著等小貓。", rejection_notes="整集都在等",
    )

    assert "Nubb 在屋頂坐著等小貓。" in prompt and "整集都在等" in prompt
