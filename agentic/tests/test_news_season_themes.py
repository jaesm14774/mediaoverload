"""Public behavior for season themes read from news history, and for keeping them visible."""

import random
from datetime import datetime, timedelta

import pytest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.news_selection import select_news_candidate
from agentic.runtime.news_themes import (
    SEASON_THEME_SHARE,
    find_season_themes,
    season_theme_clause,
    select_season_article,
)
from agentic.runtime.prompt_tasks.graphics import build_dynamic_sprite_motion_plan
from agentic.runtime.prompt_tasks.news_fusion import generate_news_fusion_story
from agentic.runtime.prompt_tasks.real_world_intruder import generate_real_world_intruder_story
from agentic.runtime.serial_story import build_news_material_prompts
from agentic.tools.context_services import NewsContextService
from provider_fakes import ScriptedLLMManager


NOW = datetime(2026, 12, 14, 12)

PLACES = (
    "板橋公園", "台中車站", "高雄港邊", "嘉義老街", "花蓮廣場", "宜蘭河濱",
    "台南市場", "新竹湖畔", "苗栗山城", "屏東碼頭", "基隆廟口", "彰化鐵道",
)
HAPPENINGS = (
    "市集熱鬧開張", "燈飾今晚亮起", "音樂晚會上場", "手作課程招生", "列車彩繪亮相",
    "大樹正式點亮", "義賣募集物資", "親子遊戲闖關", "美食攤位進駐", "街頭表演接力",
    "志工送暖長者", "限定郵戳發行",
)


def _titles(word):
    """Many different stories that all mention one word."""
    return [f"{place}{word}{happening}" for place, happening in zip(PLACES, HAPPENINGS)]


def _everyday(count=200):
    """The ordinary news that is there every week."""
    return ["道路施工進度說明會" for _ in range(count)]


def _earlier_year(word):
    """An earlier year: (the same weeks, the weeks well before them)."""
    return ([*_titles(word), *_everyday()], _everyday())


def _themes(recent_extra, earlier_word):
    return [
        theme.term
        for theme in find_season_themes(
            recent=[*recent_extra, *_everyday()],
            baseline=_everyday(),
            earlier_years=[_earlier_year(earlier_word), _earlier_year(earlier_word)],
        )
    ]


def test_user_given_a_word_rising_now_that_also_rose_in_earlier_years_when_looking_for_the_season_then_it_is_the_theme():
    """User Given many different stories this week mention a word that also rose in the same weeks of earlier years When looking for the season theme Then that word is offered and the everyday words are not."""
    themes = _themes(_titles("耶誕"), "耶誕")

    assert themes[0] == "耶誕"
    assert not any(theme in "道路施工進度說明會" for theme in themes)


def test_user_given_a_word_that_is_new_this_year_when_looking_for_the_season_then_it_is_not_a_theme():
    """User Given a word floods this week's news but did not rise in the same weeks of earlier years When looking for the season theme Then it is not treated as a season."""
    assert "火星" not in _themes(_titles("火星"), "耶誕")


def test_user_given_one_story_retold_many_times_when_looking_for_the_season_then_it_is_not_a_theme():
    """User Given one yearly happening is retold by many articles in nearly the same words When looking for the season theme Then it is not treated as a theme of many stories."""
    retold = [f"央行升息半碼決議出爐第{index}報" for index in range(12)]
    earlier = ([*retold, *_everyday()], _everyday())

    themes = find_season_themes(
        recent=[*retold, *_everyday()], baseline=_everyday(), earlier_years=[earlier, earlier]
    )

    assert themes == []


def test_user_given_no_history_for_an_earlier_year_when_looking_for_the_season_then_nothing_is_claimed():
    """User Given the news store does not reach back to an earlier year When looking for the season theme Then no theme is claimed."""
    themes = find_season_themes(
        recent=[*_titles("耶誕"), *_everyday()],
        baseline=_everyday(),
        earlier_years=[_earlier_year("耶誕"), ([], [])],
    )

    assert themes == []


def _article(title, *, hours_ago=1, url="https://news.example.test/a", source="Outlet A"):
    return {
        "title": title,
        "keyword": "",
        "created_at": NOW - timedelta(hours=hours_ago),
        "url": url,
        "source": source,
    }


def test_user_given_a_season_theme_when_picking_its_article_then_it_is_a_recent_traceable_happening_about_that_theme():
    """User Given this week's theme and a mix of articles When an article is picked for the theme Then it is a recent traceable happening whose headline names the theme."""
    themes = find_season_themes(
        recent=[*_titles("耶誕"), *_everyday()],
        baseline=_everyday(),
        earlier_years=[_earlier_year("耶誕"), _earlier_year("耶誕")],
    )
    wanted = _article("板橋耶誕市集開幕")
    rows = [
        wanted,
        _article("網友回憶耶誕往事"),
        _article("台中耶誕市集開幕", hours_ago=24 * 6),
        _article("高雄耶誕市集開幕", url=""),
        _article("嘉義耶誕市集開幕", source=""),
        _article("一般道路市集開幕"),
    ]

    picks = [
        select_season_article(rows, themes, reference_time=NOW, rng=random.Random(seed))
        for seed in range(20)
    ]

    assert all(pick.selected is wanted for pick in picks)
    assert all(pick.reason == "season_theme" for pick in picks)
    assert all(pick.evidence["season_theme"] == "耶誕" for pick in picks)


def test_user_given_no_article_about_the_theme_when_picking_then_nothing_is_forced():
    """User Given a theme with no recent article about it When an article is picked for the theme Then none is returned."""
    themes = find_season_themes(
        recent=[*_titles("耶誕"), *_everyday()],
        baseline=_everyday(),
        earlier_years=[_earlier_year("耶誕"), _earlier_year("耶誕")],
    )

    assert select_season_article(
        [_article("一般道路市集開幕")], themes, reference_time=NOW, rng=random.Random(0)
    ) is None


def test_user_given_unrelated_stories_that_share_one_phrase_when_selecting_hot_news_then_they_do_not_become_one_event():
    """User Given three publishers report unrelated happenings that only share one phrase When selecting hot news Then they are not counted as one hot event."""
    stories = (
        ("台中男子返家途中失聯，家屬盼民眾協尋", "媽祖廟前最後身影曝光", "A"),
        ("屏東信眾百年慶典活動登場，糕餅業者趕製平安龜", "媽祖廟香火鼎盛", "B"),
        ("台北高中生研究石雕獲科展首獎，校方公布得獎名單", "媽祖廟成為題材", "C"),
    )

    def row(title, source, age):
        return {
            "title": title,
            "keyword": "",
            "source": source,
            "url": f"https://news.example.test/{source}",
            "created_at": NOW - age,
        }

    today = [
        row(f"{body}，{phrase}", source, timedelta(hours=index))
        for index, (body, phrase, source) in enumerate(stories)
    ]
    # Older coverage of each story's own words, so the shared phrase is only a part of each headline.
    older = [row(body, source, timedelta(days=10)) for body, _, source in stories]

    decision = select_news_candidate([*today, *older], rng=random.Random(0), reference_time=NOW)

    assert decision.reason == "regular_fallback"


FESTIVE = {
    "title": "板橋耶誕市集開幕",
    "keyword": "市集",
    "content": "板橋耶誕市集今天開幕，攤位販售手作飾品。",
    "url": "https://news.example.test/a",
    "source": "Outlet A",
    "season_theme": "耶誕",
}
ORDINARY = {**FESTIVE, "season_theme": ""}


def _asked(write, news_context):
    """Everything the writer was asked; its answer is irrelevant here, so it may be refused."""
    manager = ScriptedLLMManager([{"prompt": "x"}], repeat_last=True)
    try:
        write(PromptClient(mode="llm", manager=manager), manager, news_context)
    except Exception:
        assert manager.text_model.requests, "the writer was never asked"
    return "\n".join(
        str(message.get("content"))
        for message in manager.text_model.requests[0]["messages"]
    )


def _scene(client, manager, news_context):
    LLMPromptEngine(mode="llm", manager=manager).generate_autonomous_scene_prompt(
        character="Kirby",
        style="anime",
        media_type="image",
        news_context=news_context,
        news_grounding_required=True,
    )


def _image_set(client, manager, news_context):
    LLMPromptEngine(mode="llm", manager=manager).expand_goal(
        GoalRequest(
            prompt="Kirby at a market",
            media_type="image",
            constraints={"character": "Kirby", "news_context": news_context, "news_driven": True},
        ),
        "anime",
        [],
    )


def _fusion(client, manager, news_context):
    generate_news_fusion_story(
        client,
        character="Kirby",
        character_profile="a round pink hero",
        news_context=news_context,
        beat_count=3,
        style="anime",
    )


def _intruder(client, manager, news_context):
    generate_real_world_intruder_story(
        client, character="Kirby", character_profile="a round pink hero", news_context=news_context
    )


def _sprite(client, manager, news_context):
    build_dynamic_sprite_motion_plan(
        client,
        GoalRequest(
            prompt="Kirby waves",
            media_type="game_sprite",
            constraints={"character": "Kirby", "news_context": news_context},
        ),
    )


@pytest.mark.parametrize("write", [_scene, _image_set, _fusion, _intruder, _sprite])
def test_user_given_a_season_article_when_the_scene_is_written_then_the_writer_is_told_to_keep_the_season_visible(write):
    """User Given an article picked for a season theme When a scene is written from it Then the writer is asked to make that season visible, and an ordinary article asks for nothing extra."""
    clause = season_theme_clause(FESTIVE)

    assert "耶誕" in clause
    assert season_theme_clause(ORDINARY) == ""
    assert clause in _asked(write, FESTIVE)
    assert clause not in _asked(write, ORDINARY)


def test_user_given_a_season_article_when_a_series_material_card_is_drawn_from_it_then_the_season_is_asked_for():
    """User Given a series is inspired by a season article When the material card is requested Then the season stays part of what is asked."""
    _, asked = build_news_material_prompts(FESTIVE)
    _, ordinary = build_news_material_prompts(ORDINARY)

    assert season_theme_clause(FESTIVE) in asked
    assert season_theme_clause(FESTIVE) not in ordinary


class _Roll(random.Random):
    """A real random source whose first theme roll is fixed by the scenario."""

    def __init__(self, value):
        super().__init__(0)
        self._first = value

    def random(self):
        if self._first is None:
            return super().random()
        value, self._first = self._first, None
        return value


def test_user_given_the_configured_news_store_when_a_run_draws_the_season_then_the_article_names_its_theme():
    """User Given a configured news store during a season When a run draws the season theme Then the article is traceable and names it, and a run that draws ordinary news carries no theme."""
    service = NewsContextService()
    if not service.is_configured():
        pytest.skip("MySQL news credentials are not configured.")

    themed = service.select_news(random_source=_Roll(0.0))
    ordinary = service.select_news(random_inspiration=True, random_source=_Roll(SEASON_THEME_SHARE))

    assert ordinary.season_theme == ""
    if themed.selection_reason != "season_theme":
        pytest.skip("The news store shows no season theme this week.")
    assert themed.season_theme in themed.title
    assert themed.to_dict()["season_theme"] == themed.season_theme
    assert themed.url.startswith("http") and themed.source
    assert themed.content
