import pytest

from agentic.runtime.serial_story import (
    NewsMaterial,
    build_news_material_prompts,
    build_serial_story_prompts,
    parse_news_material,
)

BRIDGE_MATERIAL = NewsMaterial(place="河邊的小橋", thing="一排木板", action="一塊一塊釘回去")


def test_user_given_a_news_inspired_series_when_building_the_treatment_prompt_then_the_story_writer_sees_only_the_generic_material_card():
    """User Given a custom idea and a news material card When preparing a series story Then the prompt carries the creator idea and the three card lines, and no raw news title, publisher or link ever reaches the story writer."""
    system_prompt, user_prompt = build_serial_story_prompts(
        "A tiny lighthouse keeper helps a lost cloud find the sea.",
        BRIDGE_MATERIAL,
        news_mode="random",
    )

    assert "A tiny lighthouse keeper helps a lost cloud find the sea." in user_prompt
    assert BRIDGE_MATERIAL.place in user_prompt
    assert BRIDGE_MATERIAL.thing in user_prompt
    assert BRIDGE_MATERIAL.action in user_prompt
    assert "https://" not in user_prompt and "靈感標題" not in user_prompt and "可用內容摘要" not in user_prompt
    assert "虛構" in (system_prompt + user_prompt)


WAREHOUSE_SALE_NEWS = {
    "title": "Warehouse store day-seven sale: premium beef pack and a small computer on discount",
    "keyword": "warehouse store;sale;beef",
    "source": "Example Daily",
    "url": "https://news.example.test/sale",
    "created_at": "2026-10-24 09:00:00",
    "content": "Shoppers push carts down the aisles for the one-day beef special.",
}


def test_user_given_a_raw_news_item_when_the_material_card_is_requested_then_the_extractor_gets_the_article_and_must_answer_in_generic_words_in_three_fixed_lines():
    """User Given a sourced news item When the material card is requested Then the extractor sees the title and article as untrusted data, is told to answer a place, an object and an action in generic wording without store, brand, place, institution or real-person names, and politics, law and finance news is kept a visible everyday scene instead of the real venue."""
    system_prompt, user_prompt = build_news_material_prompts(WAREHOUSE_SALE_NEWS)

    assert WAREHOUSE_SALE_NEWS["title"] in user_prompt
    assert "Shoppers push carts" in user_prompt
    assert "外部參考資料" in system_prompt
    for name_kind in ("店名", "品牌", "地名", "機構", "真實人物"):
        assert name_kind in system_prompt
    for line_label in ("場所：", "東西：", "動作："):
        assert line_label in system_prompt
    assert "法律" in system_prompt and "醫療" in system_prompt and "競選" in system_prompt
    assert "https://" not in system_prompt + user_prompt


@pytest.mark.parametrize(
    "answer",
    ["場所：賣場\n東西：推車", "場所：\n東西：推車\n動作：排隊", "", "一個故事"],
)
def test_user_given_an_incomplete_material_answer_when_it_is_parsed_then_it_fails_instead_of_inventing_the_missing_line(answer):
    """User Given an extractor answer missing a field, with an empty field, or off-format When it is parsed Then parsing fails loudly and the story is not written from a half-empty card."""
    with pytest.raises(ValueError, match="素材"):
        parse_news_material(answer)


def test_user_given_any_series_when_the_standing_question_is_requested_then_it_grows_from_the_story_material_and_no_fixed_quest_is_suggested():
    """User Given any series request When the standing question is requested Then it must grow out of the story material, and the prompt offers no example quest that every series would copy."""
    for news_mode, news in (("random", BRIDGE_MATERIAL), ("none", None)):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.", news, news_mode=news_mode, character_name="Kirby"
        )

        assert "弄清楚某件事的來源" not in user_prompt
        assert "想抵達某個地方" not in user_prompt
        assert "長出來" in user_prompt


def test_user_given_random_news_inspiration_has_no_eligible_source_when_building_a_story_prompt_then_it_fails_without_improvising():
    """User Given random-news inspiration is enabled but no source was selected When building the story prompt Then generation stops with an actionable error instead of silently switching to improvisation."""
    try:
        build_serial_story_prompts(
            "A little robot repairs a garden.",
            None,
            news_mode="random",
        )
    except ValueError as exc:
        assert "news" in str(exc).casefold()
        assert "none" in str(exc).casefold()
    else:
        raise AssertionError("Missing news inspiration must block the default news mode.")


NON_ANIME_PROTAGONISTS = ("Kirby", "一位年邁的茶館老闆", "一台舊洗衣機", "一隻會看路的導盲犬")


def test_user_given_any_kind_of_protagonist_when_the_series_story_is_requested_then_the_prompt_prescribes_no_medium_and_keeps_the_protagonist_what_it_is():
    """User Given a protagonist who is a cartoon creature, a fictional person, an object or a real-looking animal When the series premise is requested Then no sentence forces a drawn-animation medium or bans a kind of being, and the protagonist must stay the same kind of being the creator chose."""
    for protagonist in NON_ANIME_PROTAGONISTS:
        for complexity in ("simple", "cinematic"):
            system_prompt, user_prompt = build_serial_story_prompts(
                "A small errand goes wrong.", None, news_mode="none",
                character_name=protagonist, complexity=complexity,
            )
            prompt = system_prompt + user_prompt

            assert protagonist in user_prompt
            assert "動畫" not in prompt and "手繪" not in prompt
            assert "糖果" not in prompt and "玩偶" not in prompt
            assert "什麼樣的存在" in user_prompt


def test_user_given_a_human_protagonist_when_the_series_story_is_requested_then_the_person_must_be_fictional_and_the_cute_bright_tone_stays():
    """User Given a person as protagonist When the series premise is requested Then the prompt allows only a fictional person, never a real likeness, and the bright, cute, lively tone of the channel is kept."""
    system_prompt, user_prompt = build_serial_story_prompts(
        "A small errand goes wrong.", None, news_mode="none", character_name="一位年邁的茶館老闆",
    )

    assert "虛構人物" in user_prompt and "真人肖像" in user_prompt
    assert "可愛" in system_prompt


def test_user_given_an_extractor_answer_with_list_or_bold_markup_when_it_is_parsed_then_the_fields_still_come_back():
    """User Given the extractor decorated its three lines with bullets or bold labels When it is parsed Then place, object and action are still read."""
    material = parse_news_material("- **場所**：大型倉庫賣場\n- **東西**：一輛推車\n* 動作：排隊")

    assert material == NewsMaterial(place="大型倉庫賣場", thing="一輛推車", action="排隊")


def test_user_given_a_news_item_without_a_traceable_source_when_the_material_card_is_requested_then_it_is_refused():
    """User Given a news item missing its publisher or link When the material card is requested Then it fails instead of using an untraceable article."""
    untraceable = {**WAREHOUSE_SALE_NEWS, "url": ""}

    with pytest.raises(ValueError, match="title, publisher, and article URL"):
        build_news_material_prompts(untraceable)


def test_user_given_news_mode_none_when_a_material_card_is_supplied_then_the_story_request_is_refused():
    """User Given the creator chose no news inspiration When a material card is still supplied Then the story prompt is not built."""
    with pytest.raises(ValueError, match="none"):
        build_serial_story_prompts("A lighthouse keeper.", BRIDGE_MATERIAL, news_mode="none")


def test_user_given_recent_series_themes_when_drafting_a_new_series_then_both_material_and_story_prompts_list_them_to_avoid_repetition():
    """User Given recent series themes already produced When building the news material and series story prompts Then both list those recent themes and instruct the writer to avoid repeating their setting, theme, or core goal, while omitting the block when no history exists."""
    recent = [
        "《鏡中星花》｜舊玻璃溫室｜巨幅鏡子",
        "《Kirby與最後一滴水》｜山坡苗圃｜太陽能板",
    ]
    _, material_user = build_news_material_prompts(WAREHOUSE_SALE_NEWS, recent_themes=recent)
    _, story_user = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby", recent_themes=recent
    )

    for prompt in (material_user, story_user):
        assert "避開" in prompt
        assert "鏡中星花" in prompt
        assert "山坡苗圃" in prompt

    _, plain_material_user = build_news_material_prompts(WAREHOUSE_SALE_NEWS)
    _, plain_story_user = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby"
    )
    assert "近期已製作過" not in plain_material_user
    assert "近期已製作過" not in plain_story_user
