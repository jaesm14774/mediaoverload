import pytest

from agentic.runtime.serial_story import (
    NewsMaterial,
    build_news_material_prompts,
    build_serial_story_prompts,
    parse_news_material,
)

BRIDGE_MATERIAL = NewsMaterial(place="河邊的小橋", thing="一排木板", action="一塊一塊釘回去")

WAREHOUSE_SALE_NEWS = {
    "title": "Warehouse store day-seven sale: premium beef pack and a small computer on discount",
    "keyword": "warehouse store;sale;beef",
    "source": "Example Daily",
    "url": "https://news.example.test/sale",
    "created_at": "2026-10-24 09:00:00",
    "content": "Shoppers push carts down the aisles for the one-day beef special.",
}


def test_user_given_a_material_answer_with_an_empty_line_when_it_is_parsed_then_it_fails_instead_of_inventing_the_missing_line():
    """User Given an extractor answer whose place line is empty When it is parsed Then parsing fails loudly and the story is not written from a half-empty card."""
    with pytest.raises(ValueError, match="素材"):
        parse_news_material("場所：\n東西：推車\n動作：排隊")


def test_user_given_an_extractor_answer_with_list_or_bold_markup_when_it_is_parsed_then_the_fields_still_come_back():
    """User Given the extractor decorated its three lines with bullets or bold labels When it is parsed Then place, object and action are still read."""
    material = parse_news_material("- **場所**：大型倉庫賣場\n- **東西**：一輛推車\n* 動作：排隊")

    assert material == NewsMaterial(place="大型倉庫賣場", thing="一輛推車", action="排隊")


def test_user_given_random_news_inspiration_has_no_eligible_source_when_building_a_story_prompt_then_it_fails_without_improvising():
    """User Given random-news inspiration is enabled but no source was selected When building the story prompt Then generation stops instead of silently switching to improvisation."""
    with pytest.raises(ValueError, match="(?i)none"):
        build_serial_story_prompts("A little robot repairs a garden.", None, news_mode="random")


def test_user_given_news_mode_none_when_a_material_card_is_supplied_then_the_story_request_is_refused():
    """User Given the creator chose no news inspiration When a material card is still supplied Then the story prompt is not built."""
    with pytest.raises(ValueError, match="none"):
        build_serial_story_prompts("A lighthouse keeper.", BRIDGE_MATERIAL, news_mode="none")


def test_user_given_a_news_item_without_a_traceable_source_when_the_material_card_is_requested_then_it_is_refused():
    """User Given a news item missing its publisher or link When the material card is requested Then it fails instead of using an untraceable article."""
    untraceable = {**WAREHOUSE_SALE_NEWS, "url": ""}

    with pytest.raises(ValueError, match="title, publisher, and article URL"):
        build_news_material_prompts(untraceable)


def test_user_given_a_news_inspired_series_with_recent_themes_when_its_prompts_are_built_then_the_idea_card_article_and_themes_reach_the_writers():
    """User Given a creator idea, a news item, its material card and recent series themes When the material and story prompts are built Then the article reaches the extractor, the idea and card reach the story writer, and both see the recent themes."""
    recent = ["《鏡中星花》｜舊玻璃溫室｜巨幅鏡子"]
    _, material_user = build_news_material_prompts(WAREHOUSE_SALE_NEWS, recent_themes=recent)
    _, story_user = build_serial_story_prompts(
        "A tiny lighthouse keeper helps a lost cloud find the sea.", BRIDGE_MATERIAL,
        news_mode="random", character_name="Kirby", complexity="cinematic", recent_themes=recent,
    )

    assert WAREHOUSE_SALE_NEWS["title"] in material_user
    assert "A tiny lighthouse keeper helps a lost cloud find the sea." in story_user
    assert all(line in story_user for line in (BRIDGE_MATERIAL.place, BRIDGE_MATERIAL.thing, BRIDGE_MATERIAL.action))
    assert "鏡中星花" in material_user and "鏡中星花" in story_user



def test_user_given_a_character_with_a_known_ability_when_its_series_is_written_then_the_story_writer_knows_what_it_looks_like_and_can_do():
    """User Given a chosen character whose library entry lists its look and ability When the story is requested Then the writer receives both, so the story can turn on something only this character can do."""
    _, prompt = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Nubb",
        character_look="a round moss-green creature with two stubby horns",
        character_ability="puffs up like a balloon and floats",
    )

    assert "a round moss-green creature with two stubby horns" in prompt
    assert "puffs up like a balloon and floats" in prompt


def test_user_given_reasons_the_creator_wrote_for_turning_earlier_work_down_when_a_new_series_is_written_then_the_writer_reads_them():
    """User Given the creator recently turned serial work down and said why When a new series is requested Then the writer receives those reasons."""
    _, prompt = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Nubb", refusal_notes=["整集都在等"]
    )

    assert "整集都在等" in prompt
