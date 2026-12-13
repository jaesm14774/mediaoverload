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


def test_user_given_any_complexity_when_the_series_story_is_requested_then_it_is_a_micro_drama_with_a_standing_question_that_the_last_of_seven_episodes_closes():
    """User Given a series request at either complexity When its treatment prompt is built Then the writer is asked for a standing question small enough to close within seven 30-40 second episodes, per-episode hooks before that, and a final episode that closes it, so the whole series stays under five minutes."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.",
            None,
            news_mode="none",
            character_name="Kirby",
            complexity=complexity,
        )

        assert "連續劇" in user_prompt
        assert "長期懸念" in user_prompt
        assert "鉤子" in user_prompt
        assert "全劇共 7 集" in user_prompt
        assert "不到五分鐘" in user_prompt
        assert "第 7 集" in user_prompt and "收束" in user_prompt
        assert "第 8 集" in user_prompt
        assert "不寫結局" not in user_prompt


def test_user_given_a_series_request_when_the_route_is_planned_then_each_episode_is_the_consequence_of_the_last_and_a_small_cast_may_recur():
    """User Given a series request When the episode route is planned Then the first few episodes are laid out as a causal chain (therefore or but, never meanwhile), each changing one visible thing, and up to two recurring characters are allowed."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.",
            None,
            news_mode="none",
            character_name="Kirby",
            complexity=complexity,
        )

        assert "前三集" in user_prompt
        assert "場景" in user_prompt and "動作" in user_prompt
        assert "因此" in user_prompt and "但是" in user_prompt
        assert "看得見的改變" in user_prompt
        assert "每集約 30 秒" in user_prompt


def test_user_given_a_series_request_when_the_route_is_planned_then_the_protagonist_has_a_weakness_that_costs_them_once_and_changes_their_approach():
    """User Given a series request at either complexity When the treatment prompt is built Then the protagonist gets one visible weakness, one episode between the fourth and sixth where the long question pushes back and that weakness costs something visible, and a different approach in the episode after, without handing the writer a list of example costs."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.",
            None,
            news_mode="none",
            character_name="Kirby",
            complexity=complexity,
        )

        assert "主角的弱點" in user_prompt
        assert "第 4 到第 6 集" in user_prompt and "（受挫集）" in user_prompt
        assert "看得見的代價" in user_prompt
        assert "和之前不同的做法" in user_prompt
        assert "弄丟東西" not in user_prompt


def test_user_given_a_series_request_when_the_finale_is_asked_for_then_it_is_a_route_line_the_last_episode_can_be_planned_from():
    """User Given a series request When the treatment prompt asks how the finale closes the series Then it asks for the same one-line "第 7 集：…" form as the other episodes, so the last episode's plan receives its own step."""
    _, user_prompt = build_serial_story_prompts("A lighthouse keeper.", None, news_mode="none", character_name="Kirby")

    assert "「第 7 集：" in user_prompt


def test_user_given_a_series_request_when_the_story_and_its_episode_plan_are_requested_then_both_arrange_movement_and_stillness_by_the_same_rule():
    """User Given a series request at either complexity When the treatment prompt and a later episode plan are built Then both are held to one pacing rule, where events decide when the character makes a big move and when it holds still and acts, and neither is told to keep travelling or moving all the way through."""
    from agentic.runtime.serial_episode_plan import BIG_MOVEMENT_RULE, PACING_RULE, build_serial_episode_outline_prompts

    assert "至少有一個大動作時刻和一段停住的演戲時刻" in PACING_RULE
    assert "不套固定順序" in PACING_RULE
    assert BIG_MOVEMENT_RULE in PACING_RULE
    assert "主角自己發力" in BIG_MOVEMENT_RULE and "滑行" in BIG_MOVEMENT_RULE
    assert "外力" in BIG_MOVEMENT_RULE and "引出的反應" in BIG_MOVEMENT_RULE
    assert "兩秒以內" in PACING_RULE and "只接在造成它的動作之後" in PACING_RULE
    for complexity in ("simple", "cinematic"):
        system_prompt, story_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.", None, news_mode="none", character_name="Kirby", complexity=complexity,
        )
        _, outline_prompt = build_serial_episode_outline_prompts(
            approved_story="A keeper chases a cloud.", approved_character="A keeper.",
            episode_number=2, episode_topic="The pier", complexity=complexity,
        )

        assert PACING_RULE in story_prompt and PACING_RULE in outline_prompt
        assert "移動一大段距離" not in story_prompt
        assert "每一集的主要動作都要是" not in story_prompt
        assert "動感十足" not in system_prompt


def test_user_given_a_news_card_with_a_small_gesture_when_the_series_premise_is_requested_then_the_gesture_only_starts_episode_one_while_place_and_object_anchor_the_first_three():
    """User Given a news material card whose action is a small gesture When the series premise is requested Then the place and object must still carry the fixed setting and the first three episodes, but the card's action is only what sets episode one off and is not replayed as every episode's action."""
    _, user_prompt = build_serial_story_prompts("", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby")

    assert "固定場景和前三集都要用上素材裡的場所和東西" in user_prompt
    assert "只當第 1 集的起因" in user_prompt
    assert "之後的集數不必重做" in user_prompt
    assert "場所、東西和動作。" not in user_prompt


def test_user_given_a_series_request_when_building_story_prompt_then_objects_behave_logically_without_forced_slapstick_clowning():
    """User Given a series request When building the treatment prompt Then the writer is required to respect natural object logic and smart, charming storytelling rather than forcing mindless slapstick clowning."""
    system_prompt, user_prompt = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby"
    )
    combined = system_prompt + "\n" + user_prompt
    assert "常識與物性" in combined
    assert "不可逆" in combined
    assert "耍寶" in combined


def test_user_given_any_episode_when_the_story_and_its_plan_are_requested_then_the_clip_opens_with_the_hero_already_going_after_the_goal():
    """User Given a series request and any episode at either complexity When the treatment and the episode plan prompts are built Then both carry the same opening rule: from the first second the hero is already acting on the episode's goal with a big movement, never standing, waving or waiting for something to happen to them."""
    from agentic.runtime.serial_episode_plan import OPENING_RULE, build_serial_episode_outline_prompts

    assert "第一秒時主角已經在對本集目標動手" in OPENING_RULE
    assert "揮手" in OPENING_RULE and "等著事情發生" in OPENING_RULE
    _, story_prompt = build_serial_story_prompts("", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby")
    assert OPENING_RULE in story_prompt
    assert "場景施加" not in story_prompt
    for complexity in ("simple", "cinematic"):
        for number in (1, 3):
            _, outline_prompt = build_serial_episode_outline_prompts(
                approved_story="A keeper chases a cloud.", approved_character="A keeper.",
                episode_number=number, episode_topic="The pier", complexity=complexity, beat_count=3,
            )
            assert OPENING_RULE in outline_prompt
            assert "場景施加" not in outline_prompt


def test_user_given_any_episode_when_it_is_planned_then_a_viewer_can_see_what_the_hero_wants_without_reading_anything():
    """User Given a series request and any episode at either complexity When the treatment and the episode plan prompts are built Then both require the hero to try for the goal with their own body, the trouble to come out of that try, the wanted thing to be beside the hero at a comparable size, and the result of the try to be visible."""
    from agentic.runtime.serial_episode_plan import ATTEMPT_RULE, build_serial_episode_outline_prompts

    assert "用自己的身體直接對目標物" in ATTEMPT_RULE
    assert "麻煩是這次嘗試引出的結果" in ATTEMPT_RULE
    assert "大小相對主角" in ATTEMPT_RULE
    assert "成了還是沒成" in ATTEMPT_RULE
    _, story_prompt = build_serial_story_prompts("", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby")
    assert ATTEMPT_RULE in story_prompt
    for complexity in ("simple", "cinematic"):
        _, outline_prompt = build_serial_episode_outline_prompts(
            approved_story="A keeper chases a cloud.", approved_character="A keeper.",
            episode_number=1, episode_topic="The pier", complexity=complexity, beat_count=3,
        )
        assert ATTEMPT_RULE in outline_prompt


def test_user_given_a_story_that_needs_no_sidekick_when_the_series_is_drafted_then_the_cast_slot_is_optional_and_never_filled_by_the_protagonist():
    """User Given any story complexity When the series premise is requested Then recurring characters are optional, each one must earn a job in the plot, "none" is a stated acceptable answer, and the protagonist is never counted as one, so the cast size comes from the story and not from the size of an empty slot."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.",
            None,
            news_mode="none",
            character_name="Kirby",
            complexity=complexity,
        )

        assert "常駐角色不是必填" in user_prompt
        assert "寫「無」" in user_prompt
        assert "主角也不算常駐角色" in user_prompt
        assert "做了什麼推進劇情" in user_prompt


WAREHOUSE_SALE_NEWS = {
    "title": "Warehouse store day-seven sale: premium beef pack and a small computer on discount",
    "keyword": "warehouse store;sale;beef",
    "source": "Example Daily",
    "url": "https://news.example.test/sale",
    "created_at": "2026-10-24 09:00:00",
    "content": "Shoppers push carts down the aisles for the one-day beef special.",
}


def test_user_given_a_news_material_card_when_the_series_premise_is_requested_then_the_writer_builds_the_fixed_setting_and_first_episodes_from_it():
    """User Given a news material card When the series premise is requested Then the writer is told to carry the card's place, object and action into the fixed setting and the first episodes, the reported event is never the premise, and the creator's own direction outranks the card."""
    _, user_prompt = build_serial_story_prompts("", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby")

    assert "固定場景" in user_prompt and "前三集" in user_prompt
    assert "不可把新聞事件本身當成故事前提" in user_prompt
    assert "創作者的方向為主" in user_prompt
    _, no_news_prompt = build_serial_story_prompts("A lighthouse keeper.", None, news_mode="none", character_name="Kirby")
    assert BRIDGE_MATERIAL.place not in no_news_prompt
    assert "新聞素材（已改成一般說法" not in no_news_prompt and "固定場景、第 1 集的場景" not in no_news_prompt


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


def test_user_given_a_well_formed_material_answer_when_it_is_parsed_then_the_three_fields_come_back_clean():
    """User Given the extractor's three-line answer, with surrounding noise and either colon style When it is parsed Then place, object and action come back trimmed."""
    material = parse_news_material("好的：\n場所：  大型倉庫賣場\n東西:一輛裝滿紙箱的推車\n動作：排隊搶最後一箱\n")

    assert material == NewsMaterial(place="大型倉庫賣場", thing="一輛裝滿紙箱的推車", action="排隊搶最後一箱")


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


def test_user_given_any_story_complexity_when_building_the_system_prompt_then_the_story_must_be_a_visible_physical_animation_not_a_procedural_drama():
    """User Given a cinematic or simple request When the system prompt is built Then both tell the writer to keep the plot visual and out of legal, tax or paperwork drama."""
    for complexity in ("simple", "cinematic"):
        system_prompt, _ = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.",
            None,
            news_mode="none",
            complexity=complexity,
        )

        assert "身體動作" in system_prompt and "有動有靜" in system_prompt
        assert "法律" in system_prompt and "稅務" in system_prompt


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


def test_user_given_a_seven_episode_series_when_the_story_is_requested_then_it_must_write_a_step_for_every_episode_and_name_the_recurring_characters_in_them():
    """User Given any story complexity When the series premise is requested Then the writer must lay out the first three episodes, a milestone for episodes four to six that only moves the standing question forward, and the finale, naming each recurring character in the steps where they act, so the middle of the series is planned instead of improvised."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_story_prompts(
            "A lighthouse keeper helps a lost cloud.", None, news_mode="none",
            character_name="Kirby", complexity=complexity,
        )

        assert "第 4 到第 6 集" in user_prompt
        assert "里程碑" in user_prompt
        assert "不可解開長期懸念" in user_prompt
        assert "出場的集數寫出名字" in user_prompt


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


def test_user_given_a_news_article_when_material_and_story_prompts_are_built_then_they_prioritize_watchability_fresh_escalations_and_ban_unneeded_bystanders():
    """User Given a news article and a series request When the news material card and series story prompts are built Then both prioritize watchability, expressive exaggeration, and fresh per-episode twists without hardcoding specific topics, and forbid repetitive chores or unnamed background bystanders."""
    material_sys, _ = build_news_material_prompts(WAREHOUSE_SALE_NEWS)
    story_sys, story_user = build_serial_story_prompts("A small errand.", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby")

    assert "創意靈感跳板" in material_sys
    assert "不要寫「人們一起…」" in material_sys
    assert "觀賞性" in story_sys
    assert "無關的路人" in story_sys
    assert "禁止七集都在原地重複做同一種動作" in story_user
    for hardcoded_gag in ("布丁", "櫻桃", "邱比特", "衣架"):
        assert hardcoded_gag not in (material_sys + story_sys + story_user)


def test_user_given_a_series_request_when_building_story_and_material_prompts_then_rules_use_abstract_story_principles_without_concrete_prop_blacklists():
    """User Given a news article and a series request When prompts are built Then storytelling relies on abstract principles (emotional stake, evolving per-episode thesis, visual presence) instead of brittle blacklists of specific props."""
    material_sys, _ = build_news_material_prompts(WAREHOUSE_SALE_NEWS)
    story_sys, story_user = build_serial_story_prompts(
        "A small errand.", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby"
    )
    combined = material_sys + "\n" + story_sys + "\n" + story_user
    assert "情感動機" in combined
    assert "視覺存在感" in combined
    assert "獨立主軸" in combined
    for concrete_blacklist in ("透明容器", "微觀零件", "摺紙", "紙片", "票券", "硬幣"):
        assert concrete_blacklist not in combined


def test_user_given_a_series_request_when_building_story_prompt_then_episodes_share_a_recognizable_world_keep_core_target_visibly_affected_and_align_emotions():
    """User Given a series story request When the treatment prompt is built Then the writer keeps episodes inside one recognizable connected world (not unrelated closed rooms), keeps the core target visibly affected on screen, and aligns expressions with the visible situation."""
    story_sys, story_user = build_serial_story_prompts(
        "A small errand.", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby"
    )
    combined = story_sys + "\n" + story_user
    assert "同一個" in combined and "主舞台" in combined
    assert "直接作用" in combined
    assert "表情" in combined and "失控" in combined


def test_user_given_diverse_news_when_extracting_material_and_writing_story_then_prompts_stay_faithful_to_the_news_domain_and_forbid_unrelated_generic_tropes():
    """User Given a sourced news article When the material card and series story prompts are built Then the extractor must keep the news's real domain and object instead of inventing unrelated lyrical metaphors, and the story writer must vary genres directly from the material rather than collapsing into one generic caretaking trope."""
    material_sys, _ = build_news_material_prompts(WAREHOUSE_SALE_NEWS)
    story_sys, _ = build_serial_story_prompts(
        "", BRIDGE_MATERIAL, news_mode="random", character_name="Kirby"
    )

    assert "忠實" in material_sys
    assert "或可自然聯想" not in material_sys
    assert "或可自然轉化" not in material_sys
    assert "改借它的核心衝突" not in material_sys
    assert "不同題材" in story_sys or "截然不同" in story_sys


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

