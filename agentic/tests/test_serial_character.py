def test_user_given_a_companion_proposal_when_it_breaks_a_rule_then_it_is_refused_and_a_valid_one_is_normalised():
    """User Given proposals from the writer When one has too many characters, the protagonist's name, a repeated name or no look Then it is refused, while zero, one or two valid characters are accepted."""
    import pytest

    from agentic.runtime.serial_character import validate_serial_companion_proposal

    story = "常駐角色：小明、甲、乙、丙。\n第 1 集：Kirby 與小明、甲、乙、丙一起找星星糖"
    valid = {"companions": [{"name": " 小明 ", "appearance": "戴草帽的青年"}]}
    assert validate_serial_companion_proposal(valid, protagonist_name="Kirby", story=story) == [
        {"name": "小明", "appearance": "戴草帽的青年"}
    ]
    assert validate_serial_companion_proposal({"companions": []}, protagonist_name="Kirby", story=story) == []
    too_many = {"companions": [{"name": name, "appearance": "外觀"} for name in ("甲", "乙", "丙")]}
    repeated = {"companions": [{"name": "甲", "appearance": "外觀"}, {"name": "甲", "appearance": "外觀"}]}
    protagonist = {"companions": [{"name": "kirby", "appearance": "外觀"}]}
    no_look = {"companions": [{"name": "甲", "appearance": " "}]}
    for payload in (too_many, repeated, protagonist, no_look):
        with pytest.raises(ValueError):
            validate_serial_companion_proposal(payload, protagonist_name="Kirby", story=story)


def test_user_given_a_story_that_wraps_or_recases_a_name_when_the_writer_repeats_it_then_the_proposal_is_still_accepted():
    """User Given a story that writes an English name in different case or across a line break When the writer proposes that same character Then the proposal is accepted, because only a different character should be refused."""
    from agentic.runtime.serial_character import validate_serial_companion_proposal

    story = "常駐角色：Meta\nKnight，深藍斗篷。\n第 2 集：Kirby 遇見  META   KNIGHT"
    proposal = {"companions": [{"name": "meta knight", "appearance": "深藍斗篷"}]}

    assert validate_serial_companion_proposal(proposal, protagonist_name="Kirby", story=story) == [
        {"name": "meta knight", "appearance": "深藍斗篷"}
    ]


def test_user_given_a_recurring_character_the_story_never_gives_an_episode_when_the_writer_proposes_them_then_the_proposal_is_refused():
    """User Given a story that lists two recurring characters but only writes episode steps for one of them When the writer proposes both Then the one with no episode step is refused, so no identity image is made and reviewed for a character who would never appear."""
    import pytest

    from agentic.runtime.serial_character import validate_serial_companion_proposal

    story = "常駐角色：小紙、露露。\n第 1 集：Kirby 遇見小紙\n第 2 集：Kirby 跟著小紙進牆洞"
    both = {"companions": [{"name": "小紙", "appearance": "紙人"}, {"name": "露露", "appearance": "管理員"}]}
    only_cast = {"companions": [{"name": "小紙", "appearance": "紙人"}]}

    assert validate_serial_companion_proposal(only_cast, protagonist_name="Kirby", story=story)[0]["name"] == "小紙"
    with pytest.raises(ValueError, match="露露"):
        validate_serial_companion_proposal(both, protagonist_name="Kirby", story=story)


def test_user_given_a_story_that_names_no_recurring_character_when_the_writer_invents_one_then_the_proposal_is_refused():
    """User Given an approved story whose cast is "none" When the writer still proposes a recurring character the story never named Then the proposal is refused, so a cast can only come from the story the reviewer approved."""
    import pytest

    from agentic.runtime.serial_character import validate_serial_companion_proposal

    story = "常駐角色：無。Kirby 一個人去找會唱歌的星星。"
    invented = {"companions": [{"name": "小明", "appearance": "戴草帽的青年"}]}

    with pytest.raises(ValueError):
        validate_serial_companion_proposal(invented, protagonist_name="Kirby", story=story)


def test_user_given_a_writer_that_sometimes_forgets_the_reference_image_section_when_the_card_is_drafted_then_it_is_asked_again_and_only_a_usable_card_is_kept():
    """User Given a writer whose first card has no reference image section When the card is drafted Then the writer is asked again and the usable card is kept; a writer that never produces one fails loudly instead of saving a card that cannot make reference images."""
    import pytest

    from agentic.runtime.serial_character import draft_character_card

    answers = iter(
        [
            "角色名稱：Kirby\n一直想要：吃",
            "角色名稱：Kirby\n\n參考圖提示：粉紅色圓球，紅腳\n",
        ]
    )
    card = draft_character_card(lambda: next(answers))
    assert "粉紅色圓球" in card

    with pytest.raises(ValueError):
        draft_character_card(lambda: "角色名稱：Kirby")
