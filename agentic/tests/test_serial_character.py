
from agentic.runtime.serial_character import (
    build_serial_character_prompts,
)


class TextModel:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages = []
        self.options = {}

    def chat_completion(self, messages, **kwargs):
        self.messages = messages
        self.options = kwargs
        return self.response


def test_user_given_character_preferences_when_drafting_a_card_then_the_preferences_and_approved_story_shape_the_readable_character_proposal():
    """User Given an approved story and character preferences When drafting a character card Then the prompt uses both, describes continuity anchors, and requests readable prose."""
    system_prompt, user_prompt = build_serial_character_prompts(
        approved_story="The keeper helps a lost cloud return to the sea.",
        user_preferences="主角是年輕的海豹郵差，勇敢但有點迷糊。",
    )

    assert "The keeper helps a lost cloud return to the sea." in user_prompt
    assert "年輕的海豹郵差" in user_prompt
    assert "外觀" in user_prompt
    assert "跨集固定" in system_prompt
    assert "外觀錨點" in system_prompt


def test_user_given_no_character_preferences_when_drafting_a_card_then_the_model_is_asked_to_invent_a_story_fitting_character():
    """User Given an approved story and no character preferences When drafting a character card Then the model invents an original protagonist that serves the story."""
    _, user_prompt = build_serial_character_prompts(
        approved_story="A clockmaker restores the town's lost seasons.",
        user_preferences="",
    )

    assert "沒有提供角色偏好" in user_prompt
    assert "自行創作" in user_prompt
    assert "外觀" in user_prompt


def test_user_given_a_simple_card_when_drafting_then_the_character_carries_a_standing_want_that_outlives_any_single_episode():
    """User Given a simple-mode character card When it is drafted Then the card asks for a standing want that later episodes can keep pursuing, not a plan for one episode's action."""
    _, user_prompt = build_serial_character_prompts(
        approved_story="The keeper helps a lost cloud return to the sea.",
        user_preferences="",
        complexity="simple",
    )

    assert "一直想要" in user_prompt
    assert "這集會怎麼行動" not in user_prompt


def test_user_given_a_series_costume_when_the_card_is_requested_then_it_must_be_big_enough_to_show_in_the_picture_without_hiding_the_face():
    """User Given a story that needs a series costume When the character card is requested Then the designer is told to use a large, commonly named item in a colour that stands out from the body, to say where it is worn, and never to cover the face, because a small or tight item gets dropped by the image model."""
    system_prompt, _ = build_serial_character_prompts(approved_story="工作室裡的追逐。", character_name="Kirby")

    assert "大件" in system_prompt and "常見的名稱" in system_prompt
    assert "對比" in system_prompt and "穿戴在哪個部位" in system_prompt
    assert "不可遮住臉" in system_prompt


def test_user_given_a_story_with_a_protagonist_weakness_when_the_card_is_requested_then_the_habit_on_the_card_is_that_weakness_and_says_how_it_costs_them():
    """User Given an approved story that names the protagonist's weakness When a simple or cinematic character card is requested Then the card's habit must be that same weakness, with one sentence on how it costs the protagonist."""
    for complexity in ("simple", "cinematic"):
        _, user_prompt = build_serial_character_prompts(
            approved_story="主角弱點：看到亮的東西就先衝過去。",
            complexity=complexity,
        )

        assert "主角弱點" in user_prompt
        assert "吃虧" in user_prompt


def test_user_given_an_approved_story_and_protagonist_when_recurring_characters_are_proposed_then_the_prompt_only_extracts_what_the_story_wrote_and_forbids_the_protagonists_name():
    """User Given an approved story and protagonist card When recurring characters are proposed Then the prompt shows both, lets the answer be empty, restricts it to characters the story already names, and tells the writer not to reuse the protagonist."""
    from agentic.runtime.serial_character import build_serial_companion_proposal_prompts

    _, user_prompt = build_serial_companion_proposal_prompts(
        approved_story="Kirby wonders where the star candy comes from. 常駐角色：小明，戴草帽的青年。",
        approved_character="Kirby is a round pink creature.",
        protagonist_name="Kirby",
    )

    assert "小明" in user_prompt
    assert "round pink creature" in user_prompt
    assert "空清單" in user_prompt
    assert "故事已經寫出名字" in user_prompt
    assert "不可以是 Kirby" in user_prompt


def test_user_given_a_story_that_names_its_recurring_characters_when_they_are_proposed_then_the_names_are_kept_exactly_as_the_story_writes_them():
    """User Given a story that names its recurring characters When they are proposed Then the prompt demands the story's own names, untranslated and unrewritten, so the cast the reviewer approved is the cast shown in the video."""
    from agentic.runtime.serial_character import build_serial_companion_proposal_prompts

    _, user_prompt = build_serial_companion_proposal_prompts(
        approved_story="常駐角色：班迪·瓦多魯迪，圓滾滾的藍色小人。",
        approved_character="Kirby is a round pink creature.",
        protagonist_name="Kirby",
    )

    assert "名字必須與故事裡寫的完全一致" in user_prompt
    assert "不翻譯" in user_prompt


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


def test_user_given_a_recurring_character_when_its_identity_image_prompt_is_built_then_it_shows_only_that_character_in_the_series_style():
    """User Given a recurring character and the series style When its identity image prompt is built Then it asks for one centred character in that style and never mentions the protagonist."""
    from agentic.runtime.serial_character import build_serial_companion_reference_prompt

    prompt = build_serial_companion_reference_prompt(
        name="小明", appearance="戴草帽的青年", style_direction="蠟筆手繪"
    )

    assert "小明" in prompt and "戴草帽的青年" in prompt and "蠟筆手繪" in prompt
    assert "只畫一個角色" in prompt
    assert "Kirby" not in prompt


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


def test_user_given_any_kind_of_protagonist_when_the_character_card_is_requested_then_the_designer_is_not_told_the_protagonist_is_an_animal_cartoon_or_kirby():
    """User Given a protagonist who is a fictional person, an object or any existing character When the card is requested Then the designer keeps that character's own silhouette and colours without being told to draw an animation, a Kirby, or an animal ('牠')."""
    for protagonist in ("Kirby", "一位年邁的茶館老闆", "一台舊洗衣機"):
        system_prompt, user_prompt = build_serial_character_prompts(
            approved_story="第 1 集：主角出門辦一件小事。", character_name=protagonist,
        )
        prompt = system_prompt + user_prompt

        assert protagonist in user_prompt
        assert "動畫" not in prompt
        assert "卡比" not in prompt
        assert "牠" not in prompt
        assert "輪廓" in system_prompt and "主色" in system_prompt


def test_user_given_any_recurring_character_when_the_companion_and_identity_prompts_are_built_then_they_name_no_medium_and_no_animal_pronoun():
    """User Given a companion proposal and identity-image requests When the prompts are built Then the companion designer names no drawn-animation medium and the identity prompt does not call the character an animal."""
    from agentic.runtime.serial_character import (
        build_serial_character_reference_prompt,
        build_serial_companion_proposal_prompts,
    )

    system_prompt, _ = build_serial_companion_proposal_prompts(
        approved_story="第 2 集：阿福遞出雨傘。", approved_character="主角：李老闆，灰色圍裙。", protagonist_name="李老闆",
    )
    identity = build_serial_character_reference_prompt(
        character_name="李老闆", character_card="角色參考圖提示：\n灰色圍裙的中年男人。", style_direction="soft photographic light",
    )

    assert "動畫" not in system_prompt
    assert "牠" not in identity


def test_user_given_a_protagonist_without_a_face_when_the_card_and_identity_images_are_requested_then_the_designer_is_told_how_to_act_it_without_eyes_or_a_mouth():
    """User Given a protagonist who is an object When the character card and identity image prompts are built Then every prompt that asks for eyes or expression also says what a character without a face does instead, so the designer is never forced to invent a face."""
    from agentic.runtime.serial_character import (
        build_serial_character_reference_prompt,
        build_serial_companion_reference_prompt,
    )

    system_prompt, _ = build_serial_character_prompts(approved_story="第 1 集：洗衣機出門。", character_name="一台舊洗衣機")
    protagonist = build_serial_character_reference_prompt(
        character_name="一台舊洗衣機", character_card="角色參考圖提示：\n銀灰色滾筒洗衣機。", style_direction="soft photographic light",
    )
    companion = build_serial_companion_reference_prompt(name="阿福", appearance="紅色水桶", style_direction="soft photographic light")

    for prompt in (system_prompt, protagonist, companion):
        assert "沒有臉的角色" in prompt


def test_user_given_an_existing_franchise_protagonist_when_drafting_a_series_character_card_then_story_specific_gear_is_required_instead_of_a_bare_stock_look():
    """User Given an approved story and an existing protagonist When the character card and reference image prompts are built Then the designer must add story-fitting bold gear or attire rather than falling back to a bare stock character, and the image prompt emphasizes drawing that signature gear clearly."""
    from agentic.runtime.serial_character import build_serial_character_reference_prompt

    system_prompt, _ = build_serial_character_prompts(
        approved_story="第 1 集：Kirby 在港口吊車旁搶修斷掉的燈籠繩索。",
        character_name="Kirby",
    )
    identity_prompt = build_serial_character_reference_prompt(
        character_name="Kirby",
        character_card="角色參考圖提示：\nKirby 頭戴亮黃色工程安全帽、背著深藍色工具包。",
        style_direction="gouache storybook illustration",
    )

    assert "為這個故事設計的版本" in system_prompt
    assert "專屬造型" in system_prompt
    assert "保留角色乾淨的原貌" not in system_prompt
    assert "亮黃色工程安全帽" in identity_prompt
    assert "不可省略" in identity_prompt


def test_user_given_a_configured_protagonist_when_onboarding_builds_character_preferences_then_canonical_identity_is_preserved_without_forbidding_story_gear():
    """User Given a configured protagonist with a canonical appearance When new-series onboarding builds character preferences Then it preserves the canonical species and colors while requiring story-fitting gear instead of forbidding accessories."""
    from agentic.runtime.serial_character import build_serial_character_preferences

    prefs = build_serial_character_preferences(
        "Kirby",
        "Kirby is a small pink spherical creature with two stubby arms, two red feet, oval eyes, and rosy cheeks.",
    )

    assert "Kirby is a small pink spherical creature" in prefs
    assert "加上新配件" not in prefs
    assert "專屬裝備" in prefs or "專屬造型" in prefs
    assert "符合劇情" in prefs

