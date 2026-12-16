import dataclasses
from pathlib import Path

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.serial_look import serial_series_look
from agentic.runtime.serial_character import build_serial_character_reference_prompt
from character_workflow_helpers import make_character_workflow_request

REPO_ROOT = Path(__file__).resolve().parents[2]
KIRBY_CONFIG = REPO_ROOT / "configs" / "characters" / "kirby.yaml"


LLM_CARD = (
    "**角色卡**\n1. 角色名稱：Kirby (卡比)\n2. 外觀辨識特徵：粉紅色圓球體、紅色小腳\n"
    "3. 性格或習慣：憧憬飛行、好奇地觀察星空變化\n4. 一直想要但還沒得到的東西：飛上天\n\n"
    "**圖片生成器參考圖提示**  \n提示：Kirby，粉紅色圓球體，紅色小腳，全身正面視角。"
)


def test_user_given_a_character_card_when_the_identity_prompt_is_built_then_only_the_visual_prompt_reaches_the_image_model_so_no_card_text_gets_painted():
    """User Given a character card with personality and wishes When the identity prompt is built Then only the visual reference prompt is sent, so the image model has no card text to paint onto the picture."""
    prompt = build_serial_character_reference_prompt(
        character_name="Kirby",
        character_card=LLM_CARD,
        style_direction="soft watercolor storybook illustration",
    )

    assert "粉紅色圓球體，紅色小腳" in prompt
    assert prompt.count("粉紅色圓球體") == 1
    for non_visual in ("性格或習慣", "憧憬飛行", "飛上天", "角色卡", "**"):
        assert non_visual not in prompt


def test_user_given_a_character_card_without_a_reference_prompt_section_when_the_identity_prompt_is_built_then_it_is_refused_instead_of_pasting_the_whole_card():
    """User Given a card that has no reference prompt section When the identity prompt is built Then it is refused, rather than pasting the whole card into the image prompt."""
    import pytest

    with pytest.raises(ValueError):
        build_serial_character_reference_prompt(
            character_name="Kirby",
            character_card="角色名稱：Kirby\n外觀辨識特徵：粉紅色圓球體",
            style_direction="watercolor",
        )


def test_user_given_a_series_look_when_identity_references_are_requested_then_the_run_uses_that_style_and_canvas(tmp_path):
    """User Given a series with a locked look When its identity references are requested Then the run's style and canvas are exactly the series look, not a fresh random draw."""
    base = make_character_workflow_request(
        REPO_ROOT,
        KIRBY_CONFIG,
        prompt="reference prompt",
        preferred_generation_type="text2img",
    )
    import yaml

    generation = yaml.safe_load(KIRBY_CONFIG.read_text(encoding="utf-8"))["generation"]
    look = serial_series_look(generation, "auto-kirby-series-1", output_root=tmp_path)
    request = dataclasses.replace(
        base,
        generation=dataclasses.replace(
            base.generation, creative_profile=look, identity_reference=True
        ),
    )

    constraints = build_goal_payload_from_character_config(request)["constraints"]

    assert constraints["visual_style_profile"]["id"] == look["style"]["id"]
    assert constraints["canvas_width"] == look["canvas"]["width"]
    assert constraints["canvas_height"] == look["canvas"]["height"]
    assert constraints["identity_reference"] is True
