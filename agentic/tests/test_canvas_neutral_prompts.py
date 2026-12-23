"""Renderer prompts stay true to a canvas that is drawn at random and to a text-only renderer."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic.app.style_catalog import STYLE_CONFIG_DIR, StyleLibrary
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.prompting import build_goal_brief
from agentic.skills.agent_primitives import AgentMediaSkills
from provider_fakes import ScriptedLLMManager

# Words that tie a style to one canvas shape, or that make a picture read as a poster
# (a poster is tall). "landscape" and "portrait" alone are subjects, not canvas shapes.
CANVAS_SHAPE = re.compile(
    r"\b(?:vertical|horizontal|widescreen|poster|tall|"
    r"(?:landscape|portrait)[- ](?:orientation|oriented|format|composition|canvas)|"
    r"(?:16:9|9:16|4:5|5:4|4:3|3:4|1:1|2:3|3:2|21:9))\b",
    re.IGNORECASE,
)
# A text-only renderer draws the words after "no", "without", "never", "avoid".
EXCLUSION = re.compile(r"\b(?:no|not|never|without|avoid|don't)\b", re.IGNORECASE)

PROFILE = {
    "label": "glowing epic painting",
    "prompt": "painterly digital illustration with visible brushstrokes",
    "composition": "the character fills the frame, centred in a spotlight",
    "palette": "indigo shadows with one amber accent",
    "motion": "light and particles drift around one clear action",
    "avoid": "muddy shadows, readable text, logos, watermarks",
}


def _enabled_style_pools():
    return [
        (path.stem, style_id, profile)
        for path in sorted(STYLE_CONFIG_DIR.glob("*.yaml"))
        for style_id, profile in StyleLibrary(path.stem).profiles().items()
    ]


@pytest.mark.parametrize(
    ("model", "style_id", "profile"),
    _enabled_style_pools(),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_user_given_a_canvas_drawn_at_random_when_any_enabled_style_is_read_then_it_names_no_canvas_shape(
    model, style_id, profile
):
    """User Given the canvas is drawn at random for every run When any style a run can draw is read Then none of its fields ties the picture to one orientation or calls it a poster."""
    text = " ".join(str(value) for value in profile.values())

    assert CANVAS_SHAPE.findall(text) == [], f"{model}:{style_id} names a canvas shape"


def _keyframe_prompt(tmp_path: Path) -> str:
    calls: list[dict[str, object]] = []

    class RecordingTools:
        def call(self, _name, payload):
            calls.append(payload)
            return {"saved_files": ["opening.png"]}

    context = SimpleNamespace(
        node=SimpleNamespace(
            inputs={
                "workflow_name": "krea2_turbo_hires",
                "prompt": "Kirby springs along a wide empty stage while mist drifts across the lights.",
                "use_prior_frame": False,
            },
            depends_on=[],
        ),
        plan=SimpleNamespace(
            goal=SimpleNamespace(
                media_type="native_h3_story",
                prompt="Kirby springs along a wide empty stage",
                style=PROFILE["label"],
                constraints={"character": "Kirby", "visual_style_profile": dict(PROFILE)},
            )
        ),
        state=SimpleNamespace(node_outputs={}),
    )
    AgentMediaSkills(RecordingTools(), tmp_path).generate_keyframe(context)
    return str(calls[0]["prompt"])


def test_user_given_a_scene_that_fixes_its_own_framing_when_the_keyframe_reaches_the_renderer_then_the_style_adds_only_its_medium_and_palette(
    tmp_path,
):
    """User Given an opening-frame scene whose framing the story already chose and a style whose composition says the character fills the frame When the keyframe reaches the text-only renderer Then the style contributes its medium and palette, and neither its composition nor its exclusion list."""
    prompt = _keyframe_prompt(tmp_path)

    assert PROFILE["prompt"] in prompt
    assert PROFILE["palette"] in prompt
    assert PROFILE["composition"] not in prompt
    assert PROFILE["avoid"] not in prompt
    assert PROFILE["motion"] not in prompt


def test_user_given_a_scene_without_exclusions_when_the_keyframe_reaches_the_renderer_then_nothing_appended_tells_it_to_leave_things_out(
    tmp_path,
):
    """User Given a scene written only as what the picture shows When the keyframe reaches the text-only renderer Then the text added around it carries no exclusion word the renderer could draw instead of leave out."""
    prompt = _keyframe_prompt(tmp_path)

    assert EXCLUSION.findall(prompt) == []


def test_user_given_a_native_h3_story_when_its_opening_frame_brief_is_built_then_the_style_composition_and_exclusions_stay_out():
    """User Given a native H3 story with a selected style When its opening-frame brief is built Then the frame prompt keeps the style's medium and palette but not its composition or exclusion list."""
    goal = GoalRequest(
        prompt="Kirby springs along a wide empty stage",
        media_type="native_h3_story",
        style=PROFILE["label"],
        constraints={"character": "Kirby", "visual_style_profile": dict(PROFILE)},
    )

    frame_prompt = build_goal_brief(goal, goal.style, [])["opening_keyframe_prompt"]

    assert PROFILE["prompt"] in frame_prompt
    assert PROFILE["palette"] in frame_prompt
    assert PROFILE["composition"] not in frame_prompt
    assert PROFILE["avoid"] not in frame_prompt


GOAL = GoalRequest(
    prompt="Kirby springs along a wide empty stage",
    media_type="native_h3_story",
    style=PROFILE["label"],
    constraints={"character": "Kirby"},
)
BASE = (
    "Kirby springs along the broad central stage of an empty arena while mist drifts across the stage lights, "
    "knees bent and both arms out for balance."
)


def _variant(label: str, tail: str) -> dict[str, str]:
    return {
        "label": label,
        "presentation": f"{label} layout",
        "prompt": (
            f"Kirby, a pink round character, is mid-spring on the broad central stage of an empty arena, {tail}"
        ),
    }


def _write_variants(responses: list[dict]) -> dict:
    engine = LLMPromptEngine(mode="llm", manager=ScriptedLLMManager(responses, repeat_last=True))
    return engine.expand_image_prompt_variants(GOAL, BASE, 2)


def test_user_given_a_prompt_writer_that_ends_with_an_exclusion_list_when_opening_frames_are_written_then_no_frame_tells_the_renderer_what_to_leave_out():
    """User Given a prompt writer that closes each frame with a sentence such as No crowd, text, or props When the opening-frame variants are written Then the exclusion sentences never reach the renderer."""
    excluding = {
        "prompt_sets": [
            _variant("Wide stage", "seen from the back rows with tiered seating receding into shadow. No crowd, text, logos, or added props."),
            _variant("Low stage", "seen across the stage floor with amber light behind. Do not add extra characters."),
        ]
    }

    result = _write_variants([excluding])

    for prompt_set in result["prompt_sets"]:
        assert not re.search(r"(?:^|[.;]\s*)(?:no|without|never|avoid)\b", prompt_set["prompt"], re.IGNORECASE)


def test_user_given_a_prompt_writer_that_only_describes_when_opening_frames_are_written_then_its_frames_are_used_as_written():
    """User Given a prompt writer that describes what each frame shows, including a character who has no mouth When the opening-frame variants are written Then those frames are used as written."""
    describing = {
        "prompt_sets": [
            _variant("Wide stage", "seen from the back rows with tiered seating receding into shadow. No mouth, wide round eyes."),
            _variant("Low stage", "seen across the stage floor with amber light behind the springing body."),
        ]
    }

    result = _write_variants([describing])

    assert result["prompt_mode"] == "llm"
    assert [item["prompt"] for item in result["prompt_sets"]] == [
        item["prompt"] for item in describing["prompt_sets"]
    ]


def test_user_given_a_prompt_that_already_carries_the_full_style_when_it_is_prepared_for_the_renderer_then_the_style_is_replaced_not_stacked():
    """User Given a scene prompt that already ends with the style's composition and exclusion list When it is prepared for the text-only renderer Then one treatment remains and it holds only the medium and palette."""
    from agentic.runtime.prompting import include_visual_style_profile

    goal = GoalRequest(
        prompt="Kirby on a stage",
        media_type="native_h3_story",
        style=PROFILE["label"],
        constraints={"visual_style_profile": dict(PROFILE)},
    )
    with_full_style = include_visual_style_profile("Kirby springs along a stage.", goal)
    assert PROFILE["composition"] in with_full_style

    prepared = include_visual_style_profile(with_full_style, goal, image_generation=True)

    assert PROFILE["composition"] not in prepared
    assert PROFILE["avoid"] not in prepared
    assert prepared.count("Selected visual style") == 1
    assert PROFILE["prompt"] in prepared


def test_user_given_the_prompt_writer_contracts_when_they_are_read_then_they_do_not_name_a_canvas_shape():
    """User Given the contracts that instruct the prompt writers When they are read Then none lists an orientation or aspect ratio, because the canvas is drawn at random."""
    from agentic.runtime import prompting
    from agentic.runtime.prompt_tasks import scenes

    for contract in (
        prompting.IMAGE_PROMPT_CONTRACT,
        prompting.IMAGE_PROMPT_QUALITY_CLAUSE,
        scenes.IMAGE_VARIANT_RESPONSE_CONTRACT,
        scenes.STEADY_IMAGE_VARIANT_RESPONSE_CONTRACT,
    ):
        assert CANVAS_SHAPE.findall(contract) == []
