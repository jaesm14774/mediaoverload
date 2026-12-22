"""User-facing masterwork acceptance: very high quality phone-format stills, composed large, never made for video.

Acceptance scenarios are written first. The LLM provider and the ComfyUI tool are injected at their public
boundaries; real GPU/LLM picture quality is outside these tests.
"""

import json
import re
from pathlib import Path

from PIL import Image
import pytest

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_publishing import (
    _resolve_publish_prompt,
    collect_media_paths_from_run_result,
)
from agentic.app.style_catalog import StyleLibrary
from agentic.assets.registry import AssetRegistry
from agentic.runtime.creativity import RetryPolicy
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_primitives import register_agent_primitive_skills
from agentic.skills.comfy_image import register_comfy_image_skills
from agentic.tools.media_services import register_media_service_tools
from character_workflow_helpers import make_character_workflow_request
from provider_fakes import ScriptedLLMManager

REPO = Path(__file__).resolve().parents[2]

BRIEF = "Kirby guards the last lantern while a storm rolls over an old mountain shrine"
NEWS = {"title": "高山部落舉辦百年燈火祭", "keyword": "燈火祭", "content": "高山部落昨晚點起上千盞燈籠。"}

SCENES = (
    "Kirby stands on the broken top step of a mountain shrine, gripping a paper lantern that throws amber light up "
    "across its face and into the rain. Mossy stone guardians frame the foreground, a cedar stair winds from the "
    "bottom of the frame up to the roof, and black storm clouds pile behind the peaks. Cold blue lightning rims the "
    "tiles while wet granite, frayed rope and lacquered wood catch small hard highlights in amber, indigo and slate.",
    "A colossal cloud dragon coils through the whole upper sky and lowers its head toward the shrine, where Kirby is a "
    "small bright point holding the lantern on the stair. Cedar trunks frame the foreground, the dragon body draws one "
    "long curve from the bottom edge to the top, and moonlight breaks through behind its antlers. Pearl scales, wet "
    "bark and worn stone glow in silver, deep teal and one ember orange.",
    "A still rain pool at the foot of the shrine carries the whole scene downward: Kirby kneels at the rim with the "
    "lantern, and the reflection shows the roof, the lightning and the mountain inverted below. Fallen maple leaves "
    "float in the foreground, ripples lead the eye upward to the hero, and a low sun burns through the storm edge. "
    "Water, leaf veins and carved stone read in crimson, ink blue and pale gold.",
    "Wind drives sparks, petals and rain across the foreground as Kirby braces behind the lantern in a doorway of the "
    "shrine, wearing a weathered straw cloak. Torn prayer ribbons stream from the bottom of the frame toward a beam of "
    "light falling from a gap in the clouds, with the valley dropping away far behind. Straw fibres, soaked paper and "
    "bronze bells shine in copper, violet and white.",
)


def writer_response(scenes=SCENES, concept="One small guardian keeps the last light alive against the storm."):
    return {"concept": concept, "takes": [{"scene": scene} for scene in scenes]}


def with_scene(index, scene):
    scenes = list(SCENES)
    scenes[index] = scene
    return writer_response(scenes=scenes)


class RecordingImageProvider:
    """Comfy T2I saved-file contract; every request is kept for inspection."""

    def __init__(self):
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        directory = Path(payload["run_dir"])
        directory.mkdir(parents=True)
        path = directory / "generated.png"
        Image.new("RGB", (payload["width"], payload["height"]), "#203050").save(path)
        summary = directory / "comfy_summary.json"
        summary.write_text(json.dumps({"saved_files": [str(path)]}), encoding="utf-8")
        return {
            "run_dir": str(directory),
            "saved_files": [str(path)],
            "summary_path": str(summary),
            "workflow_name": payload["workflow_name"],
            "memory_retry_count": 0,
        }


def runtime(output, response, *, mode="llm"):
    tools, skills = ToolRegistry(), SkillRegistry()
    register_media_service_tools(tools, output)
    tools.register(
        "asset.ensure_workflow_ready",
        lambda p: AssetRegistry(REPO).validate_workflow(p["workflow_name"]),
        "Real manifest validation; external assets outside this test",
    )
    provider = RecordingImageProvider()
    tools.register("comfy.workflow.text_to_image", provider, "Injected Comfy image provider")
    engine = LLMPromptEngine(mode=mode, manager=ScriptedLLMManager([response], repeat_last=True))
    register_agent_primitive_skills(skills, tools, output, prompt_engine=engine)
    register_comfy_image_skills(skills, tools, output)
    runner = WorkflowRunner(skills, retry_policy=RetryPolicy(max_attempts=1))
    return TaskPlanner(AssetRegistry(REPO)), runner, provider


def payload_for(**values):
    values.setdefault("prompt", BRIEF)
    return build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO,
            REPO / "configs" / "characters" / "kirby.yaml",
            preferred_generation_type="masterwork",
            publish_after_generate=False,
            **values,
        )
    )


def planned(planner, payload):
    return planner.build_plan(
        planner.create_goal(
            prompt=payload["prompt"],
            media_type=payload["media_type"],
            duration_seconds=int(payload["duration_seconds"]),
            style=str(payload["style"]),
            constraints=dict(payload["constraints"]),
        )
    )


def test_user_given_the_kirby_config_when_masterwork_is_requested_then_it_is_a_large_phone_format_still_in_its_own_art_styles():
    """User Given the Kirby config, When a masterwork is requested on many runs, Then every run is a still with a 4:5 or 9:16 canvas composed far larger than the video canvas, drawn by the 2x renderer in a style from the masterwork pool, and both phone formats come up."""
    pool = set(StyleLibrary("krea2_masterwork").profiles())
    formats = set()
    for seed in range(12):
        payload = payload_for(seed=seed)
        constraints = payload["constraints"]
        width, height = constraints["canvas_width"], constraints["canvas_height"]
        ratio = constraints["canvas_aspect_ratio"]
        formats.add(ratio)
        wide, tall = (int(part) for part in ratio.split(":"))

        assert payload["media_type"] == "masterwork"
        assert width * tall == height * wide
        assert width >= 720 and height >= 1120
        assert (constraints["still_canvas_width"], constraints["still_canvas_height"]) == (width, height)
        assert constraints["image_workflow_name"] == "krea2_turbo_hires"
        assert constraints["visual_style_profile"]["id"] in pool
        assert "youtube" not in constraints["platforms"]

    assert formats == {"4:5", "9:16"}


def test_user_given_only_a_news_item_when_a_masterwork_goal_is_built_then_the_news_is_kept_as_inspiration_and_no_scene_is_prewritten():
    """User Given no brief and a news item, When the masterwork goal is built, Then the writer receives the news as inspiration instead of an earlier cute scene prompt."""
    payload = payload_for(prompt="", news_context=dict(NEWS))

    assert payload["prompt"] == ""
    assert payload["constraints"]["news_context"]["title"] == NEWS["title"]
    assert payload["constraints"]["news_grounding_required"] is False


def test_user_given_a_brief_when_masterwork_runs_then_every_take_is_rendered_large_with_the_hero_and_style_and_offered_for_review(
    tmp_path,
):
    """User Given a brief, When masterwork runs, Then one large still per take is rendered, each carrying its own scene, the hero and the chosen art style, and all of them are offered for review."""
    payload = payload_for(seed=7)
    planner, runner, provider = runtime(tmp_path, writer_response())

    result = runner.run(planned(planner, payload))

    assert result.status == "success", result.to_dict()
    constraints = payload["constraints"]
    assert len(provider.payloads) == len(SCENES) == constraints["image_count"]
    for request, scene in zip(provider.payloads, SCENES, strict=True):
        assert scene in request["prompt"]
        assert re.search(r"\bKirby\b", request["prompt"])
        assert constraints["visual_style_profile"]["prompt"] in request["prompt"]
        assert (request["width"], request["height"]) == (constraints["canvas_width"], constraints["canvas_height"])
        assert request["workflow_name"] == "krea2_turbo_hires"
        assert not any(other in request["prompt"] for other in SCENES if other != scene)
    media = collect_media_paths_from_run_result(result.to_dict())
    assert len(media) == len(SCENES) and all(Path(path).is_file() for path in media)


@pytest.mark.parametrize(
    "response",
    [
        writer_response(concept=""),
        writer_response(scenes=SCENES[:2]),
        with_scene(1, SCENES[0]),
        with_scene(0, "Kirby holds a lantern."),
        with_scene(0, SCENES[0].replace("Kirby", "A hero")),
        with_scene(2, SCENES[2] + " Masterpiece, best quality, 8k."),
        with_scene(2, SCENES[2] + " No text anywhere."),
        with_scene(3, SCENES[3] + " The mood stays cute and chibi."),
    ],
    ids=[
        "no-concept",
        "too-few-takes",
        "repeated-take",
        "thin-scene",
        "hero-missing",
        "quality-slogan",
        "negative-sentence",
        "cute-wording",
    ],
)
def test_user_given_a_weak_or_cute_scene_set_when_masterwork_runs_then_nothing_is_rendered(tmp_path, response):
    """User Given a writer result that is thin, repeated, missing the hero, padded with quality slogans, negatively worded or cute, When masterwork runs, Then it fails and no image is rendered."""
    payload = payload_for(seed=7)
    planner, runner, provider = runtime(tmp_path, response)

    result = runner.run(planned(planner, payload))

    assert result.status != "success"
    assert provider.payloads == []


def test_user_given_no_llm_when_masterwork_runs_then_it_refuses_instead_of_using_a_canned_scene(tmp_path):
    """User Given template mode, When masterwork runs, Then no canned scene is invented and nothing is rendered."""
    payload = payload_for(seed=7)
    planner, runner, provider = runtime(tmp_path, writer_response(), mode="template")

    result = runner.run(planned(planner, payload))

    assert result.status != "success"
    assert provider.payloads == []


def test_user_given_a_finished_masterwork_when_the_publish_copy_is_requested_then_it_is_about_the_idea_and_what_the_pictures_show(
    tmp_path,
):
    """User Given a finished run, When publish copy is requested, Then the copy is briefed with the shared idea and the takes, not with the render instructions."""
    planner, runner, _ = runtime(tmp_path, writer_response())
    result = runner.run(planned(planner, payload_for(seed=7)))

    prompt, kind = _resolve_publish_prompt(result.to_dict(), fallback_prompt=BRIEF)

    assert kind == "masterwork"
    assert writer_response()["concept"] in prompt
    assert all(scene in prompt for scene in SCENES)
    assert "Rendering style" not in prompt
