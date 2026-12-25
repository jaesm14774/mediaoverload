"""User-facing masterwork acceptance: very high quality phone-format stills, composed large, never made for video.

Acceptance scenarios are written first. The LLM provider and the ComfyUI tool are injected at their public
boundaries; real GPU/LLM picture quality is outside these tests.
"""

import json
import random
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
from agentic.runtime.prompt_tasks.masterwork import validate_takes
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_primitives import register_agent_primitive_skills
from agentic.skills.comfy_image import register_comfy_image_skills
from agentic.tools.media_services import register_media_service_tools
from character_workflow_helpers import make_character_workflow_request
from provider_fakes import ScriptedLLMManager

REPO = Path(__file__).resolve().parents[2]

# A sparse picture in the manner of the creator's collection: one enormous shape and a lot of bare paper.
SPARE_SCENE = (
    "Kirby sits tiny at the bottom edge, balancing a round paper lantern on its head and leaning back to look up. One "
    "colossal wet black brush stem climbs from beside its feet, bends across the full height and ends in a single "
    "broad leaf that leaves the top corner, its dry bristle ends splitting into streaks. Light comes from the bare "
    "paper itself, which stays open on both sides. Black ink carries everything and the lantern is the only orange."
)

# Pleasant, but too short to say what fills the picture, how big anything is and where the light comes from.
CALM_SCENE = (
    "Kirby sits beside a wooden bench in a garden and smiles at a small butterfly. A basket, two flower pots and a "
    "watering can stand next to the path, and a few leaves lie on the ground."
)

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


IDEAS = (
    "The lantern is the only warm thing on the whole mountain.",
    "The storm takes the shape of a creature that bows to the flame.",
    "The pool holds a second storm under the first one.",
    "Every loose thing in the wind points back to the doorway.",
)


def offered(payload):
    """The art directions this run offers the writer, in the order it sees them."""
    return [direction["id"] for direction in payload["constraints"]["art_directions"]]


def writer_response(directions, scenes=SCENES, ideas=IDEAS, concept="One small guardian keeps the last light alive against the storm.", subject="paper lanterns"):
    return {
        "subject": subject,
        "concept": concept,
        "takes": [
            {"direction": direction, "idea": idea, "scene": scene}
            for direction, idea, scene in zip(directions, ideas, scenes)
        ],
    }


def with_scene(index, scene):
    def build(directions):
        scenes = list(SCENES)
        scenes[index] = scene
        return writer_response(directions, scenes=scenes)

    return build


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
    writer = ScriptedLLMManager([response], repeat_last=True)
    provider.writer = writer.text_model
    engine = LLMPromptEngine(mode=mode, manager=writer)
    register_agent_primitive_skills(skills, tools, output, prompt_engine=engine)
    register_comfy_image_skills(skills, tools, output)
    runner = WorkflowRunner(skills, retry_policy=RetryPolicy(max_attempts=1))
    return TaskPlanner(AssetRegistry(REPO)), runner, provider


def payload_for(draw=7, **values):
    """Build the run payload; `draw` fixes the random canvas and art direction."""
    values.setdefault("prompt", BRIEF)
    values.setdefault("rng", random.Random(draw))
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


def test_user_given_the_kirby_config_when_masterwork_is_requested_then_it_is_a_large_phone_format_still():
    """User Given the Kirby config, When a masterwork is requested on many runs, Then every run is a still with a 4:5, 9:16 or 1:2 canvas drawn once at a full phone screen's width, never enlarged from a smaller picture, and every phone format comes up."""
    formats = set()
    for seed in range(40):
        payload = payload_for(draw=seed)
        constraints = payload["constraints"]
        width, height = constraints["canvas_width"], constraints["canvas_height"]
        ratio = constraints["canvas_aspect_ratio"]
        formats.add(ratio)
        wide, tall = (int(part) for part in ratio.split(":"))

        assert payload["media_type"] == "masterwork"
        assert width * tall == height * wide
        assert width >= 1024 and width * height >= 2_000_000
        assert (constraints["still_canvas_width"], constraints["still_canvas_height"]) == (width, height)
        assert constraints["image_workflow_name"] == "krea2_turbo"
        assert "youtube" not in constraints["platforms"]

    assert formats == {"4:5", "9:16", "1:2"}


def test_user_given_many_runs_when_art_directions_are_offered_then_each_run_has_a_real_choice_and_runs_differ():
    """User Given many runs, When masterwork offers art directions, Then each run offers at least as many different ones as it draws pictures, all from the masterwork pool, and the offer changes from run to run so sets do not all look alike."""
    pool = set(StyleLibrary("krea2_masterwork").profiles())
    offers = set()
    for seed in range(20):
        payload = payload_for(draw=seed)
        directions = offered(payload)

        assert len(set(directions)) == len(directions) >= payload["constraints"]["image_count"]
        assert set(directions) <= pool
        offers.add(frozenset(directions))

    assert len(offers) > 10
    assert set().union(*offers) == pool


def test_user_given_the_styles_other_strategies_run_on_when_masterwork_draws_then_it_uses_only_directions_of_its_own():
    """User Given the styles the running strategies already draw from, When masterwork offers art directions, Then none of them is one of those styles, so the two never change each other."""
    running = set(StyleLibrary("krea2").profiles())

    for seed in range(20):
        assert running.isdisjoint(offered(payload_for(draw=seed)))


def test_user_given_only_a_news_item_when_a_masterwork_goal_is_built_then_the_news_is_kept_as_inspiration_and_no_scene_is_prewritten():
    """User Given no brief and a news item, When the masterwork goal is built, Then the writer receives the news as inspiration instead of an earlier cute scene prompt."""
    payload = payload_for(prompt="", news_context=dict(NEWS))

    assert payload["prompt"] == ""
    assert payload["constraints"]["news_context"]["title"] == NEWS["title"]
    assert payload["constraints"]["news_grounding_required"] is False


def test_user_given_a_brief_when_masterwork_runs_then_every_take_is_rendered_large_in_its_own_art_direction(
    tmp_path,
):
    """User Given a brief, When masterwork runs, Then one large still per take is rendered, each with its own scene, the hero and the medium of the direction chosen for that take, and all of them are offered for review."""
    payload = payload_for()
    directions = offered(payload)[:4]
    planner, runner, provider = runtime(tmp_path, writer_response(directions))

    result = runner.run(planned(planner, payload))

    assert result.status == "success", result.to_dict()
    constraints = payload["constraints"]
    media_by_id = {direction["id"]: direction["prompt"] for direction in constraints["art_directions"]}
    assert len(provider.payloads) == len(SCENES) == constraints["image_count"]
    for request, scene, direction in zip(provider.payloads, SCENES, directions, strict=True):
        assert scene in request["prompt"]
        assert re.search(r"\bKirby\b", request["prompt"])
        # The medium leads the render prompt: it decides the picture more than any detail after it.
        assert request["prompt"].startswith(media_by_id[direction].rstrip(". "))
        assert (request["width"], request["height"]) == (constraints["canvas_width"], constraints["canvas_height"])
        assert request["workflow_name"] == "krea2_turbo"
        assert not any(other in request["prompt"] for other in SCENES if other != scene)
    media = collect_media_paths_from_run_result(result.to_dict())
    assert len(media) == len(SCENES) and all(Path(path).is_file() for path in media)


@pytest.mark.parametrize(
    "response",
    [
        lambda d: writer_response(d, concept=""),
        lambda d: writer_response(d, scenes=SCENES[:2]),
        with_scene(1, SCENES[0]),
        with_scene(0, "Kirby holds a lantern."),
        with_scene(0, CALM_SCENE),
        with_scene(0, SCENES[0].replace("Kirby", "A hero")),
        with_scene(2, SCENES[2] + " Masterpiece, best quality, 8k."),
        with_scene(2, SCENES[2] + " No text anywhere."),
        lambda d: writer_response([d[0], d[0], d[1], d[2]]),
        lambda d: writer_response([d[0], d[1], d[2], "a-style-nobody-offered"]),
        lambda d: writer_response(d, ideas=("", *IDEAS[1:])),
        lambda d: writer_response(d, subject=""),
        lambda d: writer_response(d, subject="燈籠"),
        with_scene(2, SCENES[2].replace("lantern", "candle")),
        lambda d: writer_response(d, subject="ant"),
    ],
    ids=[
        "no-concept",
        "too-few-takes",
        "repeated-take",
        "thin-scene",
        "pleasant-but-too-short",
        "hero-missing",
        "quality-slogan",
        "negative-sentence",
        "same-direction-twice",
        "direction-not-offered",
        "no-idea",
        "no-subject",
        "subject-not-in-english",
        "one-take-without-the-subject",
        "subject-only-inside-another-word",
    ],
)
def test_user_given_a_weak_or_samey_set_when_masterwork_runs_then_nothing_is_rendered(tmp_path, response):
    """User Given a writer result that is thin, repeated, missing the hero, padded with quality slogans, negatively worded, without an idea, staging two takes the same way, or leaving the subject out of even one picture, When masterwork runs, Then it fails and no image is rendered."""
    payload = payload_for()
    planner, runner, provider = runtime(tmp_path, response(offered(payload)))

    result = runner.run(planned(planner, payload))

    assert result.status != "success"
    assert provider.payloads == []


@pytest.mark.parametrize(
    ("subject", "word"),
    [("paper lanterns (hung at festivals)", "lantern"), ("Paper Lantern.", "lantern"), ("maple leaves", "leaf"), ("sugar candies", "candy")],
    ids=["explained", "singular", "leaf-and-leaves", "candy-and-candies"],
)
def test_user_given_a_subject_named_in_another_form_when_every_picture_shows_it_then_the_set_is_rendered(tmp_path, subject, word):
    """User Given a subject written in the plural, with an explanation or with punctuation, When every scene shows it under its everyday name, Then the set is accepted and rendered."""
    payload = payload_for()
    scenes = tuple(scene.replace("lantern", word) for scene in SCENES)
    planner, runner, provider = runtime(tmp_path, writer_response(offered(payload), scenes=scenes, subject=subject))

    result = runner.run(planned(planner, payload))

    assert result.status == "success", result.to_dict()
    assert len(provider.payloads) == 4


def test_user_given_a_cute_and_sparse_scene_on_open_paper_when_masterwork_runs_then_it_is_rendered(tmp_path):
    """User Given a charming, sparse scene that is mostly bare paper like the reference collection, When masterwork runs, Then it is accepted and rendered, because craft rather than density or seriousness is the bar."""
    payload = payload_for()
    planner, runner, provider = runtime(tmp_path, with_scene(0, SPARE_SCENE)(offered(payload)))

    result = runner.run(planned(planner, payload))

    assert result.status == "success", result.to_dict()
    assert SPARE_SCENE in provider.payloads[0]["prompt"]


def test_user_given_offered_art_directions_when_the_writer_is_briefed_then_it_can_choose_by_medium_and_colour(tmp_path):
    """User Given the directions offered to a run, When the writer is briefed, Then it receives the medium and colours of each one, so it can match a direction to each idea and stage the picture itself."""
    payload = payload_for()
    planner, runner, provider = runtime(tmp_path, writer_response(offered(payload)[:4]))

    runner.run(planned(planner, payload))

    briefing = provider.writer.requests[0]["messages"][-1]["content"]
    for direction in payload["constraints"]["art_directions"]:
        assert direction["id"] in briefing
        assert direction["prompt"] in briefing
        assert direction["palette"] in briefing


@pytest.mark.parametrize(
    "ability",
    ["Inhales things and spits them back out as star projectiles.", ""],
    ids=["card-with-ability", "card-without-ability"],
)
def test_user_given_a_character_card_when_masterwork_runs_then_the_writer_gets_its_look_and_what_it_can_do(tmp_path, ability):
    """User Given a character card, with or without an ability, When masterwork runs, Then the writer is told how the character looks and whatever it can do, and the set is drawn either way."""
    payload = payload_for(news_context=dict(NEWS))
    profile = payload["constraints"]["subject_context"]["subjects"][0]["profile"]
    profile.update(role_description="Kirby is a small pink spherical creature.", ability=ability)
    planner, runner, provider = runtime(tmp_path, writer_response(offered(payload)[:4]))

    result = runner.run(planned(planner, payload))

    assert result.status == "success", result.to_dict()
    briefing = provider.writer.requests[0]["messages"][-1]["content"]
    assert "small pink spherical creature" in briefing
    assert NEWS["title"] in briefing
    assert ability in briefing
    assert ("can do" in briefing) is bool(ability)
    assert len(provider.payloads) == 4


@pytest.mark.parametrize("draw", [3, 4, 5, 6])
def test_user_given_a_tall_canvas_when_the_writer_is_briefed_then_it_knows_the_shape_it_has_to_fill(tmp_path, draw):
    """User Given the canvas drawn for a run, When the writer is briefed, Then it is told that shape, so the picture is composed for its full height instead of leaving part of it empty by accident."""
    payload = payload_for(draw=draw)
    planner, runner, provider = runtime(tmp_path, writer_response(offered(payload)[:4]))

    runner.run(planned(planner, payload))

    briefing = provider.writer.requests[0]["messages"][-1]["content"]
    assert payload["constraints"]["canvas_aspect_ratio"] in briefing


def test_user_given_a_character_without_mouth_or_feet_when_a_scene_names_a_colour_or_place_then_only_real_actions_are_refused():
    """User Given a character without a mouth or feet, When a scene mentions a yellow light or a walkway, Then it is accepted, and it is still refused when the character yells or walks."""
    rules = {"characters": ("Kirby",), "take_count": 4, "lacks": {"Kirby": ("mouth", "feet")}, "offered": ("a", "b", "c", "d"), "min_scene_words": 55}

    def answer(extra):
        scenes = [scene.replace("at the foot of", "below") for scene in SCENES]
        return writer_response(list("abcd"), scenes=[f"{scenes[0]} {extra}", *scenes[1:]])

    accepted = validate_takes(answer("A yellow glow lies along the stone walkway."), **rules)

    assert len(accepted["takes"]) == 4
    for action in ("It yells into the wind.", "It walks up the stair."):
        with pytest.raises(ValueError, match="the character has no"):
            validate_takes(answer(action), **rules)


def test_user_given_the_masterwork_art_pool_when_any_direction_is_drawn_then_it_gives_medium_and_colour_and_leaves_the_staging_open():
    """User Given any art direction the strategy can draw, When it is read, Then it carries a medium and a palette and no fixed composition, so each picture is staged by its own idea."""
    profiles = StyleLibrary("krea2_masterwork").profiles()

    assert profiles
    for style_id, profile in profiles.items():
        assert profile.get("prompt") and profile.get("palette"), style_id
        assert "composition" not in profile, style_id


def test_user_given_no_llm_when_masterwork_runs_then_it_refuses_instead_of_using_a_canned_scene(tmp_path):
    """User Given template mode, When masterwork runs, Then no canned scene is invented and nothing is rendered."""
    payload = payload_for()
    planner, runner, provider = runtime(tmp_path, writer_response(offered(payload)[:4]), mode="template")

    result = runner.run(planned(planner, payload))

    assert result.status != "success"
    assert provider.payloads == []


def test_user_given_a_finished_masterwork_when_the_publish_copy_is_requested_then_it_is_about_the_idea_and_what_the_pictures_show(
    tmp_path,
):
    """User Given a finished run, When publish copy is requested, Then the copy is briefed with the shared idea and the takes, not with the render instructions."""
    payload = payload_for()
    response = writer_response(offered(payload)[:4])
    planner, runner, _ = runtime(tmp_path, response)
    result = runner.run(planned(planner, payload))

    prompt, kind = _resolve_publish_prompt(result.to_dict(), fallback_prompt=BRIEF)

    assert kind == "masterwork"
    assert response["concept"] in prompt
    assert all(scene in prompt for scene in SCENES)
    assert "Rendering style" not in prompt
