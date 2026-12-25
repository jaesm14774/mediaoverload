"""User-facing grand-scene acceptance: the character of the run inside a large painted place, drawn once at feed size.

The LLM provider and the ComfyUI server are injected at their public boundaries; picture quality is outside these tests.
"""

import random
from datetime import date
from pathlib import Path

import pytest

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_publishing import _resolve_publish_prompt, collect_media_paths_from_run_result
from agentic.app.style_catalog import StyleLibrary
from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.creativity import RetryPolicy
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_primitives import register_agent_primitive_skills
from agentic.skills.comfy_image import register_comfy_image_skills
from agentic.tools.comfyui.workflow_tool import ComfyWorkflowToolset
from agentic.tools.media_services import register_media_service_tools
from character_workflow_helpers import make_character_workflow_request
from comfy_fake import FakeComfy
from provider_fakes import ScriptedLLMManager

REPO = Path(__file__).resolve().parents[2]
FEED_WIDTH, FEED_TALLEST = 1440, 4 / 5
PICKED = "Bandana Waddle Dee"
PROFILE = "Bandana Waddle Dee is an orange, round-bodied Waddle Dee with a pear-shaped face, tall dark oval eyes, no mouth, and a blue bandana."

STATION = {
    "idea": "The one who waited all evening finally sees the lamps of the last train.",
    "scene": (
        "Under the iron arches of an old railway hall one towering fir tree, dense with small lamps, brass bells and red velvet "
        "bows, pours warm amber light over the wet stone platform and leaves the glass roof in teal shadow. Close to the "
        "viewer {name}, wearing a mustard knitted scarf with a loose end, holds a dented brass lantern up beside its face, "
        "which is turned three-quarters toward us and lit gold along the cheek. On one side a dark green engine with a pine "
        "wreath on its round front waits in drifting steam, melting snow shining on its rivets; on the other a small kiosk of "
        "oranges and cocoa cups stands half in shadow. Behind the tree the rails run out through a tall arch into blue "
        "night, where a signal lamp glows red over falling snow. At the front edge a worn leather suitcase with brass "
        "corners rests in a puddle that holds the lights of the tree."
    ),
}
BAKERY = {
    "idea": "A town of gingerbread shines for someone who only stopped to warm up.",
    "scene": (
        "Honey light from the bow window of a crooked timber bakery falls in long panes across the snow of a steep lane, the "
        "only bright thing in a deep blue evening, and a tall fir tree at the corner catches it on every branch. {name}, in a "
        "thick cream shawl with a frayed hem, leans both arms on the snowy sill near the viewer, its face turned three-quarters "
        "toward us with gold in its eyes. Behind the glass stand gingerbread houses with white icing roofs, braided glossy "
        "loaves and two candles with wax running down. Garlands of pine and red berries sag from the carved beams above, and "
        "a sled leans against the stone wall in shadow. Up the hill tiled roofs climb under snow toward a church tower, faint "
        "in the falling flakes. In front, small round prints lead across the lane, blue inside and gold along their rims."
    ),
}
CONCEPT = "Two winter evenings where one warm light brings somebody close."


def answer(directions, character, takes=(STATION, BAKERY), subject="fir tree"):
    return {
        "subject": subject,
        "concept": CONCEPT,
        "takes": [
            {"direction": directions[index % len(directions)], **take, "scene": take["scene"].replace("{name}", character)}
            for index, take in enumerate(takes)
        ],
    }


def payload_for(**values):
    values.setdefault("prompt", "聖誕夜的火車站")
    values.setdefault("rng", random.Random(7))
    return build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO,
            REPO / "configs" / "characters" / "kirby.yaml",
            preferred_generation_type="grand_scene",
            publish_after_generate=False,
            **values,
        )
    )


def run(tmp_path, response, *, mode="llm", picked=None, **values):
    """The real plan, writer checks, render step and workflow tool; only the LLM and the ComfyUI server are fakes."""
    payload = payload_for(**values)
    constraints = payload["constraints"]
    if picked:
        constraints["character"] = picked
        constraints["subject_context"] = {"subjects": [{"name": picked, "profile": {"role_description": PROFILE}}]}
    directions = [entry["id"] for entry in constraints["art_directions"]]
    registry = AssetRegistry(REPO)
    tools, skills = ToolRegistry(), SkillRegistry()
    register_media_service_tools(tools, tmp_path)
    tools.register("asset.ensure_workflow_ready", lambda p: registry.validate_workflow(p["workflow_name"]), "manifest")
    writer = ScriptedLLMManager([response(directions, constraints["character"])], repeat_last=True)
    register_agent_primitive_skills(skills, tools, tmp_path, prompt_engine=LLMPromptEngine(mode=mode, manager=writer))
    register_comfy_image_skills(skills, tools, tmp_path)
    planner = TaskPlanner(registry)
    plan = planner.build_plan(
        planner.create_goal(
            prompt=payload["prompt"],
            media_type=payload["media_type"],
            duration_seconds=int(payload["duration_seconds"]),
            style=str(payload["style"]),
            constraints=dict(constraints),
        )
    )
    with FakeComfy() as comfy:
        ComfyWorkflowToolset(registry, tmp_path / "comfy", comfy_host="127.0.0.1", comfy_port=comfy.port).register_tools(tools)
        result = WorkflowRunner(skills, retry_policy=RetryPolicy(max_attempts=1)).run(plan)
        return result, [painted(graph) for _process, graph in comfy.accepted]


def painted(graph):
    """The graph ComfyUI receives for one picture, read as a user would: what it is told to show, how large, in which steps."""

    def value(link):
        return graph[link[0]]["inputs"].get("value") if isinstance(link, list) else link

    latent = next(node["inputs"] for node in graph.values() if "Latent" in node["class_type"] and "width" in node["inputs"])
    texts = [str(value(node["inputs"]["text"])) for node in graph.values() if node["class_type"] == "CLIPTextEncode"]
    kinds = {node["class_type"] for node in graph.values()}
    return {"text": max(texts, key=len), "size": (value(latent["width"]), value(latent["height"])), "kinds": kinds}


def test_user_given_the_kirby_account_when_a_grand_scene_is_requested_then_it_is_one_feed_sized_still():
    """User Given the account config, When a grand scene is requested, Then the picture is a still exactly as wide as the feed keeps and no taller than 4:5, so nothing has to be enlarged, cropped or framed."""
    constraints = payload_for()["constraints"]

    assert payload_for()["media_type"] == "grand_scene"
    assert constraints["canvas_width"] == FEED_WIDTH
    assert constraints["canvas_width"] / constraints["canvas_height"] >= FEED_TALLEST


@pytest.mark.parametrize("picked", [None, PICKED], ids=["the-account's-own-character", "another-member-of-its-cast"])
def test_user_given_a_character_when_a_grand_scene_runs_then_every_picture_shows_that_character_in_one_whole_place(tmp_path, picked):
    """User Given the character picked for the run, When a grand scene runs, Then every picture names and describes that character inside one place told as a whole, is drawn once at feed size, and is offered for review."""
    result, pictures = run(tmp_path, answer, picked=picked)

    assert result.status == "success", result.to_dict()
    assert len(pictures) == 2
    shown = picked or payload_for()["constraints"]["character"]
    for picture, take in zip(pictures, (STATION, BAKERY), strict=True):
        width, height = picture["size"]
        assert width == FEED_WIDTH and width / height >= FEED_TALLEST
        assert not any(word in kind for kind in picture["kinds"] for word in ("Upscale", "ImageScale", "SetArea"))
        assert take["scene"].replace("{name}", shown) in picture["text"]
        if picked:
            assert "blue bandana" in picture["text"]
    media = collect_media_paths_from_run_result(result.to_dict())
    assert len(media) == 2 and all(Path(path).is_file() for path in media)


@pytest.mark.parametrize(
    "response",
    [
        lambda d, c: answer(d, "a small boy"),
        lambda d, c: answer(d, c, takes=(STATION, {**BAKERY, "scene": "{name} looks into a bakery beside a fir tree."})),
        lambda d, c: answer(d, c, takes=(STATION, {**BAKERY, "scene": BAKERY["scene"] + " No people."})),
        lambda d, c: answer(d, c, takes=(STATION, {**BAKERY, "scene": BAKERY["scene"].replace("fir tree", "lamp")})),
        lambda d, c: answer(d, c, takes=(STATION, STATION)),
        lambda d, c: answer(d, c, takes=(STATION,)),
    ],
    ids=["character-missing", "thin-scene", "exclusion", "subject-missing", "repeated-picture", "too-few-pictures"],
)
def test_user_given_a_weak_answer_when_a_grand_scene_runs_then_nothing_is_rendered(tmp_path, response):
    """User Given a writer answer without the character or the subject, with a thin scene, an exclusion or too few different pictures, When a grand scene runs, Then it fails and no picture is rendered."""
    result, pictures = run(tmp_path, response)

    assert result.status != "success"
    assert pictures == []


def test_user_given_no_llm_when_a_grand_scene_runs_then_it_refuses_instead_of_using_a_canned_scene(tmp_path):
    """User Given template mode, When a grand scene runs, Then no canned scene is invented and nothing is rendered."""
    result, pictures = run(tmp_path, answer, mode="template")

    assert result.status != "success"
    assert pictures == []


def test_user_given_a_finished_grand_scene_when_the_publish_copy_is_requested_then_it_is_about_these_pictures(tmp_path):
    """User Given a finished run, When publish copy is requested, Then the copy is briefed with the idea and with every scene, character included."""
    result, _ = run(tmp_path, answer, picked=PICKED)

    prompt, kind = _resolve_publish_prompt(result.to_dict(), fallback_prompt="聖誕夜的火車站")

    assert kind == "grand_scene"
    assert CONCEPT in prompt
    assert STATION["scene"].replace("{name}", PICKED) in prompt and BAKERY["scene"].replace("{name}", PICKED) in prompt


def brief_for_the_writer(clock):
    payload = payload_for()
    goal = TaskPlanner(AssetRegistry(REPO)).create_goal(
        prompt=payload["prompt"],
        media_type=payload["media_type"],
        duration_seconds=0,
        style=str(payload["style"]),
        constraints=dict(payload["constraints"]),
    )
    directions = [entry["id"] for entry in payload["constraints"]["art_directions"]]
    writer = ScriptedLLMManager([answer(directions, payload["constraints"]["character"])], repeat_last=True)
    LLMPromptEngine(mode="llm", manager=writer).build_grand_scene(goal, 2, today=clock)
    return str([request["messages"] for request in writer.text_model.requests])


def test_user_given_a_day_in_winter_when_the_scenes_are_written_then_the_writer_knows_that_day():
    """User Given a run on 25 December, When the scenes are written, Then the writer is told the day, so it does not paint a summer festival at Christmas."""
    assert "25 December" in brief_for_the_writer(date(2026, 12, 25))
    assert "3 July" in brief_for_the_writer(date(2026, 7, 3))


def test_user_given_news_that_is_not_in_the_picture_when_the_caption_is_written_then_the_caption_writer_never_hears_of_it():
    """User Given news that only led to a place, When the caption of the grand scene is written, Then the writer gets the scenes but not the news, so no post names an event the picture does not show."""
    payload = payload_for()
    goal = TaskPlanner(AssetRegistry(REPO)).create_goal(
        prompt=CONCEPT,
        media_type="publish_review",
        duration_seconds=0,
        style=str(payload["style"]),
        constraints={
            "source_generation_type": payload["constraints"]["source_generation_type"],
            "character": PICKED,
            "news_context": {"title": "智慧眼鏡獲全球科技研發獎", "keyword": "智慧眼鏡"},
            "news_grounding_required": True,
        },
    )
    writer = ScriptedLLMManager([{"caption": "熱氣球亮了。", "hashtags": "#熱氣球", "platform_captions": {}}], repeat_last=True)

    LLMPromptEngine(mode="llm", manager=writer).prepare_publish_caption(goal, "", [], ["instagram_graph"])

    briefs = str([request["messages"] for request in writer.text_model.requests])
    assert CONCEPT in briefs and PICKED in briefs
    assert "智慧眼鏡" not in briefs
    assert "the source it comes from" not in briefs
    assert "News grounding required: False" in briefs


PAIR = {
    "mode": "two_character_interaction",
    "subject_mode": "two_character_interaction",
    "selected_character": "Kirby",
    "is_same_group": False,
    "subjects": [
        {"slot": "primary", "group_name": "Kirby", "name": "Kirby", "profile": {"role_description": "Kirby is a small pink ball with a tiny smile."}},
        {"slot": "secondary", "group_name": "Kirby", "name": PICKED, "profile": {"role_description": PROFILE}},
    ],
}


def test_user_given_the_character_card_drew_two_characters_when_a_grand_scene_runs_then_both_are_in_every_picture(tmp_path):
    """User Given a run whose character card drew two characters, When a grand scene runs, Then every picture names and describes both, and only the one without a mouth is said to have none."""
    result, pictures = run(tmp_path, lambda d, _: answer(d, f"Kirby beside {PICKED}"), character_selection=PAIR)

    assert result.status == "success", result.to_dict()
    assert len(pictures) == 2
    for picture in pictures:
        assert "small pink ball" in picture["text"] and "blue bandana" in picture["text"]
        assert f"{PICKED} has no mouth" in picture["text"]
        assert "Kirby has no mouth" not in picture["text"]


def test_user_given_two_characters_when_one_is_left_out_of_a_picture_then_nothing_is_rendered(tmp_path):
    """User Given a run with two characters, When the writer leaves one of them out, Then the run fails and no picture is rendered."""
    result, pictures = run(tmp_path, lambda d, _: answer(d, "Kirby"), character_selection=PAIR)

    assert result.status != "success"
    assert pictures == []


def test_user_given_the_account_styles_when_many_grand_scenes_run_then_every_style_of_the_account_is_drawn():
    """User Given the styles switched on for the account, When grand scenes run again and again, Then each picture gets its own style and over time every one of those styles is used."""
    drawn = [
        [entry["id"] for entry in payload_for(rng=random.Random(seed))["constraints"]["art_directions"]] for seed in range(100)
    ]

    assert all(len(set(styles)) == 2 for styles in drawn)
    assert {style for styles in drawn for style in styles} == set(StyleLibrary("krea2").profiles())


def test_user_given_any_style_of_the_account_when_a_grand_scene_is_written_then_the_picture_is_made_in_that_style():
    """User Given any style of the account, with or without colours of its own, When a grand scene is written, Then the picture is asked for in that style."""
    constraints = payload_for()["constraints"]
    for style_id, profile in StyleLibrary("krea2").profiles().items():
        goal = GoalRequest(
            prompt="聖誕夜的火車站", media_type="grand_scene", duration_seconds=0, style="",
            constraints={**constraints, "art_directions": [{"id": style_id, **profile}]},
        )
        writer = ScriptedLLMManager([answer([style_id], constraints["character"])], repeat_last=True)
        bundle = LLMPromptEngine(mode="llm", manager=writer).build_grand_scene(goal, 2, today=date(2026, 12, 25))
        assert all(profile["prompt"].rstrip(". ") in picture["prompt"] for picture in bundle["prompt_sets"]), style_id


def test_user_given_one_of_two_characters_has_no_mouth_when_the_other_laughs_then_only_the_mouthless_one_is_held_back(tmp_path):
    """User Given Kirby beside a mouthless partner, When Kirby laughs, Then the pictures are drawn; When the partner is the one laughing, Then nothing is."""

    def acting(sentence):
        return lambda d, _: answer(
            d, f"Kirby beside {PICKED}", takes=[{**take, "scene": f"{take['scene']} {sentence}"} for take in (STATION, BAKERY)]
        )

    kirby_laughs, pictures = run(tmp_path / "a", acting("Kirby laughs at the snow."), character_selection=PAIR)
    assert kirby_laughs.status == "success", kirby_laughs.to_dict()
    assert len(pictures) == 2

    partner_laughs, pictures = run(tmp_path / "b", acting(f"{PICKED} laughs at the snow."), character_selection=PAIR)
    assert partner_laughs.status != "success"
    assert pictures == []


def test_user_given_two_characters_with_overlapping_names_when_only_the_longer_name_is_written_then_nothing_is_rendered(tmp_path):
    """User Given Waddle Dee beside Bandana Waddle Dee, When a scene names only Bandana Waddle Dee, Then the run fails, because Waddle Dee is missing."""
    plain = {**PAIR["subjects"][0], "name": "Waddle Dee"}
    pair = {**PAIR, "selected_character": "Waddle Dee", "subjects": [plain, PAIR["subjects"][1]]}

    result, pictures = run(tmp_path / "a", lambda d, _: answer(d, PICKED), character_selection=pair)
    assert result.status != "success"
    assert pictures == []

    result, pictures = run(tmp_path / "b", lambda d, _: answer(d, f"Waddle Dee beside {PICKED}"), character_selection=pair)
    assert result.status == "success", result.to_dict()
