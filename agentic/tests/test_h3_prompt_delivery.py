from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.registry import ToolRegistry
from agentic.skills.longvideo import LongVideoSkills
from agentic.tools.comfyui.h3 import ComfyH3Toolset


class RecordedTextModel:
    """LLM transport fake using the JSON response contract retained in run records."""

    def __init__(self, responses: list[dict]) -> None:
        self.responses = iter(responses)
        self.calls: list[dict] = []

    def chat_completion(self, messages: list[dict], **kwargs) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        response = json.dumps(next(self.responses))
        if callable(kwargs.get("_response_validator")):
            kwargs["_response_validator"](response)
        return response


class CapturingVideoRenderer:
    """GPU boundary fake matching the saved_files contract of completed Comfy runs."""

    def __init__(self) -> None:
        self.payload: dict | None = None

    def __call__(self, payload: dict) -> dict:
        self.payload = payload
        return {"saved_files": [str(Path(payload["run_dir"]) / "video.mp4")]}


def segment_context(prompt: object) -> SkillContext:
    goal = GoalRequest(
        prompt="A paper boat reaches the harbor.", media_type="long_video", style="watercolor",
        constraints={},
    )
    segment = {
        "segment_id": "segment-1", "visual": "Earlier planning text.",
        "action": "Planning action.", "camera": "Planning camera advice.",
    }
    node = ExecutionNode(
        node_id="segment-video-01", skill_name="longvideo.render_segment_video",
        inputs={"segment_index": 0, "recipe": "t2v", "workflow_name": "minimax_h3_t2va",
                "render_tool": "comfy.render_h3", "length": 120,
                "h3_prompt_node": ""},
        depends_on=["segment-prompt-01"],
    )
    state = RunState(goal={}, metadata={}, node_outputs={
        "script-plan": {"segments": [segment]}, "idea-brief": {"negative_prompt": ""},
        "segment-prompt-01": {"prompt": prompt, "overall_soundscape": "Wind and water move softly.",
                              "non_diegetic_music": "N/A"},
    })
    return SkillContext(plan=ExecutionPlan(goal=goal, workflow_name="longvideo", nodes=[node]), node=node, state=state)


@pytest.mark.parametrize("recipe", ["t2v", "anchor_first_last"])
def test_user_given_llm_scene_when_rendered_then_h3_receives_that_scene_and_its_audio(tmp_path: Path, recipe: str) -> None:
    """User Given a final LLM scene, When the segment renders with or without anchor frames, Then the H3 payload carries that scene and its soundscape (a past bug rendered without the LLM prompt)."""
    description = "A watercolor paper boat tilts into a gust, slides past a buoy, and settles in the harbor. The camera tracks alongside it."
    context = segment_context(description)
    context.node.inputs["recipe"] = recipe
    if recipe == "anchor_first_last":
        context.node.inputs["anchor_nodes"] = {"first": "first-frame", "last": "last-frame"}
        context.state.node_outputs["first-frame"] = {"frame_path": str(tmp_path / "first.png")}
        context.state.node_outputs["last-frame"] = {"frame_path": str(tmp_path / "last.png")}
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([
        {"prompt": description, "narration": "The boat reaches shelter.",
         "overall_soundscape": "Wind and water move softly.", "non_diegetic_music": "N/A"},
    ])))
    prepared = engine.prepare_segment(context.plan.goal, context.state["script-plan"]["segments"][0], "")
    context.state.node_outputs["segment-prompt-01"] = prepared
    if recipe != "t2v":
        context.node.inputs["h3_prompt_node"] = "segment-h3-prompt-01"
        context.state.node_outputs["segment-h3-prompt-01"] = prepared
    renderer = CapturingVideoRenderer()
    tools = ToolRegistry()
    tools.register("comfy.render_h3", renderer, "Comfy GPU boundary")

    result = LongVideoSkills(tools, tmp_path).render_segment_video(context)

    assert result.status == "success"
    assert description in renderer.payload["prompt"]
    assert "Wind and water move softly" in renderer.payload["prompt"]


def test_user_given_conditioning_frames_when_h3_prompt_is_prepared_then_vision_model_receives_them_in_order(tmp_path: Path) -> None:
    """User Given approved first and last frames, When the H3 prompt is prepared, Then the vision model receives both frames in role order and its scene is used."""
    first_frame = tmp_path / "first.png"
    last_frame = tmp_path / "last.png"
    first_frame.write_bytes(b"first frame test fixture")
    last_frame.write_bytes(b"last frame test fixture")
    scene = "The masked knight turns toward the warning monitor and lifts one hand to the visor."
    vision_model = RecordedTextModel([
        {"prompt": scene, "overall_soundscape": "One monitor beep.", "non_diegetic_music": "N/A"}
    ])
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision_model),
    )

    prepared = engine.prepare_h3_segment(
        GoalRequest(prompt="A knight sees a warning", media_type="long_video", style="comics"),
        {"segment_id": "segment-1", "visual": "The knight reacts to the monitor."},
        draft_prompt="A masked knight reacts to the monitor.",
        overall_soundscape="Clinic room tone.",
        non_diegetic_music="N/A",
        duration_seconds=5.0,
        image_references=[
            {"path": str(first_frame), "label": "<Picture 1>", "role": "first-frame input"},
            {"path": str(last_frame), "label": "<Picture 2>", "role": "last-frame input"},
        ],
    )

    assert prepared["prompt"] == scene
    assert vision_model.calls[0]["kwargs"]["images"] == [str(first_frame), str(last_frame)]


SERIAL_CAST = "- Dede: Yellow duckling with a blue bow tied on its head"
SERIAL_ACTION = "Kirby shows the key to Dede, who tilts his head."
SERIAL_OUTCOME = "Dede stays beside Kirby, still looking at the key."


def _serial_goal(episode_number: int) -> GoalRequest:
    return GoalRequest(
        prompt="Kirby finds a small key and shows it to Dede.",
        media_type="long_video",
        style="bold flat-color cartoon",
        constraints={
            "serial_mode": True,
            "serial_episode_number": episode_number,
            "serial_cast": SERIAL_CAST,
        },
    )


def _serial_scene_with(segment_extra: dict) -> str:
    vision_model = RecordedTextModel(
        [{"prompt": "Kirby lifts the key.", "overall_soundscape": "Soft grass.", "non_diegetic_music": "N/A"}]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision_model),
    )
    prepared = engine.prepare_h3_segment(
        _serial_goal(2),
        {"segment_id": "segment-1", "action": SERIAL_ACTION, "effect": SERIAL_OUTCOME, **segment_extra},
        draft_prompt="Kirby holds up the key.",
        overall_soundscape="Soft grass.",
        non_diegetic_music="N/A",
        duration_seconds=10.0,
        image_references=[],
    )
    return prepared["prompt"]


@pytest.mark.parametrize(
    "bad_prompt",
    [
        "### Bad Heading Kirby leaps at the ball. 0.00-3.00 s: Kirby runs. 3.00-6.00 s: Kirby leaps beside Dede. 6.00-9.00 s: Kirby rolls. 9.00-12.00 s: Kirby kicks. 12.00-15.00 s: Kirby lands.",
        (
            "In the sunlit road view, pink Kirby stands beside the blue ball and Dede. "
            "0.00-3.00 s: Kirby charges at the blue ball beside Dede. "
            "3.00-6.00 s: Kirby leaps over the ball beside Dede. "
            "6.00-9.00 s: Kirby rebounds and hangs in midair beside Dede. "
            "9.00-12.00 s: Kirby lands beside Dede. "
            "12.00-15.00 s: Kirby holds the final pose for two seconds beside Dede."
        ),
        (
            "In the sunlit road view, pink Kirby stands beside the blue ball and Dede. "
            "0.00-5.00 s: Kirby charges at the blue ball beside Dede. "
            "5.00-15.00 s: Kirby tumbles beside Dede."
        ),
    ],
)
def test_user_given_grounded_h3_scene_with_markdown_freezes_or_sparse_beats_when_prepared_then_it_is_rejected_and_rewritten(
    tmp_path: Path, bad_prompt: str
) -> None:
    """User Given a grounded serial clip whose vision model returns markdown headings, static freeze/midair-hover wording, or sparse timed beats When prepare_h3_segment runs Then it refuses the defect and accepts only tight continuous timed prose."""
    picture = tmp_path / "tail.png"
    Image.new("RGB", (64, 64), "white").save(picture)
    bad = {"prompt": bad_prompt, "overall_soundscape": "Grass.", "non_diegetic_music": "N/A"}
    clean = {
        "prompt": (
            "In the full-bleed crayon roadside view, pink Kirby stands beside the blue ball and Dede. "
            "0.00-3.00 s: Kirby charges at the blue ball and pushes it across the road beside Dede. "
            "3.00-6.00 s: The ball bounces back and Kirby leaps beside Dede to grab it. "
            "6.00-9.00 s: Kirby tumbles backward in a squash-and-stretch roll while Dede scrambles after the ball. "
            "9.00-12.00 s: Kirby springs back onto his feet and dashes right after the wobbling ball beside Dede. "
            "12.00-15.00 s: Kirby stomps his red feet in playful shock with wide eyes beside Dede as the ball bounces past."
        ),
        "overall_soundscape": "Soft road scuff and ball thump.",
        "non_diegetic_music": "N/A",
    }
    vision = RecordedTextModel([bad, clean])
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision))

    prepared = engine.prepare_h3_segment(
        _serial_goal(2),
        {"segment_id": "2", "action": "0.00-3.00 s: Kirby pushes the ball.", "effect": "The ball rolls."},
        draft_prompt="Stale blind draft mentioning an off-screen truck.",
        overall_soundscape="Grass.",
        non_diegetic_music="N/A",
        duration_seconds=15.0,
        image_references=[{"path": str(picture), "label": "<Picture 1>", "role": "first-frame input"}],
    )

    assert prepared["prompt"] == clean["prompt"]


def test_user_given_a_serial_clip_when_its_h3_scene_is_written_then_the_planned_action_and_result_reach_h3_once_without_still_image_wording() -> None:
    """User Given a serial clip with a planned action, a visible result and a still-image brief When the H3 scene is written Then H3 gets the action once and the result once, and no still-image wording."""
    scene = _serial_scene_with({"visual": "Frozen instant on the meadow: Kirby holds the key."})

    assert scene.count(SERIAL_ACTION) == 1
    assert scene.count(SERIAL_OUTCOME) == 1
    assert "frozen instant" not in scene.casefold()


def test_user_given_a_tracking_plan_whose_action_still_marks_shots_when_the_h3_scene_is_written_then_the_marks_are_dropped_so_the_clip_stays_one_continuous_shot() -> None:
    """User Given a plan whose camera is one sideways tracking shot but whose action marks [Shot 2] and [Shot 3] When the H3 scene is written Then no shot marks reach H3, because marks that the camera plan does not back make H3 cut to places the plan never showed."""
    scene = _serial_scene_with(
        {
            "camera": "A low tracking shot moves sideways with Kirby the whole time.",
            "action": "0.00-3.00 s: Kirby grabs the key. 3.00-6.50 s: [Shot 2] Kirby is yanked forward. 6.50-10.00 s: [Shot 3] Kirby weaves past the lanterns.",
        }
    )

    assert "[Shot" not in scene
    assert "3.00-6.50 s: Kirby is yanked forward." in scene


def test_user_given_nested_llm_prompt_when_repaired_then_only_scene_text_is_accepted() -> None:
    """User Given an LLM prompt object like the retained failed run, When the response is repaired, Then the accepted prompt is description text rather than a serialized object."""
    description = "Kirby catches a drifting lantern and lifts it above the canal."
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([
        {"prompt": {"video_prompt": {"description": description}, "image_prompt_alternative": "Unused still."},
         "narration": {"voiceover_style": "Unused explanation."}},
        {"prompt": description, "narration": "The lantern is safe.",
         "overall_soundscape": "Canal water moves softly.", "non_diegetic_music": "N/A"},
    ])))

    result = engine.prepare_segment(GoalRequest(prompt="Save the lantern", media_type="long_video"),
                                    {"segment_id": "segment-1", "visual": "Lantern rescue"}, "")

    assert result["prompt"] == description


def test_user_given_unrepairable_prompt_when_prepared_then_generation_stops() -> None:
    """User Given repeated non-text LLM prompts, When repairs cannot produce a description, Then preparation fails rather than returning a serialized response or a template."""
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([
        {"prompt": {"description": "Kirby jumps."}, "narration": "Kirby jumps."},
    ] * 3)))
    with pytest.raises(PromptGenerationError, match="prompt"):
        engine.prepare_segment(GoalRequest(prompt="Kirby jumps", media_type="long_video"), {"segment_id": "segment-1", "visual": "Kirby jumps."}, "")


@pytest.mark.parametrize("prompt", [{"description": "Kirby jumps."}, "   "])
def test_user_given_invalid_prompt_when_render_requested_then_h3_is_not_submitted(tmp_path: Path, prompt: object) -> None:
    """User Given a non-text or blank prompt, When rendering is requested, Then it fails before submission to the GPU provider."""
    renderer = CapturingVideoRenderer()
    tools = ToolRegistry()
    tools.register("comfy.render_h3", renderer, "Comfy GPU boundary")

    with pytest.raises(ValueError, match="prompt"):
        LongVideoSkills(tools, tmp_path).render_segment_video(segment_context(prompt))

    assert renderer.payload is None


def test_user_given_nested_prompt_at_tool_entry_when_called_then_h3_rejects_it(tmp_path: Path) -> None:
    """User Given a nested prompt at the H3 tool entry, When the tool is called, Then invalid content is rejected before contacting ComfyUI."""
    repo = Path(__file__).resolve().parents[2]
    toolset = ComfyH3Toolset(AssetRegistry(repo / "agentic", models_root=repo), tmp_path)

    with pytest.raises(ValueError, match="prompt"):
        toolset.execute({"workflow_name": "minimax_h3_i2va", "run_dir": str(tmp_path / "run"), "prompt": {"description": "Kirby runs."}})
