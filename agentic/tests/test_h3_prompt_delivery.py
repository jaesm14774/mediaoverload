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
from agentic.skills.agent_primitives import AgentMediaSkills
from agentic.skills.longvideo import LongVideoSkills
from agentic.storyboard import format_native_h3_prompt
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


@pytest.mark.parametrize("recipe", ["t2v", "anchor_first", "anchor_last", "anchor_first_last", "reference_bundle"])
def test_user_given_llm_scene_when_rendered_then_h3_receives_mode_specific_scene_and_audio_fields(tmp_path: Path, recipe: str) -> None:
    """User Given a final LLM scene and conditioning recipe, When the segment renders, Then H3 receives the official mode fields and image alignment."""
    description = "A watercolor paper boat tilts into a gust, slides past a buoy, and settles in the harbor. The camera tracks alongside it."
    context = segment_context(description)
    context.node.inputs["recipe"] = recipe
    context.node.inputs["anchor_nodes"] = {"first": "first-frame", "last": "last-frame"}
    if recipe in {"anchor_first", "anchor_first_last"}:
        context.state.node_outputs["first-frame"] = {"frame_path": str(tmp_path / "first.png")}
    if recipe in {"anchor_last", "anchor_first_last"}:
        context.state.node_outputs["last-frame"] = {"frame_path": str(tmp_path / "last.png")}
    if recipe == "reference_bundle":
        context.node.inputs["reference_node"] = "reference-images"
        context.state.node_outputs["reference-images"] = {"reference_manifest": [{
            "path": str(tmp_path / "ref.png"), "type": "image", "prompt_label": "<Picture 1>",
            "role": "identity", "retention": "appearance",
        }]}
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
    context.node.inputs["render_tool"] = "comfy.render_h3"

    result = LongVideoSkills(tools, tmp_path).render_segment_video(context)

    assert result.status == "success"
    assert "integrated_multimodal_description:" in renderer.payload["prompt"] or "subject_definitions:" in renderer.payload["prompt"]
    assert "overall_soundscape:" in renderer.payload["prompt"]
    assert "non_diegetic_music:" in renderer.payload["prompt"]
    if recipe == "anchor_first":
        assert "<Picture 1> (from [Shot 1]) is fully referenced" in renderer.payload["prompt"]
    elif recipe == "anchor_last":
        assert "<Picture 1> (from [Shot 1]) aligns with the 5.00-second mark" in renderer.payload["prompt"]
    elif recipe == "anchor_first_last":
        assert "<Picture 1> (from [Shot 1]) aligns with the 0.00-second mark" in renderer.payload["prompt"]
        assert "<Picture 2> (from [Shot 1]) aligns with the 5.00-second mark" in renderer.payload["prompt"]
    elif recipe == "reference_bundle":
        assert "subject_definitions:" in renderer.payload["prompt"]
    assert description in renderer.payload["prompt"]
    assert prepared["narration"] == "The boat reaches shelter."


def test_user_given_a_reviewed_keyframe_and_action_prompt_when_short_h3_renders_then_the_first_request_uses_the_official_i2va_contract(tmp_path: Path) -> None:
    """User Given a reviewed keyframe and action-only short-video prompt When the first H3 I2VA request is submitted Then the prompt uses official image alignment and separate audio fields without motion-style rules overriding the action."""
    renderer = CapturingVideoRenderer()
    tools = ToolRegistry()
    tools.register("comfy.render_h3", renderer, "Comfy GPU boundary")
    image_path = tmp_path / "selected-first-frame.png"
    image_path.write_bytes(b"test frame at the external image boundary")
    action = (
        "Kirby coils into a tight ball, rockets diagonally toward the fuel can, "
        "strikes its rim, and rebounds into a balanced landing as the camera tracks upward."
    )
    node = ExecutionNode(
        node_id="animate-video",
        skill_name="image.animate",
        inputs={"workflow_name": "minimax_h3_i2va", "image_path": str(image_path), "length": 240},
        depends_on=["idea-brief"],
    )
    context = SkillContext(
        plan=ExecutionPlan(
            goal=GoalRequest(
                prompt="Animate Kirby reaching the fuel can",
                media_type="text2img2video",
                duration_seconds=10,
                style="simple doodle",
                constraints={
                    "visual_style_profile": {
                        "prompt": "wobbly ballpoint lines",
                        "motion": "slow contemplative drift",
                    }
                },
            ),
            workflow_name="short_video",
            nodes=[node],
        ),
        node=node,
        state=RunState(
            goal={},
            metadata={},
            node_outputs={
                "idea-brief": {
                    "prompt": action,
                    "overall_soundscape": "Air rushes, the metal rim rings, and Kirby's feet tap the can.",
                    "non_diegetic_music": "Fast taiko strikes build beneath a rising brass phrase.",
                }
            },
        ),
    )

    AgentMediaSkills(tools, tmp_path / "runs").animate_image(context)

    assert renderer.payload is not None
    h3_prompt = renderer.payload["prompt"]
    assert h3_prompt.startswith(
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    )
    assert "integrated_multimodal_description: [Shot 1]" in h3_prompt
    assert "Preserve its visible subject identity, pose, silhouette, colors, composition, and existing props." in h3_prompt
    assert action in h3_prompt
    assert "overall_soundscape: Air rushes" in h3_prompt
    assert "non_diegetic_music: Fast taiko" in h3_prompt
    assert "Selected visual style rules take priority" not in h3_prompt
    assert "slow contemplative drift" not in h3_prompt


def test_user_given_conditioning_images_and_scene_draft_when_h3_prompt_is_prepared_then_vision_model_receives_images(tmp_path: Path) -> None:
    """User Given approved first and last frames with a scene draft, When the H3 prompt is prepared, Then the vision model receives both frames in role order and returns separate audio fields."""
    first_frame = tmp_path / "first.png"
    last_frame = tmp_path / "last.png"
    first_frame.write_bytes(b"first frame test fixture")
    last_frame.write_bytes(b"last frame test fixture")
    vision_model = RecordedTextModel([
        {
            "prompt": "The masked knight turns toward the warning monitor and lifts one hand to the visor.",
            "overall_soundscape": "One monitor beep over quiet clinic room tone.",
            "non_diegetic_music": "N/A",
        }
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

    assert prepared["prompt"] == "The masked knight turns toward the warning monitor and lifts one hand to the visor."
    assert prepared["overall_soundscape"] == "One monitor beep over quiet clinic room tone."
    assert vision_model.calls[0]["kwargs"]["images"] == [str(first_frame), str(last_frame)]
    assert "first-frame input" in str(vision_model.calls[0]["messages"][1]["content"])
    assert "interpret those poses as successive views of the same subject" in str(vision_model.calls[0]["messages"][1]["content"])
    assert "ordered chain of positive physical-action beats" in str(vision_model.calls[0]["messages"][1]["content"])
    assert "slow gentle push-in" not in str(vision_model.calls[0]["messages"][1]["content"])
    assert "a locked camera" in str(vision_model.calls[0]["messages"][1]["content"])
    assert "still moving in the last frame" in str(vision_model.calls[0]["messages"][1]["content"])


def test_user_given_later_episode_plan_when_vision_prompt_repeats_prior_prop_then_h3_prompt_keeps_new_action_primary() -> None:
    """User Given a later serial episode with a new planned event When vision guidance repeats the prior episode prop Then H3 still receives the new action, outcome, and a brief-continuity instruction as primary."""
    action = "Kirby guides a lost firefly across moonlit stepping stones to a hollow tree."
    outcome = "The firefly reaches its glowing home beneath the old tree."
    vision_model = RecordedTextModel(
        [
            {
                "prompt": "Kirby cups a glowing star flower as the camera pushes into a macro close-up.",
                "overall_soundscape": "The flower hums softly in the garden night.",
                "non_diegetic_music": "A gentle glockenspiel melody.",
            }
        ]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(
            text_model=RecordedTextModel([]), vision_model=vision_model
        ),
    )
    prepared = engine.prepare_h3_segment(
        GoalRequest(
            prompt="Kirby follows the star flower's glow as it leads a lost firefly home.",
            media_type="long_video",
            style="watercolor storybook animation",
            constraints={"serial_mode": True, "serial_episode_number": 2},
        ),
        {
            "segment_id": "episode-2-segment-1",
            "action": action,
            "effect": outcome,
            "visual": "A distinct moonlit path leads away from the star flower to the firefly's home.",
        },
        draft_prompt="A lost firefly follows Kirby across the garden toward its home.",
        overall_soundscape="Night insects and soft steps on stone.",
        non_diegetic_music="N/A",
        duration_seconds=10.0,
        image_references=[],
    )

    scene = prepared["prompt"]
    assert scene.count(action) == 1
    assert scene.count(outcome) == 1
    assert scene.index(action) < scene.index(outcome)
    vision_request = str(vision_model.calls[0]["messages"][1]["content"])
    assert "This is a serial episode." in vision_request
    assert "show the characters, props and locations it names in the opening description" in vision_request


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


def _vision_engine() -> tuple[LLMPromptEngine, RecordedTextModel]:
    vision_model = RecordedTextModel(
        [{"prompt": "Kirby lifts the key.", "overall_soundscape": "Soft grass.", "non_diegetic_music": "N/A"}]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision_model),
    )
    return engine, vision_model


def test_user_given_the_first_serial_episode_when_an_h3_scene_is_written_then_the_planned_story_action_stays_primary() -> None:
    """User Given the first episode of a series with a planned action and outcome per clip When the H3 scene is written Then the clip still receives that action and outcome, as later episodes do, instead of whatever the picture suggests."""
    engine, _ = _vision_engine()

    prepared = engine.prepare_h3_segment(
        _serial_goal(1),
        {"segment_id": "episode-1-segment-2", "action": SERIAL_ACTION, "effect": SERIAL_OUTCOME, "visual": "Kirby and Dede on the meadow."},
        draft_prompt="Kirby holds up the key.",
        overall_soundscape="Soft grass.",
        non_diegetic_music="N/A",
        duration_seconds=10.0,
        image_references=[],
    )

    assert SERIAL_ACTION in prepared["prompt"]
    assert SERIAL_OUTCOME in prepared["prompt"]
    assert "prior reference" not in prepared["prompt"]


def test_user_given_a_serial_episode_when_an_h3_scene_is_written_then_the_writer_knows_the_cast_and_describes_only_the_opening_look() -> None:
    """User Given a series with a recurring duckling When the H3 scene is written for any episode Then the writer is told the duckling's real look and to keep the first frame's art style, and it writes only the opening look because the planned action is added to the scene after it."""
    for episode_number in (1, 2):
        engine, vision_model = _vision_engine()

        engine.prepare_h3_segment(
            _serial_goal(episode_number),
            {"segment_id": "segment-1", "action": SERIAL_ACTION, "effect": SERIAL_OUTCOME},
            draft_prompt="Kirby holds up the key.",
            overall_soundscape="Soft grass.",
            non_diegetic_music="N/A",
            duration_seconds=10.0,
            image_references=[],
        )

        request = str(vision_model.calls[0]["messages"][1]["content"])
        assert "Yellow duckling with a blue bow" in request
        assert "Keep the first frame's art style" in request
        assert "write only what the clip's opening shows" in request
        assert "nothing that happens after the opening" in request


def _serial_h3_request(tmp_path: Path, role: str) -> str:
    picture = tmp_path / "picture.png"
    Image.new("RGB", (64, 80), "white").save(picture)
    engine, vision_model = _vision_engine()
    engine.prepare_h3_segment(
        _serial_goal(1),
        {"segment_id": "segment-1", "action": SERIAL_ACTION, "effect": SERIAL_OUTCOME},
        draft_prompt="Kirby holds up the key.",
        overall_soundscape="Soft grass.",
        non_diegetic_music="N/A",
        duration_seconds=10.0,
        image_references=[{"path": str(picture), "label": "<Picture 1>", "role": role}],
    )
    return json.dumps(vision_model.calls[0]["messages"], ensure_ascii=False, default=str)


def test_user_given_a_serial_clip_built_from_a_character_picture_when_its_h3_scene_is_written_then_the_place_and_prop_size_are_drawn_and_the_hero_opens_mid_move(tmp_path: Path) -> None:
    """User Given a serial clip whose only picture shows the character on a blank backdrop When the H3 scene is written Then the writer is told that blank backdrop and pose are not the setting or the opening pose, to draw the planned place and how big the wanted prop is beside the hero, and to open with the hero already launched into the first move, with nothing telling it to take the location or starting pose from that picture."""
    request = _serial_h3_request(tmp_path, "identity")

    assert "plain backdrop of a character identity reference is not the setting" in request
    assert "how big the main prop is next to the protagonist" in request
    assert "already launched" in request and "never standing, waiting, waving or posing" in request
    assert "written as an action in progress" in request
    assert "or the segment plan" in request
    assert "source of truth for character identity and design, palette, art style, location" not in request
    assert "Keep the visible starting pose" not in request
    assert "clip's opening moment" not in request and "Use the supplied image as the opening instant" not in request


def test_user_given_a_serial_clip_that_continues_from_the_previous_frame_when_its_h3_scene_is_written_then_that_frames_setting_and_framing_govern_the_whole_scene(tmp_path: Path) -> None:
    """User Given a serial clip anchored on a real story frame (opening keyframe or prior tail frame) When the H3 scene is written Then the vision writer writes the complete scene grounded in that exact frame's framing, setting, and visible props, and stale pre-planned camera or props are never blindly appended to contradict the frame."""
    for role in ("first-frame input", "continuation"):
        picture = tmp_path / f"{role.replace(' ', '_')}.png"
        Image.new("RGB", (64, 80), "white").save(picture)
        grounded = (
            "In the same full-bleed medium view of the sunlit meadow, pink Kirby stands beside the red balloon and Dede. "
            "0.00-3.00 s: Kirby leaps toward the red balloon and snatches its string as Dede hops alongside. "
            "3.00-6.00 s: Kirby tugs the string hard while the balloon lifts him slightly across the grass past Dede. "
            "6.00-9.00 s: Kirby kicks his feet and tumbles forward as the balloon bobs overhead beside Dede. "
            "9.00-12.00 s: Kirby springs back up and lunges for the trailing ribbon while Dede dashes in to help. "
            "12.00-15.00 s: Kirby lands squarely on both feet beside Dede, stomping playfully with wide sparkling eyes as the balloon bounces above them."
        )
        vision = RecordedTextModel([{"prompt": grounded, "overall_soundscape": "Grass rustles.", "non_diegetic_music": "N/A"}])
        engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision))
        goal = _serial_goal(2)
        goal.constraints["visual_style_profile"] = {
            "prompt": "painterly digital poster illustration with one glowing light source behind the character and swirling flame shapes",
            "palette": "deep shadows with one bright accent",
        }
        prepared = engine.prepare_h3_segment(
            goal,
            {
                "segment_id": "segment-2",
                "camera": "Tight close-up by the inkwell and glass window.",
                "action": "0.00-5.00 s: Kirby slams into the inkwell near the glass window.",
                "effect": "The inkwell rattles by the window.",
            },
            draft_prompt="Kirby chases the balloon.",
            overall_soundscape="Soft grass.",
            non_diegetic_music="N/A",
            duration_seconds=15.0,
            image_references=[{"path": str(picture), "label": "<Picture 1>", "role": role}],
        )

        request = json.dumps(vision.calls[0]["messages"], ensure_ascii=False, default=str)
        assert "keep its exact setting, art style, framing" in request
        assert "is not the setting" not in request
        assert "never cut or zoom to a different framing" in request.casefold()
        assert "Scene draft:" not in request
        assert "Tight close-up" not in request
        assert "swirling flame shapes" not in request
        assert "lens flares" in request.casefold()
        assert "inkwell" not in prepared["prompt"]
        assert "Tight close-up" not in prepared["prompt"]
        assert "centred, large" not in prepared["prompt"]
        assert prepared["prompt"] == grounded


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
    assert len(vision.calls) == 2


def test_user_given_a_serial_clip_with_a_calm_planned_action_when_an_h3_scene_is_written_then_the_plan_is_performed_as_written_and_the_score_stays_quick() -> None:
    """User Given a serial clip and a slow lullaby score When the H3 scene is written Then the score direction asks for a quick playful pace and the planned action reaches H3 unchanged instead of being re-imagined by the picture writer."""
    for episode_number in (1, 2):
        engine, vision_model = _vision_engine()
        planned = "Kirby rolls the big red ball down the slope while Dede chases it, hopping."

        prepared = engine.prepare_h3_segment(
            _serial_goal(episode_number),
            {"segment_id": "segment-1", "action": planned, "effect": SERIAL_OUTCOME},
            draft_prompt="Kirby sleeps.",
            overall_soundscape="Soft grass.",
            non_diegetic_music="A slow lullaby.",
            duration_seconds=10.0,
            image_references=[],
        )

        request = str(vision_model.calls[0]["messages"][1]["content"])
        assert "never a slow lullaby" in request
        assert "push-in" not in request
        assert planned in prepared["prompt"]


def test_user_given_a_serial_clip_when_its_h3_scene_is_written_then_it_reads_as_one_clean_scene_without_instruction_text() -> None:
    """User Given a serial clip with a planned action, a visible result and a still-image brief When the H3 scene is written Then H3 gets the opening look, one continuous locked shot, the action once and the result once, and no instruction labels or still-image wording."""
    engine, _ = _vision_engine()

    prepared = engine.prepare_h3_segment(
        _serial_goal(2),
        {
            "segment_id": "segment-1",
            "action": SERIAL_ACTION,
            "effect": SERIAL_OUTCOME,
            "visual": "Frozen instant on the meadow: Kirby holds the key.",
        },
        draft_prompt="Kirby holds up the key.",
        overall_soundscape="Soft grass.",
        non_diegetic_music="N/A",
        duration_seconds=10.0,
        image_references=[],
    )

    scene = prepared["prompt"]
    assert scene.startswith("Kirby lifts the key.")
    assert "one continuous shot with a locked camera" in scene.casefold()
    assert scene.count(SERIAL_ACTION) == 1
    assert scene.count(SERIAL_OUTCOME) == 1
    for instruction_text in (
        "required", "visually primary", "takes priority", "Reference-aware",
        "Last frame (", "Current episode", "Frozen instant", "continuity point",
    ):
        assert instruction_text.casefold() not in scene.casefold()


def _serial_scene_with(segment_extra: dict) -> str:
    engine, _ = _vision_engine()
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


def test_user_given_a_serial_clip_with_a_planned_camera_when_its_h3_scene_is_written_then_that_camera_is_what_h3_reads_instead_of_a_fixed_locked_shot() -> None:
    """User Given a serial clip whose plan says the camera tracks sideways level with the chase When the H3 scene is written Then H3 reads that camera once, in place of the fixed locked-camera sentence, and the action and result still appear once each."""
    camera = "Low camera tracking sideways level with the chase from left to right."

    scene = _serial_scene_with({"camera": camera})

    assert scene.count(camera) == 1
    assert "locked camera" not in scene.casefold()
    assert scene.count(SERIAL_ACTION) == 1
    assert scene.count(SERIAL_OUTCOME) == 1


def test_user_given_a_planned_camera_that_carries_a_shot_label_when_the_h3_scene_is_written_then_the_label_is_dropped_so_h3_sees_one_clean_shot_marker() -> None:
    """User Given a serial plan whose camera text starts with a [Shot 1] label When the H3 scene is written Then the label is removed from the camera text, so the final H3 prompt cannot carry two [Shot 1] markers."""
    scene = _serial_scene_with({"camera": "[Shot 1] Medium shot tracking sideways along the counter."})

    assert "[Shot" not in scene
    assert "Medium shot tracking sideways along the counter." in scene


def test_user_given_shot_labels_in_any_case_or_spacing_when_the_h3_scene_is_written_then_h3_sees_no_extra_first_shot_marker() -> None:
    """User Given a plan whose camera, action or opening carries [shot 1] or [Shot 1] labels in odd case or spacing When the H3 scene is written Then no first-shot label is left in the scene and later planned cuts in the action are kept."""
    scene = _serial_scene_with(
        {
            "camera": "[shot 1]Wide tracking, then a hard cut.[Shot 2] Close-up on Kirby's face.",
            "action": "[Shot 1] 0.00-3.00 s: Kirby runs. [Shot 2] 3.00-6.00 s: a close-up of Kirby's grin.",
        }
    )

    assert "[shot 1]" not in scene.casefold()
    assert "Wide tracking, then a hard cut. Close-up on Kirby's face." in scene
    assert "[Shot 2] 3.00-6.00 s" in scene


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


def test_user_given_a_serial_clip_without_a_planned_camera_when_its_h3_scene_is_written_then_it_is_one_locked_shot() -> None:
    """User Given a serial clip whose plan carries no camera When the H3 scene is written Then H3 still gets one continuous locked shot, so a plan without a camera never leaves the shot undefined."""
    assert "one continuous shot with a locked camera" in _serial_scene_with({}).casefold()


def test_user_given_a_serial_episode_when_the_clip_prompt_is_written_then_the_recurring_cast_look_is_given() -> None:
    """User Given a series with a recurring duckling When a segment prompt is written Then the writer is given the duckling's real appearance instead of inventing one."""
    text_model = RecordedTextModel(
        [{"prompt": "Kirby shows Dede the key.", "narration": "A key.", "overall_soundscape": "Grass.", "non_diegetic_music": "N/A"}]
    )
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=text_model))

    engine.prepare_segment(_serial_goal(1), {"segment_id": "segment-1", "visual": "Kirby and Dede."}, "")

    assert "Yellow duckling with a blue bow" in str(text_model.calls[0]["messages"][1]["content"])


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
    assert result["narration"] == "The lantern is safe."


def test_user_given_nested_narration_when_repaired_then_voiceover_remains_text() -> None:
    """User Given valid scene text but nested narration, When the LLM response is repaired, Then both accepted output fields are text."""
    description = "Kirby lifts the lantern above the canal."
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([
        {"prompt": description, "narration": {"voiceover": "The lantern is safe."},
         "overall_soundscape": "Canal water moves softly.", "non_diegetic_music": "N/A"},
        {"prompt": description, "narration": "The lantern is safe.",
         "overall_soundscape": "Canal water moves softly.", "non_diegetic_music": "N/A"},
    ])))
    result = engine.prepare_segment(GoalRequest(prompt="Lantern rescue", media_type="long_video"), {"segment_id": "segment-1", "visual": description}, "")
    assert result["prompt"] == description
    assert result["narration"] == "The lantern is safe."


def test_user_given_unrepairable_prompt_when_prepared_then_generation_stops() -> None:
    """User Given repeated non-text LLM prompts, When repairs cannot produce a description, Then preparation fails rather than returning a serialized response or a template."""
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=RecordedTextModel([
        {"prompt": {"description": "Kirby jumps."}, "narration": "Kirby jumps."},
    ] * 3)))
    with pytest.raises(PromptGenerationError, match="prompt"):
        engine.prepare_segment(GoalRequest(prompt="Kirby jumps", media_type="long_video"), {"segment_id": "segment-1", "visual": "Kirby jumps."}, "")


@pytest.mark.parametrize("prompt", [None, {"description": "Kirby jumps."}, ["Kirby jumps."], "", "   "])
def test_user_given_invalid_prompt_when_render_requested_then_h3_is_not_submitted(tmp_path: Path, prompt: object) -> None:
    """User Given an empty or non-text prompt, When rendering is requested, Then it fails before submission to the GPU provider."""
    renderer = CapturingVideoRenderer()
    tools = ToolRegistry()
    tools.register("comfy.render_h3", renderer, "Comfy GPU boundary")

    with pytest.raises(ValueError, match="prompt"):
        LongVideoSkills(tools, tmp_path).render_segment_video(segment_context(prompt))

    assert renderer.payload is None


@pytest.mark.parametrize("mode", ["t2va", "i2va", "fl2va", "l2va", "ref2va"])
def test_user_given_nested_prompt_at_tool_entry_when_called_then_h3_rejects_it(tmp_path: Path, mode: str) -> None:
    """User Given a nested prompt at any H3 tool entry, When the tool is called, Then invalid content is rejected before contacting ComfyUI."""
    repo = Path(__file__).resolve().parents[2]
    toolset = ComfyH3Toolset(AssetRegistry(repo / "agentic", models_root=repo), tmp_path)

    with pytest.raises(ValueError, match="prompt"):
        toolset.execute({"workflow_name": f"minimax_h3_{mode}", "run_dir": str(tmp_path / "run"), "prompt": {"description": "Kirby runs."}})


def test_user_given_native_story_when_formatted_then_h3_gets_scene_without_editorial_context() -> None:
    """User Given native shots plus source and editorial records, When the H3 description is formatted, Then scene, camera and audio remain while source explanations and generic guidance stay out."""
    story = {
        "character": "Kirby", "base_prompt": "Kirby beside a canal.",
        "world": {"setting": "A moonlit canal.", "visual_language": "Watercolor with amber light."},
        "native_shots": [{"time": "0-15s", "action": "Kirby catches a lantern.",
                          "camera": "The camera tracks beside Kirby.", "state_change": "The lantern stops drifting."}],
        "native_audio": "Water ripples and a bright lantern chime.",
        "news_trace": {"source_fact": "SOURCE_RECORD_ONLY", "character_mapping": {"Kirby": "EDITORIAL_MAPPING_ONLY"}},
        "gag_card": {"prop_rule": "EDITORIAL_CARD_ONLY"},
    }

    prompt = format_native_h3_prompt(story)

    for description in ("moonlit canal", "Watercolor", "Kirby catches a lantern", "camera tracks", "lantern chime"):
        assert description in prompt
    for metadata in ("SOURCE_RECORD_ONLY", "EDITORIAL_MAPPING_ONLY", "EDITORIAL_CARD_ONLY",
                     "Video action and camera direction:", "Input relation:", "Follow the supplied creative brief"):
        assert metadata not in prompt
    assert story["news_trace"]["source_fact"] == "SOURCE_RECORD_ONLY"


@pytest.mark.parametrize("mode", ["t2va", "i2va", "fl2va", "l2va", "ref2va"])
@pytest.mark.parametrize("invalid", [False, True])
def test_user_given_native_description_when_rendered_then_every_h3_mode_validates_it(tmp_path: Path, mode: str, invalid: bool) -> None:
    """User Given a native scene and separate reference notes, When any H3 mode renders, Then the official mode prompt is delivered and nested output is rejected before GPU submission."""
    description = "Kirby catches a drifting lantern as the camera tracks beside the canal. Water ripples."
    goal = GoalRequest(prompt="Lantern rescue", media_type="native_h3_story", duration_seconds=15)
    node = ExecutionNode(node_id="native-h3-render", skill_name="longvideo.render_native_h3",
                         inputs={"workflow_name": "minimax_h3_test", "use_last_frame": mode == "fl2va"})
    references = [{"path": str(tmp_path / "reference.png"), "type": "image", "tag": "subject_1", "role": "subject", "retention": "appearance",
                   "summary": "EDITORIAL_REFERENCE_ONLY", "retention_analysis": "EDITORIAL_REVIEW_ONLY"}]
    state = RunState(goal={}, metadata={}, node_outputs={
        "native-story-prompt": {"prompt": {"description": description} if invalid else description,
                                "native_audio": "EDITORIAL_AUDIO_NOTE_ONLY"},
        "native-keyframe-source-check": {"first_frame_path": str(tmp_path / "first.png"), "last_frame_path": str(tmp_path / "last.png")},
        "native-l2va-frame-source-check": {"last_frame_path": str(tmp_path / "last.png")},
        "native-ref2va-reference-check": {"reference_manifest": references},
    })
    context = SkillContext(plan=ExecutionPlan(goal=goal, workflow_name="native", nodes=[node]), node=node, state=state)
    renderer = CapturingVideoRenderer()
    tools = ToolRegistry()
    for tool_name in ("comfy.render_h3",):
        tools.register(tool_name, renderer, "Comfy GPU boundary")
    skills = LongVideoSkills(tools, tmp_path)
    render = {"t2va": skills.render_native_h3_t2v, "i2va": skills.render_native_h3,
              "fl2va": skills.render_native_h3, "l2va": skills.render_native_h3_l2va,
              "ref2va": skills.render_native_h3_ref2va}[mode]

    if invalid:
        with pytest.raises(ValueError, match="prompt"):
            render(context)
        assert renderer.payload is None
    else:
        assert render(context).status == "success"
        assert "overall_soundscape:" in renderer.payload["prompt"]
        assert "non_diegetic_music:" in renderer.payload["prompt"]
        if mode == "i2va":
            assert "<Picture 1> (from [Shot 1]) is fully referenced" in renderer.payload["prompt"]
        elif mode == "fl2va":
            assert "<Picture 2> (from [Shot 1]) aligns" in renderer.payload["prompt"]
        elif mode == "l2va":
            assert "<Picture 1> (from [Shot 1]) aligns" in renderer.payload["prompt"]
        elif mode == "ref2va":
            assert "subject_definitions:" in renderer.payload["prompt"]
        assert description in renderer.payload["prompt"]
        if mode == "ref2va":
            assert renderer.payload["reference_manifest"] == references


def test_user_given_a_serial_clip_when_the_h3_scene_is_written_then_it_ends_with_the_protagonist_clearly_framed_with_open_room_and_every_character_as_a_separate_figure() -> None:
    """User Given an identity-only serial clip When the H3 scene is written Then the writer must name every recurring character exactly as listed and never merge two characters into one figure, and the finished scene closes with the protagonist fully in frame with a clear face and open room around them beside every other character, without forcing oversized crowding or still-moving endings."""
    for episode_number in (1, 2):
        engine, vision_model = _vision_engine()
        goal = _serial_goal(episode_number)
        goal.constraints["character"] = "Kirby"

        prepared = engine.prepare_h3_segment(
            goal,
            {"segment_id": "segment-1", "action": SERIAL_ACTION, "effect": SERIAL_OUTCOME},
            draft_prompt="Kirby holds up the key.",
            overall_soundscape="Soft grass.",
            non_diegetic_music="N/A",
            duration_seconds=15.0,
            image_references=[],
        )

        request = str(vision_model.calls[0]["messages"][1]["content"])
        assert "exactly as listed" in request
        assert "never merge two characters" in request
        assert "colours, clothing and accessories" in request
        last_sentence = prepared["prompt"].strip().split(". ")[-1]
        assert "Kirby" in last_sentence and "fully in frame with a visible face" in last_sentence
        assert "centred, large" not in last_sentence
        assert "still moving" not in last_sentence and "mid-move" not in last_sentence
        assert "every other character stays in frame beside Kirby" in last_sentence
        assert "on either side" not in last_sentence
        assert "visible face" in last_sentence


def test_user_given_a_series_style_that_asks_for_a_small_figure_in_a_calm_drifting_scene_when_clips_are_written_then_serial_writers_get_only_its_medium_and_colours() -> None:
    """User Given a series whose drawn style also describes a calm scene with a small character and slow drifting motion When the clip writer and the H3 scene writer prepare a serial clip Then both receive the style's medium, colours and exclusions but not its framing or motion, so the style cannot undo the planned shot and pacing, while a non-serial video still receives the whole style."""
    profile = {
        "prompt": "bold brush strokes on white paper",
        "composition": "the character small inside a calm swirling opening",
        "palette": "black ink with one indigo accent",
        "motion": "slow drifting petals",
        "avoid": "photographic textures",
    }

    def requests(serial: bool) -> list[str]:
        goal = GoalRequest(
            prompt="Kirby leaps for the rail.",
            media_type="long_video",
            duration_seconds=10,
            style="ink wash",
            constraints={"character": "Kirby", "visual_style_profile": profile, **({"serial_mode": True} if serial else {})},
        )
        planner = RecordedTextModel([{"segments": [{"segment_id": "s0", "visual": "v", "narration": "", "action": "Kirby leaps over the rail.", "cause": "c", "effect": "e", "camera": "locked"}]}])
        vision = RecordedTextModel([{"prompt": "Kirby by the rail.", "overall_soundscape": "Cloth.", "non_diegetic_music": "N/A"}])
        engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=planner, vision_model=vision))
        engine.segment_story(goal, "brief", 1, "playful")
        engine.prepare_h3_segment(
            goal,
            {"segment_id": "s0", "action": "Kirby leaps over the rail.", "effect": "The rail rattles."},
            draft_prompt="Kirby by the rail.",
            overall_soundscape="Cloth.",
            non_diegetic_music="N/A",
            duration_seconds=10.0,
            image_references=[],
        )
        return [str(model.calls[0]["messages"][1]["content"]) for model in (planner, vision)]

    for request in requests(serial=True):
        assert "bold brush strokes" in request and "one indigo accent" in request
        assert "photographic textures" in request
        assert "character small inside" not in request
        assert "slow drifting petals" not in request
    non_serial_clip_plan = requests(serial=False)[0]
    assert "character small inside" in non_serial_clip_plan
    assert "slow drifting petals" in non_serial_clip_plan


def test_user_given_a_serial_video_when_it_is_expanded_and_its_clips_are_written_then_no_writer_is_told_to_move_nonstop_or_never_hold() -> None:
    """User Given a serial video whose plot holds still on a reaction between big moves When the goal is expanded, its clips are planned and the H3 scene is written Then no request to any writer, system message included, forbids a held pose or demands motion all the way to the last frame, while a non-serial video keeps that demand."""
    nonstop = ("do not freeze", "still moving in the last frame", "moving energetically through the whole clip",
               "keep it moving through most of the shot", "do not settle early")

    def requests(serial: bool) -> str:
        goal = GoalRequest(
            prompt="Kirby is knocked over by a swinging trouser leg, gets up and stares at it.",
            media_type="long_video",
            duration_seconds=10,
            style="ink wash",
            constraints={"character": "Kirby", **({"serial_mode": True} if serial else {})},
        )
        text = RecordedTextModel([
            {"creative_brief": "Kirby and a swinging trouser leg.", "prompt": "Kirby tumbles.", "opening_keyframe_prompt": "Kirby by a rack."},
            {"segments": [{"segment_id": "s0", "visual": "v", "narration": "", "action": "Kirby tumbles across the floor, then stares.", "cause": "c", "effect": "e", "camera": "locked"}]},
        ])
        vision = RecordedTextModel([{"prompt": "Kirby by a rack.", "overall_soundscape": "Cloth.", "non_diegetic_music": "N/A"}])
        engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=text, vision_model=vision))
        engine.expand_goal(goal, "ink wash", [])
        engine.segment_story(goal, "brief", 1, "playful")
        engine.prepare_h3_segment(
            goal,
            {"segment_id": "s0", "action": "Kirby tumbles across the floor, then stares.", "effect": "The leg swings."},
            draft_prompt="Kirby by a rack.",
            overall_soundscape="Cloth.",
            non_diegetic_music="N/A",
            duration_seconds=10.0,
            image_references=[],
        )
        return " ".join(
            str(message["content"]) for model in (text, vision) for call in model.calls for message in call["messages"]
        ).casefold()

    serial_requests = requests(serial=True)
    for demand in nonstop:
        assert demand not in serial_requests
    assert "do not freeze" in requests(serial=False)


def test_user_given_cross_episode_continuation_frame_when_h3_scene_is_written_then_shot_two_zone_transition_is_allowed_without_contradicting_single_shot_rule(tmp_path) -> None:
    """User Given a serial Episode 2+ clip conditioned on the previous episode's tail frame When the H3 scene is written Then the prompt allows a story-motivated [Shot 2] transition into the new zone without contradicting itself with single-shot prohibitions, while within-episode I2VA stays locked to one continuous shot."""
    frame = tmp_path / "tail.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")

    def inspect_request(role: str) -> str:
        vision = RecordedTextModel(
            [
                {
                    "prompt": (
                        "Kirby stands in the snow before a striped ramp. "
                        "0.00-3.00 s: Kirby spins around and sprints up the striped ramp. "
                        "[Shot 2] 3.00-6.00 s: At the ramp crest, Kirby leaps onto the bright red rocket. "
                        "6.00-9.00 s: The foam rocket bends and flings Kirby into two somersaults. "
                        "9.00-12.00 s: Kirby lands beside the ramp clutching his head and wobbling dizzy. "
                        "12.00-15.00 s: Kirby stumbles forward chasing the spinning rocket."
                    ),
                    "overall_soundscape": "Crisp snow crunch and elastic foam boing.",
                    "non_diegetic_music": "Playful bouncy orchestral pizzicato score.",
                }
            ]
        )
        engine = LLMPromptEngine(
            mode="llm",
            manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision),
        )
        engine.prepare_h3_segment(
            GoalRequest(
                prompt="Kirby charges up the jump ramp onto the red rocket.",
                media_type="long_video",
                duration_seconds=30,
                style="storybook",
                constraints={"serial_mode": True, "serial_episode_number": 3, "character": "Kirby"},
            ),
            {
                "segment_id": "1",
                "action": "0.00-3.00 s: Kirby sprints up the ramp; 3.00-6.00 s: leaps onto rocket.",
                "cause": "Rocket sailed past the ramp.",
                "effect": "Kirby gets flung into somersaults.",
            },
            draft_prompt="Kirby sprints up the ramp.",
            overall_soundscape="Snow crunch.",
            non_diegetic_music="Playful orchestral score.",
            duration_seconds=15.0,
            image_references=[{"path": str(frame), "label": "<Picture 1>", "role": role}],
        )
        return str(vision.calls[0]["messages"][1]["content"])

    cross_ep_request = inspect_request("continuation")
    assert "[Shot 2] 3.00-6.00 s:" in cross_ep_request
    assert "never cutting to another room" not in cross_ep_request
    assert "Never add unnamed bystanders or off-screen props." not in cross_ep_request
    assert "never N/A" in cross_ep_request

    within_ep_request = inspect_request("first-frame input")
    assert "never cutting to another room" in within_ep_request
    assert "[Shot 2] 3.00-6.00 s:" not in within_ep_request


def test_user_given_grounded_serial_clip_when_h3_scene_is_written_then_series_medium_is_locked_against_3d_drift_and_garbled_text(tmp_path) -> None:
    """User Given a grounded serial clip with a 2D illustrated series look When the H3 scene is written Then the vision writer receives the series medium/palette lock against 3D CGI drift and an explicit ban on garbled text or letters on arches and signs."""
    frame = tmp_path / "opening.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")
    vision = RecordedTextModel(
        [
            {
                "prompt": (
                    "In the 2D hand-inked storybook snow clearing, pink Kirby stands beside the red wooden sleigh. "
                    "0.00-3.50 s: Kirby leans forward with bright eyes and pushes the red sleigh onto the snowy track. "
                    "3.50-7.50 s: The sleigh gathers speed smoothly along the trail as Kirby hops aboard and steers. "
                    "7.50-11.50 s: A sudden gust bends a pine branch across the trail, forcing Kirby to bank sharply past it. "
                    "11.50-15.00 s: Kirby steadies the sleigh on the clear ridge, blinking with a determined smile as snow drifts past."
                ),
                "overall_soundscape": "Crisp snow runners gliding and gentle winter wind.",
                "non_diegetic_music": "Warm adventurous woodwind and pizzicato score.",
            }
        ]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision),
    )
    goal = GoalRequest(
        prompt="Kirby launches the sleigh down the mountain trail.",
        media_type="long_video",
        duration_seconds=30,
        style="collector storybook illustration",
        constraints={
            "serial_mode": True,
            "serial_episode_number": 2,
            "character": "Kirby",
            "visual_style_profile": {
                "prompt": "2D hand-inked storybook illustration with crisp ink contours and flat painted shading",
                "palette": "bright berry red, soft sky blue, warm cream snow",
                "avoid": "3D CGI, glossy plastic, photorealism",
                "composition": "tiny distant figure in wide swirl",
                "motion": "slow floating drift",
            },
        },
    )
    engine.prepare_h3_segment(
        goal,
        {"segment_id": "1", "action": "0.00-3.50 s: Kirby launches the sleigh.", "cause": "c", "effect": "e"},
        draft_prompt="Kirby launches the sleigh.",
        overall_soundscape="Snow glide.",
        non_diegetic_music="Warm orchestral score.",
        duration_seconds=15.0,
        image_references=[{"path": str(frame), "label": "<Picture 1>", "role": "first-frame input"}],
    )
    request = str(vision.calls[0]["messages"][1]["content"])
    assert "collector storybook illustration" in request
    assert "bright berry red, soft sky blue, warm cream snow" in request
    assert "3D CGI, glossy plastic, photorealism" in request
    assert "tiny distant figure" not in request
    assert "slow floating drift" not in request
    assert "NEVER draw any letters, words, logos, or garbled text" in request


def test_user_given_a_grounded_serial_clip_when_h3_scene_is_written_then_spatial_continuity_keeps_object_positions_consistent_without_teleporting(tmp_path) -> None:
    """User Given a grounded serial clip When the H3 scene is written Then the vision writer enforces one stable spatial stage and continuous relative positions between protagonist and key objects so nothing teleports behind and ahead across frames."""
    frame = tmp_path / "opening.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")
    vision = RecordedTextModel(
        [
            {
                "prompt": (
                    "In a storybook workshop, pink Kirby stands left of the brass music box on the wooden table. "
                    "0.00-3.50 s: Kirby leans in with bright eyes and turns the brass crank on the right side of the box. "
                    "3.50-7.50 s: The lid springs open and a glowing mechanical bird hops out onto the table between them. "
                    "7.50-11.50 s: Kirby reaches gently toward the bird as it chirps and flaps up to perch on the open lid. "
                    "11.50-15.00 s: Kirby settles on both feet smiling warmly with blinking sparkling eyes as the bird tilts its head."
                ),
                "overall_soundscape": "Soft brass clicks, bright spring chime, and gentle wooden tap.",
                "non_diegetic_music": "Warm playful celesta and pizzicato melody.",
            }
        ]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision),
    )
    engine.prepare_h3_segment(
        GoalRequest(
            prompt="Kirby winds the music box.",
            media_type="long_video",
            duration_seconds=30,
            style="storybook",
            constraints={"serial_mode": True, "serial_episode_number": 1, "character": "Kirby"},
        ),
        {"segment_id": "1", "action": "0.00-3.50 s: Kirby turns the crank.", "cause": "c", "effect": "e"},
        draft_prompt="Kirby turns the crank.",
        overall_soundscape="Click.",
        non_diegetic_music="Warm melody.",
        duration_seconds=15.0,
        image_references=[{"path": str(frame), "label": "<Picture 1>", "role": "first-frame input"}],
    )
    request = str(vision.calls[0]["messages"][1]["content"])
    assert "stable spatial stage" in request.casefold()
    assert "relative position" in request.casefold()
    assert "closed container" not in request.casefold()


def test_user_given_a_grounded_serial_clip_when_h3_scene_is_written_then_expressions_must_match_visible_state_and_keep_core_payoff_in_frame(tmp_path) -> None:
    """User Given a grounded serial clip When the H3 scene is written Then facial expressions are required to match the dominant visible state (never smiling while a hazard/leak is still unresolved) and the core target stays visibly impacted in frame."""
    frame = tmp_path / "opening.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")
    vision = RecordedTextModel(
        [
            {
                "prompt": (
                    "In a sunlit courtyard, pink Kirby stands beside the leaking brass spout and dry clay pot. "
                    "0.00-3.50 s: Kirby rushes forward with wide alarmed eyes and grips the brass valve wheel tightly. "
                    "3.50-7.50 s: Kirby turns the valve shut with both arms until the gushing stream stops to a single drip. "
                    "7.50-11.50 s: Kirby steps back and lifts the revived pot as its green leaves perk up cleanly. "
                    "11.50-15.00 s: Only after the leak is fully stopped does Kirby settle on both feet and blink with a warm relieved smile."
                ),
                "overall_soundscape": "Rushing water slowing to a crisp metallic click and soft drips.",
                "non_diegetic_music": "Lively woodwind and plucked strings shifting from urgency to gentle relief.",
            }
        ]
    )
    engine = LLMPromptEngine(
        mode="llm",
        manager=SimpleNamespace(text_model=RecordedTextModel([]), vision_model=vision),
    )
    engine.prepare_h3_segment(
        GoalRequest(
            prompt="Kirby shuts off the overflowing valve before smiling.",
            media_type="long_video",
            duration_seconds=30,
            style="storybook",
            constraints={"serial_mode": True, "serial_episode_number": 2, "character": "Kirby"},
        ),
        {"segment_id": "1", "action": "0.00-3.50 s: Kirby shuts the valve.", "cause": "c", "effect": "e"},
        draft_prompt="Kirby shuts the valve.",
        overall_soundscape="Click.",
        non_diegetic_music="Woodwind.",
        duration_seconds=15.0,
        image_references=[{"path": str(frame), "label": "<Picture 1>", "role": "first-frame input"}],
    )
    request = str(vision.calls[0]["messages"][1]["content"]).casefold()
    assert "dominant visible state" in request
    assert "active" in request and ("hazard" in request or "leak" in request)
    assert "directly affected" in request or "visibly present" in request


def test_user_given_prior_episode_tail_reference_mode_when_rendering_opening_batch_then_flux_klein_continues_previous_world_instead_of_inventing_new_room(tmp_path) -> None:
    """User Given Episode 2+ opening keyframe batch with reference_mode='prior_episode_tail' When FLUX 3 Image Klein is invoked Then the edit prompt instructs continuing directly from the previous episode's ending world, lighting, and props instead of inventing a brand-new room."""
    from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, RunState, SkillContext
    from agentic.skills.agent_primitives import AgentMediaSkills

    captured_payloads: list[dict] = []

    class FakeTools:
        def call(self, tool_name: str, payload: dict):
            captured_payloads.append({"tool_name": tool_name, "payload": payload})
            out = tmp_path / "out.png"
            out.write_bytes(b"\x89PNG\r\n\x1a\n")
            return {"saved_files": [str(out)]}

    prior_tail = tmp_path / "ep1_tail.png"
    prior_tail.write_bytes(b"\x89PNG\r\n\x1a\n")
    goal = GoalRequest(
        prompt="Kirby steps toward the glowing gate right ahead of him.",
        media_type="long_video",
        duration_seconds=30,
        style="storybook",
        constraints={
            "serial_mode": True,
            "serial_episode_number": 2,
            "serial_opening_reference_mode": "prior_episode_tail",
            "character": "Kirby",
        },
    )
    node = ExecutionNode(
        node_id="opening-keyframe",
        skill_name="media.image.render_batch",
        inputs={
            "workflow_name": "flux3_image_klein_img2img",
            "width": 512,
            "height": 640,
            "image_count": 1,
            "suffix": "serial_opening",
            "reference_image_path": str(prior_tail),
            "reference_mode": "prior_episode_tail",
        },
        depends_on=["opening-frame-prompt-variants"],
    )
    plan = ExecutionPlan(goal=goal, workflow_name="minimax_h3_i2va", nodes=[node])
    state = RunState(
        goal={"prompt": goal.prompt},
        metadata={},
        node_outputs={
            "opening-frame-prompt-variants": {
                "prompt_sets": [{"label": "opening", "prompt": "Kirby leans toward the open gate."}]
            },
            "idea-brief": {"negative_prompt": "blurry"},
        },
    )
    skill = AgentMediaSkills(tools=FakeTools(), output_root=tmp_path, prompt_engine=None)  # type: ignore[arg-type]
    skill.render_image_batch(SkillContext(plan=plan, node=node, state=state))

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["tool_name"] == "comfy.workflow.image_to_image"
    sent_prompt = str(captured_payloads[0]["payload"]["prompt"])
    assert "ending frame of the previous episode" in sent_prompt.casefold()
    assert "brand-new scene" not in sent_prompt.casefold()
