"""Real-world intruder: a drawn character wanders into a real photograph, and a kid's taped sketch of it sits in the corner.

Acceptance scenarios are written first. The LLM provider and the ComfyUI tool are
injected at their public boundaries; the sketch-inset compositing runs on real
FFmpeg. Real GPU/LLM quality is covered by the live run recorded in docs.
"""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from agentic.app.character_publishing import _resolve_publish_prompt
from agentic.app.main import build_runtime
from agentic.character_anatomy import anatomy_canon
from agentic.minimax_prompting import extract_h3_scene_description
from agentic.runtime.contracts import MIN_VIDEO_DURATION_SECONDS, RunState
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.prompt_tasks.real_world_intruder import (
    CLIP_SECONDS,
    generate_real_world_intruder_story,
    keyframe_prompt,
    sketch_prompt,
)
from agentic.skills.real_world_intruder import LOCKED_SCENE, RealWorldIntruderSkills
from agentic.tools.context_services import CharacterGroupSelectionService
from agentic.tools.ffmpeg_adapter import FFmpegAdapter
from agentic.tools.sketch_inset_adapter import SketchInsetAdapter
from provider_fakes import ScriptedLLMManager

REPO_ROOT = Path(__file__).resolve().parents[2]

NEWS = {
    "title": "嘉義市夜市新推出草莓冰沙 排隊人潮繞整條街",
    "keyword": "夜市 草莓冰沙",
    "content": "嘉義市文化路夜市今天推出草莓冰沙，攤位前擺滿新鮮草莓，排隊人潮繞整條街。",
}
PINK = "Kirby is a round pink puffball with two short stubby arms, two round red feet, big dark-blue oval eyes and rosy cheeks"
ABILITY = "Inhales enemies and objects to copy their abilities or spit them out as star projectiles."
MOUTHLESS = "Waddle Dee is a tan, round creature with no mouth, small stubby arms, honey-colored feet"


def story_payload() -> dict:
    return {
        "premise": "A pink puffball wanders onto a night-market counter and tries to move a real strawberry.",
        "source_anchors": [{"source_excerpt": "新鮮草莓", "visual_mapping": "a glossy heap of fresh strawberries"}],
        "ability": "Uses its stubby arms and heavy round body to shove things much bigger than itself.",
        "event": "A new strawberry drink drew a queue around the whole street and the stall could barely keep up.",
        "plots": [
            "It steals the biggest strawberry and the whole heap follows it.",
            "It guards one strawberry from the queue until the bulbs blow out.",
            "It tries to restock the heap and ends up wearing it.",
        ],
        "plot": "It shoves the biggest strawberry proudly, gets splashed, then a bulb bangs and it is frightened.",
        "real_scene": "a night-market stall counter lit by warm bulbs, a glossy heap of fresh strawberries on a steel tray",
        "opening": "The character stands beside the heap, chest puffed out, both arms already on the biggest strawberry.",
        "beats": [
            {"start": 0, "text": "The character shoves one strawberry across the steel tray with both stubby arms, straining."},
            {"start": 4, "text": "The strawberry wobbles and squishes with a juicy splat; the character bounces back and flings its arms up."},
            {"start": 11, "text": "A string of bulbs above the stall pops with a bang and sparks; the character leaps in fright, eyes wide."},
        ],
        "soundscape": "distant night-market chatter, soft wet squish, tiny bouncy boing",
        "music": "N/A",
    }


def with_beat(payload: dict, number: int, addition: str) -> dict:
    payload["beats"][number]["text"] += f" {addition}"
    return payload


def write_story(payload: dict, profile: str = PINK) -> dict:
    client = PromptClient(mode="llm", manager=ScriptedLLMManager([payload], repeat_last=True))
    return generate_real_world_intruder_story(
        client, character="Kirby", character_profile=profile, character_ability=ABILITY, news_context=NEWS
    )


# ---- the story ----


def test_user_given_a_story_missing_a_part_when_it_is_written_then_it_is_rejected():
    """User Given an LLM answer without its beats, When the story is written, Then it is rejected instead of padded from a template."""
    payload = story_payload()
    del payload["beats"]

    with pytest.raises(ValueError, match="beats"):
        write_story(payload)


def test_user_given_a_story_part_that_is_not_plain_text_when_the_story_is_written_then_it_is_rejected():
    """User Given an LLM answer whose beat text is a nested object instead of a sentence, When the story is written, Then it is rejected, because the object's text would be pasted into the video prompt as a Python dict."""
    payload = story_payload()
    payload["beats"][0]["text"] = {"action": payload["beats"][0]["text"]}

    with pytest.raises(ValueError, match="beats"):
        write_story(payload)


@pytest.mark.parametrize(
    "starts",
    [[2, 6, 11], [0, 9, 6], [0, 6, 6], [0, 1, 9], [0, 7, 15], [0], [0, 3, 6, 9, 12], [0, float("nan")], [False, 6], [0, "6"]],
    ids=["late first beat", "out of order", "two at once", "too short to see", "starts as the clip ends", "one beat", "five beats",
         "not a number", "a yes or no", "a number written as text"],
)
def test_user_given_beats_the_clip_cannot_play_when_the_story_is_written_then_it_is_rejected(starts):
    """User Given beat times that do not start the clip, run backwards, leave no time to be seen or cut it into too many pieces, When the story is written, Then it is rejected before anything renders."""
    payload = story_payload()
    payload["beats"] = [{"start": start, "text": "The character shoves one strawberry across the steel tray."} for start in starts]

    with pytest.raises(ValueError, match="beats"):
        write_story(payload)


@pytest.mark.parametrize("starts", [[0, 11], [0, 3, 5, 12]], ids=["a long build and one turn", "four uneven beats"])
def test_user_given_the_writers_own_timing_when_the_clip_is_rendered_then_each_beat_starts_where_the_writer_put_it(tmp_path, starts):
    """User Given a story that places its own turns in the fifteen seconds, When the clip is rendered, Then the video prompt changes beat at exactly those moments, not at fixed fifths."""
    payload = story_payload()
    payload["beats"] = [{"start": start, "text": f"The character does thing number {start} to the strawberry heap."} for start in starts]

    scene = rendered_scene(tmp_path, write_story(payload))

    for start in starts[1:]:
        assert f"00:{start:02d}.000" in scene
    assert "00:10.000" not in scene


def test_user_given_only_one_plot_weighed_when_the_story_is_written_then_it_is_rejected():
    """User Given an answer that never compared different ways to tell the news, When the story is written, Then it is rejected, because the first idea is the same idea every time."""
    payload = story_payload()
    payload["plots"] = payload["plots"][:1]

    with pytest.raises(ValueError, match="plots"):
        write_story(payload)


def test_user_given_an_anchor_not_in_the_article_when_the_story_is_written_then_it_is_rejected():
    """User Given an anchor quote the article never says, When the story is written, Then the story is rejected so the scene stays grounded in the news."""
    payload = story_payload()
    payload["source_anchors"][0]["source_excerpt"] = "太空旅行"

    with pytest.raises(ValueError, match="source_excerpt"):
        write_story(payload)


@pytest.mark.parametrize("act", ["laughs out loud", "looks delighted", "whirls into a broad, delighted rolling loop"])
def test_user_given_a_mouthless_character_when_the_story_needs_a_mouth_then_it_is_rejected(act):
    """User Given a character whose profile says it has no mouth, When a gag line makes it laugh or look delighted, Then the story is rejected so no video is asked to draw a mouth."""
    payload = story_payload()
    with_beat(payload, 2, f"and it {act}")

    with pytest.raises(ValueError, match="mouth"):
        write_story(payload, profile=MOUTHLESS)


def test_user_given_a_mouthless_character_when_the_real_scene_is_a_delightful_place_then_the_story_is_kept():
    """User Given a character whose profile says it has no mouth, When the real scene is a delightful café with sunlight beaming in, Then the story is kept, because only a character that looks delighted makes the video model draw a mouth."""
    payload = story_payload()
    payload["real_scene"] += " in a delightful corner café with sunlight beaming through the window"

    story = write_story(payload, profile=MOUTHLESS)

    assert "delightful corner café" in story["real_scene"]


def test_user_given_a_key_object_that_is_paper_when_the_story_is_written_then_it_is_rejected():
    """User Given a key object that is paper or a screen, When the story is written, Then it is rejected, because nothing in it can move for the character to play with."""
    payload = story_payload()
    payload["real_scene"] += " The key object is the poster."

    with pytest.raises(ValueError, match="real_scene"):
        write_story(payload)


def test_user_given_quiet_and_gentle_beats_when_the_story_is_written_then_they_are_kept_as_written():
    """User Given a news item whose moment holds still and ends gently, When the story is written, Then it is kept as written, because how much the character moves follows the news, not a fixed arc."""
    payload = story_payload()
    payload["beats"][1]["text"] = "It freezes and waits, eyes on the last strawberry as it rocks on the edge of the tray."
    payload["beats"][2]["text"] = "It gently nudges the last strawberry back and settles beside it."

    story = write_story(payload)

    assert [beat["text"] for beat in story["beats"]] == [beat["text"] for beat in payload["beats"]]


def test_user_given_a_story_without_the_characters_own_ability_when_it_is_written_then_it_is_rejected():
    """User Given an LLM answer that never names what this character is known for doing, When the story is written, Then it is rejected, because the moment must be that ability used on the real world, not a generic push."""
    payload = story_payload()
    del payload["ability"]

    with pytest.raises(ValueError, match="ability"):
        write_story(payload)


def test_user_given_a_character_with_a_mouth_when_its_ability_uses_the_mouth_then_the_story_is_kept():
    """User Given Kirby, who has a mouth, When the story makes inhaling its ability and the plot, Then the story is kept so the ability shows on screen."""
    payload = story_payload()
    payload["ability"] = "Opens its mouth wide and inhales whatever is in front of it."
    payload["plot"] = "The character inhales the biggest strawberry in one go."

    story = write_story(payload)

    assert "inhales" in story["ability"] and story["plot"] == payload["plot"]


@pytest.mark.parametrize("ability", ["Inhales whatever is in front of it.", "Swallows the object whole."])
def test_user_given_a_mouthless_character_when_its_ability_needs_a_mouth_then_it_is_rejected(ability):
    """User Given a character whose profile says it has no mouth, When the story picks an ability that works through a mouth, Then it is rejected so no video is asked to draw one."""
    payload = story_payload()
    payload["ability"] = ability

    with pytest.raises(ValueError, match="mouth"):
        write_story(payload, profile=MOUTHLESS)


def test_user_given_an_ability_when_the_writer_is_asked_then_the_request_carries_the_character_and_asks_for_that_ability():
    """User Given a character and a news item, When the story writer is asked, Then the request names the character's own description and asks for its signature ability, so the model is not left to invent a generic prop push."""
    manager = ScriptedLLMManager([story_payload()], repeat_last=True)
    generate_real_world_intruder_story(
        PromptClient(mode="llm", manager=manager), character="Kirby", character_profile=PINK, character_ability=ABILITY, news_context=NEWS
    )

    asked = " ".join(str(message["content"]) for message in manager.text_model.requests[0]["messages"])
    assert PINK in asked and "ability" in asked


@pytest.mark.parametrize(
    "words", ["In one unbroken, gently tracking shot, the character", "The camera pushes in on the character", "The shot zooms in as the character"]
)
def test_user_given_a_beat_that_moves_the_camera_when_the_story_is_written_then_it_is_rejected(words):
    """User Given a beat that tracks, pushes in or zooms, When the story is written, Then it is rejected, because a camera word makes the video model follow the character and swell it to fill the frame."""
    payload = story_payload()
    payload["beats"][0]["text"] = f"{words} shoves one strawberry across the steel tray."

    with pytest.raises(ValueError, match="beats"):
        write_story(payload)




def prepare_story_request(tmp_path, *, ability):
    """Run the story step of a Kirby plan and return the text the writer model was sent."""
    manager = ScriptedLLMManager([story_payload()], repeat_last=True)
    engine = SimpleNamespace(client=PromptClient(mode="llm", manager=manager))
    goal = SimpleNamespace(
        prompt="", media_type="real_world_intruder", style="cute 2D cartoon",
        constraints={
            "character": "Kirby", "news_context": NEWS,
            "subject_context": {"subjects": [{"name": "Kirby", "profile": {"role_description": PINK, "ability": ability}}]},
        },
    )
    context = SimpleNamespace(plan=SimpleNamespace(goal=goal), node=SimpleNamespace(inputs={}, depends_on=[]),
                              state=RunState(goal={}, metadata={}, node_outputs={}))
    result = RealWorldIntruderSkills(RecordingTools(), tmp_path, llm_engine=engine).prepare_story(context)
    return result, " ".join(str(m["content"]) for m in manager.text_model.requests[0]["messages"])


def test_user_given_a_character_with_a_stored_ability_when_the_story_is_prepared_then_the_writer_is_given_that_ability(tmp_path):
    """User Given a character whose role row lists its abilities, When the story is prepared, Then the writer is handed exactly those abilities to pick from instead of guessing them."""
    result, asked = prepare_story_request(tmp_path, ability=ABILITY)

    assert result.status == "success" and ABILITY in asked


def test_user_given_a_story_that_opens_in_its_own_way_when_the_pictures_are_planned_then_the_first_frame_shows_it(tmp_path):
    """User Given a story that says how the character is at the first second, When the story is prepared, Then the first frame is drawn that way, not in one pose every clip shares."""
    result, _ = prepare_story_request(tmp_path, ability=ABILITY)

    assert result.outputs["opening"] in result.outputs["keyframe_prompt"]


def test_user_given_a_character_without_a_stored_ability_when_the_story_is_prepared_then_the_run_stops(tmp_path):
    """User Given a character whose role row has no ability, When the story is prepared, Then the run stops instead of inventing one."""
    with pytest.raises(ValueError, match="ability"):
        prepare_story_request(tmp_path, ability="")


@pytest.mark.skipif(not CharacterGroupSelectionService().is_configured(), reason="needs the role table (MySQL settings)")
def test_user_given_the_kirby_group_when_its_roles_load_then_every_role_carries_an_ability_into_its_profile():
    """User Given the Kirby group in the role table, When its roles are loaded, Then every role has an ability and the selected role's profile carries it."""
    selection = CharacterGroupSelectionService().select_random_character("Kirby")

    assert selection.candidates and all(candidate.ability for candidate in selection.candidates)
    assert selection.selected_profile["ability"]


# ---- the plan ----


def build_plan(tmp_path, *, human_review=False, duration_seconds=10):
    planner, _, _ = build_runtime(REPO_ROOT, output_root=tmp_path)
    goal = planner.create_goal(
        prompt="",
        media_type="real_world_intruder",
        duration_seconds=duration_seconds,
        style="cute 2D cartoon",
        constraints={"character": "Kirby", "require_human_review": human_review},
    )
    return planner.build_plan(goal)


def by_id(plan):
    return {node.node_id: node for node in plan.nodes}


def index_of(plan, node_id):
    return [node.node_id for node in plan.nodes].index(node_id)


def test_user_given_a_long_default_duration_when_the_plan_is_built_then_the_clip_is_the_gag_length_within_what_h3_accepts(tmp_path):
    """User Given a character whose default video duration is 30 seconds, When the plan is built, Then the single clip is the length the gag was written for, at least the pipeline's minimum and short enough for the H3 adapter."""
    clip = by_id(build_plan(tmp_path, duration_seconds=30))["intruder-clip"]

    assert round(clip.inputs["length"] / 24) == CLIP_SECONDS
    assert MIN_VIDEO_DURATION_SECONDS <= clip.inputs["length"] / 24
    assert clip.inputs["length"] <= 362  # the H3 adapter refuses longer clips at render time


def test_user_given_a_finished_plan_when_it_is_packaged_then_the_package_carries_the_composed_video(tmp_path):
    """User Given the plan, When the video is quality-checked, previewed and packaged, Then all three read the video that already carries the sketch, never the bare clip."""
    nodes = by_id(build_plan(tmp_path))

    def ancestors(node_id):
        found, pending = set(), [node_id]
        while pending:
            for parent in nodes[pending.pop()].depends_on:
                if parent not in found:
                    found.add(parent)
                    pending.append(parent)
        return found

    for node_id in ("native-h3-qa", "native-h3-package"):
        video_node = nodes[node_id].inputs["video_node"]
        assert video_node != "intruder-clip"
        assert video_node == "intruder-compose" or "intruder-compose" in ancestors(video_node)


def test_user_given_human_review_when_the_plan_is_built_then_no_video_renders_before_the_keyframe_is_approved(tmp_path):
    """User Given human review, When the plan is built, Then the keyframe has a review step and the clip starts from the approved frame."""
    plan = build_plan(tmp_path, human_review=True)
    nodes = by_id(plan)

    assert nodes["intruder-clip"].inputs["anchor_node"] == "intruder-keyframe-review"
    assert index_of(plan, "intruder-keyframe-review") < index_of(plan, "intruder-clip")


# ---- the skills ----


class RecordingTools:
    """A file-free fake at the public comfy tool boundary."""

    def __init__(self):
        self.calls = []

    def call(self, tool_name, payload):
        self.calls.append((tool_name, copy.deepcopy(payload)))
        return {"saved_files": ["rendered.mp4"]}


def skill_context(tmp_path, inputs, outputs, profile=PINK):
    goal = SimpleNamespace(
        prompt="",
        media_type="real_world_intruder",
        style="cute 2D cartoon",
        constraints={
            "character": "Kirby",
            "subject_context": {"subjects": [{"name": "Kirby", "profile": {"role_description": profile}}]},
        },
    )
    return SimpleNamespace(
        plan=SimpleNamespace(goal=goal),
        node=SimpleNamespace(inputs=inputs, depends_on=[]),
        state=RunState(goal={}, metadata={}, node_outputs=outputs),
    )


def stored_story():
    story = write_story(story_payload())
    return {**story, "keyframe_prompt": keyframe_prompt(story, character="Kirby", character_profile=PINK),
            "sketch_prompt": sketch_prompt(character="Kirby", character_profile=PINK)}


def rendered_scene(tmp_path, story) -> str:
    tools = RecordingTools()
    context = skill_context(
        tmp_path,
        {"kind": "clip", "workflow_name": "minimax_h3_i2va", "story_node": "intruder-story",
         "anchor_node": "intruder-keyframe", "width": 448, "height": 768, "length": 362},
        {"intruder-story": story, "intruder-keyframe": {"selected_assets": ["k.png"]}},
    )
    RealWorldIntruderSkills(tools, tmp_path).render_clip(context)
    return extract_h3_scene_description(tools.calls[0][1]["prompt"])


def test_user_given_a_keyframe_when_the_clip_is_rendered_then_h3_animates_that_frame_with_the_story_gag(tmp_path):
    """User Given an approved keyframe, When the clip is rendered, Then H3 animates that image-to-video with the story's gag and sound."""
    tools = RecordingTools()
    context = skill_context(
        tmp_path,
        {"kind": "clip", "workflow_name": "minimax_h3_i2va", "story_node": "intruder-story",
         "anchor_node": "intruder-keyframe", "width": 448, "height": 768, "length": 242},
        {"intruder-story": stored_story(), "intruder-keyframe": {"selected_assets": ["k.png"]}},
    )

    result = RealWorldIntruderSkills(tools, tmp_path).render_clip(context)

    tool, payload = tools.calls[0]
    assert result.status == "success"
    assert tool == "comfy.render_h3"
    assert payload["h3_mode"] == "i2va" and payload["image_path"] == "k.png"
    assert "shoves one strawberry" in payload["prompt"] and "night-market chatter" in payload["prompt"]


def test_user_given_a_mouthless_character_when_the_intrusion_is_drawn_and_animated_then_both_prompts_say_it_has_no_mouth_and_the_clip_opens_one_first_shot(tmp_path):
    """User Given a character whose description says it has no mouth, When the keyframe is described and the clip is rendered, Then both prompts say on their own that it has no mouth, and the clip prompt opens a single first shot that carries the locked scene."""
    tools = RecordingTools()
    story = write_story(story_payload(), profile=MOUTHLESS)
    context = skill_context(
        tmp_path,
        {"kind": "clip", "workflow_name": "minimax_h3_i2va", "story_node": "intruder-story",
         "anchor_node": "intruder-keyframe", "width": 448, "height": 768, "length": 242},
        {"intruder-story": story, "intruder-keyframe": {"selected_assets": ["k.png"]}},
        profile=MOUTHLESS,
    )

    RealWorldIntruderSkills(tools, tmp_path).render_clip(context)

    canon = anatomy_canon("Kirby", MOUTHLESS)
    scene = extract_h3_scene_description(tools.calls[0][1]["prompt"])
    assert canon and canon in scene
    assert scene.count("[Shot 1]") == 1 and LOCKED_SCENE in scene
    assert canon in keyframe_prompt(story, character="Kirby", character_profile=MOUTHLESS)


def test_user_given_a_written_ending_when_the_clip_is_rendered_then_the_last_shot_ends_with_that_ending_and_nothing_added(tmp_path):
    """User Given a story with its own ending, When the clip is rendered, Then the last shot ends with exactly that ending, so no fixed reaction line overrides what the character feels."""
    story = write_story(story_payload())

    scene = rendered_scene(tmp_path, story)

    assert scene.rstrip().endswith(story["beats"][-1]["text"])


def test_user_given_a_finished_run_when_publish_copy_is_prepared_then_it_tells_the_intrusion():
    """User Given a finished run, When publish copy is prepared, Then the copy source names the news item, the scene and the gag instead of an empty goal prompt."""
    story = write_story(story_payload())
    result = {"state": {"node_outputs": {"intruder-story": {**story, "news_context": {"title": "Strawberry smoothie news"}}}}}

    text, source = _resolve_publish_prompt(result, fallback_prompt="")

    assert source == "real_world_intruder"
    assert "Strawberry smoothie news" in text and "shoves one strawberry" in text


# ---- the corner sketch, on real FFmpeg ----

FPS = 24
SECONDS = 6
SIZE = (320, 560)


def make_source(path: Path, size: tuple[int, int] = SIZE, seconds: int = SECONDS) -> None:
    """A moving test picture with a stereo tone, so a copied audio track and a changed picture are both observable."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=size={size[0]}x{size[1]}:rate={FPS}:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-filter_complex", "[1:a]aformat=channel_layouts=stereo[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
        ],
        check=True,
    )


def make_sketch(path: Path) -> None:
    image = Image.new("RGB", (512, 512), (250, 250, 245))
    ImageDraw.Draw(image).ellipse([120, 120, 392, 392], outline=(0, 0, 0), width=14)
    image.save(path)


def frame_at(video: Path, second: float, directory: Path) -> np.ndarray:
    target = directory / f"{video.stem}_{second}.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(second), "-i", str(video), "-frames:v", "1", str(target)], check=True
    )
    return np.asarray(Image.open(target).convert("RGB"), dtype=np.int16)


@pytest.fixture(scope="module")
def composed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("inset")
    source, sketch, output = directory / "source.mp4", directory / "sketch.png", directory / "composed.mp4"
    make_source(source)
    make_sketch(sketch)
    result = SketchInsetAdapter(FFmpegAdapter()).compose(
        video_path=str(source), sketch_path=str(sketch), output_path=str(output)
    )
    return SimpleNamespace(directory=directory, source=source, output=output, result=result)


def test_user_given_a_clip_and_a_sketch_when_they_are_composed_then_the_picture_audio_and_length_are_unchanged(composed):
    """User Given a rendered clip and a taped sketch, When they are composed, Then the video keeps its canvas, frame rate, duration and stereo audio, so every later QA still passes."""
    source = FFmpegAdapter().probe_media(str(composed.source))
    output = FFmpegAdapter().probe_media(str(composed.output))

    assert (output["width"], output["height"]) == (source["width"], source["height"])
    assert abs(float(output["frame_rate"]) - float(source["frame_rate"])) < 0.15
    assert abs(float(output["duration"]) - float(source["duration"])) < 0.1
    assert output["has_audio"] and output["channels"] == source["channels"] == 2


def test_user_given_a_composed_clip_when_it_opens_then_the_sketch_sits_in_the_top_left_corner_and_nothing_else_changes(composed):
    """User Given a composed clip, When its first seconds are watched, Then the top-left corner shows the sketch and the rest of the picture is the original."""
    before = frame_at(composed.source, 1.0, composed.directory)
    after = frame_at(composed.output, 1.0, composed.directory)
    height, width = before.shape[:2]
    corner = (slice(0, int(height * 0.22)), slice(0, int(width * 0.4)))
    elsewhere = (slice(int(height * 0.4), height), slice(int(width * 0.4), width))

    assert np.abs(after[corner] - before[corner]).mean() > 10
    assert np.abs(after[elsewhere] - before[elsewhere]).mean() < 3


def test_user_given_a_composed_clip_when_it_ends_then_the_sketch_has_gone_and_the_scene_is_clean(composed):
    """User Given a composed clip, When its last second plays, Then the sketch has faded away and the top-left corner is the original picture again."""
    before = frame_at(composed.source, SECONDS - 0.7, composed.directory)
    after = frame_at(composed.output, SECONDS - 0.7, composed.directory)

    assert np.abs(after - before).mean() < 3


def test_user_given_a_landscape_clip_when_the_sketch_is_taped_then_it_stays_a_small_corner_note(tmp_path):
    """User Given a 16:9 clip, When the sketch is taped in, Then the sketch covers a small corner of the frame, not a large part of the scene's height."""
    source, sketch, output = tmp_path / "wide.mp4", tmp_path / "sketch.png", tmp_path / "wide_out.mp4"
    make_source(source, (640, 360), seconds=2)
    make_sketch(sketch)
    SketchInsetAdapter(FFmpegAdapter()).compose(video_path=str(source), sketch_path=str(sketch), output_path=str(output))

    before = frame_at(source, 1.0, tmp_path)
    after = frame_at(output, 1.0, tmp_path)
    changed_rows = np.where(np.abs(after - before).mean(axis=(1, 2)) > 8)[0]

    assert len(changed_rows) > 0
    assert changed_rows.max() < before.shape[0] * 0.35
