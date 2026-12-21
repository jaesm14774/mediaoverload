"""Game sprite: one new skill made from a news item, used by the character on a news-derived target in one clip.

Acceptance scenarios are written first. The LLM provider and the ComfyUI tool are injected at their public
boundaries; real GPU/LLM quality is covered by the live run recorded in docs.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic.app.character_publishing import _resolve_publish_prompt
from agentic.app.main import build_runtime
from agentic.runtime.contracts import MIN_VIDEO_DURATION_SECONDS, RunState
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.prompt_tasks.game_sprite import CLIP_SECONDS, generate_game_sprite_story
from agentic.skills.game_sprite import GameSpriteSkills
from provider_fakes import ScriptedLLMManager

REPO_ROOT = Path(__file__).resolve().parents[2]

NEWS = {
    "title": "台北馬拉松雨中開跑 補給站擺滿香蕉與運動飲料",
    "keyword": "台北馬拉松 雨",
    "content": "台北馬拉松昨天在大雨中開跑，終點拱門前的補給站擺滿香蕉與運動飲料，跑者踏過水窪衝線。",
}
PINK = "Kirby is a round pink puffball with two short stubby arms, two round red feet, big dark-blue oval eyes and rosy cheeks"
ABILITY = "Inhales objects to copy their power or spit them out as star projectiles."
MOUTHLESS = "Waddle Dee is a tan, round creature with no mouth, small stubby arms, honey-colored feet"


def story_payload() -> dict:
    return {
        "premise": "Kirby inhales the rain and spits it back as a volley of banana-shaped water bombs at the finish arch.",
        "source_anchors": [{"source_excerpt": "終點拱門", "visual_mapping": "a tall inflatable finish arch"}],
        "ability": "Inhales whatever is in front of it and spits it back out as a projectile.",
        "news_material": "bananas",
        "skill_name": "Peel Storm",
        "skill": "Kirby gulps the rain and fires it back as a spiralling volley of bananas that spin in yellow streaks.",
        "target": "a tall inflatable finish arch standing across the road",
        "target_reaction": "the arch wobbles, spins and deflates into a floppy loop",
        "stage": "a rain-soaked road in front of a tall inflatable finish arch with a row of drink tables",
        "windup_beat": "Kirby crouches and gulps in a big breath of rain, its cheeks swelling as bananas swirl around it.",
        "release_beat": "Kirby leaps and spits a spiralling volley of bananas that streaks across the road toward the arch.",
        "impact_beat": "The bananas smash into the arch and it spins and deflates in a puff; Kirby bounces on the spot and flings its arms up, still jumping.",
        "soundscape": "pouring rain, a deep gulp, whistling spinning bananas, a big rubbery boing",
        "music": "N/A",
    }


def write_story(payload: dict, profile: str = PINK) -> dict:
    client = PromptClient(mode="llm", manager=ScriptedLLMManager([payload], repeat_last=True))
    return generate_game_sprite_story(
        client, character="Kirby", character_profile=profile, character_ability=ABILITY, news_context=NEWS
    )


# ---- the skill is invented from the news ----


def test_user_given_a_news_item_when_the_skill_is_written_then_it_carries_the_news_material_a_target_and_three_beats():
    """User Given a news item and a character with an ability, When the skill is written, Then the skill is made of one physical thing from the article, hits a target, and plays out as wind-up, release and impact."""
    story = write_story(story_payload())

    assert story["news_material"].casefold() in story["skill"].casefold()
    assert story["target"] and story["stage"]
    assert all(story[key] for key in ("windup_beat", "release_beat", "impact_beat"))


def test_user_given_a_skill_that_is_not_made_of_its_news_material_when_it_is_written_then_it_is_rejected():
    """User Given a skill description that never uses the news material it names, When the skill is written, Then it is rejected, because the skill would be the ability's usual look with a new label."""
    payload = story_payload()
    payload["skill"] = "Kirby fires a spiralling volley of glowing stars that spin in yellow streaks."

    with pytest.raises(ValueError, match="news_material"):
        write_story(payload)


@pytest.mark.parametrize("field", ["target", "target_reaction"])
def test_user_given_a_story_missing_the_target_or_its_reaction_when_it_is_written_then_it_is_rejected(field):
    """User Given an LLM answer without a target or without what it does when hit, When the skill is written, Then it is rejected instead of padded from a template, because nothing would be hit or nothing would answer."""
    payload = story_payload()
    payload[field] = ""

    with pytest.raises(ValueError, match=field):
        write_story(payload)


def test_user_given_an_anchor_not_in_the_article_when_the_skill_is_written_then_it_is_rejected():
    """User Given an anchor quote the article never says, When the skill is written, Then it is rejected so the skill stays grounded in the news."""
    payload = story_payload()
    payload["source_anchors"][0]["source_excerpt"] = "太空旅行"

    with pytest.raises(ValueError, match="source_excerpt"):
        write_story(payload)


@pytest.mark.parametrize(
    ("field", "addition"),
    [
        ("impact_beat", " The character freezes in place."),
        ("release_beat", " The character makes a gently swaying motion."),
        ("windup_beat", " The camera zooms in on the character."),
        ("target", " It is a printed poster."),
        ("news_material", " poster"),
    ],
)
def test_user_given_a_still_ending_a_gentle_release_a_camera_move_or_a_flat_target_when_it_is_written_then_it_is_rejected(field, addition):
    """User Given a beat that ends in stillness, a gentle release, a camera move, or a target or material that is paper, When the skill is written, Then it is rejected, because live runs written that way came out static or followed the character."""
    payload = story_payload()
    payload[field] += addition
    if field == "news_material":
        payload["skill"] += addition

    with pytest.raises(ValueError, match=field):
        write_story(payload)


def test_user_given_a_mouthless_character_when_the_skill_needs_a_mouth_then_it_is_rejected():
    """User Given a character whose profile says it has no mouth, When the skill is inhaled or spat, Then it is rejected so no video is asked to draw a mouth."""
    with pytest.raises(ValueError, match="mouth"):
        write_story(story_payload(), profile=MOUTHLESS)


def test_user_given_a_mouthless_character_when_the_soundscape_has_a_voice_then_it_is_rejected():
    """User Given a character with no mouth, When its soundscape has it laughing, Then the skill is rejected, because the video model draws a mouth for any voice."""
    payload = story_payload()
    payload["ability"] = "Throws its spear a long way."
    payload["skill"] = "Its spear is wrapped in bananas that spin in yellow streaks."
    payload["windup_beat"] = "The character crouches and swings its spear around as bananas swirl in."
    payload["release_beat"] = "The character throws the spear, which streaks across the road toward the arch."
    payload["soundscape"] = "pouring rain and the character laughing out loud"

    with pytest.raises(ValueError, match="mouth"):
        write_story(payload, profile=MOUTHLESS)


def test_user_given_a_character_without_a_stored_ability_when_the_skill_is_written_then_the_run_stops():
    """User Given a character whose role row has no ability, When the skill is written, Then the run stops instead of inventing one."""
    client = PromptClient(mode="llm", manager=ScriptedLLMManager([story_payload()], repeat_last=True))

    with pytest.raises(ValueError, match="ability"):
        generate_game_sprite_story(client, character="Kirby", character_profile=PINK, character_ability="", news_context=NEWS)


# ---- the plan ----


def build_plan(tmp_path, *, duration_seconds=10):
    planner, _, _ = build_runtime(REPO_ROOT, output_root=tmp_path)
    goal = planner.create_goal(
        prompt="", media_type="game_sprite", duration_seconds=duration_seconds, style="cute 2D cartoon",
        constraints={"character": "Kirby"},
    )
    return planner.build_plan(goal)


def by_id(plan):
    return {node.node_id: node for node in plan.nodes}


def test_user_given_any_default_duration_when_the_plan_is_built_then_one_clip_is_the_skill_length_within_what_h3_accepts(tmp_path):
    """User Given a character whose default video duration is 30 seconds, When the plan is built, Then the single clip is as long as the skill was written for and short enough for the H3 adapter."""
    clip = by_id(build_plan(tmp_path, duration_seconds=30))["sprite-clip"]

    assert round(clip.inputs["length"] / 24) == CLIP_SECONDS
    assert MIN_VIDEO_DURATION_SECONDS <= clip.inputs["length"] / 24
    assert clip.inputs["length"] <= 362


def test_user_given_the_plan_when_it_is_built_then_the_keyframe_is_drawn_larger_than_the_clip_and_the_video_is_the_deliverable(tmp_path):
    """User Given the game-sprite plan, When it is built, Then the opening frame is drawn at twice the clip canvas, the clip starts from it, and the package carries the video itself, with no atlas or cut-out step."""
    nodes = by_id(build_plan(tmp_path))

    assert nodes["sprite-keyframe"].inputs["width"] == 2 * nodes["sprite-clip"].inputs["width"]
    assert nodes["sprite-clip"].inputs["anchor_node"] == "sprite-keyframe"
    assert "native-h3-package" in nodes
    assert not any("package" in node_id and node_id.startswith("sprite") for node_id in nodes)


# ---- the skills ----


class RecordingTools:
    """A file-free fake at the public comfy tool boundary."""

    def __init__(self):
        self.calls = []

    def call(self, tool_name, payload):
        self.calls.append((tool_name, copy.deepcopy(payload)))
        return {"saved_files": ["rendered.png"]}


def skill_goal(profile=PINK, ability=ABILITY):
    return SimpleNamespace(
        prompt="", media_type="game_sprite", style="cute 2D cartoon",
        constraints={
            "character": "Kirby",
            "news_context": NEWS,
            "visual_style_profile": {"prompt": "soft gouache with visible brush strokes", "palette": "warm pastel"},
            "subject_context": {"subjects": [{"name": "Kirby", "profile": {"role_description": profile, "ability": ability}}]},
        },
    )


def prepared_story(tmp_path):
    manager = ScriptedLLMManager([story_payload()], repeat_last=True)
    engine = SimpleNamespace(client=PromptClient(mode="llm", manager=manager))
    context = SimpleNamespace(
        plan=SimpleNamespace(goal=skill_goal()), node=SimpleNamespace(inputs={}, depends_on=[]),
        state=RunState(goal={}, metadata={}, node_outputs={}),
    )
    return GameSpriteSkills(RecordingTools(), tmp_path, llm_engine=engine).prepare_story(context)


def test_user_given_a_skill_when_the_opening_frame_is_prompted_then_it_holds_the_hero_the_target_the_stage_and_the_style(tmp_path):
    """User Given a written skill, When the opening frame prompt is built, Then the hero, the target facing it and the stage are all in the frame, in the selected style, with no flat backdrop to cut out."""
    prompt = prepared_story(tmp_path).outputs["keyframe_prompt"]

    assert "Kirby" in prompt and "finish arch" in prompt and "rain-soaked road" in prompt
    assert "deflates" not in prompt, "the opening frame shows the target untouched; its reaction belongs to the clip"
    assert "soft gouache" in prompt
    assert "green" not in prompt.casefold() and "backdrop" not in prompt.casefold()


def test_user_given_a_skill_when_the_clip_is_prompted_then_every_beat_is_a_timed_shot_under_a_locked_camera(tmp_path):
    """User Given a written skill, When the clip prompt is built, Then it holds the three beats as consecutive shots of one take, and the camera is locked off from the first frame to the last."""
    story = prepared_story(tmp_path).outputs
    tools = RecordingTools()
    context = SimpleNamespace(
        plan=SimpleNamespace(goal=skill_goal()),
        node=SimpleNamespace(
            inputs={"workflow_name": "minimax_h3_i2va", "story_node": "story", "anchor_node": "frame", "width": 512, "height": 640, "length": 243},
            depends_on=[],
        ),
        state=RunState(goal={}, metadata={}, node_outputs={"story": story, "frame": {"saved_files": ["frame.png"]}}),
    )

    GameSpriteSkills(tools, tmp_path).render_clip(context)

    prompt = tools.calls[0][1]["prompt"]
    assert tools.calls[0][0] == "comfy.render_h3" and tools.calls[0][1]["image_path"] == "frame.png"
    assert all(f"[Shot {number}]" in prompt for number in (1, 2, 3))
    assert "locked-off static tripod shot" in prompt
    assert prompt.index(story["windup_beat"]) < prompt.index(story["release_beat"]) < prompt.index(story["impact_beat"])


def test_user_given_a_finished_skill_when_the_publish_copy_is_requested_then_it_is_about_the_skill_and_its_news(tmp_path):
    """User Given the finished run, When the publish copy is requested, Then the copy is briefed with the news item, the skill and what happens, so it claims only what the video shows."""
    story = prepared_story(tmp_path).outputs
    prompt, kind = _resolve_publish_prompt({"state": {"node_outputs": {"sprite-story": story}}}, fallback_prompt="")

    assert kind == "game_sprite"
    assert NEWS["title"] in prompt and "Peel Storm" in prompt and story["target"] in prompt
