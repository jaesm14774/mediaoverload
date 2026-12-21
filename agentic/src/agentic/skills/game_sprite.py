"""Skills for the game-sprite skill clip: invent the skill from the news, draw the opening frame, render the clip."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agentic.character_anatomy import anatomy_canon
from agentic.minimax_prompting import format_h3_video_prompt, h3_continuation
from agentic.runtime.contracts import SkillContext, SkillResult
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.news_grounding import is_usable_news_selection
from agentic.runtime.prompt_tasks.game_sprite import (
    BEAT_FIELDS,
    BEAT_STARTS,
    generate_game_sprite_story,
    keyframe_prompt,
)
from agentic.runtime.prompting import include_role_description, selected_ability, selected_role_description, style_profile_direction
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.skills.shared import build_run_dir, first_file

FRAME_KEYS = ("selected_frame_path", "selected_assets", "saved_files")
# The video model follows a travelling character with the camera and swells it to fill the frame, so the whole clip is one
# locked shot and the big motion is played in place while the skill, not the character, crosses the stage.
LOCKED_STAGE = (
    "A locked-off static tripod shot of a game skill, holding the same wide framing from the first frame to the last, "
    "so the stage stays exactly where it is; the character stays large and clear on its own patch of the stage for the whole clip; "
    "the skill gathers around the character, travels across the stage to the target and hits it, and the target visibly reacts; "
    "large, fast, lively whole-body motion in the second and third shots, played in place, until the last frame, still in motion on the last frame."
)
# The reaction is what the viewer reads as the story: without its own sentence H3 animated the hit and left the character standing.
REACTION_TAIL = (
    "The character's own reaction lasts the whole shot: its body leaves its pose, "
    "and it is still mid-reaction on the last frame."
)


def timed_shots(story: dict[str, Any], *, opening: str = "") -> str:
    """The three beats as H3 shots of one unbroken take, each cut at its start time; opening leads the first shot."""
    shots = []
    for number, (field, start) in enumerate(zip(BEAT_FIELDS, BEAT_STARTS), start=1):
        cut = (f"{opening} " if opening else "") if number == 1 else f"{h3_continuation(str(start))} "
        tail = f" {REACTION_TAIL}" if number == len(BEAT_FIELDS) else ""
        shots.append(f"[Shot {number}] {cut}{story[field]}{tail}")
    return " ".join(shots)


class GameSpriteSkills:
    def __init__(self, tools: ToolRegistry, output_root: Path, llm_engine: LLMPromptEngine | None = None) -> None:
        self.tools = tools
        self.output_root = Path(output_root)
        self._llm_engine = llm_engine

    @property
    def llm_engine(self) -> LLMPromptEngine:
        if self._llm_engine is None:
            self._llm_engine = LLMPromptEngine(mode=os.environ.get("AGENTIC_LLM_MODE", "llm"))
        return self._llm_engine

    def prepare_story(self, context: SkillContext) -> SkillResult:
        goal = context.plan.goal
        constraints = goal.constraints
        news_context = dict(constraints.get("news_context") or {})
        if news_context.get("error"):
            raise RuntimeError(f"Game sprite news context failed: {news_context['error']}")
        if not is_usable_news_selection(str(news_context.get("title") or ""), str(news_context.get("keyword") or "")):
            raise RuntimeError("Game sprite requires a routed news item; none was provided")
        character = str(constraints.get("character") or "the protagonist")
        profile = selected_role_description(goal)
        story = generate_game_sprite_story(
            self.llm_engine.client,
            character=character,
            character_profile=profile,
            character_ability=selected_ability(goal),
            news_context=news_context,
        )
        # The style supplies the medium, surface and palette only: its own scene and framing would replace the stage.
        style = style_profile_direction(goal, include_motion=False, include_composition=False, include_avoid=False)
        outputs = {
            **story,
            "news_context": news_context,
            "keyframe_prompt": keyframe_prompt(
                story,
                character=character,
                character_profile=profile,
                style_direction=f"Rendering style (medium, surface and palette only): {style}" if style else "",
            ),
        }
        return SkillResult(
            status="success",
            outputs=outputs,
            logs=[f"Invented the skill {story['skill_name']} from news: {news_context.get('title', '')}"],
        )

    def render_image(self, context: SkillContext) -> SkillResult:
        """Draw the opening frame from the prompt the story already finished."""
        inputs = context.node.inputs
        story = context.state.node_outputs.get(str(inputs["story_node"]))
        prompt = str((story or {}).get("keyframe_prompt") or "").strip()
        if not prompt:
            raise RuntimeError("The skill story has no keyframe prompt to draw")
        result = self.tools.call(
            "comfy.workflow.text_to_image",
            {
                "workflow_name": str(inputs["workflow_name"]),
                "run_dir": str(build_run_dir(self.output_root, prompt, "keyframe", default_slug="game_sprite")),
                "prompt": prompt,
                "width": int(inputs["width"]),
                "height": int(inputs["height"]),
                "image_count": 1,
            },
        )
        saved = [str(path) for path in result.get("saved_files", [])]
        return SkillResult(
            status="success",
            outputs={**result, "generated_files": saved, "rejected_files": []},
            metrics={"image_count": len(saved)},
            logs=["Drew the opening frame of the skill."],
        )

    def render_clip(self, context: SkillContext) -> SkillResult:
        inputs = context.node.inputs
        story = context.state.node_outputs.get(str(inputs["story_node"]))
        if not isinstance(story, dict):
            raise RuntimeError("Skill clip rendering needs the written story")
        first = first_file(context.state.node_outputs.get(str(inputs["anchor_node"])), FRAME_KEYS)
        if not first:
            raise RuntimeError("Skill clip did not resolve its opening frame")
        length = int(inputs["length"])
        # The video model only knows the picture and this text, so the character's anatomy rides along and opens the first shot.
        goal = context.plan.goal
        canon = anatomy_canon(str(goal.constraints.get("character") or "the protagonist"), selected_role_description(goal))
        opening = " ".join(part for part in (include_role_description(LOCKED_STAGE, goal), canon) if part)
        prompt = format_h3_video_prompt(
            timed_shots(story, opening=opening),
            mode="i2va",
            duration_seconds=length / 24,
            overall_soundscape=story["soundscape"],
            non_diegetic_music=story["music"],
        )
        result = self.tools.call(
            "comfy.render_h3",
            {
                "workflow_name": str(inputs["workflow_name"]),
                "run_dir": str(build_run_dir(self.output_root, story["skill_name"], "skill_clip", default_slug="game_sprite")),
                "prompt": prompt,
                "h3_mode": "i2va",
                "width": int(inputs["width"]),
                "height": int(inputs["height"]),
                "length": length,
                "video_count": 1,
                "character": str(goal.constraints.get("character") or ""),
                "image_path": first,
            },
        )
        return SkillResult(
            status="success",
            outputs={**result, "h3_mode": "i2va", "first_frame_path": first, "news_context": story.get("news_context") or {}},
            metrics={"video_count": len(result.get("saved_files", []))},
            logs=["Rendered the skill clip with i2va."],
        )


def register_game_sprite_skills(
    skill_registry: SkillRegistry,
    tool_registry: ToolRegistry,
    output_root: Path,
    llm_engine: LLMPromptEngine | None = None,
) -> None:
    skills = GameSpriteSkills(tool_registry, output_root, llm_engine=llm_engine)
    skill_registry.register("game_sprite.prepare_story", skills.prepare_story, "Invent a new skill from a news item for the character")
    skill_registry.register("game_sprite.render_image", skills.render_image, "Draw the opening frame: hero, target and stage")
    skill_registry.register("game_sprite.render_clip", skills.render_clip, "Render the skill clip with H3 image-to-video")
