"""Skills for media prompt: draw a template from the collection, cast it, and play it out as a clip."""

from __future__ import annotations

import io
import os
import random
from itertools import zip_longest
from pathlib import Path

from PIL import Image, ImageOps

from agentic.character_anatomy import anatomy_canon
from agentic.media_prompt_library import MediaTemplate, PublishedPicture, load_picture, load_templates
from agentic.minimax_prompting import format_h3_video_prompt
from agentic.native_h3_plays import names_character
from agentic.runtime.contracts import SkillContext, SkillResult
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.prompt_tasks.media_prompt import can_play, cast_template, introduce, looks_of
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.skills.real_world_intruder import FRAME_KEYS, timed_shots
from agentic.skills.shared import build_run_dir, first_file

TEMPLATES_TRIED = 5  # a template may have no part for a character; the run then takes the next one
MOST_CROPPED = 0.1  # a film does not open on a published picture that would lose more than this on its canvas
PORTRAIT_SIDE = 768
EDIT_LONG_SIDE = 1280  # the size the edit model keeps a whole picture sharp at


def _film_pictures(template: MediaTemplate, aspect: float) -> list[PublishedPicture]:
    """The published pictures a film can open on; stills take any of them, because a still keeps its own shape."""
    shapes = {picture: picture.width / picture.height for picture in template.pictures}
    return [picture for picture, shape in shapes.items() if min(shape / aspect, aspect / shape) >= 1 - MOST_CROPPED]


def _draw_order(pool: list[MediaTemplate], rng: random.Random) -> list[MediaTemplate]:
    """A random order in which the sources take turns, so hundreds of old pages do not bury the newest packs."""
    rng.shuffle(pool)
    groups: dict[str, list[MediaTemplate]] = {}
    for template in pool:
        groups.setdefault(template.source, []).append(template)
    turns = sorted(groups.values(), key=lambda _group: rng.random())
    return [template for turn in zip_longest(*turns) for template in turn if template]


class MediaPromptSkills:
    def __init__(self, tools: ToolRegistry, output_root: Path, llm_engine: LLMPromptEngine | None = None) -> None:
        self.tools = tools
        self.output_root = Path(output_root)
        self._llm_engine = llm_engine

    @property
    def llm_engine(self) -> LLMPromptEngine:
        if self._llm_engine is None:
            self._llm_engine = LLMPromptEngine(mode=os.environ.get("AGENTIC_LLM_MODE", "llm"))
        return self._llm_engine

    def write(self, context: SkillContext) -> SkillResult:
        goal = context.plan.goal
        film = bool(context.node.inputs["film"])
        looks = looks_of(goal)
        lead_look = next(iter(looks.values()))
        pool = [template for template in load_templates() if (film or not template.is_film) and can_play(template, lead_look)]
        extras = goal.constraints["media_prompt"]
        width, height = int(context.node.inputs["width"]), int(context.node.inputs["height"])
        opens_on = {t.template_id: _film_pictures(t, width / height) if film else t.pictures for t in pool}
        # Drawing a template anew loses the joke its picture has, so it waits for a run whose canvas fits the picture.
        pool = [template for template in pool if opens_on[template.template_id] or not template.pictures]
        rng = random.Random(extras["template_seed"])
        for template in _draw_order(pool, rng)[:TEMPLATES_TRIED]:
            pictures = opens_on[template.template_id]
            source = rng.choice(pictures) if pictures else None
            story = cast_template(self.llm_engine.client, goal, template, film=film, source=source)
            if story["fits"]:
                if "swaps" in story:
                    story["prompt_sets"][0]["source_image_path"] = str(
                        self._ready_to_edit(source, (width, height) if film else None, story["idea"])
                    )
                return SkillResult(
                    status="success",
                    outputs={**story, "template_id": template.template_id, **extras},
                    metrics={"templates_available": len(pool)},
                    logs=[f"Cast {', '.join(looks)} in {template.template_id}: {story['idea']}"],
                )
        raise RuntimeError(f"No drawn template has a part for {next(iter(looks))} on a {width}x{height} canvas ({len(pool)} could be drawn)")

    def draw_cast(self, context: SkillContext) -> SkillResult:
        """Draw each newcomer once on its own: the edit model does not know our characters, the drawing model does.

        A template that is drawn anew needs no portrait, so its prompt passes through unchanged.
        """
        story = context.state.node_outputs[str(context.node.inputs["story_node"])]
        prompt_set = dict(story["prompt_sets"][0])
        if "source_image_path" not in prompt_set:
            return SkillResult(status="success", outputs={"prompt_sets": [prompt_set]})
        looks = looks_of(context.plan.goal)
        names = list(dict.fromkeys(swap["character"] for swap in story["swaps"]))
        run_dir = build_run_dir(self.output_root, story["idea"], "media_prompt_cast", default_slug="media_prompt")
        seed = context.plan.goal.constraints.get("seed")
        sheet = Image.new("RGB", (PORTRAIT_SIDE * len(names), PORTRAIT_SIDE))
        for index, name in enumerate(names):
            drawn = self.tools.call(
                "comfy.workflow.text_to_image",
                {
                    "workflow_name": str(context.node.inputs["workflow_name"]),
                    "prompt": f"{introduce(name, {name: looks[name]})}. Full body, standing, facing the viewer, plain light grey "
                    "background, clean soft light. One character only.",
                    "width": 1024,
                    "height": 1024,
                    "image_count": 1,
                    "run_dir": str(run_dir / f"portrait_{index}"),
                    **({} if seed is None else {"seed": int(seed) + index}),
                },
            )
            with Image.open(drawn["saved_files"][0]) as portrait:
                sheet.paste(portrait.convert("RGB").resize((PORTRAIT_SIDE, PORTRAIT_SIDE)), (PORTRAIT_SIDE * index, 0))
        path = run_dir / "cast.png"
        sheet.save(path)
        who = f"{names[0]} looks" if len(names) == 1 else f"{' and '.join(names)}, from left to right, look"
        prompt_set["cast_image_path"] = str(path)
        prompt_set["prompt"] += (
            f" The second reference picture shows exactly how {who}: same body shape, proportions, face and colours, only redrawn in the "
            "medium of the first picture. Nothing else is taken from it."
        )
        return SkillResult(status="success", outputs={"prompt_sets": [prompt_set]}, logs=[f"Drew {', '.join(names)} for the edit."])

    def _ready_to_edit(self, picture: PublishedPicture, canvas: tuple[int, int] | None, idea: str) -> Path:
        """The picture at the edit model's size, whole, or cropped to the film's canvas."""
        path = build_run_dir(self.output_root, idea, "media_prompt_source", default_slug="media_prompt") / "source.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(load_picture(picture))) as image:
            shape = canvas or image.size
            size = tuple(round(side * EDIT_LONG_SIDE / max(shape) / 16) * 16 for side in shape)
            ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS).save(path)
        return path

    def render_clip(self, context: SkillContext) -> SkillResult:
        inputs = context.node.inputs
        story = context.state.node_outputs[str(inputs["story_node"])]
        first = first_file(context.state.node_outputs.get(str(inputs["anchor_node"])), FRAME_KEYS)
        if not first:
            raise RuntimeError("The media-prompt clip did not resolve its first frame")
        length = int(inputs["length"])
        looks = looks_of(context.plan.goal)
        told = " ".join((story["picture"], *(beat["text"] for beat in story["beats"])))
        present = {name: look for name, look in looks.items() if names_character(name, told)}
        # The video model only knows the frame and this text, so everybody in the clip is introduced before the first beat.
        opening = " ".join(
            part
            for name, look in present.items()
            for part in (f"{introduce(name, {name: look})}.", anatomy_canon(name, look))
            if part
        )
        prompt = format_h3_video_prompt(
            timed_shots(story, opening=opening), mode="i2va", duration_seconds=length / 24, overall_soundscape=story["soundscape"]
        )
        result = self.tools.call(
            "comfy.render_h3",
            {
                "workflow_name": str(inputs["workflow_name"]),
                "run_dir": str(build_run_dir(self.output_root, story["idea"], "media_prompt_clip", default_slug="media_prompt")),
                "prompt": prompt,
                "h3_mode": "i2va",
                "width": int(inputs["width"]),
                "height": int(inputs["height"]),
                "length": length,
                "video_count": 1,
                "character": str(context.plan.goal.constraints.get("character") or ""),
                "image_path": first,
            },
        )
        return SkillResult(
            status="success",
            outputs={**result, "h3_mode": "i2va", "first_frame_path": first},
            metrics={"video_count": len(result.get("saved_files", []))},
            logs=["Rendered the media-prompt clip with i2va."],
        )


def register_media_prompt_skills(
    skill_registry: SkillRegistry,
    tool_registry: ToolRegistry,
    output_root: Path,
    llm_engine: LLMPromptEngine | None = None,
) -> None:
    skills = MediaPromptSkills(tool_registry, output_root, llm_engine=llm_engine)
    skill_registry.register("media_prompt.write", skills.write, "Draw an accepted template from the template library and cast our characters in it")
    skill_registry.register("media_prompt.draw_cast", skills.draw_cast, "Draw the newcomers on their own as the look reference of the edit")
    skill_registry.register("media_prompt.render_clip", skills.render_clip, "Play the cast template out with H3 image-to-video")
