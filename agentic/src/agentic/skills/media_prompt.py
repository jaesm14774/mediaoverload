"""Skills for media prompt: draw a template from the collection, cast the character group in it, and play one casting out."""

from __future__ import annotations

import io
import logging
import os
import random
from itertools import zip_longest
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from agentic.character_anatomy import anatomy_canon
from agentic.media_prompt_library import MediaTemplate, PublishedPicture, load_picture, load_templates
from agentic.minimax_prompting import format_h3_video_prompt
from agentic.native_h3_plays import names_character
from agentic.runtime.contracts import GoalRequest, SkillContext, SkillResult
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.model_backends import ProviderRequestError
from agentic.runtime.prompt_tasks.media_prompt import can_play, cast_template, introduce, leads_of, looks_of, with_lead
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.skills.shared import FRAME_KEYS, build_run_dir, first_file, slug_path_component, timed_shots

logger = logging.getLogger(__name__)

TEMPLATES_TRIED = 5  # a template may have no part for a character; the run then takes the next one
MOST_FAILED_CASTINGS = 3  # past this the models are not answering, so the run draws what it has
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
        order = _draw_order(pool, rng)[:TEMPLATES_TRIED]
        leads = leads_of(goal, rng)
        for template in order:
            pictures = opens_on[template.template_id]
            source = rng.choice(pictures) if pictures else None
            casts = self._cast_group(goal, template, leads, int(context.node.inputs["candidates"]), film=film, source=source)
            if casts:
                break
        else:
            raise RuntimeError(f"No drawn template has a part for {next(iter(looks))} on a {width}x{height} canvas ({len(pool)} could be drawn)")

        prompt_sets = [{**cast.pop("prompt_sets")[0], "label": cast["label"]} for cast in casts]
        edited = [prompt_set for prompt_set, cast in zip(prompt_sets, casts, strict=True) if "swaps" in cast]
        if edited:
            original = str(self._ready_to_edit(source, (width, height) if film else None, casts[0]["idea"]))
            for prompt_set in edited:
                prompt_set["source_image_path"] = original
        # Pictures drawn anew come first, so the drawing model is finished before the edit model takes over.
        prompt_sets.sort(key=lambda prompt_set: "source_image_path" in prompt_set)
        return SkillResult(
            status="success",
            outputs={
                "casts": casts,
                "prompt_sets": prompt_sets,
                "prompt_mode": casts[0]["prompt_mode"],
                "template_id": template.template_id,
                **extras,
            },
            metrics={"templates_available": len(pool), "casts": len(casts)},
            logs=[f"Cast {cast['lead']} in {template.template_id}: {cast['idea']}" for cast in casts],
        )

    def _cast_group(
        self,
        goal: GoalRequest,
        template: MediaTemplate,
        leads: list[dict[str, Any]],
        wanted: int,
        *,
        film: bool,
        source: PublishedPicture | None,
    ) -> list[dict[str, Any]]:
        """One casting per lead until there are enough; none when the template has no part for the run's own lead."""
        casts: list[dict[str, Any]] = []
        failed = 0
        for lead in leads:
            if len(casts) == wanted or failed == MOST_FAILED_CASTINGS:
                break
            own = with_lead(goal, lead)
            looks = looks_of(own)
            if casts and not can_play(template, looks[lead["name"]]):
                continue
            try:
                story = cast_template(self.llm_engine.client, own, template, film=film, source=source)
            except (ProviderRequestError, ValueError) as exc:  # the model chain reports a rejected answer and an outage alike
                if not casts:
                    raise
                # One bad extra is one candidate less; the pictures already cast are still worth choosing from.
                logger.warning("media_prompt.cast.skipped | character=%s | reason=%s", lead["name"], exc)
                failed += 1
                continue
            if story["fits"]:
                casts.append({**story, "lead": lead["name"], "label": slug_path_component(lead["name"], default="lead"), "looks": looks})
            elif not casts:
                break
        return casts

    def draw_cast(self, context: SkillContext) -> SkillResult:
        """Draw each newcomer once on its own: the edit model does not know our characters, the drawing model does.

        A template that is drawn anew needs no portrait, so its prompts pass through unchanged.
        """
        story = context.state.node_outputs[str(context.node.inputs["story_node"])]
        casts = {cast["label"]: cast for cast in story["casts"]}
        prompt_sets = [dict(prompt_set) for prompt_set in story["prompt_sets"]]
        newcomers = {
            prompt_set["label"]: list(dict.fromkeys(swap["character"] for swap in casts[prompt_set["label"]]["swaps"]))
            for prompt_set in prompt_sets
            if "source_image_path" in prompt_set
        }
        if not newcomers:
            return SkillResult(status="success", outputs={"prompt_sets": prompt_sets})
        looks = {name: look for cast in casts.values() for name, look in cast["looks"].items()}
        run_dir = build_run_dir(self.output_root, story["casts"][0]["idea"], "media_prompt_cast", default_slug="media_prompt")
        seed = context.plan.goal.constraints.get("seed")
        portraits: dict[str, Image.Image] = {}
        for index, name in enumerate(dict.fromkeys(name for names in newcomers.values() for name in names)):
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
                portraits[name] = portrait.convert("RGB").resize((PORTRAIT_SIDE, PORTRAIT_SIDE))
        for prompt_set in prompt_sets:
            names = newcomers.get(prompt_set["label"])
            if not names:
                continue
            sheet = Image.new("RGB", (PORTRAIT_SIDE * len(names), PORTRAIT_SIDE))
            for index, name in enumerate(names):
                sheet.paste(portraits[name], (PORTRAIT_SIDE * index, 0))
            path = run_dir / f"cast_{prompt_set['label']}.png"
            sheet.save(path)
            who = f"{names[0]} looks" if len(names) == 1 else f"{' and '.join(names)}, from left to right, look"
            prompt_set["cast_image_path"] = str(path)
            prompt_set["prompt"] += (
                f" The second reference picture shows exactly how {who}: same body shape, proportions, face and colours, only redrawn in "
                "the medium of the first picture. Nothing else is taken from it."
            )
        return SkillResult(status="success", outputs={"prompt_sets": prompt_sets}, logs=[f"Drew {', '.join(portraits)} for the edits."])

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
        written = context.state.node_outputs[str(inputs["story_node"])]
        first = first_file(context.state.node_outputs.get(str(inputs["anchor_node"])), FRAME_KEYS)
        if not first:
            raise RuntimeError("The media-prompt clip did not resolve its first frame")
        # The clip plays the casting whose frame was approved.
        drawn = context.state.node_outputs[str(inputs["picture_node"])]["items"]
        label = next((item["label"] for item in drawn if first in item["saved_files"]), None)
        story = next((cast for cast in written["casts"] if cast["label"] == label), None)
        if story is None:
            raise RuntimeError(f"The approved first frame {first} belongs to none of the castings")
        length = int(inputs["length"])
        looks = story["looks"]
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
                "character": story["lead"],
                "image_path": first,
            },
        )
        return SkillResult(
            status="success",
            outputs={**result, "h3_mode": "i2va", "first_frame_path": first, "casts": [story]},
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
