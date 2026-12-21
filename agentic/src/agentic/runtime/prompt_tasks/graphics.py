"""Graphics prompt contracts and response validation."""

from __future__ import annotations

import json
import re
from typing import Any
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.prompting import (
    DYNAMIC_SPRITE_SYSTEM_PROMPT,
    LONG_VIDEO_SYSTEM_PROMPT,
    STICKER_SYSTEM_PROMPT,
    build_animated_sticker_motion_prompt,
    build_dynamic_sprite_motion_fallback,
    build_game_sprite_reference_context,
    compile_dynamic_sprite_image_prompt,
    compile_dynamic_sprite_video_prompt,
    dynamic_sprite_frame_map,
    normalize_dynamic_sprite_beats,
    include_role_description,
    selected_role_description,
    style_profile_direction,
)
from agentic.runtime.llm_client import PromptClient, PromptGenerationError
from agentic.runtime.news_themes import season_theme_clause
from agentic.runtime.series_carousel import PLACEMENTS, series_prompt_sets


STICKER_ACTING = (
    "A sticker is a reaction someone sends in a chat, so the acting is bigger than life: the whole body squashes, "
    "stretches, tilts, or flops, the eyes and mouth are exaggerated, and where it helps the feeling read, a simple "
    "drawn emotion mark that fits that one feeling sits beside the character. Cuteness comes first: the character is "
    "drawn at its most adorable, with soft round shapes, big shining eyes, and a feeling that reads at thumbnail size."
)

# The die-cut wraps the character together with the thing it plays with, so
# the news subject survives; only the background is cleared.
STICKER_PACK_LOOK = (
    "Clean cel-shaded chat sticker style, thick white die-cut outline around the character and the thing it plays "
    "with, plain flat pale backdrop, no background scenery, crowd, or writing."
)

STICKER_SHEET_CROPS = (
    "The character fills most of its cell; crops rotate between face close-up, diagonal dynamic, edge peek, and "
    "squash close-up instead of always small and centered."
)

# An animated sticker needs the whole body and room around it to move in.
ANIMATED_STICKER_FRAMING = (
    "Cute chat sticker: one isolated subject, the whole character from head to feet, small and centered, with a thick "
    "white die-cut outline and wide empty space on every side of that outline, on a plain, flat, pale backdrop with "
    "no scenery, ground, crowd, or writing."
)

# A pack rendered one sticker at a time drifts in style, proportions, and
# identity between cells. Rendering the whole pack as one sheet keeps one
# character in one visual language; slicing is a postprocess step.
STICKER_SHEET_GRID = {4: (2, 2), 6: (2, 3), 8: (2, 4), 9: (3, 3), 12: (3, 4)}


# Typographic quotes and dashes are ordinary English; anything still outside
# ASCII after this is an emoji or symbol the renderer cannot draw.
_PLAIN_PUNCTUATION = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}
)


def _plain(value: Any) -> str:
    return " ".join(str(value or "").translate(_PLAIN_PUNCTUATION).split()).rstrip(".")


def _words(text: str) -> str:
    """Lower-case words only, so "e-bike" and "e bike" match and "cat" never matches "catalog"."""
    return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split()) + " "


def _subject(value: Any) -> str:
    """The writer's subject without a leading article; the sheet prompt adds its own."""
    return re.sub(r"^(?:a|an|the)\s+", "", _plain(value), flags=re.IGNORECASE)


def _sticker_reaction(payload: Any, target_count: int) -> list[str]:
    """Check the writer's reactions and join each into one drawable sentence.

    Every reaction must name the shared subject, so the news reaches each
    sticker instead of only the run's caption.
    """
    reactions = payload.get("reactions") if isinstance(payload, dict) else None
    if not isinstance(reactions, list) or len(reactions) != target_count:
        raise ValueError(f"sticker writer must return exactly {target_count} reactions.")
    subject = _subject(payload.get("subject"))
    if not subject or len(subject.split()) > 6 or not subject.isascii():
        raise ValueError("sticker writer must name one subject in one to six plain English words.")
    feelings: set[str] = set()
    sentences: list[str] = []
    for index, reaction in enumerate(reactions, start=1):
        fields = {
            key: _plain((reaction or {}).get(key))
            for key in ("feeling", "body", "eyes", "mark")
        }
        if not all(fields.values()):
            raise ValueError(f"sticker reaction {index} needs feeling, body, eyes, and mark.")
        if not all(character.isascii() for character in "".join(fields.values())):
            raise ValueError(f"sticker reaction {index} must be plain English words without symbols.")
        if _words(subject) not in _words(fields["body"]):
            raise ValueError(
                f"sticker reaction {index} body must name the subject '{subject}' in those exact words."
            )
        if fields["feeling"].casefold() in feelings:
            raise ValueError("sticker reactions must each carry a different feeling.")
        feelings.add(fields["feeling"].casefold())
        sentences.append(
            f"{fields['body']}. "
            f"For this feeling the eyes are drawn as {fields['eyes']}. "
            f"{fields['mark'][:1].upper()}{fields['mark'][1:]} floats beside the head"
        )
    return sentences


def sticker_expressions(
    client: PromptClient,
    goal: GoalRequest,
    prompt: str,
    character: str,
    expression_count: int,
) -> dict[str, Any]:
    """Write one shared subject from the theme and a reaction per sticker that plays with it.

    A news run reads the reported happening, not the stage-one scene prompt:
    that prompt is written for one picture and carries style and framing
    rules that crowd out the thing the news is about.
    """
    target_count = max(1, int(expression_count))
    theme = _source_happening(goal) or prompt

    user_prompt = "\n".join(
        [
            f"Character: {character}",
            f"Character features: {selected_role_description(goal) or character}",
            f"Theme: {theme}",
            f"Write exactly {target_count} sticker reactions.",
            # Packs built on a place ("narrow training lane") or a specimen were sent back for a redo; the
            # accepted ones played with a thing read at a glance ("Santa suit", "rain puddle").
            "First pick the subject: the one concrete thing at the centre of the theme that a viewer would recognise "
            "the theme by, named as a drawable thing in one to six words. It is a single thing a viewer knows by its "
            "outline alone when the sticker is the size of a thumbnail; a place or a scene is not a subject, nor is "
            "anything that needs writing or a label to be understood, so for a place take the one thing in it a "
            "viewer would pick up or point at. Every sticker in the set plays with that same subject.",
            "Each reaction is a different funny or sweet moment between the character and the subject, the kind a "
            "person would send in a chat, and its feeling comes out of that moment, so the feelings differ in kind "
            "and are not several shades of happy. Where the subject sits against the body, how big it is drawn, and "
            "what the body does with it change from reaction to reaction; the subject may be drawn larger than the "
            "character.",
            STICKER_ACTING,
            "Fill four fields for each reaction, in plain English words with no emoji or symbol characters. "
            "feeling: the feeling in one or two words; no two reactions share it. "
            "body: starting with the word Body, what the whole body is doing with the subject, as a painter would "
            "draw it, in ten to twenty words, naming the subject with the exact words of the subject field; the "
            "body's outline differs so much between reactions that their silhouettes filled in solid black could be "
            "told apart. "
            "eyes: the shape the eyes take for this feeling, which replaces their normal shape, described as lines "
            "and shapes a painter can copy and never by repeating how the character's eyes normally look. "
            "mark: one small drawn object or shape that shows this feeling, named as a thing.",
            'Return a JSON object with keys "subject" and "reactions" only.',
        ]
    )
    try:
        manager = client.require_manager()
        payload = client.generate_json(
            manager,
            STICKER_SYSTEM_PROMPT,
            user_prompt,
            schema_name="sticker_expressions",
            schema={
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "reactions": {
                        "type": "array",
                        "minItems": target_count,
                        "maxItems": target_count,
                        "items": {
                            "type": "object",
                            "properties": {
                                "feeling": {"type": "string"},
                                "body": {"type": "string"},
                                "eyes": {"type": "string"},
                                "mark": {"type": "string"},
                            },
                            "required": ["feeling", "body", "eyes", "mark"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["subject", "reactions"],
                "additionalProperties": False,
            },
            validate_response=lambda response: {
                **response,
                "expressions": _sticker_reaction(response, target_count),
            },
        )
        return {"subject": _subject(payload["subject"]), "expressions": list(payload["expressions"])}
    except Exception as exc:
        # A canned mood list makes every pack look the same, so a failed
        # writer stops the run instead.
        raise client.generation_error("sticker_expressions", exc) from exc


def build_sticker_prompt_set(
    goal: GoalRequest, expressions: list[str], subject: str
) -> dict[str, Any]:
    """One sheet prompt for a sticker pack, one prompt per expression otherwise.

    Separate renders re-roll style and identity, so a pack whose count has a
    grid is drawn as one sheet. An animated sticker is animated from a single
    picture, so it is never drawn as a sheet. Each expression already names
    the shared subject; the sheet also names it once for the whole pack.
    """
    identity = include_role_description("", goal).rstrip(".")
    who = f"The character is {identity}." if identity else ""
    animated = goal.media_type == "animated_sticker"
    grid = None if animated else STICKER_SHEET_GRID.get(len(expressions))
    if grid is None:
        style = style_profile_direction(goal, include_motion=False) if animated else ""
        style = f"{style.rstrip('.')}." if style else ""
        prompt_sets = []
        for index, expression in enumerate(expressions, start=1):
            pose = f"{expression.rstrip('.')}."
            parts = (pose, ANIMATED_STICKER_FRAMING, who, style) if animated else (who, pose, STICKER_PACK_LOOK)
            prompt_sets.append(
                {
                    "label": f"sticker_{index:02d}",
                    "expression": expression,
                    "prompt": " ".join(part for part in parts if part),
                    "self_contained": True,
                }
            )
        return {"prompt_sets": prompt_sets, "prompt_count": len(prompt_sets)}
    rows, cols = grid
    cells = "; ".join(
        f"cell {index}: {expression.rstrip('.')}"
        for index, expression in enumerate(expressions, start=1)
    )
    # The cells come before the identity line: a long identity description
    # read first fixes the eyes and pose, and every cell comes out the same.
    sheet_prompt = " ".join(
        part
        for part in (
            f"One sticker sheet image, {rows} rows by {cols} columns grid, "
            f"{len(expressions)} separate stickers of the same character playing with a {subject}, "
            "drawn in one style, each cell a different moment with a different pose and face.",
            cells + ".",
            who,
            "In each cell the eyes take that cell's shape instead of their usual look.",
            STICKER_PACK_LOOK,
            STICKER_SHEET_CROPS,
            "Each cell is one sticker with clear empty gutters between cells so the sheet can be sliced.",
        )
        if part
    )
    return {
        "prompt_sets": [
            {
                "label": "sticker_sheet",
                "expression": "; ".join(expressions),
                "prompt": sheet_prompt,
                "self_contained": True,
            }
        ],
        "prompt_count": 1,
        "sheet_grid": {"rows": rows, "cols": cols},
    }


def build_sticker_motion_prompt(
    client: PromptClient,
    goal: GoalRequest,
    base_prompt: str,
    character: str,
    selected_expression: str = "",
) -> dict[str, Any]:
    role_description = selected_role_description(goal)
    fallback = {
        "prompt": include_role_description(
            build_animated_sticker_motion_prompt(goal), goal
        ),
    }
    manager = client.require_manager()

    user_prompt = "\n".join(
        [
            f"Goal: {goal.prompt}",
            f"Character: {character}",
            *(
                [f"Character feature description to preserve: {role_description}"]
                if role_description
                else []
            ),
            f"Base sticker prompt: {base_prompt}",
            f"Primary expression: {selected_expression}",
            f"Style: {goal.style}",
            f"Resolved visual style rules: {style_profile_direction(goal)}",
            "Return JSON with key: prompt.",
            "Create an animated sticker motion prompt from the user's brief.",
        ]
    )
    try:
        payload = client.generate_json(
            manager,
            STICKER_SYSTEM_PROMPT,
            user_prompt,
            schema_name="animated_sticker_motion",
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        )
        fallback["prompt"] = include_role_description(
            payload.get("prompt") or fallback["prompt"], goal
        )
        return client.mark_payload(fallback)
    except Exception as exc:
        raise client.generation_error("build_sticker_motion_prompt", exc) from exc


def build_motion_graphics_plan(
    client: PromptClient,
    goal: GoalRequest,
    *,
    duration_seconds: float,
    fps: float,
) -> dict[str, Any]:
    """Produce a validated, declarative overlay plan without executable code."""
    from agentic.runtime.motion_graphics import (
        MotionGraphicsPlan,
        motion_graphics_plan_json_schema,
    )

    plan_schema = motion_graphics_plan_json_schema()
    user_prompt = "\n".join(
        [
            f"Creative request: {goal.prompt}",
            f"Character: {goal.constraints.get('character') or ''}",
            f"Style: {goal.style}",
            f"Source duration: {duration_seconds:.6f} seconds",
            f"Source frame rate: {fps:.6f} fps",
            "Create a compact plan for program-rendered motion graphics layered over the finished character video.",
            "Keep the generated character, face, silhouette, hands, and action unobscured; do not draw or redraw the character.",
            "Use only captions, impact bursts, sparkles, and motion lines. Keep every cue inside the supplied normalized safe area.",
            "Each caption has at most 32 characters. Use precise start/end times that follow the action in the clip.",
            "Return JSON with duration_seconds and cues only. Every cue must contain all schema fields.",
        ]
    )
    try:
        payload = client.generate_json(
            client.require_manager(),
            LONG_VIDEO_SYSTEM_PROMPT,
            user_prompt,
            schema_name="motion_graphics_plan",
            schema=plan_schema,
        )
        normalized = MotionGraphicsPlan.from_dict(payload)
        if (
            abs(normalized.duration_seconds - float(duration_seconds))
            > (1 / float(fps)) + 1e-3
        ):
            raise ValueError(
                "motion graphics plan duration does not match the source video"
            )
        return normalized.to_dict()
    except Exception as exc:
        raise client.generation_error("build_motion_graphics_plan", exc) from exc


def review_motion_graphics_plan(
    client: PromptClient,
    goal: GoalRequest,
    *,
    plan: dict[str, Any],
    contact_sheet_path: str,
    round_number: int,
) -> dict[str, Any]:
    """Review sampled rendered frames and return a bounded declarative revision."""
    from agentic.runtime.motion_graphics import (
        MotionGraphicsPlan,
        motion_graphics_plan_json_schema,
    )

    plan_schema = motion_graphics_plan_json_schema()
    try:
        current_plan = MotionGraphicsPlan.from_dict(plan).to_dict()
        payload = client.generate_json(
            client.require_manager(),
            "You review sampled frames of short character videos with programmatic graphic overlays. Protect character readability and action causality.",
            "\n".join(
                [
                    f"Creative request: {goal.prompt}",
                    f"Character: {goal.constraints.get('character') or ''}",
                    f"Current review round: {int(round_number)} of 2",
                    f"Current declarative plan: {json.dumps(current_plan, ensure_ascii=False)}",
                    "Inspect the attached contact sheet. Decide whether the timing, safe placement, restraint, and relationship to the visible action are ready.",
                    "Do not request changes to the generated character itself. If changes are needed, return a revised declarative plan in the same schema.",
                    "Keep the existing plan when it already works. Return satisfied, critique, and plan.",
                ]
            ),
            schema_name="motion_graphics_visual_review",
            schema={
                "type": "object",
                "properties": {
                    "satisfied": {"type": "boolean"},
                    "critique": {"type": "string", "maxLength": 1200},
                    "plan": plan_schema,
                },
                "required": ["satisfied", "critique", "plan"],
                "additionalProperties": False,
            },
            model="vision",
            images=[contact_sheet_path],
        )
        if not isinstance(payload, dict) or not isinstance(
            payload.get("satisfied"), bool
        ):
            raise ValueError(
                "motion graphics visual review returned an invalid response"
            )
        normalized_plan = MotionGraphicsPlan.from_dict(payload.get("plan"))
        return {
            "satisfied": payload["satisfied"],
            "critique": str(payload.get("critique") or ""),
            "plan": normalized_plan.to_dict(),
        }
    except Exception as exc:
        raise client.generation_error("review_motion_graphics_plan", exc) from exc


def _sprite_theme(goal: GoalRequest) -> str:
    """What the sprite acts out: the happening this run took from its source.

    The scene brief also carries the run's rendering style, which a sprite
    must not inherit, so the theme is the source-to-scene mapping, or the
    headline when the run has none.
    """
    return _source_happening(goal) or str(goal.prompt or "").strip()


def build_dynamic_sprite_motion_plan(
    client: PromptClient, goal: GoalRequest
) -> dict[str, Any]:
    """Build direct sprite prompts with only renderer-required metadata."""
    fallback = build_dynamic_sprite_motion_fallback(goal)
    reference_context = build_game_sprite_reference_context(goal)
    target_duration_seconds = min(362 / 24, float(goal.duration_seconds))
    user_prompt = "\n".join(
        part
        for part in (
            f"Subject: {goal.constraints.get('character') or ''}",
            f"Theme (the character acts out its one action): {_sprite_theme(goal)}",
            season_theme_clause(goal.constraints.get("news_context")),
            f"Mandatory game-sprite visual contract: {reference_context['visual_contract']}",
            "Reduce the theme to the one everyday action it is about and at most one prop; drop the rest of the scene. "
            "Stage that action so its phases (getting ready, starting, doing it, what happens, settling back) each change "
            "the silhouette.",
            "Return JSON with image_prompt and video_prompt, plus exactly five ordered beats for the same phases.",
        )
        if part
    )
    try:
        manager = client.require_manager()
        payload = client.generate_json(
            manager,
            DYNAMIC_SPRITE_SYSTEM_PROMPT,
            user_prompt,
            schema_name="dynamic_game_sprite_prompts",
            schema={
                "type": "object",
                "properties": {
                    "image_prompt": {"type": "string"},
                    "video_prompt": {"type": "string"},
                    "beats": {
                        "type": "array",
                        "minItems": 5,
                        "maxItems": 5,
                        "items": {
                            "type": "object",
                            "properties": {
                                "purpose": {"type": "string"},
                                "action": {"type": "string"},
                                "body_change": {"type": "string"},
                                "spatial_change": {"type": "string"},
                                "cause": {"type": "string"},
                                "transition": {"type": "string"},
                            },
                            "required": ["purpose", "action"],
                            "additionalProperties": True,
                        },
                    },
                    "animation_kind": {"type": "string"},
                    "fps": {"type": "number"},
                    "negative_prompt": {"type": "string"},
                    "motion_name": {"type": "string"},
                },
                "required": ["image_prompt", "video_prompt"],
                "additionalProperties": True,
            },
        )
        if not isinstance(payload, dict):
            raise ValueError("dynamic sprite prompt response must be an object")
        beats = normalize_dynamic_sprite_beats(
            payload.get("beats"), list(fallback.get("beats") or [])
        )
        phases = ("anticipation", "charge", "release", "impact_or_peak", "recovery")
        if len(beats) != len(phases):
            beats = list(fallback.get("beats") or [])
        else:
            for beat, phase in zip(beats, phases):
                beat["purpose"] = phase
        creative_video_prompt = str(
            payload.get("video_prompt") or fallback["creative_video_prompt"]
        ).strip()
        creative_image_prompt = str(payload.get("image_prompt") or "").strip()
        image_prompt = (
            compile_dynamic_sprite_image_prompt(
                creative_image_prompt, reference_context["visual_contract"]
            )
            if creative_image_prompt
            else str(fallback["image_prompt"])
        )
        animation_kind = str(
            goal.constraints.get("sprite_animation_kind") or "one_shot"
        ).strip()
        if animation_kind not in {"periodic", "one_shot"}:
            animation_kind = "one_shot"
        normalized = {
            **fallback,
            "motion_name": str(
                payload.get("motion_name") or fallback["motion_name"]
            ).strip(),
            "motion_plan_mode": "direct_prompt",
            "image_prompt": image_prompt,
            "creative_video_prompt": creative_video_prompt,
            "beats": beats,
            "video_prompt": compile_dynamic_sprite_video_prompt(
                creative_video_prompt, reference_context["visual_contract"]
            ),
            "negative_prompt": str(goal.constraints.get("negative_prompt") or ""),
            "animation_kind": animation_kind,
            "fps": max(4.0, min(24.0, float(payload.get("fps", fallback["fps"])))),
            "video_duration_seconds": target_duration_seconds,
            "action_reference_pack": reference_context["pack_version"],
            "frame_map": dynamic_sprite_frame_map(beats),
        }
        return client.mark_payload(normalized)
    except Exception as exc:
        fallback["action_reference_pack"] = reference_context["pack_version"]
        fallback["video_duration_seconds"] = target_duration_seconds
        fallback["video_prompt"] = compile_dynamic_sprite_video_prompt(
            str(fallback.get("creative_video_prompt") or goal.prompt),
            reference_context["visual_contract"],
        )
        return client.template_fallback(
            fallback, exc, fallback_reason="json_parse_failed"
        )


SERIES_SCENE_CONTRACT = (
    "Write one shared world and one page per cast member. The scene is at most two short sentences: the first names "
    "the selected medium with two or three observable surface cues from the style rules, the second fixes only what "
    "every page shares, the place, the weather and light, and the two or three big objects from the source happening "
    "that make it recognisable (for example a lit landmark, a stage, falling rain or snow). It holds no character, "
    "writes no cast member's name, and fixes no camera angle, pose, or action. "
    "The pages are a relay: read in cast order they advance the one source happening step by step, the first page on "
    "its main part and the last page on its payoff, and every page works on a different object or beat of it. "
    "Each page is that member's own moment inside the world: one or two sentences that name only that member, say "
    "how large it is drawn, and show the member using its signature ability from the cast JSON on one concrete object "
    "or beat of the source happening. Turn the ability into one visible, playful cue the picture can actually draw "
    "(a swirl of air pulling snow in, a spinning spear lifting a star up a tree, a hammer slam that sets lights "
    "glowing, fruit tossed in an arc); a fighting, damaging, or explosive ability is shown as its festive or helpful "
    "counterpart, never as an attack. The member keeps the body parts its description lists, and may also hold or "
    "touch the source objects and the props its ability needs. Do not give pages the same action, and do not default "
    "to a still pose. Each page also names where the member sits in the frame, one of the nine grid spots; spread the "
    "pages across the frame, put at most one page at the centre, and let no spot hold more than half the pages. "
    "Each picture holds that one character and the scene only, with no writing, numbers, labels, or signs."
)


def _source_happening(goal: GoalRequest) -> str:
    """The reported happening this run took from its source: source-to-scene mappings plus the headline."""
    anchors = goal.constraints.get("news_source_anchors")
    mappings = [
        str(anchor.get("visual_mapping") or "").strip()
        for anchor in (anchors if isinstance(anchors, list) else [])
        if isinstance(anchor, dict)
    ]
    news = goal.constraints.get("news_context")
    headline = (
        str(news.get("title") or news.get("keyword") or "").strip()
        if isinstance(news, dict)
        else ""
    )
    return "; ".join(part for part in (*mappings, headline) if part)


def build_series_template(
    client: PromptClient, goal: GoalRequest, members: list[dict[str, Any]]
) -> dict[str, Any]:
    """Write one shared world plus a moment and a spot per member. No canned scene exists."""
    if client.mode == "template":
        raise PromptGenerationError(
            "Series carousel requires an LLM; canned scenes are not supported"
        )
    cast = [
        {
            "name": str(member["name"]),
            "description": str(member.get("role_description") or ""),
            "ability": str(member.get("ability") or ""),
        }
        for member in members
    ]
    happening = _source_happening(goal)
    user_prompt = "\n".join(
        [
            f"Scene idea: {goal.prompt}",
            *([f"Source happening to keep recognisable: {happening}"] if happening else []),
            season_theme_clause(goal.constraints.get("news_context")),
            f"Style: {goal.style}",
            f"Resolved visual style rules: {style_profile_direction(goal)}",
            f"Cast JSON: {json.dumps(cast, ensure_ascii=False)}",
            SERIES_SCENE_CONTRACT,
            "Return a JSON object with the keys scene and pages; pages has one item per cast member in cast "
            "order, each with name, moment, and placement.",
        ]
    )
    manager = client.require_manager()

    def validate_response(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("series writer must return an object.")
        series_prompt_sets(payload.get("scene"), payload.get("pages") or [], members)
        return payload

    payload = client.generate_json(
        manager,
        LONG_VIDEO_SYSTEM_PROMPT,
        user_prompt,
        schema_name="series_scene",
        schema={
            "type": "object",
            "properties": {
                "scene": {"type": "string"},
                "pages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "moment": {"type": "string"},
                            "placement": {"type": "string", "enum": list(PLACEMENTS)},
                        },
                        "required": ["name", "moment", "placement"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["scene", "pages"],
            "additionalProperties": False,
        },
        validate_response=validate_response,
    )
    return client.mark_payload(
        {
            "scene": " ".join(str(payload["scene"]).split()),
            "prompt_sets": series_prompt_sets(payload["scene"], payload["pages"], members),
        }
    )
