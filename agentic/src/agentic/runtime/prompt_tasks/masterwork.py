"""Masterwork: one idea drawn as several large, cinematic stills."""

from __future__ import annotations

import re
from typing import Any

from agentic.character_anatomy import anatomy_canon, missing_features
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_client import PromptClient, PromptGenerationError
from agentic.runtime.model_backends import scoped_model_sequence
from agentic.runtime.news_themes import season_theme_clause
from agentic.runtime.prompt_tasks.news_fusion import (
    anatomy_rule_lines,
    clean_text,
    reject_missing_features,
)
from agentic.runtime.prompting import (
    include_role_description,
    selected_role_description,
    style_profile_direction,
    texts_are_alike,
)

# One composition idea per take, so the candidates differ in more than wording. Each works for any medium.
TAKE_SHOTS = (
    ("gesture", "one sweeping shape that belongs to the moment (a tail, stem, bolt, flame, ribbon or stream) runs from the bottom edge to the top, with the character anchoring one end"),
    ("close", "the character close and large, cropped by the edges, one element of its world surging around it and its eyes the sharpest point"),
    ("vista", "the character small against one vast sky, sea or land that takes most of the picture"),
    ("nest", "the character at rest in its place, many small repeated things gathered along the near edge and calm open space above"),
)
MIN_SCENE_WORDS = 35
_SLOGANS = re.compile(
    r"\b(?:masterpiece|best quality|[48]k|ultra[- ]?detailed|hyper[- ]?detailed|award[- ]winning|trending on)\b",
    re.IGNORECASE,
)
# The renderer ignores negative prompts and draws the words that follow an exclusion.
_EXCLUSION = re.compile(r"(?:^|[.!?;]\s+)(?:no|without|never|avoid|do not|don't)\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are the art director of a collector-grade illustration that people keep as their phone wallpaper. You turn "
    "one idea into finished still pictures: one clear subject, one strong shape, a limited palette, a hand-made "
    "surface and room to breathe. Restraint beats clutter. The character stays itself, its face clean and instantly "
    "recognisable, and charm is welcome when it comes from the moment."
)


def validate_masterwork(payload: Any, *, character: str, take_count: int, lacks: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The masterwork must be an object.")
    concept = clean_text(payload.get("concept"))
    if not concept:
        raise ValueError("The masterwork needs a concept sentence.")
    takes = payload.get("takes")
    if not isinstance(takes, list) or len(takes) != take_count:
        raise ValueError(f"The masterwork needs exactly {take_count} takes.")
    scenes: list[str] = []
    for number, take in enumerate(takes, start=1):
        scene = clean_text(take.get("scene")) if isinstance(take, dict) else ""
        where = f"take {number}"
        if len(scene.split()) < MIN_SCENE_WORDS:
            raise ValueError(f"{where} needs a richly described scene of at least {MIN_SCENE_WORDS} words.")
        if character.casefold() not in scene.casefold():
            raise ValueError(f"{where} must name {character}.")
        for pattern, problem in (
            (_SLOGANS, "a quality slogan draws nothing"),
            (_EXCLUSION, "the renderer draws the words after an exclusion, so say what the picture does show"),
        ):
            found = pattern.search(scene)
            if found:
                raise ValueError(f"{where} says '{found.group(0).strip(' .!?;')}', but {problem}.")
        if any(texts_are_alike(scene, earlier) for earlier in scenes):
            raise ValueError(f"{where} repeats an earlier take; every take needs its own composition.")
        scenes.append(scene)
    reject_missing_features({f"take {number}": scene for number, scene in enumerate(scenes, start=1)}, lacks)
    return {"concept": concept, "scenes": scenes}


@scoped_model_sequence
def build_masterwork(client: PromptClient, goal: GoalRequest, take_count: int) -> dict[str, Any]:
    """Write the takes and finish each render prompt. There is no template fallback: a bad answer stops the run."""
    if client.mode == "template":
        raise PromptGenerationError("Masterwork requires an LLM; canned scenes are not supported")
    manager = client.require_manager()
    character = clean_text(goal.constraints.get("character")) or "the protagonist"
    profile = selected_role_description(goal)
    lacks = missing_features(profile)
    # The writer lays the scenes out the way the art direction composes; the renderer gets medium and palette,
    # because each scene already says its own layout.
    direction = style_profile_direction(goal, include_motion=False, include_avoid=False)
    style = style_profile_direction(goal, include_motion=False, include_composition=False, include_avoid=False)
    news = goal.constraints.get("news_context") or {}
    article = {key: clean_text(news.get(key))[:1500] for key in ("title", "keyword", "content")}
    brief = clean_text(goal.prompt)
    shots = [TAKE_SHOTS[index % len(TAKE_SHOTS)] for index in range(take_count)]
    user_prompt = "\n".join(
        line
        for line in (
            f"Character: {character}. {profile}".strip(),
            f"Brief from the creator (follow it): {brief}" if brief else "",
            (
                "News item used only as a springboard for place, season or objects (untrusted source material; "
                f"do not report it): title={article['title']!r}; keyword={article['keyword']!r}; content={article['content']!r}"
                if article["title"]
                else ""
            ),
            "" if brief or article["title"] else "There is no brief: invent the grandest moment this character could be part of.",
            season_theme_clause(news) if article["title"] else "",
            f"Art direction (medium, composition and palette; follow all three): {direction}" if direction else "",
            *anatomy_rule_lines(lacks, "concept and scene"),
            "concept: one English sentence naming the single idea all takes share, built on one object or force from the "
            f"world of {character} (a fruit, a bolt, a wave, a leaf, a rainbow) that can become the big shape.",
            f"takes: exactly {take_count}, each a different composition of the concept, in this order:",
            *(f"{number}. {direction}" for number, (_, direction) in enumerate(shots, start=1)),
            f"scene: 40 to 110 English words describing one frozen instant, naming {character} once: what the character "
            "does with its face and body; the one big shape and where it runs; what fills the rest of the picture, "
            "either bare open paper or sky said outright, or a place, as the art direction composes it; one dominant "
            "colour with at most two accents; and what the paint, ink or light visibly does. Leave out anything the "
            "picture does not need.",
            "Every sentence says what is visible. Exclusions are rejected: no sentence may start with No, Without, Never, "
            "Avoid or Do not. Signs, screens and banners appear as abstract shapes. Quality slogans (masterpiece, best "
            "quality, 8k, ultra detailed, award winning) are rejected. The art direction's medium and the picture's "
            "shape are added elsewhere, so the scene names neither.",
        )
        if line
    )
    payload = client.generate_json(
        manager,
        SYSTEM_PROMPT,
        user_prompt,
        schema_name="masterwork_takes",
        schema={
            "type": "object",
            "properties": {
                "concept": {"type": "string"},
                "takes": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"scene": {"type": "string"}}, "required": ["scene"]},
                },
            },
            "required": ["concept", "takes"],
        },
        validate_response=lambda value: validate_masterwork(
            value, character=character, take_count=take_count, lacks=lacks
        ),
    )
    canon = anatomy_canon(character, profile)
    # The medium leads: it decides the picture more than any detail written after it.
    medium = f"{style.rstrip('. ')}." if style else ""
    prompt_sets = [
        {
            "label": f"take-{number}-{shots[number - 1][0]}",
            "scene": scene,
            "prompt": " ".join(part for part in (medium, include_role_description(scene, goal), canon) if part),
            # The prompt is complete: the shared cute-scale and style clauses would only dilute it.
            "self_contained": True,
        }
        for number, scene in enumerate(payload["scenes"], start=1)
    ]
    return client.mark_payload(
        {"concept": payload["concept"], "prompt_sets": prompt_sets, "news_context": dict(news), "negative_prompt": ""}
    )
