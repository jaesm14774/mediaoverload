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
    texts_are_alike,
    visual_style_profile_direction,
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
    "surface and room to breathe. Restraint beats clutter. Every subject asks for its own presentation, so no two "
    "pictures are built the same way. The character stays itself, its face clean and instantly recognisable, and charm "
    "is welcome when it comes from the moment."
)


def validate_masterwork(
    payload: Any, *, character: str, take_count: int, lacks: tuple[str, ...], offered: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The masterwork must be an object.")
    concept = clean_text(payload.get("concept"))
    if not concept:
        raise ValueError("The masterwork needs a concept sentence.")
    takes = payload.get("takes")
    if not isinstance(takes, list) or len(takes) != take_count:
        raise ValueError(f"The masterwork needs exactly {take_count} takes.")
    scenes: list[str] = []
    staged: list[dict[str, str]] = []
    for number, take in enumerate(takes, start=1):
        take = take if isinstance(take, dict) else {}
        direction, idea, scene = (clean_text(take.get(key)) for key in ("direction", "idea", "scene"))
        where = f"take {number}"
        if direction not in offered:
            raise ValueError(f"{where} must use one of these art directions: {', '.join(offered)}.")
        if not idea:
            raise ValueError(f"{where} needs the idea it is built on.")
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
        staged.append({"direction": direction, "idea": idea, "scene": scene})
    if len({take["direction"] for take in staged}) < min(take_count, len(offered)):
        raise ValueError("Every take needs its own art direction.")
    reject_missing_features({f"take {number}": scene for number, scene in enumerate(scenes, start=1)}, lacks)
    return {"concept": concept, "takes": staged}


@scoped_model_sequence
def build_masterwork(client: PromptClient, goal: GoalRequest, take_count: int) -> dict[str, Any]:
    """Write the takes and finish each render prompt. There is no template fallback: a bad answer stops the run."""
    if client.mode == "template":
        raise PromptGenerationError("Masterwork requires an LLM; canned scenes are not supported")
    manager = client.require_manager()
    character = clean_text(goal.constraints.get("character")) or "the protagonist"
    profile = selected_role_description(goal)
    lacks = missing_features(profile)
    directions = {entry["id"]: entry for entry in goal.constraints.get("art_directions") or []}
    if not directions:
        raise PromptGenerationError("Masterwork requires the art directions offered to this run")
    offers = [
        f"- {style_id}: {entry['prompt']}. Usually composed: {entry['composition']}. Colour: {entry['palette']}."
        for style_id, entry in directions.items()
    ]
    news = goal.constraints.get("news_context") or {}
    article = {key: clean_text(news.get(key))[:1500] for key in ("title", "keyword", "content")}
    brief = clean_text(goal.prompt)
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
            "" if brief or article["title"] else "There is no brief: pick a subject from this character's world that is worth keeping as a picture.",
            season_theme_clause(news) if article["title"] else "",
            "Art directions on offer for this set:",
            *offers,
            *anatomy_rule_lines(lacks, "concept and scene"),
            "Start from the subject itself: what the things in the brief or news are made of, how they move, how big "
            "they are and where they belong. Let that decide how each picture is presented.",
            "concept: one English sentence naming what the set is about.",
            f"takes: exactly {take_count}, unrelated visual ideas about that subject, each staged in a different art "
            "direction from the list. From take to take change the distance, where the character sits, how the eye "
            "travels, how full the picture is and what kind of picture it is.",
            "direction: the id of the art direction that suits this take's idea best.",
            "idea: one English sentence saying the visual idea this take is built on and why the subject suggests it. "
            "The composition listed for a direction is how it usually works; bend it whenever the idea asks.",
            f"scene: 40 to 110 English words describing one frozen instant, naming {character} once: what the character "
            "does with its face and body; how the idea appears and where it sits in the picture; what fills the rest, "
            "bare open paper or sky said outright, or a place; one dominant colour with at most two accents; and what "
            "the medium's marks or light visibly do. Leave out anything the picture does not need.",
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
                    "items": {
                        "type": "object",
                        "properties": {key: {"type": "string"} for key in ("direction", "idea", "scene")},
                        "required": ["direction", "idea", "scene"],
                    },
                },
            },
            "required": ["concept", "takes"],
        },
        validate_response=lambda value: validate_masterwork(
            value, character=character, take_count=take_count, lacks=lacks, offered=tuple(directions)
        ),
    )
    canon = anatomy_canon(character, profile)
    prompt_sets = []
    for number, take in enumerate(payload["takes"], start=1):
        # The medium leads: it decides the picture more than any detail written after it. The scene says the layout.
        medium = visual_style_profile_direction(
            directions[take["direction"]], include_motion=False, include_composition=False, include_avoid=False
        ).rstrip(". ")
        parts = (f"{medium}.", include_role_description(take["scene"], goal), canon)
        prompt_sets.append(
            {
                "label": f"take-{number}-{take['direction']}",
                **take,
                "prompt": " ".join(part for part in parts if part),
                # The prompt is complete: the shared cute-scale and style clauses would only dilute it.
                "self_contained": True,
            }
        )
    return client.mark_payload(
        {"concept": payload["concept"], "prompt_sets": prompt_sets, "news_context": dict(news), "negative_prompt": ""}
    )
