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

# One camera idea per take, so the candidates differ in more than wording.
TAKE_SHOTS = (
    ("hero", "a heroic low-angle view: the hero large in the lower middle, the world towering above"),
    ("colossal", "a colossal-scale view: the hero small and sharply lit against one enormous subject that fills most of the picture"),
    ("reflection", "a mirrored view: water, ice, glass or polished stone carries the scene downward, so it reads above and below"),
    ("immersion", "a close atmospheric view: foreground elements wrap around the hero while weather and particles cross the depth"),
)
MIN_SCENE_WORDS = 60
_SLOGANS = re.compile(
    r"\b(?:masterpiece|best quality|[48]k|ultra[- ]?detailed|hyper[- ]?detailed|award[- ]winning|trending on)\b",
    re.IGNORECASE,
)
_CUTE = re.compile(r"\b(?:cute\w*|chibi|kawaii|adorabl\w*)\b", re.IGNORECASE)
# The renderer ignores negative prompts and draws the words that follow an exclusion.
_EXCLUSION = re.compile(r"(?:^|[.!?;]\s+)(?:no|without|never|avoid|do not|don't)\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are the art director of a collector-grade illustration. You turn one idea into finished still pictures that "
    "are looked at full screen on a phone, so the tall picture has to reward close inspection. The aim is the highest "
    "craft: grandeur, atmosphere, light and material, with the character treated as a legend in a living world, "
    "never as a mascot, toy or sticker."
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
            (_CUTE, "this picture is about craft, not cuteness"),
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
    # The style supplies the medium, surface and palette only: its own scene and framing would replace the take's.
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
            f"Art style the pictures are rendered in: {style}" if style else "",
            *anatomy_rule_lines(lacks, "concept and scene"),
            "concept: one English sentence naming the single idea all takes share. The mood is awe, majesty, tension or "
            f"stillness. {character} may wear armour, robes or regalia that belong to that world.",
            f"takes: exactly {take_count}, each a different composition of the concept, in this order:",
            *(f"{number}. {direction}" for number, (_, direction) in enumerate(shots, start=1)),
            f"scene: 90 to 170 English words describing one frozen instant, naming {character} once, in this order: "
            "what the character is doing; the foreground, middle distance and far background; one strong line (a stair, "
            "river, ribbon, trail, trunk or wing) that leads the eye from the bottom edge to the top and uses the tall "
            "picture; the light source, its direction, its colour and what it visibly does; a three-colour script; "
            "and the surface texture of at least three materials.",
            "Every sentence says what is visible. Exclusions are rejected: no sentence may start with No, Without, Never, "
            "Avoid or Do not. Signs, screens and banners appear as abstract shapes. Quality slogans (masterpiece, best "
            "quality, 8k, ultra detailed, award winning) and the words cute, chibi, kawaii and adorable are rejected. "
            "The art style and the picture's shape are added elsewhere, so the scene names neither.",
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
    finish = f"Rendering style (medium, surface and palette only): {style}" if style else ""
    prompt_sets = [
        {
            "label": f"take-{number}-{shots[number - 1][0]}",
            "scene": scene,
            "prompt": " ".join(part for part in (include_role_description(scene, goal), canon, finish) if part),
            # The prompt is complete: the shared cute-scale and style clauses would only dilute it.
            "self_contained": True,
        }
        for number, scene in enumerate(payload["scenes"], start=1)
    ]
    return client.mark_payload(
        {"concept": payload["concept"], "prompt_sets": prompt_sets, "news_context": dict(news), "negative_prompt": ""}
    )
