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

MIN_SCENE_WORDS = 55
_SLOGANS = re.compile(
    r"\b(?:masterpiece|best quality|[48]k|ultra[- ]?detailed|hyper[- ]?detailed|award[- ]winning|trending on)\b",
    re.IGNORECASE,
)
# Singular and plural of one noun share what is left when these endings go ("leaf" and "leaves").
_NUMBER_ENDING = re.compile(r"(?<=\w{3})(?:ies|ves|es|s|y|fe|f)$")
# The renderer ignores negative prompts and draws the words that follow an exclusion.
_EXCLUSION = re.compile(r"(?:^|[.!?;]\s+)(?:no|without|never|avoid|do not|don't)\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are the art director of a collector's poster series: pictures that stop a thumb mid-scroll and stay on a phone "
    "as its wallpaper for a year. Every picture is one overwhelming idea: the very thing it is about, grown past all "
    "reason, fills the tall picture and dwarfs everything else, it is caught at its peak, and one light decides what "
    "blazes and what stays dark or bare. Awe comes from force, from scale or from absolute stillness, and each picture "
    "commits fully to one of them. Two failures go in the bin: a grand picture nobody can connect to its subject, and a "
    "character sitting or standing beside ordinary things. The character stays itself, instantly recognisable, lit by "
    "the same light and touched by the same marks as the world around it."
)


def validate_masterwork(
    payload: Any, *, character: str, take_count: int, lacks: tuple[str, ...], offered: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The masterwork must be an object.")
    concept = clean_text(payload.get("concept"))
    if not concept:
        raise ValueError("The masterwork needs a concept sentence.")
    subject = clean_text(payload.get("subject"))
    name = re.findall(r"[a-z]+", subject.partition("(")[0].casefold())
    if not name:
        raise ValueError("The masterwork needs the plain English name of the subject that every take shows.")
    shows_subject = re.compile(rf"\b{_NUMBER_ENDING.sub('', name[-1])}", re.IGNORECASE)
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
        if not shows_subject.search(scene):
            raise ValueError(f"{where} must show the subject, {subject}, and call it by that name.")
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
    return {"subject": subject, "concept": concept, "takes": staged}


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
    width, height, ratio = (goal.constraints.get(f"canvas_{key}") for key in ("width", "height", "aspect_ratio"))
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
            "" if brief or article["title"] else "There is no brief: the subject is a thing of your choice from this character's world.",
            season_theme_clause(news) if article["title"] else "",
            "Art directions on offer for this set:",
            *offers,
            *anatomy_rule_lines(lacks, "scene"),
            "subject: the plain name, three words at most, of the one thing people in Taiwan picture at once when they hear "
            "the brief or the news. A festival or a day of the year stands for its own food, object or custom, never for the "
            "weather or the date. News about people, an organisation or numbers stands for the object, food or place in it.",
            "Every take is a picture of that subject, and a stranger recognises it before anything else. The subject is the "
            "dominant thing: grown impossibly large, heaped beyond counting, or become the place the character is in. It is "
            "shown the way people meet it in life, together with what it is always served, kept, worn or used with, and that "
            "is large and clear too. It keeps its true shape and its true colours; the palette of the direction goes to the "
            "light, the ground and the surroundings. Sky, weather and landscape are only its setting. Where a direction is "
            "composed around a sky, a wave, a coil, a glow or a world, the subject is what that is made of or what stands in "
            "its place.",
            "The character does with the subject what people really do with it, or what this character's own nature makes of "
            "it: a different deed in every take, with the ability it is famous for in one take at most. Where the two are "
            "alike in colour or shape, the light, the ground or a clear gap sets the character apart.",
            "concept: one English sentence naming what the set is about.",
            f"takes: exactly {take_count}, unrelated visual ideas about that subject, each staged in a different art "
            "direction from the list. In at least one take the character is gigantic and cropped by the edges; in at least one "
            "it is tiny against something colossal. Its face is seen in all takes but one.",
            "direction: the id of the art direction that suits this take's idea best.",
            "idea: one English sentence naming the one thing that fills the picture, what the character is doing with it, "
            "and what makes someone who knows this character catch their breath. Keep the way the direction is composed: it "
            "is proven, and the idea supplies what fills it.",
            f"scene: 70 to 110 English words describing one frozen instant, naming {character} once. Write in concrete "
            "nouns a painter can draw at once, each with its kind, material and colour; a force is shown as the real thing "
            "it moves, never as energy or power. In this order: the character, its size and the single spot of the frame its "
            "body takes, the side it is seen from and the one action its whole body performs on the subject; then the subject, called by its name "
            "and described by shape, colour, surface and what it comes in, so that a painter who never heard of it draws it "
            "right; it gets the most words and at least half of the picture, from which edge to which edge it runs, and "
            "the small details on it that reward a close look; then what else that one place holds, large and close to the eye or tiny and far off for scale; then exactly where the light stands, "
            "what it turns white-hot and what it leaves dark, with the few colours of the picture by name.",
            "The action has to read from the pose and from what happens around the character, because small facial "
            "features disappear at this scale.",
            f"Canvas: {width}x{height}, a tall {ratio} phone picture; the dominant thing uses its full height.",
            "Every sentence says what is visible. Exclusions are rejected: no sentence may start with No, Without, Never, "
            "Avoid or Do not. Signs, screens and banners appear as abstract shapes. Quality slogans (masterpiece, best "
            "quality, 8k, ultra detailed, award winning) are rejected. The art direction's medium is added elsewhere, so the "
            "scene does not name it.",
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
                "subject": {"type": "string"},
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
            "required": ["subject", "concept", "takes"],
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
        {
            "subject": payload["subject"],
            "concept": payload["concept"],
            "prompt_sets": prompt_sets,
            "news_context": dict(news),
            "negative_prompt": "",
        }
    )
