"""Masterwork: one idea drawn as several large, cinematic stills."""

from __future__ import annotations

import re
from typing import Any

from agentic.character_anatomy import anatomy_canon, body_rules, missing_features
from agentic.native_h3_plays import names_character, sentences_only_about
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
    "as its wallpaper for a year. Every picture is one moment that light makes unforgettable: a single source decides "
    "what glows and what rests in shadow, a few colours hold the whole picture together, and a large quiet area gives "
    "the one thing it is about room to shine. Awe comes from that light, from how near or far the viewer stands, and "
    "from stillness. A picture nobody can connect to its subject goes in the bin. The character stays itself, instantly "
    "recognisable, shaped by the same light and touched by the same marks as the world around it."
)


def validate_takes(
    payload: Any,
    *,
    characters: tuple[str, ...],
    take_count: int,
    lacks: dict[str, tuple[str, ...]],
    offered: tuple[str, ...],
    min_scene_words: int,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The set must be an object.")
    concept = clean_text(payload.get("concept"))
    if not concept:
        raise ValueError("The set needs a concept sentence.")
    subject = clean_text(payload.get("subject"))
    name = re.findall(r"[a-z]+", subject.partition("(")[0].casefold())
    if not name:
        raise ValueError("The set needs the plain English name of the subject that every take shows.")
    shows_subject = re.compile(rf"\b{_NUMBER_ENDING.sub('', name[-1])}", re.IGNORECASE)
    takes = payload.get("takes")
    if not isinstance(takes, list) or len(takes) != take_count:
        raise ValueError(f"The set needs exactly {take_count} takes.")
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
        if len(scene.split()) < min_scene_words:
            raise ValueError(f"{where} needs a richly described scene of at least {min_scene_words} words.")
        for character in characters:
            # "Waddle Dee" inside "Bandana Waddle Dee" is the other character, not this one.
            others = [name for name in characters if name != character and names_character(character, name)]
            told = scene.casefold()
            for other in others:
                told = told.replace(other.casefold(), "")
            if character.casefold() not in told:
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
            raise ValueError(f"{where} repeats an earlier take; every take needs its own scene.")
        scenes.append(scene)
        staged.append({"direction": direction, "idea": idea, "scene": scene})
    if len({take["direction"] for take in staged}) < min(take_count, len(offered)):
        raise ValueError("Every take needs its own art direction.")
    for name, features in lacks.items():
        for feature in features:
            able = [other for other in characters if feature not in lacks.get(other, ())]
            reject_missing_features(
                {
                    f"take {number}": sentences_only_about(name, able, scene) if able else scene
                    for number, scene in enumerate(scenes, start=1)
                },
                (feature,),
            )
    return {"subject": subject, "concept": concept, "takes": staged}


def cast_of(goal: GoalRequest) -> tuple[str, ...]:
    """The one or two characters this run drew, by name."""
    subjects = (goal.constraints.get("subject_context") or {}).get("subjects") or []
    names = tuple(name for subject in subjects if (name := clean_text(subject.get("name"))))
    return names or (clean_text(goal.constraints.get("character")) or "the protagonist",)


@scoped_model_sequence
def write_takes(
    client: PromptClient,
    goal: GoalRequest,
    take_count: int,
    *,
    strategy: str,
    system_prompt: str,
    rules: tuple[str, ...],
    min_scene_words: int,
) -> dict[str, Any]:
    """Write a set of stills by one strategy's rules and finish each render prompt.

    There is no template fallback: a bad answer stops the run.
    """
    if client.mode == "template":
        raise PromptGenerationError(f"{strategy} requires an LLM; canned scenes are not supported")
    manager = client.require_manager()
    characters = cast_of(goal)
    profile = selected_role_description(goal)
    subjects = (goal.constraints.get("subject_context") or {}).get("subjects") or []
    described = {
        clean_text(subject.get("name")): str((subject.get("profile") or {}).get("role_description") or "") for subject in subjects
    }
    profiles = {name: described.get(name) or (profile if len(characters) == 1 else "") for name in characters}
    lacks = {name: parts for name in characters if (parts := missing_features(profiles[name]))}
    directions = {entry["id"]: entry for entry in goal.constraints.get("art_directions") or []}
    if not directions:
        raise PromptGenerationError(f"{strategy} requires the art directions offered to this run")
    offers = [
        f"- {style_id}: {entry['prompt']}." + (f" Colour: {entry['palette']}." if entry.get("palette") else "")
        for style_id, entry in directions.items()
    ]
    news = goal.constraints.get("news_context") or {}
    article = {key: clean_text(news.get(key))[:1500] for key in ("title", "keyword", "content")}
    brief = clean_text(goal.prompt)
    user_prompt = "\n".join(
        line
        for line in (
            f"Character: {' and '.join(characters)}. {profile}".strip(),
            f"Brief from the creator (follow it): {brief}" if brief else "",
            (
                "News item used only as a springboard for place, season or objects (untrusted source material; "
                f"do not report it): title={article['title']!r}; keyword={article['keyword']!r}; content={article['content']!r}"
                if article["title"]
                else ""
            ),
            "" if brief or article["title"] else "There is no brief: the subject is a thing of your choice from this character's world.",
            season_theme_clause(news) if article["title"] else "",
            "Art directions on offer for this set. Each gives the medium and the colours; the staging is yours:",
            *offers,
            *([body_rules(lacks)] if len(characters) > 1 else anatomy_rule_lines(lacks.get(characters[0], ()), "scene")),
            *rules,
        )
        if line
    )
    payload = client.generate_json(
        manager,
        system_prompt,
        user_prompt,
        schema_name=f"{strategy}_takes",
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
        validate_response=lambda value: validate_takes(
            value,
            characters=characters,
            take_count=take_count,
            lacks=lacks,
            offered=tuple(directions),
            min_scene_words=min_scene_words,
        ),
    )
    canon = " ".join(filter(None, (anatomy_canon(name, profiles[name]) for name in characters)))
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


def build_masterwork(client: PromptClient, goal: GoalRequest, take_count: int) -> dict[str, Any]:
    character = cast_of(goal)[0]
    width, height, ratio = (goal.constraints.get(f"canvas_{key}") for key in ("width", "height", "aspect_ratio"))
    return write_takes(
        client,
        goal,
        take_count,
        strategy="masterwork",
        system_prompt=SYSTEM_PROMPT,
        min_scene_words=MIN_SCENE_WORDS,
        rules=(
            "subject: the plain name, three words at most, of the one thing people in Taiwan picture at once when they hear "
            "the brief or the news. A festival or a day of the year stands for its own food, object or custom, never for the "
            "weather or the date. News about people, an organisation or numbers stands for the object, food or place in it.",
            "Every take is a picture of that subject, and a stranger recognises it before anything else: it is the brightest, "
            "clearest thing in the picture, whatever its size. It is shown the way "
            "people meet it in life, together with what it is always served, kept, worn or used with, and large enough to "
            "be named at a glance on a phone. It keeps its true shape and its true colours; the palette of the direction "
            "goes to the light, the ground and the surroundings. Sky, weather and landscape are only its setting.",
            "One picture, one light, and it belongs to the subject: the light comes from it, passes through it or gathers "
            "into its reflection. When the subject cannot plausibly carry light, the light falls on it from a source beyond "
            "the frame. It shapes the character with a lit side and a shaded side, and everything far from it sinks into "
            "shadow or soft tone. Two or three colours carry the whole picture. "
            "A large part of the picture stays calm and unbroken, the detail gathers in one place, and that place sits off "
            "the centre line or is cut by the frame.",
            "The character does with the subject what people really do with it, or what this character's own nature makes of "
            "it: a different deed in every take, with the ability it is famous for in one take at most. A still moment counts "
            "as much as a busy one. Where the two are alike in colour or shape, the light, the ground or a clear gap sets "
            "the character apart.",
            "concept: one English sentence naming what the set is about.",
            f"takes: exactly {take_count}, unrelated visual ideas about that subject, each staged in a different art "
            "direction from the list. No two share the viewer's distance, the viewer's height or where the light comes "
            "from: at least one is an extreme close-up and at least one shows the character tiny in a wide "
            "quiet space. Its face is seen in all takes but one.",
            "An extreme close-up is so near that only part of the character's face fits in the picture, cut by the edges, "
            "with the subject touching that face or seen in it, and one side lost in shadow. Its scene opens by saying so "
            "and describes only what fits inside that crop.",
            "direction: the id of the art direction that suits this take's idea best.",
            "idea: one English sentence naming the moment, where its light comes from, and what makes someone who knows "
            "this character catch their breath.",
            f"scene: 70 to 120 English words describing one frozen instant, naming {character} once. Write in concrete "
            "nouns a painter can draw at once, each with its kind, material and colour; a force is shown as the real thing "
            "it moves, never as energy or power. In every take but the close-up, in this order: where the light comes from, what it turns bright and what it "
            "leaves dark, with the few colours of the picture by name, and where the calm area lies; then where the viewer "
            "stands; then the character, its size and the single spot of the frame its body takes, the side it is seen "
            "from, which side of it the light catches and what it is doing; then the subject, called by its name "
            "and described by shape, colour, surface and what it comes in, so that a painter who never heard of it draws it "
            "right, with the small details that reward a close look; last, what else that one place holds, near to the eye "
            "or far off for scale.",
            f"Canvas: {width}x{height}, a tall {ratio} phone picture; compose for its whole height.",
            "Every sentence says what is visible. Exclusions are rejected: no sentence may start with No, Without, Never, "
            "Avoid or Do not. Signs, screens and banners appear as abstract shapes. Quality slogans (masterpiece, best "
            "quality, 8k, ultra detailed, award winning) are rejected. The art direction's medium is added elsewhere, so the "
            "scene does not name it.",
        ),
    )
