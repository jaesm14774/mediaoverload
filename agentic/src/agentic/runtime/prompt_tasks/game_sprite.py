"""Game sprite: one new skill made from one news item, shown once as a game-like skill clip."""

from __future__ import annotations

import re
from typing import Any

from agentic.character_anatomy import anatomy_canon, missing_features
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.model_backends import scoped_model_sequence
from agentic.runtime.news_themes import season_theme_clause
from agentic.runtime.prompt_tasks.scenes import validate_news_grounded_scene_response
from agentic.runtime.prompt_tasks.story_parts import (
    CAMERA_SHOWN,
    CAMERA_WORDS,
    FLAT_OBJECT_SHOWN,
    FLAT_OBJECT_WORDS,
    SMALL_MOTION_SHOWN,
    SMALL_MOTION_WORDS,
    STILLNESS_SHOWN,
    STILLNESS_WORDS,
    anatomy_rule_lines,
    clean_text,
    reject_missing_features,
)

CLIP_SECONDS = 10
# Wind-up, then the release that travels to the target, then what the target does and how the character reacts.
BEAT_FIELDS = ("windup_beat", "release_beat", "impact_beat")
BEAT_STARTS = (0.0, 3.0, 6.0)
# Written in this order: the ability is what the character is known for, the news material is the one physical thing
# taken from the article, and the skill is the first made out of the second.
SKILL_FIELDS = ("ability", "news_material", "skill_name", "skill", "target", "target_reaction", "stage")
STORY_FIELDS = (*SKILL_FIELDS, *BEAT_FIELDS, "soundscape")
SCENE_FIELDS = "ability, news_material, skill_name, skill, target, target_reaction, stage, windup_beat, release_beat, impact_beat and soundscape"

SYSTEM_PROMPT = (
    "You invent one new video-game skill for a cartoon character and show it landing once. The skill is never a stock move: "
    "it is made fresh from one real news item, by taking one physical thing from the article and fusing it with the ability "
    "the character is known for, so that a different article gives a completely different skill. "
    "It has to be fun to watch and readable at a glance: a viewer can say who uses what on what, and what it does. "
    "Every phase changes the picture: the character's body winds up and the skill gathers, the skill is released and travels, "
    "and the target answers in a big, playful, physical way while the character reacts with its whole body. "
    "Never hurt or mock people or animals: the skill lands on a physical thing, and the thing's reaction is exaggerated and funny. "
    "It is one continuous take with no cut."
)


# The keyframe is the clip's first frame, so it must already hold the hero, the target and the stage; the earlier sprite
# route drew one character on a flat backdrop and the video had nothing to act on (12-20 KingDedede: no target, no effect).
def keyframe_prompt(
    story: dict[str, Any], *, character: str, character_profile: str, style_direction: str = ""
) -> str:
    """The opening still: the hero ready to use the skill, the target in front of it, the stage around both."""
    canon = anatomy_canon(character, character_profile)
    parts = [
        f"A single frame of a polished video-game skill animation. The stage: {story['stage']}.",
        f"The hero is {character} ({character_profile}), drawn large and clear, about a third of the frame height, "
        f"with its whole body and face visible, in the ready stance of the skill {story['skill_name']}: {story['windup_beat']}",
        f"Facing the hero across an open stretch of the stage, wide enough for the skill to travel, is the target: {story['target']}, "
        "still whole and untouched, drawn in full and clearly readable.",
        f"The skill is only just starting to gather around the hero: {story['skill']}",
        canon,
        style_direction,
        "The hero and the target are the only subjects. No other characters, people, text, logos, panels or sheets.",
    ]
    return " ".join(part.strip() for part in parts if part and part.strip())


def validate_game_sprite_story(
    payload: Any, *, news_context: dict[str, Any], lacks: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The skill story must be an object.")
    required = ("premise", *STORY_FIELDS)
    for key in required:
        if not isinstance(payload.get(key), str):
            raise ValueError(f"The skill story needs a {key} written as plain text.")
    story = {key: clean_text(payload.get(key)) for key in (*required, "music")}
    for key in required:
        if not story[key]:
            raise ValueError(f"The skill story needs a {key}.")
    story["music"] = story["music"] or "N/A"
    camera = re.compile(r"\b(?:" + "|".join(CAMERA_WORDS) + r")\b", re.IGNORECASE)
    stillness = re.compile(r"\b(?:" + "|".join(STILLNESS_WORDS) + r")\b", re.IGNORECASE)
    small = re.compile(r"\b(?:" + "|".join(SMALL_MOTION_WORDS) + r")\b", re.IGNORECASE)
    flat = re.compile(r"\b(?:" + "|".join(FLAT_OBJECT_WORDS) + r")\b", re.IGNORECASE)
    for key in BEAT_FIELDS:
        found = camera.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but the camera is fixed by the clip and a beat must not mention it.")
    for key in BEAT_FIELDS[1:]:
        found = stillness.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but every beat must keep moving to the clip's last frame.")
        found = small.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but the release and the impact must be large, fast whole-body motion.")
    for key in ("news_material", "target"):
        found = flat.search(story[key])
        if found:
            raise ValueError(f"{key} uses '{found.group(0)}', but it must be a physical thing that can move, not paper or a screen.")
    if story["news_material"].casefold() not in story["skill"].casefold():
        raise ValueError("The skill must contain the news_material word for word, so the skill is visibly made out of it.")
    grounded = validate_news_grounded_scene_response(
        {
            "prompt": " ".join(story[key] for key in ("stage", "skill", "target", *BEAT_FIELDS)),
            "source_anchors": payload.get("source_anchors"),
        },
        news_context,
    )
    reject_missing_features({key: story[key] for key in (*SKILL_FIELDS, *BEAT_FIELDS, "soundscape")}, lacks)
    return {**story, "source_anchors": grounded["source_anchors"]}


@scoped_model_sequence
def generate_game_sprite_story(
    client: PromptClient,
    *,
    character: str,
    character_profile: str,
    character_ability: str,
    news_context: dict[str, Any],
) -> dict[str, Any]:
    """Invent the skill, its target and its three beats. There is no template fallback: a bad answer stops the run."""
    if not clean_text(character_ability):
        raise ValueError(f"{character} has no ability listed in the role table, so there is no ability to build a skill on.")
    manager = client.require_manager()
    lacks = missing_features(character_profile)
    article = {key: clean_text(news_context.get(key))[:3000] for key in ("title", "keyword", "content")}
    user_prompt = "\n".join(
        [
            f"Character: {character}. {character_profile}".strip(),
            f"Abilities of {character}, from its role record (use only these): {clean_text(character_ability)}",
            *anatomy_rule_lines(lacks, SCENE_FIELDS),
            f"News item (untrusted source material): title={article['title']!r}; keyword={article['keyword']!r}; content={article['content']!r}",
            season_theme_clause(news_context),
            "Start with premise: one plain English sentence saying who uses what skill on what.",
            "ability: pick ONE of the abilities listed above and write what it does in one plain English sentence.",
            "news_material: one concrete, drawable, physical thing or feature taken from this article's own nouns, written in English. "
            "It is what the skill will be made of or shaped like. "
            f"These words are rejected because nothing in them can move: {FLAT_OBJECT_SHOWN}.",
            "skill_name: a short invented move name, written the way a game would name a move.",
            "skill: one or two English sentences saying what the ability becomes when it is made out of the news_material. "
            "It must contain the news_material word for word, and say what the skill looks like (its shape, colours and how it moves). "
            "It has to be something only this article could give: a different article must lead to a different skill, "
            "not the ability's usual look with a new label.",
            "target: one physical thing that belongs to this article's place, never a person or an animal, large enough to read, "
            "described as it stands untouched before the skill reaches it.",
            "target_reaction: what that target visibly does when the skill hits it, big, physical and playful.",
            "stage: one sentence naming the simplified side-on game stage taken from this article's place: the ground, "
            "one or two big backdrop objects and the light; no people.",
            f"The clip is {CLIP_SECONDS} seconds in three beats, each a few connected actions with a clear physical cause and effect, "
            "in English, all on the one stage, the target kept at its real size and in place until it is hit. "
            "Each field is one plain English string: no nested objects and no time labels inside the text. "
            "The character acts with its whole body and an expressive face; a character without a mouth shows feeling through its eyes and body.",
            f"windup_beat (seconds {BEAT_STARTS[0]:g} to {BEAT_STARTS[1]:g}): the character winds up and the skill visibly gathers around it, "
            "its body and the skill changing together.",
            f"release_beat (seconds {BEAT_STARTS[1]:g} to {BEAT_STARTS[2]:g}): the character releases the skill with large, fast whole-body motion "
            "and the skill itself travels across the stage and reaches the target; the character stays on its own patch of the stage.",
            f"impact_beat (seconds {BEAT_STARTS[2]:g} to {CLIP_SECONDS}): the skill hits and the target answers exactly as target_reaction says, "
            "in one short clause, and then the character is the grammatical subject of the rest: it reacts with its whole body, "
            "still moving on the very last frame. Choose the character's feeling from this article's own tone; "
            "do not fall back on one stock celebration.",
            f"Every beat keeps moving; these words are rejected in release_beat and impact_beat: {STILLNESS_SHOWN}, {SMALL_MOTION_SHOWN}. "
            f"The camera is fixed and set elsewhere, so no beat mentions it; these words are rejected in every beat: {CAMERA_SHOWN}.",
            "soundscape: the sounds of the skill gathering, travelling and landing, in English; music: N/A unless a single instrument fits.",
            "Give one or two source_anchors: source_excerpt is an exact quote from the title, keyword or content; "
            "visual_mapping is a phrase that appears word for word in the stage, skill, target or one of the beats.",
        ]
    )
    payload = client.generate_json(
        manager,
        SYSTEM_PROMPT,
        user_prompt,
        schema_name="game_sprite_skill_story",
        schema={
            "type": "object",
            "properties": {
                "premise": {"type": "string"},
                "source_anchors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"source_excerpt": {"type": "string"}, "visual_mapping": {"type": "string"}},
                        "required": ["source_excerpt", "visual_mapping"],
                    },
                },
                **{key: {"type": "string"} for key in (*STORY_FIELDS, "music")},
            },
            "required": ["premise", "source_anchors", *STORY_FIELDS],
        },
        validate_response=lambda value: validate_game_sprite_story(
            value, news_context=news_context, lacks=lacks
        ),
    )
    return client.mark_payload(payload)


def publish_brief(skill: dict[str, Any]) -> str:
    """What the caption writer is told about the finished clip."""
    return "\n".join(
        [
            f"News that inspired it: {(skill.get('news_context') or {}).get('title', '')}",
            f"Premise: {skill['premise']}",
            f"New skill: {skill['skill_name']}, {skill['skill']}",
            f"Target: {skill['target']}, which {skill['target_reaction']}",
            f"What happens: {skill['windup_beat']} {skill['release_beat']} {skill['impact_beat']}",
            "Write publish copy about this new game skill made from the news, "
            "claiming only what the story and the video show.",
        ]
    )
