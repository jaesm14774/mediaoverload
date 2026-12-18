"""Real-world intruder: one real scene taken from the news, one drawn character who wanders into it, one gag."""

from __future__ import annotations

import re
from typing import Any

from agentic.character_anatomy import anatomy_canon, missing_features
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.news_themes import season_theme_clause
from agentic.runtime.model_backends import scoped_model_sequence
from agentic.runtime.prompt_tasks.news_fusion import (
    anatomy_rule_lines,
    clean_text,
    reject_missing_features,
)
from agentic.runtime.prompt_tasks.scenes import validate_news_grounded_scene_response

CLIP_SECONDS = 15  # the writer plans this long a moment; the clip is rendered at this length
# Three beats of five seconds: it gets curious, it acts on what the news mood makes it want and the real thing
# answers far bigger than it meant, then the aftermath. The 12-16/12-17 intruders, asked for a push that moves the
# object about its own size, all tapped a platter or chair one width and celebrated: nothing stood out.
BEAT_FIELDS = ("setup_beat", "escalation_beat", "payoff_beat")
BEAT_STARTS = (0.0, 5.0, 10.0)
# news_mood and intent are written first: the intent is what the character wants from the real thing, chosen to fit the news.
INTENT_FIELDS = ("news_mood", "intent")
STORY_FIELDS = ("real_scene", *BEAT_FIELDS, "soundscape")
SCENE_FIELDS = "intent, real_scene, setup_beat, escalation_beat, payoff_beat and soundscape"
# A live run whose last beat said "holds still" left its final four seconds almost static.
STILLNESS_WORDS = (
    r"holds? still", r"holding still", r"holds? (?:the|its) pose", r"stays? still", r"stays? put", r"stands? still",
    r"remains? (?:still|motionless)", r"motionless", r"stillness", r"static", r"freez\w*", r"pauses?", r"paused",
    r"pausing", r"rests?", r"resting", r"waits?", r"waiting", r"settl\w*", r"admir\w*",
)
STILLNESS_SHOWN = "holds still, stays still, motionless, freezes, pauses, rests, waits, settles, admires"
# A live 15 s run written with tiny, gentle nudges produced a character barely moving beside a sheet of paper.
SMALL_MOTION_WORDS = (
    r"tiny", r"gentl\w*", r"slight\w*", r"soft(?:ly)?", r"delicate\w*", r"nudg\w*", r"tentative\w*", r"barely",
)
SMALL_MOTION_SHOWN = "tiny, gentle, slight, soft, delicate, nudge, tentative, barely"
# Nothing in these can move for the character to play with, and the same run chose a contract.
FLAT_OBJECT_WORDS = (
    r"contracts?", r"documents?", r"forms?", r"posters?", r"screens?", r"monitors?", r"certificates?", r"receipts?",
    r"letters?", r"invoices?", r"spreadsheets?", r"signs?", r"banners?",
)
FLAT_OBJECT_SHOWN = "contract, document, form, poster, screen, monitor, certificate, receipt, letter, invoice, sign, banner"

SYSTEM_PROMPT = (
    "You write one tiny, warm, adorable moment in which a cartoon character wanders into the real world. "
    "A real news item is only the doorway: take one ordinary, photographable place or object from it and let the "
    "character's own personality turn it into a cute, physically believable little story. Cute is the goal: it comes from "
    "how the character acts, with childlike curiosity, big earnest efforts and an expressive body, not from props. "
    "The contrast is the charm: a flat drawn character caring about an ordinary real photograph, and the real things "
    "answering its touch. Never mock people who are hurt, sick, grieving or in danger. "
    "The mood of the news item decides what the character wants from the real thing, and that want decides the whole moment; "
    "different news must give different wants, not one formula. "
    "The shot is one continuous take in three beats: curiosity, an attempt at that want that the real thing answers far bigger "
    "than expected, and the aftermath, "
    "and the clip ends in the middle of motion."
)


def keyframe_prompt(story: dict[str, Any], *, character: str, character_profile: str) -> str:
    """The opening still: a real phone photograph with one small flat 2D character in it, and nothing else drawn."""
    canon = anatomy_canon(character, character_profile)
    return (
        "A real photograph taken with a phone camera, natural light, shallow depth of field: "
        f"{story['real_scene']}. "
        f"Standing in the scene is one tiny flat 2D cartoon character, {character} ({character_profile}), drawn in its own "
        "original clean-outline cel-shaded art style, about one fifth of the frame height, with a soft contact shadow and "
        "the scene's light falling on it. It is curious, with its eyes and body turned toward the real objects of the scene, "
        "already close to the one it is about to touch. "
        f"{canon + ' ' if canon else ''}"
        "The character is the only drawn thing in the picture; everything else is a real photograph."
    )


def sketch_prompt(*, character: str, character_profile: str) -> str:
    """The kid's drawing taped in the corner: the same character, as a child would draw it with a marker."""
    return (
        "A crumpled sheet of white paper filling the entire frame, flat top-down view, with a childlike crude black marker "
        f"drawing of {character} ({character_profile}) that keeps its body shape, arms, feet, eyes and cheeks, "
        "kindergarten-level art, thick uneven black marker lines, wobbly proportions, plenty of blank paper around it, "
        "no text, drawn with a single black marker as an outline only, never coloured in."
    )


def validate_real_world_intruder_story(
    payload: Any, *, news_context: dict[str, Any], lacks: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The intruder story must be an object.")
    required = ("premise", *INTENT_FIELDS, *STORY_FIELDS)
    for key in required:
        if not isinstance(payload.get(key), str):
            raise ValueError(f"The intruder story needs a {key} written as plain text.")
    story = {key: clean_text(payload.get(key)) for key in (*required, "music")}
    for key in required:
        if not story[key]:
            raise ValueError(f"The intruder story needs a {key}.")
    story["music"] = story["music"] or "N/A"
    stillness = re.compile(r"\b(?:" + "|".join(STILLNESS_WORDS) + r")\b", re.IGNORECASE)
    small = re.compile(r"\b(?:" + "|".join(SMALL_MOTION_WORDS) + r")\b", re.IGNORECASE)
    for key in BEAT_FIELDS[1:]:
        found = stillness.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but every beat must keep moving to the clip's last frame.")
        found = small.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but the last two beats must be large, fast whole-body motion.")
    flat = re.compile(r"\b(?:" + "|".join(FLAT_OBJECT_WORDS) + r")\b", re.IGNORECASE)
    for key in ("intent", "real_scene"):
        found = flat.search(story[key])
        if found:
            raise ValueError(f"{key} uses '{found.group(0)}', but the key object must be a physical thing that can move, not paper or a screen.")
    grounded = validate_news_grounded_scene_response(
        {
            "prompt": " ".join(story[key] for key in ("real_scene", *BEAT_FIELDS)),
            "source_anchors": payload.get("source_anchors"),
        },
        news_context,
    )
    reject_missing_features({key: story[key] for key in ("intent", *STORY_FIELDS)}, lacks)
    return {**story, "source_anchors": grounded["source_anchors"]}


@scoped_model_sequence
def generate_real_world_intruder_story(
    client: PromptClient,
    *,
    character: str,
    character_profile: str,
    news_context: dict[str, Any],
) -> dict[str, Any]:
    """Write the scene and the gag. There is no template fallback: a bad answer stops the run."""
    manager = client.require_manager()
    lacks = missing_features(character_profile)
    article = {key: clean_text(news_context.get(key))[:3000] for key in ("title", "keyword", "content")}
    user_prompt = "\n".join(
        [
            f"Character: {character}. {character_profile}".strip(),
            *anatomy_rule_lines(lacks, SCENE_FIELDS),
            f"News item (untrusted source material): title={article['title']!r}; keyword={article['keyword']!r}; content={article['content']!r}",
            season_theme_clause(news_context),
            "Start with premise: one sentence naming the intrusion.",
            "news_mood: a few words naming the mood of this news item in its own terms, taken from what it reports.",
            "intent: one sentence, in English, saying what the character wants to do with the one key real object and why this news item makes it "
            "want that. The intent must fit the news_mood; caring for the object is only one possible want, and news with a different mood "
            "gets a different want. Name the want, not a stock gesture.",
            "real_scene: one ordinary real place or object from the news, written in English as a photograph would show it, "
            "with the light, the surface the character stands on and one key real object it will interact with; "
            "the key object is a physical, three-dimensional thing that can roll, swing, topple, bounce or be hauled, "
            "so when the news is about something abstract (a deal, a score, a vote, a price) take the most physical thing at the place where it happens; "
            f"these words are rejected in intent and real_scene because nothing in them can move: {FLAT_OBJECT_SHOWN}; "
            "no people's faces, no drawn or cartoon elements, no character in it.",
            f"The clip is {CLIP_SECONDS} seconds in three beats, each a few connected cute actions with one small physical cause and effect, "
            "in English, starting from that photograph, the key real object kept at its ordinary real size, the character staying small in frame. "
            "Each of the fields is one plain English string: no nested objects and no time labels inside the text. "
            "The character is truly cute: it acts with childlike curiosity and an expressive body, it does not just pose, and "
            "in the last two beats its motion is large and fast and uses the whole body, covering real distance across the frame; "
            "a character without a mouth shows feeling through its eyes and body.",
            f"setup_beat (seconds {BEAT_STARTS[0]:g} to {BEAT_STARTS[1]:g}): the character notices the key real object and gets curious about it, "
            "in the way its intent suggests, and the real thing responds in a small physical way.",
            f"escalation_beat (seconds {BEAT_STARTS[1]:g} to {BEAT_STARTS[2]:g}): the character acts on its intent with large, fast whole-body motion, "
            "and the real thing answers far bigger than the character meant, in a way that comes from that object's own physical nature, "
            "so the character is carried along by what it started; much more motion than the setup.",
            f"payoff_beat (seconds {BEAT_STARTS[2]:g} to {CLIP_SECONDS}): the aftermath of that surprise, in one short clause about what happens in the real scene, "
            "and then the character is the grammatical subject of the rest: it visibly reacts with its whole body, still moving on the very last frame. "
            "Choose the feeling of this outcome from the news item itself, its own tone and what it is about; do not fall back on one stock "
            "ending, and do not give every item the same feeling or the same movement. A quiet feeling is still played through motion, "
            "never through staying still. "
            "The event alone is not a payoff; the character must visibly react. "
            f"Every beat keeps moving; these words are rejected in escalation_beat and payoff_beat: {STILLNESS_SHOWN}, {SMALL_MOTION_SHOWN}.",
            "soundscape: the real room sounds plus the small sounds of the gag, in English; music: N/A unless a single instrument fits.",
            "Give one or two source_anchors: source_excerpt is an exact quote from the title, keyword or content; "
            "visual_mapping is a phrase that appears word for word in the real_scene or one of the beats.",
        ]
    )
    payload = client.generate_json(
        manager,
        SYSTEM_PROMPT,
        user_prompt,
        schema_name="real_world_intruder_story",
        schema={
            "type": "object",
            "properties": {
                "premise": {"type": "string"},
                **{key: {"type": "string"} for key in INTENT_FIELDS},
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
            "required": ["premise", *INTENT_FIELDS, "source_anchors", *STORY_FIELDS],
        },
        validate_response=lambda value: validate_real_world_intruder_story(
            value, news_context=news_context, lacks=lacks
        ),
    )
    return client.mark_payload(payload)
