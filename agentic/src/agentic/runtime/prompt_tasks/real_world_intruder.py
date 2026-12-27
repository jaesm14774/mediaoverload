"""Real-world intruder: one real scene taken from the news, one drawn character who wanders into it, two or three turns."""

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
# Three beats of five seconds. Where the clip moves and where it holds is the writer's choice for each news item: the
# names carry no arc, because a fixed quiet, climax, quiet order made every clip the same (12-26).
BEAT_FIELDS = ("first_beat", "second_beat", "third_beat")
BEAT_STARTS = (0.0, 5.0, 10.0)
# ability, news_mood, intent and rhythm are written first: the ability is what this character is known for doing in its
# own series, the intent is that ability turned on one real thing to fit the news, and the rhythm is how the pace of
# this particular moment changes.
INTENT_FIELDS = ("ability", "news_mood", "intent", "rhythm")
STORY_FIELDS = ("real_scene", *BEAT_FIELDS, "soundscape")
SCENE_FIELDS = "ability, intent, real_scene, first_beat, second_beat, third_beat and soundscape"
# The stillness and small-motion lists are for game_sprite and native_h3. This strategy rejects neither: it lets the
# writer hold still or move gently wherever the news item calls for it.
STILLNESS_WORDS = (
    r"holds? still", r"holding still", r"holds? (?:the|its) pose", r"stays? still", r"stays? put", r"stands? still",
    r"remains? (?:still|motionless)", r"motionless", r"stillness", r"static", r"freez\w*", r"pauses?", r"paused",
    r"pausing", r"rests?", r"resting", r"waits?", r"waiting", r"settl\w*", r"admir\w*",
)
STILLNESS_SHOWN = "holds still, stays still, motionless, freezes, pauses, rests, waits, settles, admires"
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

# The video model follows the character with the camera when a beat moves it, and swells it to fill the frame: the
# 12-21 Kirby run opened "in one unbroken, gently tracking shot" and pushed in from the fifth second. The camera is
# fixed by the clip prompt, so a beat never mentions it.
CAMERA_WORDS = (
    r"cameras?", r"track\w*", r"pans?", r"panning", r"panned", r"zoom\w*", r"dolly\w*", r"close[- ]?ups?",
    r"push(?:es|ed)?[- ]in", r"pull(?:s|ed)?[- ]back", r"lens", r"framing",
)
CAMERA_SHOWN = "camera, tracking, pan, zoom, dolly, close-up, push in, pull back, lens, framing"

SYSTEM_PROMPT = (
    "You write one short, adorable episode in which a cartoon character wanders into the real world. "
    "A real news item is only the doorway: take one ordinary, photographable place or object from it and let the "
    "character's own special ability meet it. The fun is the contrast: a flat drawn character using the very thing it is "
    "famous for on an ordinary real thing, and the real thing changing the way that ability would really make it change. "
    "Cute comes from how the character acts, childlike and earnest, with an expressive body. "
    "Never mock people who are hurt, sick, grieving or in danger. "
    "The mood of the news item decides what the character wants to do with its ability on the real thing, and that want "
    "decides the whole episode; different news must give different wants, not one formula. "
    "It is not a single gag: two or three things happen one after another, each growing out of the one before. "
    "How it moves comes from the news item too, and differs from one item "
    "to the next. It is one unbroken take with no cut."
)


# 12-21 Krea2 lab, Kirby in a hall with a bubble machine: "flat 2D ... cel-shaded art style" gave a glossy 3D figurine and the
# video then stayed 3D; "hand-drawn 2D, bold outline, flat fills, a frame from a 2D animated series" gave a flat drawing, but
# alone it also turned the bubble machine into a cartoon, so the real objects are stated as real in the same prompt.
def keyframe_prompt(story: dict[str, Any], *, character: str, character_profile: str) -> str:
    """The opening still: a real phone photograph with one flat 2D character laid into it, and nothing else drawn."""
    canon = anatomy_canon(character, character_profile)
    return (
        "A real photograph taken with a phone camera, natural light, shallow depth of field: "
        f"{story['real_scene']}. "
        "The objects and the whole room are real photographed things with real materials, reflections and camera grain. "
        f"Standing in the scene is one tiny hand-drawn 2D cartoon character, {character} ({character_profile}), "
        "a flat drawing made of a bold black outline and flat solid colour fills with one flat shadow shape, like a single frame "
        "from a 2D animated series, laid onto the photograph, about one fifth of the frame height, with a faint flat contact shadow. "
        "It is curious, with its eyes and body turned toward the real objects of the scene, "
        "already close to the one it is about to touch. "
        f"{canon + ' ' if canon else ''}"
        "The character is the only drawn thing in the picture."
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
    camera = re.compile(r"\b(?:" + "|".join(CAMERA_WORDS) + r")\b", re.IGNORECASE)
    for key in BEAT_FIELDS:
        found = camera.search(story[key])
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but the camera is fixed by the clip and a beat must not mention it.")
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
    reject_missing_features({key: story[key] for key in ("ability", "intent", *STORY_FIELDS)}, lacks)
    return {**story, "source_anchors": grounded["source_anchors"]}


@scoped_model_sequence
def generate_real_world_intruder_story(
    client: PromptClient,
    *,
    character: str,
    character_profile: str,
    character_ability: str,
    news_context: dict[str, Any],
) -> dict[str, Any]:
    """Write the scene and the gag. There is no template fallback: a bad answer stops the run."""
    if not clean_text(character_ability):
        raise ValueError(f"{character} has no ability listed in the role table, so there is no ability to build the moment on.")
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
            "Start with premise: one sentence naming the intrusion.",
            "news_mood: a few words naming the mood of this news item in its own terms, taken from what it reports.",
            "ability: pick ONE of the abilities listed above that suits this news and an ordinary real object, and write it as one "
            "plain English sentence about what it does to a thing. Leave out anything about fighting, hurting or damaging; "
            "if the description shows a carried item, that item's real use counts. It is never a generic push, tap or carry that "
            "any character could do.",
            "intent: one sentence, in English, saying what the character wants to do to the one key real object with that ability and why "
            "this news item makes it want that. The intent must be the ability in use and must fit the news_mood; news with a different "
            "mood gets a different want. Name the want, not a stock gesture.",
            "rhythm: one sentence saying how the pace of these fifteen seconds changes for this news item, and why that "
            "follows from how the thing in the news actually happens.",
            "real_scene: one ordinary real place or object from the news, written in English as a photograph would show it, "
            "with the light, the surface the character stands on, the one key real object the character starts with, and the "
            "other real things around it that a later turn can reach; "
            "the key object is a physical, three-dimensional thing that the ability can act on and visibly change or move, "
            "so when the news is about something abstract (a deal, a score, a vote, a price) take the most physical thing at the place where it happens; "
            f"these words are rejected in intent and real_scene because nothing in them can move: {FLAT_OBJECT_SHOWN}; "
            "no people's faces, no drawn or cartoon elements, no character in it.",
            f"The clip is {CLIP_SECONDS} seconds in three beats that follow your rhythm, in English, starting from that "
            "photograph, the key real object kept at its ordinary real size, the character staying small in frame. "
            "Each of the fields is one plain English string: no nested objects and no time labels inside the text. "
            "The character is truly cute: childlike and earnest, with an expressive body. "
            "It stays on its own small patch of floor, within about two body-widths of where it started, so it is the real "
            "thing that travels; a character without a mouth shows feeling through its eyes and body. "
            "What the character does is what this ability does to this object in this news item's situation: it is always "
            "dealing with the real thing, never performing a feeling on its own, and its feeling is the one that what has "
            "just happened would really give it, welcome or not. "
            "The clip holds two or three turns, as many as this news item has in it: each one is a new visible change to a "
            "real thing, or a new thing for the character to deal with, caused by what came before, and never the same trick "
            "again. At least one of them is bigger than the character expected. The ability acts on each thing the way it "
            "physically would; it is the ability, not the character running around, that does it. "
            "By the end of each beat the picture has visibly changed from how the beat began, in the character or in the "
            "real thing.",
            f"first_beat (seconds {BEAT_STARTS[0]:g} to {BEAT_STARTS[1]:g}): what the character is doing with the key real "
            "object as the clip opens on that photograph.",
            f"second_beat (seconds {BEAT_STARTS[1]:g} to {BEAT_STARTS[2]:g}): what comes of that.",
            f"third_beat (seconds {BEAT_STARTS[2]:g} to {CLIP_SECONDS}): the latest turn is still under way as this beat opens; "
            "whether the character gets what its intent wanted is only decided here, either way, while it is still dealing "
            "with a real thing. "
            f"The camera is fixed and set elsewhere, so no beat mentions it; these words are rejected in every beat: {CAMERA_SHOWN}.",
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
