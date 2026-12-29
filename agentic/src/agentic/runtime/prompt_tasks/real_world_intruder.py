"""Real-world intruder: one real scene taken from the news, one drawn character who wanders into it."""

from __future__ import annotations

import math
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
# The writer places the turns itself. Three fixed five-second slots, and then a rule that every story ends by changing
# the whole picture, each made every clip play the same way (12-26, 12-27). The limits are only what a clip can show.
BEAT_COUNT = (2, 4)
BEAT_MIN_SECONDS = 2
PLOT_COUNT = 3  # plots weighed before one is filmed
# Written in this order: the ability is what this character is known for doing in its own series, the event is what
# happens in the news told as drama, the plots are three different ways to play that event again with this character, and
# the plot is the one that gets filmed. Without the event, eight drafts out of eight were one small mishap tidied up.
PLAN_FIELDS = ("ability", "event", "plot")
STORY_FIELDS = ("real_scene", "opening", "soundscape")
SCENE_FIELDS = "ability, plot, real_scene, opening, the beats and soundscape"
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
    f"You write one short episode, {CLIP_SECONDS} seconds long, in which a cartoon character wanders into the real world, "
    "seen as one unbroken take from a fixed spot. A real news item is the material: what happens in it, where it happens "
    "and the things there. The fun is a drawn character's cartoon superpower let loose in an ordinary real place: the "
    "power looks as big, bright and wild as it does in the character's own series, and the real place answers it. Cute "
    "comes from how the character acts and reacts, childlike and earnest, with an expressive body. What kind of episode "
    "this is, and the order it plays in, is your decision for this character and this news; different news must give "
    "different episodes, not one formula. Never mock people who are hurt, sick, grieving or in danger."
)


# 12-21 Krea2 lab, Kirby in a hall with a bubble machine: "flat 2D ... cel-shaded art style" gave a glossy 3D figurine and the
# video then stayed 3D; "hand-drawn 2D, bold outline, flat fills, a frame from a 2D animated series" gave a flat drawing, but
# alone it also turned the bubble machine into a cartoon, so the real objects are stated as real in the same prompt.
def keyframe_prompt(story: dict[str, Any], *, character: str, character_profile: str) -> str:
    """The opening still: a real phone photograph with one flat 2D character laid into it, and nothing else drawn."""
    canon = anatomy_canon(character, character_profile)
    return (
        "A real photograph taken with a phone camera: "
        f"{story['real_scene']}. "
        "The objects and the whole place are real photographed things with real materials, reflections and camera grain. "
        f"In the scene is one tiny hand-drawn 2D cartoon character, {character} ({character_profile}), "
        "a flat drawing made of a bold black outline and flat solid colour fills with one flat shadow shape, like a single frame "
        "from a 2D animated series, laid onto the photograph, about one fifth of the frame height, with a faint flat contact shadow. "
        f"{story['opening'].rstrip('. ')}. "
        f"{canon + ' ' if canon else ''}"
        "Only the character and whatever its power makes are drawn."
    )


def sketch_prompt(*, character: str, character_profile: str) -> str:
    """The kid's drawing taped in the corner: the same character, as a child would draw it with a marker."""
    return (
        "A crumpled sheet of white paper filling the entire frame, flat top-down view, with a childlike crude black marker "
        f"drawing of {character} ({character_profile}) that keeps its body shape, arms, feet, eyes and cheeks, "
        "kindergarten-level art, thick uneven black marker lines, wobbly proportions, plenty of blank paper around it, "
        "no text, drawn with a single black marker as an outline only, never coloured in."
    )


def validated_beats(value: Any, clip_seconds: int = CLIP_SECONDS) -> list[dict[str, Any]]:
    """The writer's own timing, checked only for what the clip can play."""
    fewest, most = BEAT_COUNT
    if not isinstance(value, list) or not fewest <= len(value) <= most:
        raise ValueError(f"The story needs {fewest} to {most} beats.")
    beats = []
    for beat in value:
        start, text = (beat.get("start"), beat.get("text")) if isinstance(beat, dict) else (None, None)
        timed = isinstance(start, (int, float)) and not isinstance(start, bool) and math.isfinite(start)
        if not timed or not isinstance(text, str) or not clean_text(text):
            raise ValueError("Each of the beats is an object with start, a number of seconds, and text, a plain string.")
        beats.append({"start": float(start), "text": clean_text(text)})
    edges = [beat["start"] for beat in beats] + [float(clip_seconds)]
    if edges[0] != 0 or any(later - earlier < BEAT_MIN_SECONDS for earlier, later in zip(edges, edges[1:])):
        raise ValueError(
            f"The beats must start at 0 and each last at least {BEAT_MIN_SECONDS} seconds, the last one ending at "
            f"{clip_seconds}; got starts {edges[:-1]}."
        )
    return beats


def validate_real_world_intruder_story(
    payload: Any, *, news_context: dict[str, Any], lacks: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("The intruder story must be an object.")
    required = ("premise", *PLAN_FIELDS, *STORY_FIELDS)
    for key in required:
        if not isinstance(payload.get(key), str):
            raise ValueError(f"The intruder story needs a {key} written as plain text.")
    story = {key: clean_text(payload.get(key)) for key in (*required, "music")}
    for key in required:
        if not story[key]:
            raise ValueError(f"The intruder story needs a {key}.")
    story["music"] = story["music"] or "N/A"
    drafts = payload.get("plots")
    plots = [clean_text(plot) for plot in drafts if isinstance(plot, str)] if isinstance(drafts, list) else []
    if len({plot for plot in plots if plot}) < PLOT_COUNT:
        raise ValueError(f"The intruder story needs plots, a list of {PLOT_COUNT} different plain strings.")
    beats = validated_beats(payload.get("beats"))
    told = " ".join(beat["text"] for beat in beats)
    camera = re.compile(r"\b(?:" + "|".join(CAMERA_WORDS) + r")\b", re.IGNORECASE)
    for key, text in (("opening", story["opening"]), ("beats", told)):
        found = camera.search(text)
        if found:
            raise ValueError(f"{key} says '{found.group(0)}', but the camera is fixed by the clip and must not be mentioned.")
    found = re.search(r"\b(?:" + "|".join(FLAT_OBJECT_WORDS) + r")\b", story["real_scene"], re.IGNORECASE)
    if found:
        raise ValueError(f"real_scene uses '{found.group(0)}', but the key object must be a physical thing that can move, not paper or a screen.")
    grounded = validate_news_grounded_scene_response(
        {"prompt": f"{story['real_scene']} {told}", "source_anchors": payload.get("source_anchors")},
        news_context,
    )
    reject_missing_features({**{key: story[key] for key in ("ability", "plot", *STORY_FIELDS)}, "beats": told}, lacks)
    return {**story, "plots": plots, "beats": beats, "source_anchors": grounded["source_anchors"]}


@scoped_model_sequence
def generate_real_world_intruder_story(
    client: PromptClient,
    *,
    character: str,
    character_profile: str,
    character_ability: str,
    news_context: dict[str, Any],
) -> dict[str, Any]:
    """Write the episode. There is no template fallback: a bad answer stops the run."""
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
            "ability: pick ONE of the abilities listed above that suits this news and an ordinary real object, and write it as one "
            "plain English sentence about what it does to a thing. Leave out anything about fighting, hurting or damaging; "
            "if the description shows a carried item, that item's real use counts. It is never a generic push, tap or carry that "
            "any character could do.",
            "event: what happens in this news item, told as drama in one or two sentences: what people there wanted or "
            "expected, what actually happened and how big it felt.",
            "plots: three one-sentence plots that each play that event over again in a real place from it, with this character "
            "and its power in the middle of it. A viewer would never mistake one for another: different first pictures, "
            "different things the power does, different feelings on the way and different endings. Their biggest moments fall in "
            "three different places: in one it is already happening in the first second and the rest is what it leaves behind, in "
            "one it breaks in partway, in one it is held back to the last seconds. Something small slipping and being put neatly "
            "back is the first idea anyone has, so none of the three is that.",
            "plot: the one to film, picked from the three or combined from them. Let the way the event really went decide the order "
            "and where the biggest moment falls, and take the one with the most to see that could only happen with this character "
            "and this news. Two or three sentences saying what happens, in order, and what the character goes through as it does.",
            "premise: one sentence naming the intrusion.",
            "real_scene: one ordinary real place from the news, written in English as a photograph would show it before the first "
            "second: its light and weather, the surface the character stands on and the real things the plot uses, framed wide. "
            "The main thing the ability acts on is physical and three-dimensional, at its ordinary real size, so when the news is "
            "about something abstract (a deal, a score, a vote, a price) take the most physical thing where it happens; "
            f"these words are rejected in real_scene because nothing in them can move: {FLAT_OBJECT_SHOWN}; "
            "no people's faces, no drawn or cartoon elements, no character in it.",
            "opening: one or two sentences in English on the character at the first second: where it is among those things, what "
            "it is already doing and what its face or body shows.",
            f"beats: the plot as it is seen, {BEAT_COUNT[0]} to {BEAT_COUNT[1]} parts in order, each with start (the second it "
            f"begins) and text. The first starts at 0, each later one at least {BEAT_MIN_SECONDS} seconds after the one before "
            f"and no later than second {CLIP_SECONDS - BEAT_MIN_SECONDS}. Put the starts where the plot turns. Each text is plain "
            "English saying only what is seen and heard from its start until the next, reading on from the one before, with no "
            f"time labels inside it. The first part carries on from opening instead of describing it again. The parts need not be alike in length. {CLIP_SECONDS} seconds is long: every part gives a "
            "viewer something new to find out.",
            "It is the character's power, not a person or a machine, that makes things happen, and the place may answer right back "
            "at the character. Everything the beats use is already in real_scene or made by that power, and no person takes part. The character stays small in frame and near its own patch of floor; a character without a mouth shows feeling "
            "through its eyes and body. What it does is what this ability does in this news item's situation: it is always "
            "dealing with a real thing, never performing a feeling on its own, and its feeling is the one that what has just "
            "happened would really give it, welcome or not. "
            f"The camera is fixed and set elsewhere, so opening and beats never mention it; these words are rejected: {CAMERA_SHOWN}.",
            "soundscape: the real room sounds plus the small sounds of the gag, in English; music: N/A unless a single instrument fits.",
            "Shapes: plots is a list of three strings; beats is a list of objects, each with start (a number) and text (a string); "
            "every other field is one plain string.",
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
                "ability": {"type": "string"},
                "event": {"type": "string"},
                "plots": {"type": "array", "items": {"type": "string"}},
                **{key: {"type": "string"} for key in ("plot", "premise", "real_scene", "opening")},
                "beats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"start": {"type": "number"}, "text": {"type": "string"}},
                        "required": ["start", "text"],
                    },
                },
                "soundscape": {"type": "string"},
                "music": {"type": "string"},
                "source_anchors": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"source_excerpt": {"type": "string"}, "visual_mapping": {"type": "string"}},
                        "required": ["source_excerpt", "visual_mapping"],
                    },
                },
            },
            "required": ["ability", "event", "plots", "plot", "premise", "real_scene", "opening", "beats", "soundscape", "source_anchors"],
        },
        validate_response=lambda value: validate_real_world_intruder_story(
            value, news_context=news_context, lacks=lacks
        ),
    )
    return client.mark_payload(payload)
