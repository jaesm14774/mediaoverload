"""What several story writers share: the drawn cast, plain-text cleaning, the body-part rule, words a clip cannot show, and timed beats.

A strategy's own module holds only its own play, so changing one strategy never changes another.
"""

from __future__ import annotations

import math
import re
from typing import Any

from agentic.character_anatomy import FEATURE_ACTIONS, banned_words
from agentic.runtime.contracts import GoalRequest

# The writer places the turns itself. Three fixed five-second slots, and then a rule that every story ends by changing
# the whole picture, each made every clip play the same way (12-26, 12-27). The limits are only what a clip can show.
BEAT_COUNT = (2, 4)
BEAT_MIN_SECONDS = 2
# Used by game_sprite and native_h3. The intruder rejects neither list: its writer may hold still or move gently
# wherever the news item calls for it.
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


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def cast_of(goal: GoalRequest) -> tuple[str, ...]:
    """The one or two characters this run drew, by name."""
    subjects = (goal.constraints.get("subject_context") or {}).get("subjects") or []
    names = tuple(name for subject in subjects if (name := clean_text(subject.get("name"))))
    return names or (clean_text(goal.constraints.get("character")) or "the protagonist",)


def anatomy_rule_lines(lacks: tuple[str, ...], fields: str) -> list[str]:
    """The writer-facing rule that keeps a story from naming a part the character lacks; empty when it lacks none."""
    if not lacks:
        return []
    return [
        f"The character's body is fixed by its profile: it has no {', no '.join(lacks)}. "
        f"Never write an action, expression, sound or gag that needs the {' or the '.join(lacks)}, not even to deny it. "
        "A video model draws a mouth for any laughing, singing, shouting, cheering, gasping or voice, and feet for any "
        "walking, running or stomping, so write none of those. "
        f"These words are rejected in every {fields}: {banned_words(lacks)}. "
        "The ban holds for crowds, bystanders and other characters too, and in soundscapes and bridges as much as in beats: "
        "no cheering crowd, no voices, no laughter, no whistling; use wind, music, props and the world for sound. "
        "Show feeling through the features it does have and through props and the world."
    ]


def reject_missing_features(parts: dict[str, str], lacks: tuple[str, ...]) -> None:
    """A video model draws whatever the text asks for, so a story never names a part the character lacks or an act that needs it."""
    for feature in lacks:
        words = "|".join((re.escape(feature), *FEATURE_ACTIONS.get(feature, ())))
        pattern = re.compile(rf"\b(?:{words})\b", re.IGNORECASE)
        for where, text in parts.items():
            found = pattern.search(text)
            if found:
                raise ValueError(
                    f"{where} says '{found.group(0)}', but the profile says the character has no {feature}."
                )


def validated_beats(value: Any, clip_seconds: int) -> list[dict[str, Any]]:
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
