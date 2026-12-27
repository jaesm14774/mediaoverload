"""What each native H3 story strategy asks its writer for, and how its clip moves.

The strategies differ in which pictures the video model is held to, and each way of holding it is a different play:

- opening picture only: a want, and a turn the character's own ability causes (native_h3_story)
- first and last picture: one place before and after a long process, with the time in between pressed into seconds
- last picture only: a reveal, where the viewer believes something else until the final picture explains it
- reference pictures: a short edited film of one event, where each cut shows what the last shot could not

A sentence belongs here only when it defines the play and holds for every article. What went wrong in one clip is that
clip's story, not a rule: each line added for one clip steers all the others with something that has nothing to do with them.

Until 2026-12-22 all four shared the first one's fields and motion rules, so every clip told the same gag and spent
its last seconds hopping in place, the only movement those rules still allowed after the turn.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentic.runtime.contracts import REVEAL_VIDEO_DURATION_SECONDS
from agentic.video_directing import (
    FILM_MOTION_DIRECTION,
    REVEAL_MOTION_DIRECTION,
    STORY_MOTION_DIRECTION,
    TIME_PASSING_MOTION_DIRECTION,
)


@dataclass(frozen=True, slots=True)
class StoryPlay:
    """fields are written before the shots, in order; rules explain them and the shots to the writer."""

    fields: tuple[str, ...]
    rules: tuple[str, ...]
    shot_fields: tuple[str, ...]
    shot_count: tuple[int, int]
    motion_direction: str
    reveals_in_last_shot: bool = False

    @property
    def camera_moves(self) -> bool:
        return "camera" in self.shot_fields

    @property
    def cuts(self) -> bool:
        return "framing" in self.shot_fields


ABILITY_RULE = "{ability}"
_CONNECTING_WORDS = frozenset(
    {"with", "from", "into", "over", "under", "that", "this", "inside", "made"}
)
_NEWS_MATERIAL = (
    "news_material: the article's most distinctive physical thing, an object, creature, place or action a viewer would recognise "
    "from the article; when the article names nothing physical, the most concrete object its situation implies. The whole story "
    "happens to this thing."
)
_STILL = (
    "one or two sentences describing a still a painter could draw without knowing the story: where the character is and its pose, "
    "what news_material looks like, and what the place looks like"
)
# Every play's ending belongs to its own story. No sample endings: writers copy samples.
_OWN_ENDING = "It belongs to this story alone; an ending that would suit another story is wrong."

ABILITY_TURN = StoryPlay(
    fields=("news_material", "ability", "want", "opening_picture", "expectation", "turn", "ending"),
    rules=(
        f"{_NEWS_MATERIAL} Light, aura, symbol or weather does not stand for it.",
        ABILITY_RULE,
        "want: what the character wants from news_material in this place, because of this article. The character goes after it with "
        "its whole body from the first second; it is never a bystander watching the news happen, it makes the story happen.",
        f"opening_picture: {_STILL}, at the instant before the first action: the character poised to go for news_material, both "
        "whole in the picture, and nothing the shots go on to bring about visible yet.",
        "expectation: what a viewer assumes will happen next after seeing the opening second.",
        "turn: what happens instead at about two thirds of the clip, produced by the ability acting on news_material. At that instant the "
        "picture is clearly different from the opening picture (what is in the frame, how big things are, what has changed) and a viewer "
        "reads it with the sound off. It is never an earlier movement repeated bigger, and never the character reacting to something "
        "it did not cause.",
        "ending: what is different in the scene when the clip ends, a visible consequence of the turn that stays, and how that "
        f"consequence leaves the character. It is not a return to the opening. {_OWN_ENDING}",
        "Then write 3 to 4 native_shots in time order: the first starts from opening_picture and sends the character after the "
        "want at once, the next is news_material pushing back or answering, one shot is the turn, and the last shows the ending. No two shots may use the same "
        "body movement, and the same movement in other words counts as the same. The article's own mood decides how the turn feels.",
    ),
    shot_fields=("time", "title", "action", "physical_cause", "state_change"),
    shot_count=(3, 4),
    motion_direction=STORY_MOTION_DIRECTION,
)

BEFORE_AND_AFTER = StoryPlay(
    fields=("news_material", "process", "part", "opening_picture", "ending_picture"),
    rules=(
        "The clip is held to two pictures of one place, its first frame and its last frame, and the pleasure is watching everything "
        "between them happen in a few seconds.",
        _NEWS_MATERIAL,
        "process: the change that news_material or its place goes through because of this article, one that in real life takes far "
        "longer than the clip.",
        f"part: what the character does in that process, and what the process has done to the character by the end. {_OWN_ENDING}",
        f"opening_picture: {_STILL}, before the process.",
        f"ending_picture: {_STILL}, when the process is complete, in the same place seen from the same viewpoint. Someone who sees "
        "only these two pictures can say what happened in between.",
        "Then write 2 to 4 native_shots in time order, the stages of the process inside one unbroken view. The first starts from "
        "opening_picture and the last arrives at ending_picture.",
    ),
    shot_fields=("time", "title", "action", "physical_cause", "state_change"),
    shot_count=(2, 4),
    motion_direction=TIME_PASSING_MOTION_DIRECTION,
)

LAST_PICTURE_REVEAL = StoryPlay(
    fields=(
        "news_material",
        "ending_picture",
        "answer",
        "false_reading",
        "shared_look",
    ),
    rules=(
        f"The clip is {REVEAL_VIDEO_DURATION_SECONDS} seconds long and held to one picture only, its last frame. It is a reveal: for the first half the viewer is "
        "sure of watching something else, and the second half shows what it really was.",
        _NEWS_MATERIAL,
        f"ending_picture: {_STILL}. Invent it first: the character with news_material, in a situation the article suggests and nobody "
        f"expects. {_OWN_ENDING}",
        "answer: one to three plain words naming what the viewer finally understands the thing on screen to be.",
        "false_reading: what the viewer believes the clip shows during the first shot, another kind of thing than answer.",
        "shared_look: what ending_picture and false_reading have in common to the eye, so that one can be taken for the other.",
        "Then write exactly 2 native_shots inside one unbroken shot, each with a camera: where the view is and how it moves. The first "
        "shows only false_reading, already in full swing, and none of its fields names answer, news_material, or any character. The "
        "second is the moment false_reading turns into answer, and it arrives at ending_picture early enough for us to read it.",
    ),
    shot_fields=("time", "title", "camera", "action", "state_change"),
    shot_count=(2, 2),
    motion_direction=REVEAL_MOTION_DIRECTION,
    reveals_in_last_shot=True,
)

EDITED_FILM = StoryPlay(
    fields=("news_material", "material_look", "event", "reaction"),
    rules=(
        "The clip is held to reference pictures of each character and of news_material, not to any frame, so it is a short edited film: "
        "the story is told by what each cut shows.",
        _NEWS_MATERIAL,
        "material_look: what news_material looks like by itself, its shape, colors, and material. It is drawn alone before the story "
        "starts, so no character, place, or event is mentioned here.",
        "event: one event between the selected cast and news_material, in one place: someone wants something, and what they did not see "
        "coming answers it. By the end something has changed for them, for better or for worse as the article's own mood has it.",
        f"reaction: how the event leaves the character the last shot looks at. {_OWN_ENDING}",
        "Then write 3 to 5 native_shots in time order. framing: how close the view is and what it shows. Every cut shows something the "
        "shot before could not, so neighbouring shots never share a framing. The last shot is the reaction.",
    ),
    shot_fields=(
        "time",
        "title",
        "framing",
        "action",
        "physical_cause",
        "state_change",
    ),
    shot_count=(3, 5),
    motion_direction=FILM_MOTION_DIRECTION,
)

_PLAYS = {
    "first_last_frame_to_video": BEFORE_AND_AFTER,
    "last_frame_to_video": LAST_PICTURE_REVEAL,
    "reference_to_video": EDITED_FILM,
}


def story_play(render_mode: str) -> StoryPlay:
    return _PLAYS.get(str(render_mode or "").strip(), ABILITY_TURN)


def names_character(name: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is not None


def sentences_only_about(name: str, others: Sequence[str], text: str) -> str:
    """The sentences that name this character and none of the others.

    Kirby beside a mouthless Waddle Dee may still inhale; before 2026-12-22 the partner's missing mouth took
    Kirby's own ability out of every pair story.
    """
    return " ".join(
        sentence
        for sentence in re.split(r"(?<=[.!?;])\s+", text)
        if names_character(name, sentence) and not any(names_character(other, sentence) for other in others)
    )


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split())


def validate_story_play(
    play: StoryPlay, story: Mapping[str, Any], *, cast: Sequence[str]
) -> tuple[dict[str, str], list[str]]:
    """The play's fields and shot actions as clean text, or a refusal the writer can act on."""
    fields = {key: _clean(story.get(key)) for key in play.fields}
    for key, value in fields.items():
        if not value or not isinstance(story.get(key), str):
            raise ValueError(f"The story needs a {key} written as plain text.")
    least, most = play.shot_count
    shots = story.get("native_shots")
    if not isinstance(shots, list) or not least <= len(shots) <= most:
        raise ValueError(f"The story needs {least} to {most} native_shots.")
    shots = [shot if isinstance(shot, Mapping) else {} for shot in shots]
    for key in (
        "action",
        *(name for name in ("camera", "framing") if name in play.shot_fields),
    ):
        if not all(_clean(shot.get(key)) for shot in shots):
            raise ValueError(
                f"Every native shot needs {'an' if key == 'action' else 'a'} {key}."
            )

    if (
        fields.get("opening_picture", "").casefold()
        == fields.get("ending_picture", "-").casefold()
    ):
        raise ValueError(
            "opening_picture and ending_picture are the same picture; the process must visibly change the place."
        )
    if any(names_character(name, fields.get("material_look", "")) for name in cast):
        raise ValueError(
            "material_look describes news_material alone; take the character out of it."
        )
    if play.cuts:
        framings = [_clean(shot["framing"]).casefold() for shot in shots]
        if any(before == after for before, after in zip(framings, framings[1:])):
            raise ValueError(
                "Two neighbouring shots share a framing; every cut must show something the shot before could not."
            )
    if play.reveals_in_last_shot:
        secrets = [
            *cast,
            *(
                word
                for word in re.findall(r"\w+", fields["answer"])
                if len(word) > 3 and word.lower() not in _CONNECTING_WORDS
            ),
        ]
        for index, shot in enumerate(shots[:-1], start=1):
            told = " ".join(
                _clean(value) for key, value in shot.items() if key != "title"
            )
            given_away = next(
                (secret for secret in secrets if names_character(secret, told)), None
            )
            if given_away:
                raise ValueError(
                    f"Shot {index} says '{given_away}', which gives the answer away; before the last shot describe only false_reading."
                )
    return fields, [_clean(shot["action"]) for shot in shots]
