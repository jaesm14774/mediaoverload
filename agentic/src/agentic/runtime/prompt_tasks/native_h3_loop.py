"""Replayable loop contract for native_h3_loop_story: one news-made prop mechanism, a fixed face, one repeating cycle."""

from __future__ import annotations

import re
from typing import Any

from agentic.runtime.prompt_tasks.news_fusion import (
    anatomy_rule_lines,
    missing_features,
    reject_missing_features,
)
from agentic.runtime.prompt_tasks.scenes import validate_news_grounded_scene_response

LOOP_BEAT_COUNT = 3

# H3 draws a mouth for any change of expression, even on a mouthless character with the profile in the
# prompt (12-16 loop runs: "eyes widen, then look delighted" gave Kracko and Bandana Waddle Dee teeth).
# The loop keeps the opening frame's face, so the story never names a facial change for anyone.
LOOP_FACE_WORDS = (
    r"expression\w*", r"smil\w*", r"grin\w*", r"laugh\w*", r"giggl\w*", r"chuckl\w*", r"gasp\w*", r"mouth\w*",
    r"teeth", r"tongue", r"lips?", r"delight\w*", r"surpris\w*", r"startl\w*", r"shock\w*", r"frown\w*",
    r"pout\w*", r"wink\w*", r"widen\w*", r"cheer\w*", r"yell\w*", r"shout\w*", r"scream\w*",
)
_FACE_PATTERN = re.compile(r"\b(?:" + "|".join(LOOP_FACE_WORDS) + r")\b", re.IGNORECASE)
LOOP_FACE_WORDS_SHOWN = ", ".join(word.replace(r"\w*", "*").replace("s?", "(s)") for word in LOOP_FACE_WORDS)

LOOP_STORY_FIELDS = "native_shots action, motive, physical_cause, state_change, story_spine and title"

# 12-16 trials: "the tread carries KingDedede back", "the leaf nudges Kracko left": the return had no reason and
# read as nonsense. The character must walk back on its own, so a prop moving the character back is rejected.
_PASSIVE_RETURN = re.compile(
    r"\b(?:carr(?:y|ies|ied|ying)|nudg\w*|sweep\w*|swept|tow(?:s|ed|ing)?)"
    r"\b[^.;]{0,50}\b(?:back|left|right)\b",
    re.IGNORECASE,
)

LOOP_MOTION_DIRECTION = (
    "The camera stays locked for the whole clip, with no push-in, pan, orbit, or cut. The illustrated look stays exactly "
    "the same; nothing morphs and no new object appears. The pace follows the story, and the last instant flows straight "
    "into the first so the replay has no visible seam. The character keeps the same size, faces the camera, stays fully "
    "in frame, and is still moving in the last frame."
)


def loop_contract_lines(*, has_news_source: bool, lacks: tuple[str, ...]) -> list[str]:
    """What the loop writer is asked for; the validator below checks the checkable parts."""
    prop_source = (
        "Then take the prop from the article: the concrete, drawable thing the article is about, the one a reader "
        "would name if asked what the news was (not a noun mentioned in passing), drawn as a plain everyday object with "
        "no brand, logo, or model name. Of the things at the heart of the article, pick the one this character would "
        "most naturally get tangled up with. The thing's real-world use decides how it behaves. A generic spring, ball, "
        "cushion, or platform the article does not name is not allowed. "
        if has_news_source
        else "Then choose one concrete prop whose real-world use decides how it behaves. "
    )
    lines = [
        "Shape the clip as one small replayable loop, like a looping animated sticker. Start from the character: read its "
        "description for its body shape, the way it moves, the item it carries, and its temperament, and let those decide "
        "what it does, so the loop would not work with any other character. Use its body and its carried item, never a "
        "magic effect, beam, or anything that appears out of nowhere. "
        + prop_source
        + "Let the material decide the loop's shape: it may repeat evenly, build up and collapse, or go wrong in a new way "
        "each time; the only requirement is that the last instant leads straight back into the opening one, so the clip "
        "can replay forever. The loop is a small gag that makes sense: the character wants something and goes for it; "
        "then something it did not expect happens, caused by the thing's real behaviour or by the character's own body or "
        "item (a mishap, a snag, the thing answering back), never the same move simply done again; then the character "
        "reacts in its own way, and that reaction is what carries it back into the opening pose and the next try. Every "
        "move has a reason a viewer can see, and the character does its own moving; the prop does not carry it around. "
        "Show the want, the growing effort, the setback, and the stubborn or proud recovery through the body. "
        "The prop can be anything the article is about: something to climb into, sit on, hide behind, stack, fill, "
        "balance, wear, or open; it does not need a moving part. Avoid stock patterns such as chasing something that "
        "keeps switching sides or pushing a swinging door that swings back. "
        "Write only the story, in plain words; do not restate these instructions in it. "
        f"Return exactly {LOOP_BEAT_COUNT} time-ordered native_shots (beats); the third beat ends in the opening "
        "arrangement and pose while still moving. Each beat names a visible change of the prop or the character, and each "
        "native_shots entry has a motive: one short sentence on why the character makes this move. Also return "
        "loop_reason: one English sentence on why this would repeat forever.",
        "The face is fixed: every character keeps exactly the face of the opening frame for the whole clip. Feeling comes "
        "only from the body (posture, squash and stretch, deflating, puffing up, drooping, trembling, a proud strut) and "
        "from the prop. Never describe a facial expression or a change of it. These words are rejected in the "
        f"{LOOP_STORY_FIELDS}: {LOOP_FACE_WORDS_SHOWN}.",
        "The prop stays on one spot of the ground for the whole clip, so the ground and background never move. If the "
        "thing travels in real life, use it standing still. The prop is about the character's size or larger, never a "
        "small detail such as a string, button, or key. The character's whole body moves clearly in every beat and "
        "stays close to the prop. The whole character and the "
        "whole prop are fully inside the frame with empty space around them. Keep the setting to the prop and a plain or "
        "very simple background so the loop reads at thumbnail size; the character is about one third of the frame height "
        "and the prop about the same size or a little larger. Lock every secondary character in place with an unchanged "
        "pose.",
        "In every native_shots entry, camera states the same fixed framing (intentional lock, no move).",
        *anatomy_rule_lines(lacks, LOOP_STORY_FIELDS),
    ]
    if has_news_source:
        lines.append(
            "Return source_anchors: one or two objects. source_excerpt quotes the article word for word in its own "
            "language (from the title, keyword, or content) and names the thing you took; visual_mapping is a short English "
            "phrase that appears word for word in a native_shots action and names the prop made from it. Also return "
            "inspiration: one English sentence on which thing you took and how its real function became the loop."
        )
    return lines


def loop_missing_features(profiles: list[str]) -> tuple[str, ...]:
    """Body parts any selected character lacks, read from its profile ('no mouth', 'no feet')."""
    return tuple(dict.fromkeys(part for profile in profiles for part in missing_features(profile)))


def _story_texts(story: dict[str, Any]) -> dict[str, str]:
    texts = {"title": str(story.get("title") or "")}
    spine = story.get("story_spine")
    if isinstance(spine, dict):
        texts.update({f"story_spine.{key}": str(value or "") for key, value in spine.items()})
    for index, shot in enumerate(story.get("native_shots") or [], start=1):
        if isinstance(shot, dict):
            for key in ("title", "action", "motive", "physical_cause", "state_change"):
                texts[f"native_shots[{index}].{key}"] = str(shot.get(key) or "")
    return texts


def validate_loop_story(
    story: dict[str, Any],
    *,
    anchors: Any,
    news_context: dict[str, Any],
    has_news_source: bool,
    lacks: tuple[str, ...],
) -> list[dict[str, str]]:
    """Reject a loop story that breaks a checkable rule; returns the validated news anchors."""
    shots = story.get("native_shots")
    if not isinstance(shots, list) or len(shots) != LOOP_BEAT_COUNT:
        raise ValueError(f"A loop story needs exactly {LOOP_BEAT_COUNT} native_shots.")
    for index, shot in enumerate(shots, start=1):
        if not isinstance(shot, dict) or not str(shot.get("motive") or "").strip():
            raise ValueError(f"native_shots[{index}] needs a motive: why the character makes this move.")
        moved = _PASSIVE_RETURN.search(str(shot.get("action") or ""))
        if moved:
            raise ValueError(
                f"native_shots[{index}].action says '{moved.group(0)}': the prop moves the character back. "
                "Let the character do its own moving, for a reason the prop gave it."
            )
    if not str(story.get("loop_reason") or "").strip():
        raise ValueError("Return loop_reason: one sentence on why this would repeat forever.")
    texts = _story_texts(story)
    for where, text in texts.items():
        found = _FACE_PATTERN.search(text)
        if found:
            raise ValueError(
                f"{where} says '{found.group(0)}', but every face stays exactly as in the opening frame; "
                "carry the feeling with the body and the prop."
            )
    reject_missing_features(texts, lacks)
    if not has_news_source:
        return []
    actions = " ".join(str(shot.get("action") or "") for shot in shots if isinstance(shot, dict))
    grounded = validate_news_grounded_scene_response(
        {"prompt": actions, "source_anchors": anchors}, news_context
    )
    return grounded["source_anchors"]
