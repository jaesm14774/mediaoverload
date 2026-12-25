"""What a character's description says it lacks, and the sentence that keeps a generation model from drawing it."""

from __future__ import annotations

import re

_LACKS = re.compile(r"\bno ([a-z][a-z -]*?)(?=[,;.]|$)", re.IGNORECASE)


def missing_features(character_profile: str) -> tuple[str, ...]:
    """Body parts the profile says the character does not have, such as 'no mouth' or 'no feet'."""
    return tuple(dict.fromkeys(found.split()[-1].casefold() for found in _LACKS.findall(character_profile)))


# What a video model draws a part for: a live render gave a mouthless character a wide mouth
# for "cheers out loud, laughs, sings", even with the profile in the prompt, and the 12-16 loops gave
# Kracko and Bandana Waddle Dee teeth for "look delighted" (12-17 intruder payoff: "a broad, delighted
# rolling loop"). Whole words only, so a "delightful" cafe or sunlight "beaming" in stays allowed.
FEATURE_ACTIONS = {
    "mouth": (
        r"laugh\w*", r"sing", r"sings", r"singing", r"sang", r"shout\w*", r"cheer", r"cheers", r"cheered", r"cheering",
        r"yell", r"yells", r"yelled", r"yelling", r"scream\w*", r"gasp\w*", r"smil\w*", r"grin", r"grins", r"grinned", r"grinning", r"giggl\w*",
        r"delighted\w*",
        r"inhal\w*", r"exhal\w*", r"swallow\w*", r"gulp\w*", r"slurp\w*",
        r"chuckl\w*", r"eat\w*", r"chew\w*", r"bite\w*", r"kiss\w*", r"talk\w*", r"speak\w*", r"whistl\w*",
        r"voice\w*", r"exclaim\w*", r"hum", r"hums", r"humming", r"lips?", r"teeth", r"tongue",
    ),
    "feet": (
        r"foot", r"footsteps?", r"kick\w*", r"stomp\w*", r"tiptoe\w*", r"walk", r"walks", r"walked", r"walking", r"run", r"runs", r"running",
        r"ran", r"sprint\w*", r"hop", r"hops", r"hopping", r"hopped", r"skip\w*", r"jog\w*", r"danc\w*",
    ),
}


def banned_words(lacks: tuple[str, ...]) -> str:
    """Every word that makes a video model draw one of the missing parts, for a writer to avoid.

    The intruder and fusion checks (`reject_missing_features`) reject exactly these whole words, so inflected
    forms are listed one by one; `x*` stands for any word that continues x.
    """
    shown: list[str] = []
    for feature in lacks:
        for pattern in (feature, *FEATURE_ACTIONS.get(feature, ())):
            word = pattern.replace(r"\w*", "*")
            shown.extend((word.replace("?", ""), re.sub(r"\w\?", "", word)) if "?" in word else (word,))
    return ", ".join(dict.fromkeys(shown))


def body_rules(lacking_by_name: dict[str, tuple[str, ...]]) -> str:
    """The writer-facing rule for a cast where each character lacks its own parts."""
    return " ".join(
        f"{name} has no {' and no '.join(lacks)}: never write an action, expression, or sound for {name} that needs "
        f"one, not even to deny it. A video model draws the missing part for any of these words, so never use them for "
        f"{name} (* stands for any ending): {banned_words(lacks)}."
        for name, lacks in lacking_by_name.items()
    )


# The character reference alone does not stop a video model: the 12-16 loops gave Kracko and Bandana Waddle Dee
# teeth with "no mouth" inside the reference, and a 12-18 lab loop drew a short line under Kracko's eye even
# though its prompt said "absolutely NO mouth". So every prompt that names the character says it once more,
# on its own, including the line the model draws in place of a mouth.
def anatomy_canon(name: str, character_profile: str) -> str:
    """The sentence a prompt carries for a character whose description says it lacks a part; empty when it lacks none."""
    lacks = missing_features(character_profile)
    if not name.strip() or not lacks:
        return ""
    return (
        f"{name.strip()} has no {' and no '.join(lacks)} at any moment, not even a drawn line for one; "
        "its feeling shows through its whole body."
    )
