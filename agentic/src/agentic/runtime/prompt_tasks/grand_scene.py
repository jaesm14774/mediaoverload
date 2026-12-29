"""Grand scene: the characters of the run living one small moment inside a large real place, told as one whole."""

from __future__ import annotations

from datetime import date
from typing import Any

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.prompt_tasks.masterwork import write_takes
from agentic.runtime.prompt_tasks.story_parts import cast_of

MIN_SCENE_WORDS = 120

SYSTEM_PROMPT = (
    "You are a picture maker who takes people to places they wish they could walk into: a real place, one small moment "
    "lived in it by a beloved character, and around it a deep world that rewards a long look. You see the whole place at "
    "once, as a visitor standing in it would, and tell it in one breath from its great sight outwards, so that every "
    "thing stands beside, behind, under or in front of the thing before it."
)


def build_grand_scene(client: PromptClient, goal: GoalRequest, take_count: int, today: date) -> dict[str, Any]:
    names = cast_of(goal)
    character = " and ".join(names)
    moment = (
        f"{character} live the moment together: they do one thing, each with its own part in it,"
        if len(names) > 1
        else f"{character} lives the moment: it does one thing"
    )
    width, height, ratio = (goal.constraints.get(f"canvas_{key}") for key in ("width", "height", "aspect_ratio"))
    return write_takes(
        client,
        goal,
        take_count,
        strategy="grand_scene",
        system_prompt=SYSTEM_PROMPT,
        min_scene_words=MIN_SCENE_WORDS,
        rules=(
            "The place: the news or the brief decides where the pictures are. It is the real place that story happens in, or where "
            "people meet the thing it is about, and it looks the way it truly looks: its own buildings or land, its own ground, "
            "plants, vehicles and people's things, of its own age. When the story names a town or a site, the pictures are "
            "there.",
            "subject: the plain English name, three words at most, of the one sight in that place that people would travel to "
            "see and photograph, something you can point at. A festival or a day of the year stands for its own food, object "
            "or custom, never for the weather or the date. A news item about devices, rules, money, an organisation or numbers "
            "gives only its town and its season: the subject is then what people go to see there now.",
            f"Today is {today.day} {today:%B}. The season outdoors is the one that place has now, unless the brief names another.",
            "The subject is the wonder of the place, in its true shape, colours and size. A thing that is large in life stands "
            "whole, as tall or as wide as the place allows. A thing that is small in life fills the place by number, where it is "
            "really made, sold, kept, grown or enjoyed. With it go at least three kinds of smaller things that belong to it in "
            "life, each with its material.",
            "The light and the colours are those of the take's art direction, and the hour and the weather are ones that suit both "
            "it and the place. One clear light shows the subject first and leads the eye from it to the viewer.",
            f"{moment} that anyone would love to do in that place, with the subject or because of it. Looks are added elsewhere, "
            "so write only what is worn for the day in one accent colour, what is held and what is done. Near the viewer and off "
            "the centre line, about a quarter of the height of the picture, whole, face turned three-quarters to the viewer.",
            "The view is wide, from a few steps back, and the place goes on and on, with layer behind layer from the ground at the "
            "viewer's feet to the farthest thing in sight. Both sides hold what that place really has there, each with its own "
            "small things. Say where a thing is by what it stands beside, behind, on or in.",
            "concept: one English sentence naming what the set is about.",
            f"takes: exactly {take_count} different spots around that subject. They differ in the hour and the weather, in "
            "where the viewer stands, and in what the character does.",
            "direction: the id of the take's art direction; every direction on offer is used.",
            "idea: one English sentence with the small moment and why it touches people.",
            f"scene: 140 to 190 English words of flowing description, naming {character} once, as the one who acts. In this "
            "order: the subject in its place, what goes with it, and the light, with the main colours by name; the "
            "character; what fills both sides; the far layers; last, what lies nearest the "
            "viewer. Every noun carries its material, colour or wear.",
            f"Canvas: {width}x{height}, an upright {ratio} picture; the place fills its whole height.",
            "Every sentence says what is visible. Exclusions are rejected: no sentence may start with No, Without, Never, "
            "Avoid or Do not. Signs and screens carry plain shapes. Quality slogans (masterpiece, best quality, 8k, ultra "
            "detailed) are rejected. The medium is added elsewhere, so the scene does not name it.",
        ),
    )
