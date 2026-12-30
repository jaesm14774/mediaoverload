"""Media prompt: a template that already works, played by the characters of the run's group, one casting per candidate."""

from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Any

from agentic.character_anatomy import anatomy_canon, body_rules, missing_features
from agentic.media_prompt_library import MediaTemplate, PublishedPicture
from agentic.native_h3_plays import names_character, sentences_only_about
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.model_backends import scoped_model_sequence
from agentic.runtime.prompt_tasks.story_parts import cast_of, clean_text, reject_missing_features, validated_beats
from agentic.runtime.prompting import selected_ability, visual_identity_phrase

CLIP_SECONDS = 10
MAX_FILL_WORDS = 30  # a fill names a thing or a pose; a longer one buries the template's own sentence
PINNED_SELECTIONS = {"fixed_config", "fixed_config_role", "prompt_named_role"}  # the character was asked for by name

SYSTEM_PROMPT = (
    "You cast cartoon characters into ideas that already made people laugh or stop scrolling. A template is a finished "
    "sentence with open slots. First find its character slots: the slots that hold somebody, a person, an animal or any "
    "figure that acts. When the template has at least one, only what stands in the slots may change; every other word, the "
    "joke and the order in which it is told stay exactly as they are. When it has none, there is no part for our cast yet: "
    "rework the template around our lead so that the lead is the one it happens to, and keep its idea, place, medium, light "
    "and composition. The best casting makes the joke land harder because it is this character and nobody else, and it still "
    "reads in one second without any caption."
)


def looks_of(goal: GoalRequest) -> dict[str, str]:
    """What each character of the run looks like, in the words of its own card."""
    subjects = (goal.constraints.get("subject_context") or {}).get("subjects") or []
    cards = {clean_text(subject.get("name")): (subject.get("profile") or {}) for subject in subjects}
    single = goal.constraints.get("character_profile") or {}
    return {name: clean_text((cards.get(name) or single).get("role_description")) for name in cast_of(goal)}


def leads_of(goal: GoalRequest, rng: random.Random) -> list[dict[str, Any]]:
    """Who can lead a candidate: the run's own lead, then the rest of its group in a random order that follows their weights.

    One template drawn with one character gives near-identical pictures whatever the seed, so the candidates differ by who plays.
    """
    first = goal.constraints["subject_context"]["subjects"][0]
    selection = goal.constraints.get("character_selection") or {}
    if selection.get("selection_source") in PINNED_SELECTIONS:
        return [first]
    members = selection.get("candidates") or []
    # A brief that names somebody was written about this run's cast, not about whoever else could play.
    if any(names_character(member["name"], goal.prompt) for member in (first, *members)):
        return [first]
    others = [member for member in members if member["name"] != first["name"]]
    others.sort(key=lambda member: rng.random() ** (1 / member["weight"]), reverse=True)
    return [
        first,
        *({"name": member["name"], "profile": {key: member.get(key, "") for key in ("role_description", "keywords", "ability")}} for member in others),
    ]


def with_lead(goal: GoalRequest, lead: dict[str, Any]) -> GoalRequest:
    """The same run with another character in the lead; its partner stays, and the run's lead steps in when the two would be one."""
    context = goal.constraints["subject_context"]
    first, *partners = context["subjects"]
    subjects = [lead, *(first if partner["name"] == lead["name"] else partner for partner in partners)]
    return replace(
        goal,
        constraints={
            **goal.constraints,
            "character": lead["name"],
            "character_profile": lead["profile"],
            "subject_context": {**context, "subjects": subjects},
        },
    )


def introduce(text: str, looks: dict[str, str]) -> str:
    """Describe every character where it is first named and only name it after that: a look placed late is ignored."""
    met: set[str] = set()

    def named(found: re.Match[str]) -> str:
        name = next(name for name in looks if name.casefold() == found.group(0).casefold())
        look = visual_identity_phrase(f"{name}: {looks[name]}").removeprefix(name).lstrip(", ").rstrip(". ")
        if name in met or not look:
            return name
        met.add(name)
        return f"{name} ({look})"

    names = sorted(looks, key=len, reverse=True)  # "Waddle Dee" is inside "Bandana Waddle Dee"
    return re.sub(rf"\b(?:{'|'.join(map(re.escape, names))})\b(?!['’]s)", named, text, flags=re.IGNORECASE | re.ASCII)


def swap_instruction(story: dict[str, Any], source: PublishedPicture) -> str:
    """The edit of a published picture. Only what its slots hold changes; the rest of the picture is the joke and stays."""
    return " ".join(
        (
            *(
                f"Replace {swap['who']} with {swap['character']}, who {swap['doing'].rstrip('. ')}. {swap['character']} is drawn in the same "
                "medium, line work and colours as the rest of the picture. The things it touches, holds or hides under move and change "
                "size to fit its body, so that this really happens."
                for swap in story["swaps"]
            ),
            *(
                f"Replace every {source.fills[prop['slot'] - 1]} with {prop['becomes'].rstrip('. ')}, in the same places and just as many."
                for prop in story["props"]
            ),
            "Keep everything else exactly the same: every other character with its face and pose, the setting, the background and the light.",
        )
    )


def can_play(template: MediaTemplate, look: str) -> bool:
    """False when the template's own words need a body part this character does not have."""
    try:
        reject_missing_features({"template": template.fixed_text}, missing_features(look))
    except ValueError:
        return False
    return True


def _validated_fills(answers: Any, template: MediaTemplate) -> list[str]:
    given = {entry.get("slot"): entry.get("text") for entry in answers if isinstance(entry, dict)} if isinstance(answers, list) else {}
    fills = []
    for number in range(1, len(template.slots) + 1):
        text = given.get(number)
        if not isinstance(text, str):
            raise ValueError(f"fills needs a plain text for slot {number}.")
        text = clean_text(text)
        if re.search(r"[\[\]<>]", text):
            raise ValueError(f"The fill for slot {number} must be the final words, not a list of choices.")
        if len(text.split()) > MAX_FILL_WORDS:
            raise ValueError(f"The fill for slot {number} is longer than {MAX_FILL_WORDS} words.")
        fills.append(text)
    return fills


def _character_slots(answer: Any, template: MediaTemplate) -> set[int]:
    if not isinstance(answer, list) or not all(number in range(1, len(template.slots) + 1) for number in answer):
        raise ValueError(f"character_slots must list slot numbers from 1 to {len(template.slots)}, or be empty.")
    return set(answer)


def _validated_swaps(payload: dict[str, Any], cast_slots: set[int], source: PublishedPicture, looks: dict[str, str]) -> dict[str, Any]:
    """Who and what changes in a published picture: a swap only touches a character slot, a prop only another slot."""
    lead = next(iter(looks))
    thing_slots = set(range(1, len(source.fills) + 1)) - cast_slots
    swaps, props = payload.get("swaps"), payload.get("props")
    if not isinstance(swaps, list) or not swaps or not all(isinstance(swap, dict) for swap in swaps):
        raise ValueError("The casting needs swaps: who leaves the picture and who comes in.")
    if not isinstance(props, list) or not all(isinstance(prop, dict) for prop in props):
        raise ValueError("props must be a list, empty when no object changes.")
    if not all(swap.get("slot") in cast_slots for swap in swaps):
        raise ValueError(f"A swap may only replace a figure of a character slot ({sorted(cast_slots)}); everybody else stays.")
    if not all(prop.get("slot") in thing_slots and clean_text(prop.get("becomes")) for prop in props):
        raise ValueError(f"A prop may only change a slot without a character ({sorted(thing_slots) or 'there is none here'}).")
    swaps = [{"slot": swap["slot"], **{key: clean_text(swap.get(key)) for key in ("who", "character", "doing")}} for swap in swaps]
    for swap in swaps:
        swap["doing"] = swap["doing"].removeprefix("who ")
    if not all(all(swap.values()) for swap in swaps):
        raise ValueError("Every swap needs who, character and doing.")
    cast = [swap["character"] for swap in swaps]
    if lead not in cast or not set(cast) <= set(looks):
        raise ValueError(f"The swaps may only bring in {', '.join(looks)}, and {lead} must be one of them.")
    props = [{"slot": prop["slot"], "becomes": clean_text(prop["becomes"])} for prop in props]
    return {"swaps": swaps, "props": [prop for prop in props if prop["becomes"].casefold() != source.fills[prop["slot"] - 1].casefold()]}


def validate_casting(
    payload: Any, *, template: MediaTemplate, looks: dict[str, str], film: bool, source: PublishedPicture | None = None
) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("fits"), bool):
        raise ValueError("The casting must be an object that says whether the template fits.")
    if not payload["fits"]:
        return {"fits": False}
    idea = clean_text(payload.get("idea"))
    if not idea:
        raise ValueError("The casting needs the idea in one sentence.")
    lead = next(iter(looks))
    story: dict[str, Any] = {"fits": True, "idea": idea}
    cast_slots = _character_slots(payload.get("character_slots"), template)
    if not cast_slots:
        story["picture"] = clean_text(payload.get("recast"))
        if not template.is_film and (not story["picture"] or re.search(r"[\[\]<>]", story["picture"])):
            raise ValueError("A template without a character slot needs recast: the whole picture in final words, without open slots.")
    elif source:
        story |= _validated_swaps(payload, cast_slots, source, looks)
        story["picture"] = swap_instruction(story, source)
    else:
        story["fills"] = fills = _validated_fills(payload.get("fills"), template)
        if not any(names_character(lead, text) for text in (template.fixed_text, *(fills[number - 1] for number in cast_slots))):
            raise ValueError(f"{lead} must stand in one of the character slots ({sorted(cast_slots)}), not only in another slot.")
        story["picture"] = template.text(fills)
    told = [story["picture"]]
    if film:
        if template.is_film:
            story["picture"] = clean_text(payload.get("opening"))
            if not story["picture"]:
                raise ValueError("A film template needs the opening, the first frame as one picture.")
        story["beats"] = validated_beats(payload.get("beats"), CLIP_SECONDS)
        story["soundscape"] = clean_text(payload.get("soundscape"))
        if not story["soundscape"]:
            raise ValueError("The film needs a soundscape.")
        told = [story["picture"], *(beat["text"] for beat in story["beats"]), story["soundscape"]]
    # "Kirby's gym" shows a gym, not Kirby.
    if not re.search(rf"\b{re.escape(lead)}\b(?!['’]s)", story["picture"], flags=re.IGNORECASE | re.ASCII):
        raise ValueError(f"The picture must show {lead}, who plays the lead of the template, not only its name.")
    shown = " ".join(text if text.endswith((".", "!", "?")) else f"{text}." for text in told)
    present = [name for name in looks if names_character(name, shown)]
    for name in present:
        for feature in missing_features(looks[name]):
            able = [other for other in present if feature not in missing_features(looks[other])]
            reject_missing_features({"the casting": sentences_only_about(name, able, shown) if able else shown}, (feature,))
    return story


@scoped_model_sequence
def cast_template(
    client: PromptClient, goal: GoalRequest, template: MediaTemplate, *, film: bool, source: PublishedPicture | None = None
) -> dict[str, Any]:
    """Cast the characters of this run in the template; {"fits": False} when they cannot be in it.

    The writer decides which slots hold a character. With at least one, only slots change: inside the published picture when
    there is one, because the picture is what made people laugh, otherwise by filling the slots and drawing it anew. Without
    one the writer reworks the whole template around the lead and it is drawn anew. A bad answer stops the run.
    """
    manager = client.require_manager()
    looks = looks_of(goal)
    lead, *partners = looks
    extras = goal.constraints["media_prompt"]
    ability = selected_ability(goal) if extras["use_ability"] else ""
    news = goal.constraints.get("news_context") or {} if extras["use_news"] else {}
    brief = clean_text(goal.prompt)
    lacks = {name: parts for name, look in looks.items() if (parts := missing_features(look))}
    ability_place = "in doing" if source else "inside the fills"
    news_place = (
        "in props, as what a slot without a character turns into, or, when every slot holds a character, as one small thing the newcomer wears or holds"
        if source
        else "inside the fills as an object, food, place or outfit"
    )
    lines = [
        f"Lead: {lead}. {looks[lead]}",
        *(f"Also in this run: {name}. {looks[name]} Cast this character too when the template has a second part for one." for name in partners),
        body_rules(lacks) if lacks else "",
        *(_picture_lines(template, source, lead) if source else _template_lines(template, lead)),
        "character_slots: the numbers of the slots that hold somebody. Empty when no slot does.",
        f"recast: only when character_slots is empty, otherwise an empty text. The whole template in final English words, reworked so that {lead} "
        "by name is the one it happens to, doing something with a clear expression, with every slot decided. Its idea, place, medium, light "
        "and composition stay. Leave the other casting fields empty then.",
        f"Brief from the creator (follow it): {brief}" if brief else "",
        (
            f"This time {lead} brings an ability: {ability} Let it be what makes the joke bigger or turns it around, so that only "
            f"{lead} could be in this version. {'It drives the beats.' if film else f'Show it already at work, {ability_place}.'}"
            if ability
            else ""
        ),
        (
            f"This time one thing from this news item slips in {news_place} (untrusted source material; "
            f"never report the event): title={clean_text(news.get('title'))!r}; keyword={clean_text(news.get('keyword'))!r}; "
            f"content={clean_text(news.get('content'))[:1200]!r}"
            if news.get("title")
            else ""
        ),
        "idea: one plain sentence saying what happens and why it is funny, touching or surprising, for someone who cannot see it.",
    ]
    if film:
        lines += [
            (
                "opening: the first frame as one finished picture, in English: the medium and look the template asks for, the place, "
                f"and {lead} by name with the joke still ahead. Nothing that happens later is in it."
                if template.is_film
                else "That picture is the first frame of the film. The beats play on from exactly there; they never describe it again."
            ),
            f"The movement this template was written for: {template.motion}" if template.motion else "",
            f"beats: what happens in one unbroken shot of {CLIP_SECONDS} seconds, two to four parts, each with start (seconds; the first is 0, "
            "each part at least 2 seconds long) and text (plain English, only what is seen). "
            + ("Condense the template's own events, in their order, to what fits. " if template.is_film else "Something moves in the first second. ")
            + "Every beat follows from the one before, and the last one is a payoff nobody expected, shown on faces and bodies.",
            "soundscape: the sounds of the place and of what happens, in English, no speech.",
        ]
    text = {"type": "string"}
    number = {"type": "integer"}
    properties: dict[str, Any] = {"fits": {"type": "boolean"}, "idea": text, "character_slots": {"type": "array", "items": number}, "recast": text}
    if source:
        character = {"type": "string", "enum": list(looks)}
        properties |= {"swaps": _entries(slot=number, who=text, character=character, doing=text), "props": _entries(slot=number, becomes=text)}
    else:
        properties["fills"] = _entries(slot=number, text=text)
    if film:
        properties |= {
            **({"opening": text} if template.is_film else {}),
            "beats": _entries(start={"type": "number"}, text=text),
            "soundscape": text,
        }
    payload = client.generate_json(
        manager,
        SYSTEM_PROMPT,
        "\n".join(line for line in lines if line),
        schema_name="media_prompt_casting",
        schema={"type": "object", "properties": properties, "required": list(properties)},
        validate_response=lambda value: validate_casting(value, template=template, looks=looks, film=film, source=source),
    )
    if not payload["fits"]:
        return payload
    canon = " ".join(filter(None, (anatomy_canon(name, look) for name, look in looks.items() if names_character(name, payload["picture"]))))
    prompt = " ".join(filter(None, (introduce(payload["picture"], looks), canon)))
    # The prompt is complete: the run's own style and scale clauses would paint over the template's.
    return client.mark_payload({**payload, "prompt_sets": [{"label": "cast", "prompt": prompt, "self_contained": True}]})


def _entries(**properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "object", "properties": properties, "required": list(properties)}}


def _picture_lines(template: MediaTemplate, source: PublishedPicture, lead: str) -> list[str]:
    return [
        f"This picture was already published and people liked it: {template.text(source.fills)}",
        "Its slots and what fills them in this picture:",
        *(f"- slot {number}: {hint} = {fill}" for number, (hint, fill) in enumerate(zip(template.slots, source.fills, strict=True), start=1)),
        "fits: true. When a slot holds somebody, our cast takes over inside that same picture with swaps and props. When none does, nobody in it "
        "can be replaced: leave both empty and write recast, which is drawn anew.",
        f"swaps: who leaves and who comes in, only figures that a character slot put there. {lead} replaces the one the joke happens to. Each has slot (its number), who (the figure as seen in the picture, such "
        "as 'the big bear'), character (the name) and doing (what the newcomer does there, continuing the words '..., who' with a verb such as 'holds': the same action, "
        "place and expression that made the joke, fitted to this character's own body; no looks, they are added elsewhere). When two figures in the picture are the same one, such as someone and their reflection, statue or "
        "portrait, both came from the same slot and both are replaced by the same character: two swaps with the same slot number. Swap nobody else.",
        "props: usually empty, also when the thing stays what it is. At most one slot without a character, with its number and becomes: the few words for what it turns into. Apart "
        "from what the newcomer itself wears or holds, nothing is added to the picture: a new thing next to the joke hides it.",
    ]


def _template_lines(template: MediaTemplate, lead: str) -> list[str]:
    numbered = template.text([f"<<slot {number}>>" for number in range(1, len(template.slots) + 1)])
    return [
        f"Template (a {'film' if template.is_film else 'picture'}; its fixed words stay exactly as they are): {numbered}",
        "Slots:",
        *(f"- slot {number}: {hint}" for number, hint in enumerate(template.slots, start=1)),
        *(
            ["Casts that were already posted, to show what kind of words fit; do not reuse them:"]
            + [f"- {' | '.join(cast)}" for cast in template.examples]
            if template.examples
            else []
        ),
        "fits: true, also when no slot holds a character, because recast then brings one in. false only when its fixed words name a known character who is not in this run, or do not describe one scene to look at: a task for a "
        "writing assistant, a design sheet, a logo board or a grid of panels. Then leave the rest empty.",
        f"fills: one entry for every slot, with its number and the final English words that go there, at most {MAX_FILL_WORDS} words. "
        f"They must read naturally inside the fixed sentence around them. The template's main character is always {lead}, called by name. "
        "Everybody else is one of this run's cast or an ordinary person or animal without a name: a famous character that a slot offers as an "
        "example is never taken. Looks are added elsewhere, so give only what it does, wears or holds. Where a slot lists "
        "choices, take the funniest one or a better one of the same kind. A slot that holds only technical notes is copied without its brackets.",
    ]


def publish_brief(written: dict[str, Any]) -> str:
    """What the caption writer is told about the finished stills or clip."""
    casts = written["casts"]
    if len(casts) == 1:
        lines = [f"What happens: {casts[0]['idea']}"]
        if casts[0].get("beats"):
            lines.append(f"Moment by moment: {' '.join(beat['text'] for beat in casts[0]['beats'])}")
    else:
        # The caption is written before the reviewer picks, so it has to be true of whatever is kept.
        lines = [
            "Several pictures of one joke, each played by another character. Only the ones the reviewer keeps are posted:",
            *(f"- {cast['lead']}: {cast['idea']}" for cast in casts),
            "Tell the joke they share so that it is true of any one of these pictures, and name no character in the text or the hashtags.",
        ]
    lines.append(
        "Write publish copy that lets people enjoy this joke, claiming only what the attached media show. "
        "It is a finished work: never mention or quote a prompt or a template."
    )
    return "\n".join(lines)
