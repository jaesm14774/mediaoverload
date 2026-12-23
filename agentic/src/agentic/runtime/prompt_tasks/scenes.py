"""Scenes prompt contracts and response validation."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from collections.abc import Sequence
from typing import Any
from agentic.minimax_prompting import require_h3_prompt
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.reference_video import (
    format_reference_video_directive,
    reference_keyframe_paths,
)
from agentic.video_directing import (
    VIDEO_MOTION_DIRECTION,
    VIDEO_SEGMENT_DIRECTION_FIELDS,
    apply_video_opening_frame_direction,
    requires_video_motion_direction,
)
from agentic.runtime.prompting import (
    IMAGE_PROMPT_CONTRACT,
    LONG_VIDEO_SYSTEM_PROMPT,
    SHARED_VIDEO_MOTION,
    SINGLE_SUBJECT_MEDIA_TYPES,
    build_autonomous_scene_prompt,
    build_goal_brief,
    include_image_prompt_quality_clause,
    include_role_description,
    include_visual_style_profile,
    news_grounding_anchor_clause,
    texts_are_alike,
    build_story_segments,
    style_profile_avoidance,
    style_profile_direction,
    visual_style_profile_direction,
    validate_story_segments,
)
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.pair_interaction import pair_interaction_craft, required_pair_names
# from agentic.runtime.news_grounding import UnsuitableNewsError, is_usable_news_selection
from agentic.runtime.news_grounding import is_usable_news_selection
from agentic.runtime.news_themes import season_theme_clause


def _goal_pair_craft(goal: GoalRequest) -> str:
    """The pair craft for a goal, never for media that draws a single isolated subject."""

    if goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES:
        return ""
    return pair_interaction_craft(goal.constraints.get("subject_context"))


def _goal_subject_instruction(goal: GoalRequest) -> str:
    """Give the prompt writer the selected cast and its visible interaction contract."""

    context = goal.constraints.get("subject_context")
    context = dict(context) if isinstance(context, dict) else {}
    subjects = [
        item
        for item in (context.get("subjects") or [])
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    character = str(goal.constraints.get("character") or "").strip()
    if not subjects:
        profile = dict(
            context.get("character_profile")
            or goal.constraints.get("character_profile")
            or {}
        )
        details = str(profile.get("role_description") or "").strip()
        return "; ".join(part for part in (character, details) if part)

    cast = []
    for subject in subjects:
        name = str(subject.get("name") or "").strip()
        role = str(subject.get("role") or "subject").strip()
        profile = dict(subject.get("profile") or {})
        details = str(profile.get("role_description") or "").strip()
        detail_clause = f" ({details})" if details else ""
        cast.append(f"{role}: {name}{detail_clause}")

    contract = dict(context.get("interaction_contract") or {})
    if bool(contract.get("required")):
        return (
            "Selected cast (exactly these required subjects): "
            + "; ".join(cast)
            + ". Keep both in the same readable frame, show their physical interaction, preserve their roles and identities, "
            "and add no other characters. "
            + _goal_pair_craft(goal)
        )

    selected_names = {
        str(subject.get("name") or "").strip().casefold() for subject in subjects
    }
    extra_cast_allowed = contract.get("unexpected_extra_subjects", True)
    if character and character.casefold() not in selected_names:
        cast.append(f"configured character: {character}")
    cast_policy = (
        "Keep these selected identities as the scene anchors; add other characters only "
        "when the creative brief names them."
        if extra_cast_allowed
        else "This is the full cast; do not add other characters."
    )
    return f"Selected cast: {'; '.join(cast)}. {cast_policy}"


def _serial_cast_instruction(goal: GoalRequest) -> str:
    """The recurring characters' real look, so writers never invent another design for them."""
    roster = str(goal.constraints.get("serial_cast") or "").strip()
    if not roster:
        return ""
    return (
        "Recurring characters with a fixed look (use exactly this appearance, never invent another design):\n"
        + roster
    )


# What the attached pictures mean depends on whether any of them is a moment of the story. Anchor frames and the
# previous episode's ending are; character identity pictures are not.
_SERIAL_STORY_FRAME_ROLES = frozenset({"first-frame input", "continuation"})
SERIAL_H3_STORY_FRAME_RULE = (
    "The attached story frame (<Picture 1>) is the ONLY visual truth for where the clip starts: keep its exact setting, "
    "art style, framing, palette, positions, and pose as the exact instant 0.00 s begins. Beat 1 (0.00-3.00 s) MUST launch "
    "smoothly from the character's exact visible location and pose in <Picture 1> (NEVER teleport the character inside or onto "
    "a different object, NEVER cut or zoom to a different framing or unrelated location, NEVER add unnamed bystanders or "
    "strangers, and NEVER invent or pop in any prop that is NOT visibly present in <Picture 1>). If the beat intent mentions "
    "anything absent from <Picture 1>, adapt the gag cleanly using ONLY the character, exposed prop, and setting already "
    "visible in <Picture 1>. Keep motion crisp, continuous, and expressive every 3 seconds with ZERO static pauses, ZERO "
    "frozen poster endings, and ZERO midair hovering."
)
SERIAL_H3_CROSS_EPISODE_FRAME_RULE = (
    "Attached <Picture 1> is the previous episode's final frame (continuity bridge), and any additional attached images "
    "(<Picture 2>, <Picture 3>, ...) are fixed character identity references in the exact series art style. "
    "First visually inspect <Picture 1> honestly: in your opening anchor sentence, describe ONLY what is visibly present in "
    "<Picture 1> (never claim an off-screen prop is already sitting beside the character if <Picture 1> does not show it). "
    "For [Shot 1] (0.00-3.00 s), keep its exact setting, art style, framing, palette, and pose so this new episode opens "
    "seamlessly from the exact momentum of the previous episode's ending: if the target prop is NOT yet visible in <Picture 1>, "
    "have the protagonist immediately spin around and sprint/charge along the visible path, ramp, or opening toward the next "
    "zone (NEVER grab an invisible prop in 0.00-3.00 s!). Never cut or zoom to a different framing arbitrarily; "
    "ONLY when this new episode's target prop or new zone/stage is absent from <Picture 1> (or a named companion enters "
    "from <Picture 2>/<Picture 3>), place ONE crisp, story-motivated hard cut '[Shot 2] 3.00-6.00 s:' straight into that new "
    "zone/stage while preserving the EXACT art style, color palette, and character designs from the attached references, with "
    "the protagonist and target prop clearly in view, and play continuously through 15.00 s. "
    "If the target prop IS already clearly visible in <Picture 1>, stay continuously in [Shot 1] without cutting. "
    "NEVER add unnamed bystanders or strangers. Keep motion crisp, continuous, and expressive every 3 seconds with ZERO static "
    "pauses, ZERO frozen poster endings, and ZERO midair hovering."
)
SERIAL_H3_IDENTITY_ONLY_RULE = (
    "The attached pictures only show how the characters look: the plain backdrop of a character identity reference is not "
    "the setting and its pose is not the opening pose. Draw the vibrant full-bleed place the segment plan names, with one "
    "or two clear fixtures behind the protagonist, keeping the protagonist prominent at about 35-45% of frame height with "
    "vivid readable facial expressions and room for energetic action, and put the protagonist in the pose of the first "
    "instant of the planned action, already launched toward the prop, written as an action in progress, never standing, "
    "waiting, waving or posing. Never add unnamed bystanders or strangers."
)
SERIAL_H3_STORY_RULES = (
    "The segment plan's action and visible result are appended to your text afterwards, word for word, so write only what the clip's opening shows, in two or three plain sentences: the art style, the setting, how big the main prop is next to the protagonist, and each character's look and place in the frame. Describe nothing that happens after the opening, and do not repeat the plan.",
    "Every character is one separate figure with its own colours and props: name each recurring character exactly as listed above, name the protagonist exactly as Character, use the recurring cast's real look, and never merge two characters into one body. State each character's colours, clothing and accessories exactly as the first frame shows them, the protagonist's included, so the clip keeps their look.",
    "Sound and score follow the planned action: lively, punchy, and playful on big moves and comedic impacts, dropping back briefly on a reaction beat so the punchline lands, never a slow lullaby.",
)
SERIAL_H3_GROUNDED_CROSS_EPISODE_RULES = (
    "Write the complete H3 scene for this clip as plain continuous prose (NO markdown headings like ###, NO titles, NO bullet lists) "
    "anchored to <Picture 1>'s exact art style, linework, palette, and character design: start with one concise sentence anchoring "
    "ONLY what is actually visible in <Picture 1> (medium, character colors, exact location/pose, and visible setting), followed by "
    "FOUR balanced timed beats covering the full 15 s clip ('0.00-3.50 s: ... 3.50-7.50 s: ... 7.50-11.50 s: ... 11.50-15.00 s: ...') "
    "with natural cinematic rhythm on one stable spatial stage: keep continuous relative positions (left/right, foreground/background, "
    "held vs resting) between the protagonist and every key object so nothing ever teleports behind or ahead of the character across "
    "frames. Keep the story's core subject visibly present and directly affected by Beat 3's payoff so the cause-and-effect reads "
    "instantly with sound off. Facial expressions MUST strictly match the dominant visible state on screen at that exact second: "
    "NEVER write a happy, relieved, or celebratory grin while an active leak, spill, hazard, or failure is still visibly happening "
    "in frame—resolve or stop the hazard visibly first, OR react with wide-eyed alarm, urgency, or focused determination, never "
    "overlapping relief and an erupting crisis in the same timed beat. Beat 1 launches purposeful action from <Picture 1>, Beat 2 "
    "develops logical movement with props behaving naturally, Beat 3 lands a clear visual consequence or plot turn, and Beat 4 gives "
    "1.5-2.5 seconds of living, expressive reaction (natural footing, blinking, bright shifting eyes, gentle wind/particles, looking "
    "toward the next milestone—NEVER dead motionless freezing, NEVER midair hovering, and NEVER manic clown flailing). Keep every "
    "sign, arch, banner, and surface completely blank—NEVER draw any letters, words, logos, or garbled text.",
    "Every character is one separate figure with its own colours and props: name each recurring character exactly as listed above, name the protagonist exactly as Character, use the recurring cast's real look, and never merge two characters into one body. State each character's colours, clothing and accessories exactly as the first frame shows them, the protagonist's included, so the clip keeps their look.",
    "Sound and score follow the planned action: lively, crisp, and fitting on big moves and plot turns, softening briefly on the calm emotional beat so the story breathes, never a slow lullaby. Always write a concrete playful score for non_diegetic_music matching the story mood (never N/A).",
)
SERIAL_H3_GROUNDED_STORY_RULES = (
    "Write the complete H3 scene for this clip as plain continuous prose (NO markdown headings like ###, NO titles, NO bullet lists) "
    "in one continuous shot on one stable spatial stage anchored to <Picture 1>'s exact setting, linework, palette, and art style "
    "(never cutting to another room, never scrolling across unrelated chambers, and never teleporting the character or key prop from "
    "their exact spot in <Picture 1>): start with one concise sentence anchoring ONLY what is actually visible in <Picture 1> (medium, "
    "character colors, exact location/pose, visible prop, and setting), followed by FOUR balanced timed beats covering the full 15 s "
    "clip ('0.00-3.50 s: ... 3.50-7.50 s: ... 7.50-11.50 s: ... 11.50-15.00 s: ...') with natural cinematic rhythm. Maintain strict "
    "continuous relative positions (left/right, front/back, held vs resting) between the protagonist and every key object throughout "
    "every beat so a prop never stays behind while the character passes it and then pops back in front. Keep the story's core subject "
    "visibly present and directly affected by Beat 3's payoff so the viewer immediately sees how the action changes the main goal with "
    "sound off. Facial expressions MUST strictly match the dominant visible state on screen at that exact second: NEVER write a happy, "
    "relieved, or celebratory grin while an active leak, spill, hazard, or failure is still visibly happening in frame—resolve or stop "
    "the hazard visibly first, OR react with wide-eyed alarm, urgency, or focused determination, never overlapping relief and an "
    "erupting crisis in the same timed beat. Beat 1 launches purposeful action from <Picture 1>, Beat 2 develops logical movement "
    "with props behaving naturally and keeping their exact design, Beat 3 lands an unmistakable visual consequence or story milestone, "
    "and Beat 4 gives 1.5-2.5 seconds of living, expressive emotional punctuation (settling cleanly on both feet, blinking, determined "
    "or surprised gaze, gentle wind/particles, looking toward what comes next—NEVER dead motionless freezing, NEVER midair hovering, "
    "and NEVER manic clown flailing). Keep every sign, arch, banner, and surface completely blank—NEVER draw any letters, words, "
    "logos, or garbled text. Never add unnamed bystanders or off-screen props.",
    "Every character is one separate figure with its own colours and props: name each recurring character exactly as listed above, name the protagonist exactly as Character, use the recurring cast's real look, and never merge two characters into one body. State each character's colours, clothing and accessories exactly as the first frame shows them, the protagonist's included, so the clip keeps their look.",
    "Sound and score follow the planned action: lively, crisp, and fitting on big moves and plot turns, softening briefly on the calm emotional beat so the story breathes, never a slow lullaby. Always write a concrete playful score for non_diegetic_music matching the story mood (never N/A).",
)


# Each serial clip is 15 seconds (360 frames at 24 fps) so a 30-second episode has only one I2VA seam.
# Four balanced timed beats create natural cinema pacing (動靜有度) on one stable spatial stage:
# purposeful launch, logical interaction, clear plot consequence, and a brief living expressive beat.
SERIAL_ACTION_RULE = (
    "Each segment is a fifteen-second clip played on one stable spatial stage: write its action as four balanced timed beats with natural rhythm, "
    "in the form '0.00-3.50 s: ...; 3.50-7.50 s: ...; 7.50-11.50 s: ...; 11.50-15.00 s: ...', "
    "about 85 to 120 words in all, crafted so any viewer with sound off understands the goal, logical action, and plot progress in two seconds. "
    "In 0.00-3.50 s, establish the protagonist's focused gaze on the target or obstacle and launch a purposeful, energetic "
    "move in the first second; whatever goes wrong is what that attempt causes, and the body "
    "never glides at a steady speed. Props and vehicles behave logically as what they really are, and the relative position between "
    "the protagonist and key objects stays physically continuous across every beat without scrolling through multiple rooms or losing "
    "spatial tracking. Every beat advances a clear, unmistakable visual state change and a vivid facial expression shift with the "
    "protagonist's face readable in front or three-quarter view, NEVER repeating the same dull action across beats and NEVER adding "
    "unnamed background bystanders or props absent at 0.00 s. "
    "The final beat (11.50-15.00 s) delivers an unmistakable visual payoff directly affecting the story's core subject in frame "
    "so viewers plainly see whether the attempt worked, and lands with a brief held moment of about two seconds right after the move "
    "that causes it (the first timed beat never holds): the protagonist settles cleanly on both feet with living subtle motion "
    "(blinking, bright shifting eyes, gentle wind or particles) whose facial expression strictly matches the dominant visible state "
    "on screen (NEVER grinning happily while an active leak, spill, hazard, or failure is still visibly happening—stop/resolve the "
    "hazard first or act alarmed/focused)—NEVER dead frozen motionless, NEVER hovering midair, and NEVER manic flailing. "
    "Show every story change as a concrete picture (a basket plainly empty with its floor bare, a key lying "
    "on the counter), so no readable text, notes, posters, signs, phone or screen messages, and no dialogue or sound as plot. "
    "When recurring characters are listed above, name every recurring character listed above in every beat so the whole cast "
    "actively plays off the protagonist and stays inside the framed area for the next clip. "
)
SERIAL_CAMERA_DIRECTION = (
    "The camera field plans how the clip is shot, in one or two plain sentences: "
    "use one steady full-bleed medium shot where the protagonist fills roughly 35-45% of the frame height so facial expressions "
    "and cartoon acting read vividly on desktop, tablet, and phone screens alike, while keeping comfortable room around the "
    "protagonist and main prop without clipping. "
    "Keep the same continuous framing across continuation clips without abrupt cuts to unrelated rooms or inventing strangers. "
    "The camera field itself never contains a [Shot] label. "
    "Never a push-in, zoom, orbit or crane, and the camera never pans away from the scene. "
)
SERIAL_VIDEO_DIRECTION = (
    "The full-bleed look of the frame stays vivid and consistent with the same colours and rendering style, with no blank borders or morphing. "
    "The protagonist stays prominent at roughly 35-45% of the frame height so big eyes, mouth shapes, and exaggerated cartoon acting "
    "are immediately entertaining on any screen while leaving room to jump, bounce, stretch, and react without clipping. "
    "Action bursts with cartoon weight, squash-and-stretch, and playful timing—never lifeless constant-speed sliding. "
    "A held moment holds: the body settles while big facial shifts sell the comedy or emotion and secondary motion stays alive in the scene. "
    "Any sign, board or paper in the scene stays blank. Do not add unnamed bystanders, a second goal, or a subplot. "
)

# The shared video prompts ask for a locked camera and motion that never stops; a serial plan paces its
# own movement and stillness and chooses its own camera, so its writers get copies with those spans replaced.
SERIAL_LONG_VIDEO_SYSTEM_PROMPT = LONG_VIDEO_SYSTEM_PROMPT.replace(
    SHARED_VIDEO_MOTION,
    "For video, default to lively character action paced as the segment plans it: most of each clip is the protagonist "
    "moving with the whole body, and a held moment is brief and follows the move that causes it, "
    "with the camera exactly as the segment's camera plan says (never a push-in, zoom, orbit or crane). Keep the illustrated "
    "look of the supplied pictures unchanged; each big move has anticipation, impact and "
    "follow-through while props and scene elements respond, and a held moment the plan asks for stays held, acted by the "
    "face and a small gesture. Do not add a second goal. ",
)


def _video_style_rules(goal: GoalRequest) -> str:
    """The style rules a video writer sees. A serial clip plans its own framing and pacing, so it takes
    only the style's medium, colours and exclusions; a catalog composition or motion line would undo the plan."""
    if not goal.constraints.get("serial_mode"):
        return style_profile_direction(goal)
    profile = goal.constraints.get("visual_style_profile")
    if not isinstance(profile, dict):
        return ""
    return visual_style_profile_direction({key: profile.get(key) for key in ("prompt", "palette", "avoid")})


def _video_system_prompt(goal: GoalRequest) -> str:
    return SERIAL_LONG_VIDEO_SYSTEM_PROMPT if goal.constraints.get("serial_mode") else LONG_VIDEO_SYSTEM_PROMPT

# A serial clip that only presses, sways or hops in place renders near-static (measured 5
# against 11-17 for the same beat), and a clip planned to move only in its first seconds renders as a still
# picture for the rest. So every timed beat of a planned action needs a verb of travel or impact, or an
# in-place verb that is given a destination. Sliding and gliding render as drifting and do not count.
# Only inflections may follow a verb, so "dragon", "charger" and "runway" are not moves.
_SERIAL_INFLECTION = r"(?:s|es|d|ed|ing|ning|ped|ping|ged|ging|med|ming|bed|bing|ted|ting|led|ling)?\b"
_SERIAL_TRAVEL_VERB = re.compile(
    r"\b(?:run|sprint|dash|race|racing|rush|chase|chasing|charge|charging|leap|vault|dive|diving|fly|flies|soar|roll|"
    r"tumble|tumbling|somersault|flip|throw|toss|hurl|hurling|kick|climb|push|pull|drag|haul|launch|burst|swoop|stomp|"
    r"waddle|waddling|scramble|scrambling|fling|hurtle|hurtling|gallop|plunge|plunging|catapult|slam|dodge|dodging|"
    r"lunge|lunging|pounce|pouncing|tackle|tackling|yank|shove|shoving|heave|heaving|crash|wrestle|wrestling|"
    r"ran|threw|thrown|flew|flown|flying|leapt|dove|stumble|stumbling|bump|march|dart|crawl|zoom|swim|swam|"
    r"carry|carries|carried|inhale|inhaling|inflate|inflating|puff|stretch|snap|pop|splash|squish|bonk|smack|"
    r"whirl|swirl|spit|spat|sneeze|sneezing|zip|rebound|steer|bank|swerve|ignite|blast|ascend|descend|grab|catch|"
    r"caught|unlock|open|brace|pivot|turn|lift|drop|land|accelerate)"
    + _SERIAL_INFLECTION,
    re.IGNORECASE,
)
_SERIAL_IN_PLACE_VERB = re.compile(
    r"\b(?:hop|jump|bound|bounce|bouncing|spring|sprang|spin|twirl|swing|swung|dance|dancing|fall|fell)" + _SERIAL_INFLECTION,
    re.IGNORECASE,
)
_SERIAL_DESTINATION = re.compile(
    r"\b(toward|towards|across|over|into|onto|past|through|along|around|off|up to|up the|up a|(?<!up and )down|away from|out of)\b",
    re.IGNORECASE,
)


_SERIAL_TIMED_BEAT = re.compile(
    r"(\d+(?:[.:]\d+)?\s*(?:[-–—~～]|to)\s*\d+(?:[.:]\d+)?\s*(?:seconds|secs|sec|s)?)\s*[\])）]?\s*[:：]",
    re.IGNORECASE,
)
_SERIAL_GROUNDED_FREEZE_PHRASE = re.compile(
    r"\b(?:"
    r"holds?\s+(?:cleanly\b|(?:the\s+|that\s+|a\s+|their\s+|his\s+|her\s+)?(?:final\s+)?(?:pose|still|position|stare|astonishment|place|steady|for\s+(?:about\s+)?(?:one|two|three|\d+)\s+seconds?))"
    r"|holding\s+(?:the\s+|that\s+|a\s+|their\s+|his\s+|her\s+)?(?:final\s+)?(?:pose|still|position|stare|astonishment|for\s+(?:about\s+)?(?:one|two|three|\d+)\s+seconds?)"
    r"|freezes?"
    r"|frozen\s+in\s+place"
    r"|hangs?\s+in\s+(?:mid-?air|the\s+air|a\s+brief)"
    r"|remains?\s+(?:still|motionless|frozen)"
    r"|stays?\s+(?:still|put|motionless|frozen)"
    r"|stands?\s+still"
    r")\b",
    re.IGNORECASE,
)


def _serial_timed_beats(action: str) -> list[tuple[str, str]]:
    """(time span, text) for each timed beat; an action written without time spans is one beat."""
    parts = _SERIAL_TIMED_BEAT.split(action)
    return list(zip(parts[1::2], parts[2::2])) or [("whole clip", action)]


def _serial_moves(text: str) -> bool:
    return bool(
        _SERIAL_TRAVEL_VERB.search(text)
        or (_SERIAL_IN_PLACE_VERB.search(text) and _SERIAL_DESTINATION.search(text))
    )


def _serial_cast_names(goal: GoalRequest) -> list[str]:
    roster = str(goal.constraints.get("serial_cast") or "")
    # The ledger writes "- name：look" with a full-width colon.
    names = (re.split(r"[：:]", line.strip().lstrip("-* "), maxsplit=1)[0].strip() for line in roster.splitlines())
    return [name for name in names if name]


def validate_serial_story_actions(
    payload: Any, cast_names: Sequence[str] = (), segment_count: int | None = None
) -> Any:
    segments = payload.get("segments") if isinstance(payload, dict) else None
    if segment_count is not None and (
        not isinstance(segments, list) or len(segments) != segment_count
    ):
        raise ValueError(f"the plan must have exactly {segment_count} segments, one beat for each clip.")
    for index, segment in enumerate(segments if isinstance(segments, list) else [], start=1):
        action = str(segment.get("action") or "") if isinstance(segment, dict) else ""
        beats = _serial_timed_beats(action)
        moving_flags = [_serial_moves(text) for _, text in beats]
        still = [span for (span, _), moves in zip(beats, moving_flags) if not moves]
        # The opening beat must always move; when there are multiple timed beats, at most one
        # later beat may be a calm acted reaction beat so writers do not pad reactions with violent filler.
        allowed_still = 1 if len(beats) >= 3 else 0
        if not moving_flags[0] or len(still) > allowed_still:
            raise ValueError(
                f"segment {index}'s action must open with a big movement and keep moving across most timed beats "
                f"(run across, leap over, bounce off, roll into, chase, throw); missing movement in {', '.join(still)}. "
                "At most one later timed beat may hold on an acted reaction, but opening still or crouching, staying at a spot, "
                "standing, posing, hopping on the spot or only sliding and gliding is not enough."
            )
        missing = [name for name in cast_names if name.casefold() not in action.casefold()]
        if missing:
            raise ValueError(
                f"segment {index}'s action must name every recurring character, even only to follow along; "
                f"it never names {', '.join(missing)}."
            )
    return payload


SCENE_RESPONSE_CONTRACT = (
    "The prompt field must contain only the final scene description as one non-empty string. "
    "Describe the subjects, appearance, setting, style, action, visible result, camera and optional sound. "
    "Include no nested JSON, alternatives, markdown, analysis, explanations, source records, "
    "or advice about writing prompts. Apply all writing guidance without copying it into prompt.\n\n"
)

OPENING_FRAME_VARIANT_GUIDANCE = (
    "These are still-image prompts for alternate compositions of one exact video opening frame. "
    "Keep the same frozen story state and initial pose in every variant. The related motion prompt describes what begins after this frame; "
    "use it only to keep the still aligned with that action, and do not depict later moments or write a motion timeline. "
    "Vary only the visual presentation through the layout idea, the viewing angle onto the scene, subject placement, depth staging, or focal path, keeping the character small in a larger world. "
    "Preserve all explicit framing and layout constraints from the user's request."
)

# A replayable loop reads like a looping sticker: the whole cast and prop centred on a plain ground.
LOOP_OPENING_FRAME_VARIANT_GUIDANCE = (
    "These are still-image prompts for alternate compositions of one exact opening frame of a replayable loop, like a "
    "looping animated sticker. Keep the same frozen story state and initial pose in every variant. Every variant shows "
    "every named character and the whole prop near the centre, fully inside the frame with clear empty space on every "
    "side, on a plain or very simple background such as one flat colour, paper, or a single soft ground line; no "
    "scenery, buildings, crowd, foliage frame, or clutter, and nothing cut by the frame edge. The main character is "
    "about one third of the frame height and the prop about the same size or a little larger. Vary only the viewing "
    "angle onto the prop (front, three-quarter, slightly above), which side the character stands on, the prop's resting "
    "position, and the background colour. Every item a character carries in its description stays in its hands, "
    "fully visible, in every variant."
)
# These two are held to the picture the story writer described, an opening or an ending that must show the news thing's size
# and state at a glance. The general layouts shrink the character into a vast world, which hides exactly that.
HELD_PICTURE_GENERATION_TYPES = frozenset({"native_h3_fl2va_story", "native_h3_l2va_story"})
HELD_PICTURE_VARIANT_GUIDANCE = (
    "These are still-image prompts for alternate drawings of one described picture that a video starts or ends on. The related "
    "motion prompt tells the whole clip; use it only to understand the picture, and draw no other moment of it. Every variant "
    "keeps the character's place and pose, the main object, its size, number and state, and the place exactly as the base still "
    "prompt says them, in a full-bleed frame. The main object stays as large as described and the character's face stays "
    "readable. Vary only the viewing angle onto the scene, which side the character is on, and what stands in the near and far distance."
)
STEADY_IMAGE_VARIANT_RESPONSE_CONTRACT = (
    "Return exactly the requested number of image prompt variants. Each prompt must be a complete, standalone scene "
    "description. All variants must preserve the exact same requested and selected subject identities, their defining "
    "physical traits, action, prop, visual medium, and style. Name every required subject in every prompt; never "
    "substitute a generic person or mascot. Do not change the story or invent props, characters, crowds, or actions. "
    "Write each prompt as a positive description of what the picture shows: no sentence may start with No, Without, "
    "Never, Avoid, or Do not, and do not describe the canvas shape or an aspect ratio. "
    "Give each item a short unique label and a presentation description that names its viewing angle and background."
)

IMAGE_FALLBACK_PRESENTATIONS = (
    (
        "tiny_in_vast_world",
        "tiny character in a vast world",
        "Favor a vast, gently detailed world with the character tiny near one edge and a large area of open sky or paper. If the request fixes the framing, preserve it and express scale through the depth layers inside that frame.",
    ),
    (
        "diagonal_flow",
        "one diagonal path leading the eye",
        "Favor one strong diagonal path such as a river, road, rope, or row of objects that leads from the foreground to the character at its far end, with quiet space on the other side. If the request fixes the layout, preserve it and emphasize the path within that layout.",
    ),
    (
        "nested_in_object",
        "character nested in or on a large familiar object",
        "Favor a large familiar object that fills most of the frame and holds the character, so the object's scale tells the story. If the request fixes the framing, preserve it and let the nearest object carry the scale.",
    ),
    (
        "soft_vignette",
        "soft-edged vignette on open paper",
        "Favor a rounded, soft-edged vignette of the scene floating on open background, with a few small related details scattered just outside its edge. If the request fixes the layout, preserve it and keep the scene's edges soft.",
    ),
    (
        "framed_through_opening",
        "scene seen through a window, doorway, or foliage frame",
        "Favor a layered foreground frame such as a window, doorway, or leaves, with the character small in the lit scene beyond it. If the request fixes the framing, preserve it and create separation through overlap and value contrast.",
    ),
    (
        "tabletop_from_above",
        "tableau seen from above",
        "Favor a viewpoint from above onto one surface where the character stands among a few related objects arranged with generous space between them. If the request fixes the viewpoint, preserve it and arrange the objects within it.",
    ),
)

IMAGE_VARIANT_RESPONSE_CONTRACT = (
    "Return exactly the requested number of image prompt variants. Each prompt must be a complete, standalone scene description. "
    "All variants must preserve the exact same requested and selected subject identities, their defining physical traits, action, "
    "setting, visual medium, and style. Name every required subject in every prompt; never substitute a generic person or mascot. "
    "Give every variant a different layout idea, chosen once each from this list: "
    + "; ".join(presentation for _, presentation, _ in IMAGE_FALLBACK_PRESENTATIONS)
    + ". Name the layout idea in the label and presentation, never a lens or camera-shot term such as low-angle, close-up, or "
    "over-the-shoulder, and write the layout into the prompt so the six images differ at thumbnail size. "
    "Keep every named character small and simple in a larger world with open space unless a close-up is explicitly requested. "
    "Do not change the story or invent props, characters, crowds, or actions. Preserve any explicitly requested "
    "framing or layout; when a dimension is locked, create variation through the dimensions the request leaves open. "
    "Write each prompt as a positive description of what the picture shows: no sentence may start with No, Without, "
    "Never, Avoid, or Do not, because the renderer draws the words that follow, and do not describe the canvas shape or "
    "an aspect ratio, because the canvas is drawn at random and set elsewhere. "
    "Give each item a short unique label and a presentation description that names its compositional approach."
)

def _news_premise_contract(*, pair: bool) -> str:
    cast = "the two characters" if pair else "the character"
    return (
        "This scene comes from the article, so a reader of the article must recognise it. From the article take one small, "
        "concrete, everyday happening that it actually reports, together with the object or place at its centre. "
        + (
            "The two characters live that happening together, in place of the people in the article, each with a feeling "
            "that reads from its face and whole body, and each does something of its own in it. "
            if pair
            else "The character lives that happening itself, in place of the people in the article, with one feeling that reads from its "
            "face and whole body. "
        )
        + "Put the exact short source excerpt and its matching visual_mapping into source_anchors. The "
        "source_excerpt is copied character for character from the article in the article's own language and is never "
        "translated or paraphrased; it is the one field the English-only rule does not apply to. Each "
        f"visual_mapping is a full clause with {cast} as its subject and the happening's own action as its verb, and "
        "include every visual_mapping verbatim in prompt. Keep what happened true to the article and add no fact it does not "
        f"state. The picture shows {cast} and that object or place only: the reported people, officials, "
        "organisations, flags, logos, slogans, numbers, and writing stay out of it. Style controls medium, surface, palette, "
        "and composition only."
        # Suitability gate disabled; re-enable together with the schema/validate/raise/reselect blocks below.
        # "and composition only. When the article is about harm, blame, punishment, loss, or a contest between sides, "
        # f"{'cute characters have' if pair else 'a cute character has'} no gentle place in it: return suitable as false with an empty prompt and no source_anchors. "
        # "Otherwise return suitable as true."
    )


NEWS_IMAGE_THING_CONTRACT = (
    "This scene is the seed of a set of pictures, so write three plain sentences and nothing about framing: the article's one key "
    "fact, meaning its own key word, number, or object, with one physical thing it can turn into, made touchable and sized so "
    "the character can be inside it, on it, held by it, or part of it, rather than a literal report of what people did; "
    "what the character does with that thing, with one feeling that reads from its face and whole body; and the selected medium "
    "with two or three observable surface cues. Leave canvas, scale, and composition to the picture writer. "
)

# A series carousel has one page per cast member, so its source scene needs several drawable parts to hand around.
CAROUSEL_SOURCE_ANCHOR_LIMIT = 4
CAROUSEL_NEWS_PREMISE_CONTRACT = (
    "This scene comes from the article, so a reader of the article must recognise it. It seeds a set of pictures that "
    "each show one cast member working on a different part of the reported event, so from the article take the "
    "event's place, weather, and light, and three or four different things in it that can each be drawn and acted on "
    "(a lit landmark, falling rain or snow, a stage, prizes, local produce, a seasonal change), each one a concrete "
    "object or beat the article actually reports. Do not boil the article down to one small detail. The prompt "
    "describes that place and those things in a few plain sentences, names the character once as the one who "
    "takes part in the event in place of the people in the article, and states the selected medium with two or three "
    "observable surface cues. The picture may hold the article's objects and scenery; the reported people, "
    "officials, organisations, flags, logos, slogans, numbers, and writing stay out of it. Put up to "
    f"{CAROUSEL_SOURCE_ANCHOR_LIMIT} exact short source excerpts, each with its matching visual_mapping, into "
    "source_anchors, one per drawable thing. Each source_excerpt is copied character for character from the "
    "article in the article's own language and is never translated or paraphrased; it is the one field the "
    "English-only rule does not apply to. Each visual_mapping is one short clause that draws that part of the "
    "event, with the thing and what happens to it, and every visual_mapping is included verbatim in prompt. Keep "
    "what happened true to the article and add no fact it does not state. Style controls medium, surface, "
    "palette, and composition only."
)

NEWS_PREMISE_CONTRACT = _news_premise_contract(pair=False)
NEWS_PAIR_PREMISE_CONTRACT = _news_premise_contract(pair=True)

def _image_moment_set_contract(*, pair: bool) -> str:
    """Six different pictures that all carry one key fact of the source, composition first."""

    cast = "the two characters" if pair else "the character"
    return (
        "Return exactly the requested number of image prompts. Together they are six different pictures that all carry the one "
        "key fact the goal scene takes from the source (its key word, number, or object), each made like a piece from a collection "
        "of hand-drawn fan illustrations: one clever idea and "
        f"{'two characters' if pair else 'a character'} that is instantly cute. Each picture turns that key fact into a different "
        "physical thing that can be touched, packed, worn, ridden, held, or lived in, takes the thing from the key fact's own "
        "meaning, shape, size, softness, openings, weight, and temperature, and shows "
        + (
            "the two characters sharing that thing in one gesture that reads in one second: the thing sits between them, their "
            "bodies touch or overlap, both are on it, in it, or holding it, and their heads are no more than one head-width apart. "
            "One of them acts on the thing or on the other, and the other answers with a visibly different feeling on its face, "
            "so the two faces differ and each looks at the thing or at the other, never both at the viewer. "
            "Draw both as cute illustrated characters in the selected medium, a real animal or a character from another franchise "
            "included, keeping what makes each one itself: its body shape, colours, and most defining feature. When a listed "
            "description is only a note about a species and says nothing about how it looks, write its shape, colours, and one "
            "unmistakable feature into the pose sentence, so it can never be mistaken for a copy of the other character. "
            if pair
            else f"{cast} in one clear relation to it that reads in one second, such as {cast} being held by it, packed inside it, "
            "standing in for part of it, riding it, wearing it, stacked or repeated within it, or a tiny figure in a whole world "
            "painted out of it. "
        )
        + "When the key fact is abstract, such as a price, an index, or a rule, use the plainest everyday object people associate with it, never a landscape or architecture standing for the idea. No two pictures share a thing or a relation. The goal scene fixes the key fact only; its framing and "
        "scale do not bind the pictures. "
        # --- composition first: this is the whole change ---
        "Before anything else, give each picture one composition type, and no two pictures share a type: a diagonal path the eye "
        "travels along, a circle the subjects ring around, an extreme viewpoint from directly above or far below, a scale "
        "contrast between one huge shape and one small figure, a frame inside the frame, or a squashed close-up cropped by the "
        "edges. The environment itself is that line, ring, or frame, and "
        f"{cast} {'sit' if pair else 'sits'} on its turning point, where the eye lands. "
        "Make the sizes differ too: at least two pictures are close and large, with "
        f"{cast} filling more than half of the frame height so the face and cheeks carry the cuteness, and at least two are "
        f"wide, with {cast} no smaller than one third of the frame height, because a tiny figure reads as pasted on. "
        "Fill two fields for each item: feeling, one or two words that no other item shares, and pose, "
        + (
            "fourteen to twenty-six words on what each of the two bodies is doing and where they touch each other and the object, "
            "written so that the joined silhouettes of any two poses filled in solid black could be told apart. "
            if pair
            else "ten to eighteen words on what the whole body is doing, written so that the silhouettes of any two poses filled in "
            "solid black could be told apart. "
        )
        + "Each feeling reads from the silhouette and face alone at thumbnail size. Write each prompt in this order: one "
        "sentence of pure layout, naming the composition type, the direction the eye travels, the viewpoint, what is cropped "
        f"out of the frame, and how large {cast} {'are' if pair else 'is'} in it; one sentence stating the thing and the relation; "
        f"the pose field word for word, then the {'faces' if pair else 'face'}; then at most two concrete small details, both "
        "next to the gag, one of which is the identity anchor that keeps the thing recognisable, such as its face, hat, or "
        "signature shape, and nothing else in the scene; then one light source and what it visibly does; last, one sentence "
        "naming the selected medium with two or three observable surface cues and three named colours of its palette, one "
        "colour family covering most of the picture and one contrasting colour on the anchor. "
        "State where the empty space is and roughly how much of the frame it takes, such as the top third left as flat sky; a "
        "picture may instead be full edge to edge only when the composition type itself carries the fullness, never by adding "
        "detail. "
        + (
            "The picture holds exactly the two named characters, one figure for each of the two cast slots, and that thing; "
            if pair
            else "The picture holds exactly the named character, repeated only when the relation is repetition, and that thing; "
        )
        + "it has no other creature or person, and any label, sign, or screen is a simple icon with no writing or numbers. "
        "Nothing in it reports or implies anything about a real person. Name every required subject by its exact name in every "
        "prompt without repeating a look its description already gives, because the renderer adds that appearance once, and keep "
        "the same medium and style in all of them. Give each item a short unique label and a presentation that names its thing, relation, size, and feeling."
    )

IMAGE_MOMENT_SET_CONTRACT = _image_moment_set_contract(pair=False)
IMAGE_PAIR_MOMENT_SET_CONTRACT = _image_moment_set_contract(pair=True)

H3_SEGMENT_RESPONSE_CONTRACT = (
    "Return a concise H3 scene description in prompt, separate from the two audio fields. "
    "Unless the brief explicitly requests an ensemble or co-leads, choose one primary visual focus "
    "and keep every other required subject subordinate. Preserve each subject's identity, action role, "
    "and stated spatial relationship across the segment; never reverse who leads, follows, pursues, "
    "or flees. When the setting changes, connect it through the subject's route or a motivated cut, "
    "preserving readable screen direction and subject order. "
    "overall_soundscape must give 1–4 concrete sentences about ambience and audible physical actions. "
    "non_diegetic_music must give 1–3 concrete sentences about instrumentation, tempo, rhythm, and dynamics, "
    "or N/A when no score is requested. Do not repeat dialogue or music in overall_soundscape. "
)

H3_INITIAL_ACTION_CONTRACT = (
    "For a video request, write prompt as a motion-only timeline for H3 I2VA, not as another image prompt. "
    "Unless the brief explicitly requests an ensemble or co-leads, keep one primary visual focus; "
    "other required subjects remain subordinate and retain their stated roles and spatial relationship. "
    "Do not reverse who leads, follows, pursues, or flees. "
    "The selected image is the exact opening state and supplies the subject's visible identity, pose, style, "
    "composition, colors, setting, and existing props. Describe only what changes after that state: immediate "
    "action onset, a chronological physical path, follow-through, and "
    "the changed result or reaction. Keep the main character action clear and energetic unless the user explicitly "
    "asks for stillness or slow pacing. Style controls medium, line, surface, and palette; its motion language may "
    "shape secondary texture, but must not slow, replace, or contradict requested subject action. Do not invent "
    "anatomy, props, locations, or a second action. Keep the opening_keyframe_prompt as one frozen loaded pose "
    "that sets up the same action and follows the still-image composition, lighting, and material contract. "
    "Apply that still-image contract only to opening_keyframe_prompt; keep prompt motion-only. "
    "Keep the illustrated look unchanged and the camera locked. Start the action in the "
    "first tenth and keep the character moving energetically through the whole clip, chaining two or three connected "
    "moves with stretch and squash, still moving in the last frame. Apply this contract without "
    "copying it into prompt."
)

_SHARED_NONSTOP_CONTRACT = (
    "Keep the illustrated look unchanged and the camera locked. Start the action in the "
    "first tenth and keep the character moving energetically through the whole clip, chaining two or three connected "
    "moves with stretch and squash, still moving in the last frame. "
)
assert _SHARED_NONSTOP_CONTRACT in H3_INITIAL_ACTION_CONTRACT, "shared video contract changed; update the serial copy"
SERIAL_INITIAL_ACTION_CONTRACT = H3_INITIAL_ACTION_CONTRACT.replace(
    _SHARED_NONSTOP_CONTRACT,
    "Keep the illustrated look unchanged. Start the action in the first tenth and pace it as the brief arranges it, "
    "big moves and held moments alike. ",
)


def validate_scene_response(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(
            "prompt response must be an object with a scene description string."
        )
    payload["prompt"] = require_h3_prompt(payload.get("prompt"))
    return payload


def _normalize_prompt_variant_count(value: object) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = 6
    return max(4, min(6, count))


def _normalize_composition_variant_count(value: object) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = 6
    return max(1, min(6, count))


def _build_fallback_image_prompt_sets(
    prompt: str, variant_count: int
) -> list[dict[str, str]]:
    return [
        {
            "label": label,
            "presentation": presentation,
            "prompt": f"{prompt.rstrip().rstrip('.')}. {direction}",
        }
        for label, presentation, direction in IMAGE_FALLBACK_PRESENTATIONS[
            :variant_count
        ]
    ]


def _required_image_subject_names(goal: GoalRequest) -> list[str]:
    subject_context = goal.constraints.get("subject_context")
    subjects = (
        dict(subject_context or {}).get("subjects") or []
        if isinstance(subject_context, dict)
        else []
    )
    names = [
        str(subject.get("name") or "").strip()
        for subject in subjects
        if isinstance(subject, dict) and str(subject.get("name") or "").strip()
    ]
    if names:
        return names
    return [
        part.split(":", 1)[0].strip()
        for part in str(goal.constraints.get("character") or "").split(";")
        if part.split(":", 1)[0].strip()
    ]


def _plain_words(text: object) -> str:
    """Lower-case words only, so quotes and punctuation never decide a comparison."""
    return " ".join(re.findall(r"\w+", str(text or "").casefold()))


_EXCLUSION_SENTENCE = re.compile(
    r"(?:no(?!\s+one\b)|avoid|exclude|do not|don't|must not)(?![\w-])", re.IGNORECASE
)


def _exclusion_sentences(prompt: str) -> list[str]:
    """Sentences that open with an exclusion; a text renderer draws what they name.

    A sentence about the mouth is a character's identity rule ("no mouth"), enforced
    elsewhere, so it is not an exclusion.
    """
    return [
        sentence.strip()
        for sentence in re.split(r"[.!?;\n]+", prompt)
        if _EXCLUSION_SENTENCE.match(sentence.strip())
        and not re.search(r"\bmouth\b", sentence, re.IGNORECASE)
    ]


def _validate_image_prompt_set(
    payload: Any,
    expected_count: int,
    required_subject_names: list[str] | None = None,
    *,
    distinct_acting: bool = False,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("image prompt response must be an object.")
    prompt_sets = payload.get("prompt_sets")
    if not isinstance(prompt_sets, list) or len(prompt_sets) != expected_count:
        raise ValueError(
            f"image prompt response must contain exactly {expected_count} variants."
        )
    labels: set[str] = set()
    presentations: set[str] = set()
    prompts: set[str] = set()
    feelings: set[str] = set()
    poses: list[str] = []
    for index, prompt_set in enumerate(prompt_sets, start=1):
        if not isinstance(prompt_set, dict):
            raise ValueError(f"image prompt variant {index} must be an object.")
        if distinct_acting:
            feeling = " ".join(str(prompt_set.get("feeling") or "").split())
            pose = " ".join(str(prompt_set.get("pose") or "").split())
            if not feeling or not pose:
                raise ValueError(f"image prompt variant {index} needs a feeling and a pose.")
            if feeling.casefold() in feelings:
                raise ValueError("image prompt variants must each carry a different feeling.")
            if any(texts_are_alike(pose, earlier) for earlier in poses):
                raise ValueError("image prompt variants must each have a different body pose.")
            if _plain_words(pose) not in _plain_words(prompt_set.get("prompt")):
                raise ValueError(f"image prompt variant {index} must draw its own pose word for word.")
            feelings.add(feeling.casefold())
            poses.append(pose)
        label = str(prompt_set.get("label") or "").strip()
        presentation = str(prompt_set.get("presentation") or "").strip()
        if not label or not presentation:
            raise ValueError(
                f"image prompt variant {index} needs a label and presentation."
            )
        prompt = require_h3_prompt(prompt_set.get("prompt"))
        exclusions = _exclusion_sentences(prompt)
        if exclusions:
            raise ValueError(
                f"image prompt variant {index} must state what the picture shows, not what it leaves out; "
                f"rewrite {exclusions[0]!r} as a positive description or drop it."
            )
        missing_subjects = [
            name
            for name in required_subject_names or []
            if name.casefold() not in prompt.casefold()
        ]
        if missing_subjects:
            raise ValueError(
                f"image prompt variant {index} omits required subjects: "
                + ", ".join(missing_subjects)
            )
        label_key = label.casefold()
        presentation_key = re.sub(r"\s+", " ", presentation.casefold())
        prompt_key = re.sub(r"\s+", " ", prompt.casefold())
        if label_key in labels or presentation_key in presentations or prompt_key in prompts:
            raise ValueError("image prompt variants must have unique presentations and prompts.")
        labels.add(label_key)
        presentations.add(presentation_key)
        prompts.add(prompt_key)
        prompt_set.update(
            {"label": label, "presentation": presentation, "prompt": prompt}
        )
    payload["prompt_sets"] = prompt_sets
    return payload


def _compose_serial_scene(
    opening: str, goal: GoalRequest, segment: dict[str, Any]
) -> str:
    """One plain scene for a serial clip: the opening look, then the planned action and result once each.

    The planned action is appended word for word, never rewritten, so the clip performs the
    beat the episode outline gave it. The text carries no instructions to the video model:
    H3 reads a visible timeline, not labels such as "required" or "takes priority".
    """
    if not goal.constraints.get("serial_mode"):
        return opening

    action = str(segment.get("action") or "").strip()
    effect = str(segment.get("effect") or segment.get("end_state") or "").strip()
    if not (action or effect):
        return opening

    protagonist = str(goal.constraints.get("character") or "").strip() or "The protagonist"
    others = (
        f", and every other character stays in frame beside {protagonist} with a visible face"
        if str(goal.constraints.get("serial_cast") or "").strip()
        else ""
    )
    # H3 marks the first shot itself, so no field may carry its own [Shot 1]; the camera text is a
    # summary and carries no shot labels at all, while the action may mark its later cuts.
    def _drop_shot_labels(text: Any, pattern: str = r"\[shot\s*\d+\]\s*") -> str:
        return " ".join(re.sub(pattern, " ", str(text or ""), flags=re.IGNORECASE).split())

    camera = _drop_shot_labels(segment.get("camera")) or "One continuous shot with a locked camera."
    opening = _drop_shot_labels(opening, r"\[shot\s*1\]\s*")
    # Later cuts are kept only when the camera text plans cuts; otherwise the clip is one continuous shot.
    plans_cuts = bool(re.search(r"\bcuts?\b|\bcutting\b", camera, re.IGNORECASE))
    action = _drop_shot_labels(action, r"\[shot\s*\d+\]\s*" if not plans_cuts else r"\[shot\s*1\]\s*")
    effect = _drop_shot_labels(effect, r"\[shot\s*1\]\s*")
    parts = [
        opening,
        camera,
        action,
        effect,
        f"In the final second {protagonist} is fully in frame with a visible face and open room around them{others}.",
    ]
    sentences = [part.strip() for part in parts if part.strip()]
    return " ".join(
        sentence if sentence[-1] in ".!?" else f"{sentence}." for sentence in sentences
    )


def validate_segment_response(payload: Any) -> dict[str, Any]:
    payload = validate_scene_response(payload)
    if not isinstance(payload.get("narration"), str):
        raise ValueError("narration must be a string, not a nested object.")
    for key in ("overall_soundscape", "non_diegetic_music"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string.")
        payload[key] = value.strip()
    return payload


# The only article fields the writer is shown and the validator searches; one
# list keeps "what it may quote" and "what we accept as a quote" identical.
QUOTABLE_NEWS_KEYS = ("title", "keyword", "content")


def _normalize_anchor_text(value: Any) -> str:
    """Letters, digits and marks only, so width, punctuation and spacing never decide a match."""
    folded = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(char for char in folded if unicodedata.category(char)[0] in "LNM")


def _shown(value: str, limit: int = 120) -> str:
    return value if len(value) <= limit else f"{value[:limit]}..."


def validate_news_grounded_scene_response(
    payload: Any, news_context: dict[str, Any], *, max_anchors: int = 2
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("news-grounded scene response must be an object.")
    prompt = require_h3_prompt(payload.get("prompt"))
    # Each field is searched on its own so a quote cannot be stitched across a boundary.
    source_fields = [
        _normalize_anchor_text(news_context.get(key)) for key in QUOTABLE_NEWS_KEYS
    ]
    raw_anchors = payload.get("source_anchors")
    if not isinstance(raw_anchors, list) or not 1 <= len(raw_anchors) <= max_anchors:
        raise ValueError(
            f"source_anchors must contain one to {max_anchors} source-to-scene mappings."
        )

    validated_anchors: list[dict[str, str]] = []
    normalized_prompt = _normalize_anchor_text(prompt)
    for index, raw_anchor in enumerate(raw_anchors, start=1):
        if not isinstance(raw_anchor, dict):
            raise ValueError(f"source_anchors[{index}] must be an object.")
        source_excerpt = str(raw_anchor.get("source_excerpt") or "").strip()
        visual_mapping = str(raw_anchor.get("visual_mapping") or "").strip()
        normalized_excerpt = _normalize_anchor_text(source_excerpt)
        normalized_mapping = _normalize_anchor_text(visual_mapping)
        if not normalized_excerpt or not any(
            normalized_excerpt in field for field in source_fields
        ):
            raise ValueError(
                f"source_anchors[{index}] source_excerpt must quote the supplied article, "
                f"but got {_shown(source_excerpt)!r}."
            )
        if not normalized_mapping or normalized_mapping not in normalized_prompt:
            raise ValueError(
                f"source_anchors[{index}] visual_mapping must appear in the scene prompt, "
                f"but got {_shown(visual_mapping)!r}."
            )
        validated_anchors.append(
            {"source_excerpt": source_excerpt, "visual_mapping": visual_mapping}
        )

    payload["prompt"] = prompt
    payload["source_anchors"] = validated_anchors
    return payload


def generate_autonomous_scene_prompt(
    client: PromptClient,
    *,
    character: str,
    style: str,
    media_type: str,
    subject_context: dict[str, Any] | None = None,
    news_context: dict[str, Any] | None = None,
    news_grounding_required: bool = False,
) -> dict[str, Any]:
    pair = (
        required_pair_names(subject_context)
        if media_type not in SINGLE_SUBJECT_MEDIA_TYPES
        else None
    )
    normalized_news_context = dict(news_context or {})
    news_grounding_required = bool(news_grounding_required)
    carousel = media_type == "carousel"
    max_anchors = CAROUSEL_SOURCE_ANCHOR_LIMIT if carousel else 2
    premise_contract = (
        CAROUSEL_NEWS_PREMISE_CONTRACT
        if carousel
        else NEWS_PAIR_PREMISE_CONTRACT if pair else NEWS_PREMISE_CONTRACT
    )
    fallback = build_autonomous_scene_prompt(
        character=character,
        style=style,
        media_type=media_type,
        news_context=normalized_news_context,
        news_grounding_required=news_grounding_required,
    )
    try:
        manager = client.require_manager()
        user_prompt = "\n".join(
            [
                (
                    f"Characters (both required, in one frame): {' and '.join(pair)}. "
                    f"{pair_interaction_craft(subject_context)}"
                    if pair
                    else f"Character: {character}"
                ),
                f"Style: {style}",
                f"Media type: {media_type}",
                "News context JSON: "
                + json.dumps(
                    {
                        key: normalized_news_context.get(key, "")
                        for key in QUOTABLE_NEWS_KEYS
                    }
                    if news_grounding_required
                    else normalized_news_context,
                    ensure_ascii=False,
                ),
                season_theme_clause(normalized_news_context),
                "Create a generation prompt that follows the supplied creative brief.",
                (
                    f"Video action direction: {VIDEO_MOTION_DIRECTION}"
                    if requires_video_motion_direction(media_type)
                    else (NEWS_IMAGE_THING_CONTRACT if news_grounding_required else IMAGE_PROMPT_CONTRACT)
                    if media_type == "image"
                    else ""
                ),
                (
                    premise_contract
                    if news_grounding_required
                    else (
                        "The supplied article is optional creative inspiration. Draw on one or two concrete people, things, places, or events it names when shaping the scene, and make their visual relationship to the scene recognizable. A character may act as an imaginative stand-in, but keep reported facts distinct from invented action. Do not add unsupported claims about what a real person did."
                        if is_usable_news_selection(
                            normalized_news_context.get("title", ""),
                            normalized_news_context.get("keyword", ""),
                        )
                        else "No usable news article was supplied. Do not invent or imply a news event; build the scene only from the character, style, and media request."
                    )
                ),
                "Return the requested JSON directly using the supplied information.",
                (
                    # "Return JSON with keys: suitable, prompt, creative_seed, source, source_anchors. Each source_anchors item has exactly source_excerpt and visual_mapping."
                    "Return JSON with keys: prompt, creative_seed, source, source_anchors. Each source_anchors item has exactly source_excerpt and visual_mapping."
                    if news_grounding_required
                    else "Return JSON with keys: prompt, creative_seed, source."
                ),
            ]
        )
        schema_properties: dict[str, Any] = {
            "prompt": {"type": "string"},
            "creative_seed": {"type": "string"},
            "source": {"type": "string"},
        }
        required_fields = ["prompt", "creative_seed", "source"]
        if news_grounding_required:
            schema_properties["source_anchors"] = {
                "type": "array",
                "maxItems": max_anchors,
                "items": {
                    "type": "object",
                    "properties": {
                        "source_excerpt": {
                            "type": "string",
                            "description": "Verbatim words from the article in its original language; never translated.",
                        },
                        "visual_mapping": {"type": "string"},
                    },
                    "required": ["source_excerpt", "visual_mapping"],
                    "additionalProperties": False,
                },
            }
            required_fields.append("source_anchors")
            # schema_properties["suitable"] = {"type": "boolean"}
            # required_fields.append("suitable")
        if news_grounding_required:
            def validate_response(payload: Any) -> dict[str, Any]:
                # if isinstance(payload, dict) and payload.get("suitable") is False:
                #     return payload
                return validate_news_grounded_scene_response(
                    payload, normalized_news_context, max_anchors=max_anchors
                )
        else:
            validate_response = validate_scene_response
        payload = client.generate_json(
            manager,
            LONG_VIDEO_SYSTEM_PROMPT,
            user_prompt,
            schema_name="autonomous_scene_prompt",
            schema={
                "type": "object",
                "properties": schema_properties,
                "required": required_fields,
                "additionalProperties": False,
            },
            validate_response=validate_response,
        )
        # if news_grounding_required and payload.get("suitable") is False:
        #     raise UnsuitableNewsError(
        #         f"No gentle everyday happening in: {normalized_news_context.get('title', '')}"
        #     )
        result = {
            "prompt": str(payload.get("prompt") or fallback["prompt"]),
            "creative_seed": str(
                payload.get("creative_seed") or fallback["creative_seed"]
            ),
            "source": str(payload.get("source") or "autonomous_llm"),
            "news_context": normalized_news_context,
            "news_grounding_required": news_grounding_required,
        }
        if news_grounding_required:
            result["source_anchors"] = list(payload["source_anchors"])
        return client.mark_payload(result)
    # except UnsuitableNewsError:
    #     raise
    except Exception as exc:
        if news_grounding_required:
            raise client.generation_error("autonomous_scene_prompt", exc) from exc
        fallback["prompt_mode"] = "template"
        fallback["fallback_reason"] = "manager_unavailable"
        fallback["manager_error"] = f"{type(exc).__name__}: {exc}"
        fallback["llm_backend"] = client.backend_info()
        fallback["news_context"] = normalized_news_context
        fallback["news_grounding_required"] = False
        return fallback


def expand_goal(
    client: PromptClient,
    goal: GoalRequest,
    selected_style: str,
    idea_variants: list[dict[str, Any]],
    reference_analysis: dict[str, Any] | None = None,
    prompt_variant_count: int = 6,
) -> dict[str, Any]:
    fallback = build_goal_brief(goal, selected_style, idea_variants)
    image_prompt_request = goal.media_type == "image"
    if image_prompt_request and goal.constraints.get("identity_reference"):
        # One fixed look to lock in: the candidates differ only by noise, never by composition.
        fallback["prompt"] = goal.prompt
        fallback["prompt_sets"] = [
            {
                "label": f"identity-{index:02d}",
                "presentation": "identity reference",
                "prompt": goal.prompt,
                "self_contained": True,
            }
            for index in range(1, _normalize_prompt_variant_count(prompt_variant_count) + 1)
        ]
        fallback["prompt_mode"] = "identity_reference"
        return fallback
    prompt_variant_count = (
        _normalize_prompt_variant_count(prompt_variant_count)
        if image_prompt_request
        else 0
    )
    video_request = requires_video_motion_direction(goal.media_type)
    reference_directive = format_reference_video_directive(
        reference_analysis, max_chars=2200
    )
    reference_images = reference_keyframe_paths(reference_analysis)[:6]
    news_context = dict(goal.constraints.get("news_context") or {})
    news_grounding_required = bool(
        goal.constraints.get("news_driven")
        or goal.constraints.get("news_grounding_required")
    )
    optional_news_context = is_usable_news_selection(
        news_context.get("title", ""), news_context.get("keyword", "")
    )
    # A pipeline-written news image run has no scene of the user's to protect,
    # so its candidates are different moments rather than layouts of one scene.
    moment_set = image_prompt_request and news_grounding_required
    news_grounding_contract = (
        "Every prompt carries the key fact the goal scene takes from the source; add no other fact from it."
        if moment_set
        else
        f"{news_grounding_anchor_clause(news_context)} "
        f"Carry the validated source-to-scene mappings into the creative brief and prompt: {json.dumps(goal.constraints.get('news_source_anchors') or [], ensure_ascii=False)}. "
        "Keep at least one mapped article fact visible in the story action or consequence; do not let style or generic mood replace it. "
        "News source accuracy: Preserve each documented location, actor, and event relationship; do not merge events from different places or invent source-specific people or actions. "
        "For a multi-place story, select one event the article explicitly ties to that place or use an unlocated metaphor for the shared impact. "
        "Any added cartoon comedy must read as allegory, not as a reported event."
        if news_grounding_required
        else (
            "The supplied article is optional creative inspiration. Draw on one or two concrete people, things, places, or events it names when shaping the scene, and make their visual relationship to the scene recognizable. Keep reported facts distinct from imagined action and do not imply unsupported claims about real people."
            if optional_news_context
            else "No usable news article was supplied. Do not invent or imply one; follow the user's brief and style."
        )
    )
    reference_motion_directive = (
        "Use the supplied reference for visual inspiration while following the current prompt."
        if reference_images or reference_analysis
        else ""
    )
    if reference_directive:
        fallback["creative_brief"] = (
            f"{fallback['creative_brief']}\n{reference_directive}"
        )
        fallback["prompt"] = (
            f"{fallback['prompt']}, {reference_motion_directive or 'use the supplied reference for visual inspiration'}"
        )
    if reference_motion_directive:
        fallback["creative_brief"] = (
            f"{fallback['creative_brief']}\n{reference_motion_directive}"
        )
        fallback["prompt"] = f"{fallback['prompt']}, {reference_motion_directive}"
    still_prompt_contract = ""
    if moment_set:
        still_prompt_contract = ""
    elif image_prompt_request:
        still_prompt_contract = IMAGE_PROMPT_CONTRACT
    elif video_request and goal.media_type not in {
        "sticker_pack",
        "animated_sticker",
    }:
        still_prompt_contract = (
            "Apply this still-image contract only to opening_keyframe_prompt; keep prompt motion-only. "
            + IMAGE_PROMPT_CONTRACT
        )
    style_treatment = (
        f"Selected video rendering treatment (for prompt only): {_video_style_rules(goal)}"
        if video_request
        else f"Selected rendering treatment: {style_profile_direction(goal, include_motion=False)}"
    )
    keyframe_treatment = (
        f"Still-image rendering treatment for opening_keyframe_prompt only: "
        f"{style_profile_direction(goal, include_motion=False)}"
        if still_prompt_contract and video_request
        else ""
    )
    if image_prompt_request:
        fallback["prompt_sets"] = _build_fallback_image_prompt_sets(
            fallback["prompt"], prompt_variant_count
        )
    try:
        manager = client.require_manager()
        if image_prompt_request:
            response_contract = (
                (
                    IMAGE_PAIR_MOMENT_SET_CONTRACT
                    if _goal_pair_craft(goal)
                    else IMAGE_MOMENT_SET_CONTRACT
                )
                if moment_set
                else IMAGE_VARIANT_RESPONSE_CONTRACT
            )
            response_schema = {
                "type": "object",
                "properties": {
                    "creative_brief": {"type": "string"},
                    "prompt_sets": {
                        "type": "array",
                        "minItems": prompt_variant_count,
                        "maxItems": prompt_variant_count,
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "presentation": {"type": "string"},
                                **(
                                    {"feeling": {"type": "string"}, "pose": {"type": "string"}}
                                    if moment_set
                                    else {}
                                ),
                                "prompt": {"type": "string"},
                            },
                            "required": [
                                "label",
                                "presentation",
                                *(["feeling", "pose"] if moment_set else []),
                                "prompt",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["creative_brief", "prompt_sets"],
                "additionalProperties": False,
            }

            required_subject_names = _required_image_subject_names(goal)

            def validate_response(payload: Any) -> dict[str, Any]:
                return _validate_image_prompt_set(
                    payload,
                    prompt_variant_count,
                    required_subject_names,
                    distinct_acting=moment_set,
                )

            response_prompt = (
                f"Return JSON with keys: creative_brief and prompt_sets. Include exactly "
                f"{prompt_variant_count} prompt_sets, each with label, presentation, "
                f"{'feeling, pose, ' if moment_set else ''}and prompt."
            )
            variant_guidance = (
                "Required cast and identity details: "
                + _goal_subject_instruction(goal)
                + ". Name every required subject by its exact name in every prompt; the renderer adds its appearance."
                if moment_set
                else "Required cast and identity details: "
                + _goal_subject_instruction(goal)
                + ". Repeat the exact name and distinguishing traits of every required subject in every prompt. Keep the same decisive action, "
                "cast, setting, and style in every prompt. Make the presentations meaningfully different at thumbnail size by changing "
                "composition, camera viewpoint or crop, subject placement, depth staging, or focal path; each prompt must be independently usable. "
                "Do not substitute a human or generic mascot, add spectators, or invent any character or prop. If the user explicitly fixes a "
                "dimension, preserve it and vary other dimensions. Do not create alternate stories."
            )
        else:
            response_contract = (
                (SERIAL_INITIAL_ACTION_CONTRACT if goal.constraints.get("serial_mode") else H3_INITIAL_ACTION_CONTRACT)
                if video_request
                else SCENE_RESPONSE_CONTRACT
            )
            response_schema = {
                "type": "object",
                "properties": {
                    "creative_brief": {"type": "string"},
                    "prompt": {"type": "string"},
                    "opening_keyframe_prompt": {"type": "string"},
                },
                "required": ["creative_brief", "prompt"],
                "additionalProperties": False,
            }
            validate_response = validate_scene_response
            response_prompt = (
                "Return JSON with keys: creative_brief, prompt, opening_keyframe_prompt."
            )
            variant_guidance = ""
        user_prompt = "\n".join(
            [
                f"Goal: {goal.prompt}",
                f"Media type: {goal.media_type}",
                f"Character: {goal.constraints.get('character', '')}",
                _goal_subject_instruction(goal),
                still_prompt_contract,
                style_treatment,
                keyframe_treatment,
                f"Style: {selected_style}",
                f"Duration seconds: {goal.duration_seconds}",
                (
                    f"Canvas: {goal.constraints.get('still_canvas_width') or goal.constraints.get('canvas_width')}"
                    f"x{goal.constraints.get('still_canvas_height') or goal.constraints.get('canvas_height')} "
                    f"({goal.constraints.get('still_canvas_aspect_ratio') or goal.constraints.get('canvas_aspect_ratio')}); "
                    "compose every picture to fill this shape."
                    if moment_set
                    and (
                        goal.constraints.get("still_canvas_aspect_ratio")
                        or goal.constraints.get("canvas_aspect_ratio")
                    )
                    else ""
                ),
                f"News context JSON: {json.dumps(goal.constraints.get('news_context', {}), ensure_ascii=False)}",
                season_theme_clause(goal.constraints.get("news_context")),
                reference_directive,
                reference_motion_directive,
                (
                    "Use attached reference keyframes as optional visual inspiration."
                    if reference_images
                    else "No reference-video keyframes were supplied."
                ),
                response_prompt,
                variant_guidance,
                (
                    ""
                    if moment_set
                    else "Preserve the requested scene, cast, action, setting, text, and explicit framing. "
                    "Style controls rendering only; its composition is a fallback only when framing is unspecified."
                ),
                (
                    (
                        "Write prompt as a motion-only timeline for H3 I2VA; the selected image will be the exact opening frame. "
                        f"Video direction: {SERIAL_VIDEO_DIRECTION}"
                        if goal.constraints.get("serial_mode")
                        else "Write prompt as a motion-only timeline for H3 I2VA; the selected image will be the exact opening frame. "
                        "Do not restate the image's pose, composition, appearance, colors, or existing objects. Begin with the first visible movement, "
                        "then describe one cause-driven action along a clear path, follow-through, "
                        "and a visible changed result or reaction. Begin the action in the first tenth, reach the resolved endpoint only in the final tenth, "
                        "and keep it moving through most of the shot. Do not settle early or leave a static tail; the character is still moving in the last frame. "
                        "Use energetic motion unless the user's request explicitly asks for stillness or slow pacing. Style controls medium, line, "
                        "surface, and palette; do not let style-profile motion language slow or replace the requested subject action. Do not invent "
                        "anatomy, props, locations, or a second action. The opening_keyframe_prompt describes one frozen loaded pose before this same action. "
                        f"Video direction: {VIDEO_MOTION_DIRECTION}"
                    )
                    if video_request
                    else ""
                ),
                news_grounding_contract,
            ]
        )
        payload = client.generate_json(
            manager,
            _video_system_prompt(goal),
            user_prompt,
            schema_name="goal_brief",
            output_contract=response_contract,
            validate_response=validate_response,
            schema=response_schema,
            images=reference_images or None,
        )
        fallback["creative_brief"] = str(
            payload.get("creative_brief") or fallback["creative_brief"]
        )
        if image_prompt_request:
            fallback["prompt_sets"] = payload["prompt_sets"]
            if moment_set:
                # These prompts already state their own scale and cast rules.
                # The cast goes first: Krea 2 drops or clones characters described after a long scene.
                for prompt_set in fallback["prompt_sets"]:
                    prompt_set["prompt"] = include_role_description(prompt_set["prompt"], goal)
                    prompt_set["self_contained"] = True
            fallback["prompt"] = fallback["prompt_sets"][0]["prompt"]
            fallback["opening_keyframe_prompt"] = fallback["prompt"]
        else:
            fallback.update(
                {
                    "prompt": require_h3_prompt(payload.get("prompt")),
                    "opening_keyframe_prompt": apply_video_opening_frame_direction(
                        str(
                            payload.get("opening_keyframe_prompt")
                            or fallback.get("opening_keyframe_prompt")
                            or fallback["prompt"]
                        ),
                        goal.media_type,
                    ),
                }
            )
        if not moment_set:
            fallback["prompt"] = include_image_prompt_quality_clause(
                fallback["prompt"], goal
            )
        return client.mark_payload(fallback)
    except Exception as exc:
        if moment_set:
            # The template fallback is six layouts of one scene, which is the
            # set this route exists to replace.
            raise client.generation_error("image_moment_set", exc) from exc
        return client.template_fallback(fallback, exc)


def expand_image_prompt_variants(
    client: PromptClient,
    goal: GoalRequest,
    base_prompt: str,
    variant_count: int,
    *,
    prompt_role: str = "opening frame",
    related_motion_prompt: str = "",
    review_guidance: str = "",
) -> dict[str, Any]:
    """Write distinct still compositions without changing the underlying scene."""
    count = _normalize_composition_variant_count(variant_count)
    base_prompt = require_h3_prompt(base_prompt)
    fallback_sets = _build_fallback_image_prompt_sets(base_prompt, count)
    fallback: dict[str, Any] = {
        "prompt": fallback_sets[0]["prompt"],
        "prompt_sets": fallback_sets,
    }
    try:
        manager = client.require_manager()
        schema = {
            "type": "object",
            "properties": {
                "prompt_sets": {
                    "type": "array",
                    "minItems": count,
                    "maxItems": count,
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "presentation": {"type": "string"},
                            "prompt": {"type": "string"},
                        },
                        "required": ["label", "presentation", "prompt"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["prompt_sets"],
            "additionalProperties": False,
        }
        required_subject_names = _required_image_subject_names(goal)
        replayable_loop = str(goal.media_type or "").strip() == "native_h3_loop_story"
        held_picture = str(goal.media_type or "").strip() in HELD_PICTURE_GENERATION_TYPES
        variant_contract = (
            STEADY_IMAGE_VARIANT_RESPONSE_CONTRACT
            if replayable_loop or held_picture
            else IMAGE_VARIANT_RESPONSE_CONTRACT
        )

        def validate_response(payload: Any) -> dict[str, Any]:
            return _validate_image_prompt_set(
                payload, count, required_subject_names
            )

        user_prompt = "\n".join(
            [
                f"Goal: {goal.prompt}",
                f"Prompt role: {prompt_role}",
                f"Base still prompt: {base_prompt}",
                (
                    f"Related motion prompt for continuity only: {related_motion_prompt}"
                    if related_motion_prompt
                    else "No separate motion prompt was supplied."
                ),
                f"Selected style: {goal.style}",
                _goal_subject_instruction(goal),
                f"Review guidance for these still compositions: {review_guidance}",
                f"Return exactly {count} complete, standalone image prompts in prompt_sets.",
                variant_contract,
                (
                    LOOP_OPENING_FRAME_VARIANT_GUIDANCE
                    if replayable_loop
                    else HELD_PICTURE_VARIANT_GUIDANCE
                    if held_picture
                    else OPENING_FRAME_VARIANT_GUIDANCE.replace(
                        "keeping the character small in a larger world",
                        "keeping the protagonist prominent (roughly 35-45% of frame height) with vivid readable eyes and repeating EVERY core story prop from Base still prompt clearly exposed in ALL variants (never omit the main object in any variant), in a full-bleed frame with zero blank margins or bystanders",
                    )
                    if goal.constraints.get("serial_mode")
                    else OPENING_FRAME_VARIANT_GUIDANCE
                ),
                "Repeat the exact required subject names and identity details in every prompt. "
                "Do not change the decisive action, cast, setting, medium, or style, and do not add characters, props, or story events.",
            ]
        )
        payload = client.generate_json(
            manager,
            LONG_VIDEO_SYSTEM_PROMPT,
            user_prompt,
            schema_name="opening_frame_prompt_variants",
            output_contract=(
                variant_contract
                + " Each prompt describes one frozen image, never video movement."
            ),
            validate_response=validate_response,
            schema=schema,
        )
        result = {
            "prompt_sets": payload["prompt_sets"],
            "prompt": payload["prompt_sets"][0]["prompt"],
        }
        return client.mark_payload(result)
    except Exception as exc:
        return client.template_fallback(fallback, exc)


def compose_prompt(
    client: PromptClient,
    goal: GoalRequest,
    prompt: str,
    style: str,
    prefix: str = "",
    suffix: str = "",
    negative_prompt: str = "",
) -> dict[str, Any]:
    fallback = {
        "prompt": ", ".join(
            part for part in (prefix, prompt, style, suffix) if part
        ),
        "negative_prompt": ", ".join(
            part
            for part in (str(negative_prompt or "").strip(), style_profile_avoidance(goal))
            if part
        ),
    }
    fallback["prompt"] = include_image_prompt_quality_clause(
        include_visual_style_profile(fallback["prompt"], goal), goal
    )
    manager = client.require_manager()
    user_prompt = "\n".join(
        [
            f"Goal: {goal.prompt}",
            f"Media type: {goal.media_type}",
            f"Base prompt: {prompt}",
            _goal_subject_instruction(goal),
            IMAGE_PROMPT_CONTRACT if goal.media_type == "image" else "",
            f"Selected rendering treatment: {style_profile_direction(goal)}",
            f"Style: {style}",
            f"Prefix: {prefix}",
            f"Suffix: {suffix}",
            f"Character: {goal.constraints.get('character', '')}",
            f"News context JSON: {json.dumps(goal.constraints.get('news_context', {}), ensure_ascii=False)}",
            season_theme_clause(goal.constraints.get("news_context")),
            "Return JSON with key: prompt.",
            "Preserve the requested scene, cast, action, setting, and explicit framing. "
            "Style controls rendering only; its composition is a fallback only when framing is unspecified.",
            "Write one natural concise prompt that follows the user's brief and base scene.",
            "When a prior or first frame is supplied, use it as the opening state and describe any requested motion from there.",
            "When using news context, keep factual claims accurate while following the user's requested visual treatment.",
        ]
    )
    try:
        payload = client.generate_json(
            manager,
            LONG_VIDEO_SYSTEM_PROMPT,
            user_prompt,
            schema_name="compose_prompt",
            output_contract=SCENE_RESPONSE_CONTRACT,
            validate_response=validate_scene_response,
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        )
        return client.mark_payload(
            {
                "prompt": include_image_prompt_quality_clause(
                    require_h3_prompt(payload.get("prompt")), goal
                ),
                "negative_prompt": fallback["negative_prompt"],
            }
        )
    except Exception as exc:
        raise client.generation_error("compose_prompt", exc) from exc


def segment_story(
    client: PromptClient,
    goal: GoalRequest,
    creative_brief: str,
    segment_count: int,
    tone: str,
    reference_analysis: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    fallback = build_story_segments(
        goal,
        creative_brief,
        segment_count,
        tone,
    )
    raw_news_context = goal.constraints.get("news_context")
    news_context = dict(raw_news_context) if isinstance(raw_news_context, dict) else {}
    has_news_source = any(
        str(news_context.get(key) or "").strip()
        for key in ("title", "content", "keyword")
    )
    manager = client.require_manager()
    reference_directive = format_reference_video_directive(
        reference_analysis, max_chars=2200
    )
    reference_images = reference_keyframe_paths(reference_analysis)[:6]

    video_story_contract = requires_video_motion_direction(goal.media_type)
    serial_episode = bool(goal.constraints.get("serial_mode"))
    if video_story_contract:
        direction_field_names = ", ".join(
            key for key, _ in VIDEO_SEGMENT_DIRECTION_FIELDS
        )
        camera_contract = (
            "Unless the brief explicitly requests an ensemble or co-leads, choose one primary visual "
            "focus and identify it in every segment; keep other required subjects subordinate and "
            "preserve their identities, roles, and spatial order. Do not reverse who leads, follows, "
            "pursues, or flees. When a setting changes, connect it through the subject's route or a "
            "motivated cut; preserve screen direction, or re-establish it clearly before changing the axis. "
            "Give every segment a distinct consecutive beat and a readable start and result. "
            + (
                "The goal lists one beat per segment. Segment i performs only beat i; do not add a beat the outline does not contain "
                "and do not move events between segments. Each beat changes a visible state and causes the next. "
                "The final segment shows the episode's small result and then its hook, an unanswered question or surprising closing image, "
                "and never closes the series' standing question. "
                "Every segment carries that beat's one goal with at least one big physical move by the named characters, and arranges movement and "
                "held moments from what happens in it; in the first segment the protagonist is already going after that goal in the first second. "
                "Sleeping, resting, breathing, glowing, drifting or posing is never the action. "
                + SERIAL_ACTION_RULE
                + "A serial episode is never solemn. "
                if serial_episode
                else "For a causal story, keep one visible goal, one obstacle, and one turn that changes the outcome; "
                "each beat changes a visible state and causes the next, and the ending resolves or reframes the opening. "
                "If the brief requests one action, do not invent a second problem or subplot. "
            )
            +
            "The first segment begins its action within its first tenth; the final segment reaches "
            + ("a clear payoff. " if serial_episode else "a clear payoff while the characters are still moving. ")
            + "Keep the subject's body, face, and goal readable. "
            "When the tone supports it, include a compact anticipation, action, follow-through, and charming "
            "reaction such as a blink, delighted glance, or proud bounce. Do not add cute business to solemn scenes. "
            f"Each segment must include {direction_field_names}. "
            + (
                SERIAL_CAMERA_DIRECTION
                if serial_episode
                else "The camera field names the starting framing as a locked camera and what stays in frame; "
                "it never plans a push-in, pan, tilt, dolly, tracking move, orbit, zoom, close-up cut, or crane. "
            )
            + "Keep the protagonist's face and every story-critical object within frame with clear edge margins for the whole segment, "
            "and show the visible result before any reaction. "
            f"Video action and camera direction: {SERIAL_VIDEO_DIRECTION if serial_episode else VIDEO_MOTION_DIRECTION} "
            "Describe the selected style with stable visible rules for medium and surface, palette and light, and motion or transitions; keep them consistent across shots."
        )
    else:
        camera_contract = ""

    user_prompt = "\n".join(
        [
            f"Goal: {goal.prompt}",
            f"Media type: {goal.media_type}",
            f"Character: {goal.constraints.get('character', '')}",
            _goal_subject_instruction(goal),
            _serial_cast_instruction(goal),
            f"Style: {goal.style}",
            f"Resolved visual style rules: {_video_style_rules(goal)}",
            f"Creative brief: {creative_brief}",
            f"Tone: {tone}",
            f"Segment count: {segment_count}",
            f"News context JSON: {json.dumps(news_context, ensure_ascii=False)}",
            season_theme_clause(news_context),
            reference_directive,
            camera_contract,
            (
                "Keep news details consistent with the supplied source; do not present the character as a real participant in the event."
                if has_news_source
                else "Follow the user's brief."
            ),
            (
                "Use the reference images as optional visual inspiration."
                if reference_images
                else "No reference-video keyframes were supplied."
            ),
            "Return one JSON object with a segments array in the requested order. Each segment needs segment_id, visual, and narration; video segments also require action, cause, effect, and camera.",
            "Write creative fields in natural English.",
        ]
    )
    segment_properties: dict[str, Any] = {
        "segment_id": {"type": "string"},
        "visual": {"type": "string"},
        "narration": {"type": "string"},
    }
    segment_required = ["segment_id", "visual", "narration"]
    if video_story_contract:
        segment_properties.update(
            {key: {"type": "string"} for key, _ in VIDEO_SEGMENT_DIRECTION_FIELDS}
        )
        segment_required.extend(key for key, _ in VIDEO_SEGMENT_DIRECTION_FIELDS)
    try:
        payload = client.generate_json(
            manager,
            _video_system_prompt(goal),
            user_prompt,
            schema_name="story_segments",
            validate_response=(
                lambda payload: validate_serial_story_actions(
                    payload, _serial_cast_names(goal), segment_count
                )
            )
            if serial_episode
            else None,
            schema={
                "type": "object",
                "properties": {
                    "segments": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": segment_properties,
                            "required": segment_required,
                            "additionalProperties": True,
                        },
                    }
                },
                "required": ["segments"],
                "additionalProperties": False,
            },
            images=reference_images or None,
        )
        segments = payload.get("segments")
        if isinstance(segments, list) and segments:
            normalized: list[dict[str, Any]] = []
            for index, item in enumerate(segments[:segment_count]):
                item = item if isinstance(item, dict) else {}
                normalized_item: dict[str, Any] = {
                    "segment_id": str(item.get("segment_id") or f"segment-{index + 1}"),
                    "visual": str(item.get("visual") or fallback[index]["visual"]),
                    "narration": str(
                        item.get("narration") or fallback[index]["narration"]
                    ),
                }
                if video_story_contract:
                    for key, _ in VIDEO_SEGMENT_DIRECTION_FIELDS:
                        value = str(item.get(key) or "").strip()
                        if value:
                            normalized_item[key] = value
                normalized.append(normalized_item)
            while len(normalized) < segment_count:
                fallback_item = dict(fallback[len(normalized)])
                normalized.append(fallback_item)
            return validate_story_segments(normalized, segment_count)
    except Exception:
        # A serial clip is never planned from nothing: a plan that never validates stops the episode.
        if serial_episode:
            raise
    return validate_story_segments(fallback, segment_count)


def prepare_segment(
    client: PromptClient,
    goal: GoalRequest,
    segment: dict[str, Any],
    negative_prompt: str,
    previous_segment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manager = client.require_manager()

    continuity_lines = [
        f"Current segment id: {segment.get('segment_id', '')}",
        f"Current segment visual: {segment.get('visual', '')}",
        (
            "Internal shot beats JSON: "
            + json.dumps(segment.get("shots"), ensure_ascii=False)
            if isinstance(segment.get("shots"), list)
            else ""
        ),
        f"Current segment narration: {segment.get('narration', '')}",
        *(
            f"Current segment {key}: {segment.get(key, '')}"
            for key, _ in VIDEO_SEGMENT_DIRECTION_FIELDS
            if str(segment.get(key) or "").strip()
        ),
        f"Style: {goal.style}",
        f"Resolved visual style rules: {_video_style_rules(goal)}",
        f"Character: {goal.constraints.get('character', '')}",
        _goal_subject_instruction(goal),
        _serial_cast_instruction(goal),
        f"News context JSON: {json.dumps(goal.constraints.get('news_context', {}), ensure_ascii=False)}",
        season_theme_clause(goal.constraints.get("news_context")),
    ]
    if previous_segment:
        continuity_lines.extend(
            [
                f"Previous segment visual: {previous_segment.get('visual', '')}",
                f"Previous segment narration: {previous_segment.get('narration', '')}",
            ]
        )
    continuity_lines.extend(
        [
            "Return JSON with keys: prompt, narration, overall_soundscape, non_diegetic_music.",
            "prompt must be one non-empty string containing only the final visual scene description for H3: "
            "subjects and appearance, setting and visual style, visible action and result, camera movement, "
            "and any dialogue or synchronized sound caused by an on-screen action. Incorporate the supplied shot details into that description. "
            "Do not include nested objects, alternative prompts, explanations, analysis, markdown, "
            "source records, or instructions about how to write a prompt. narration must be a string. "
            "overall_soundscape describes only concrete environmental and physical-action sounds; "
            "non_diegetic_music describes an audience-only score or is N/A when no score is requested.",
            "Writing guidance (apply it to the scene; do not copy it into prompt): "
            + (SERIAL_VIDEO_DIRECTION if goal.constraints.get("serial_mode") else VIDEO_MOTION_DIRECTION),
            "Follow the user's requested scene, action, framing, style, and pacing.",
            "Keep claims about supplied news context within the source; use its visual treatment as requested.",
        ]
    )
    try:
        payload = client.generate_json(
            manager,
            _video_system_prompt(goal),
            "\n".join(continuity_lines),
            schema_name="segment_prompt",
            output_contract=H3_SEGMENT_RESPONSE_CONTRACT,
            validate_response=validate_segment_response,
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "narration": {"type": "string"},
                    "overall_soundscape": {"type": "string"},
                    "non_diegetic_music": {"type": "string"},
                },
                "required": ["prompt", "narration", "overall_soundscape", "non_diegetic_music"],
                "additionalProperties": False,
            },
        )
        subject_context = goal.constraints.get("subject_context")
        result = {
            "segment_id": segment["segment_id"],
            "prompt": require_h3_prompt(payload.get("prompt")),
            "narration": payload["narration"],
            "overall_soundscape": payload["overall_soundscape"],
            "non_diegetic_music": payload["non_diegetic_music"],
            "negative_prompt": negative_prompt,
            "subject_context": dict(subject_context)
            if isinstance(subject_context, dict)
            else {},
        }
        return client.mark_payload(result)
    except Exception as exc:
        raise client.generation_error("prepare_segment", exc) from exc


def prepare_h3_segment(
    client: PromptClient,
    goal: GoalRequest,
    segment: dict[str, Any],
    *,
    draft_prompt: str,
    overall_soundscape: str,
    non_diegetic_music: str,
    duration_seconds: float,
    image_references: list[dict[str, str]],
) -> dict[str, Any]:
    """Write the final H3 scene after reviewing its actual conditioning images."""
    manager = client.require_manager()
    image_paths: list[str] = []
    image_context: list[str] = []
    for index, reference in enumerate(image_references, start=1):
        path = str(reference.get("path") or "").strip()
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"H3 prompt reference image is not readable: {path}")
        image_paths.append(path)
        label = str(reference.get("label") or f"Image {index}").strip()
        role = str(reference.get("role") or "visual reference").strip()
        image_context.append(f"Attached image {index} ({label}) is the {role}.")

    source_prompt = require_h3_prompt(draft_prompt)
    serial_mode = bool(goal.constraints.get("serial_mode"))
    grounded_story_frame = serial_mode and any(
        reference.get("role") in _SERIAL_STORY_FRAME_ROLES for reference in image_references
    )
    cross_episode_continuation = serial_mode and any(
        reference.get("role") == "continuation" for reference in image_references
    )
    identity_only = serial_mode and not grounded_story_frame
    if serial_mode:
        if grounded_story_frame:
            profile = goal.constraints.get("visual_style_profile")
            safe_style_lock = (
                visual_style_profile_direction(
                    {key: profile.get(key) for key in ("palette", "avoid")}
                )
                if isinstance(profile, dict)
                else ""
            )
            style_lock_clause = (
                f"Medium & art-style lock (keep the exact '{goal.style}' rendering medium, linework, and shading of <Picture 1> strictly—NEVER drift into 3D CGI, clay, glossy plastic, or photorealistic rendering, and NEVER invent new glows or lens flares): {safe_style_lock}"
                if safe_style_lock
                else f"Keep the exact '{goal.style}' rendering medium, linework, shading, and palette of <Picture 1> unchanged—NEVER drift into 3D CGI, glossy plastic, or photorealistic rendering."
            )
            if cross_episode_continuation:
                motion_rules = [
                    *SERIAL_H3_GROUNDED_CROSS_EPISODE_RULES,
                    SERIAL_H3_CROSS_EPISODE_FRAME_RULE,
                    style_lock_clause,
                    f"Segment duration: {float(duration_seconds):.2f} seconds. Keep the exact art style, colours, lighting, and character design already visible in <Picture 1> unchanged for the whole clip: do not restyle, add new light rays, lens flares, or glows, or re-render the character in a different medium.",
                ]
            else:
                motion_rules = [
                    *SERIAL_H3_GROUNDED_STORY_RULES,
                    SERIAL_H3_STORY_FRAME_RULE,
                    style_lock_clause,
                    f"Segment duration: {float(duration_seconds):.2f} seconds. Keep the exact art style, colours, lighting, camera distance and line quality already visible in the first frame unchanged for the whole clip: do not restyle, re-frame, zoom, add new light rays, lens flares, or glows, or re-render the scene.",
                ]
        else:
            motion_rules = [
                *SERIAL_H3_STORY_RULES,
                SERIAL_H3_IDENTITY_ONLY_RULE,
                f"Keep the first frame's art style, colours and line quality unchanged for the whole clip: do not restyle or re-render the scene. Draw any place or prop the attached pictures lack in that same style. Style rules: {_video_style_rules(goal)}",
            ]
    else:
        motion_rules = [
            "Write an ordered chain of positive physical-action beats, not a list of prohibitions: from the first moment name what moves, its target and path, the next connected movement, and the visible resulting state. Use 2–3 concrete action verbs; do not describe a static pose and expect H3 to infer movement. Start the prompt with a motion verb for the character and never describe the picture as it stands; even when the image is calm or the draft has no action, give the character a lively physical action in its own scene, such as bouncing, hopping, swinging its feet, or reaching, chained into connected moves within the visible scene; the character never travels to a place the image does not show, and the camera stays locked rather than following it. When the draft's action needs a place or object the image does not show, such as a platform, a train, or a street, replace it with a lively action on the visible props, for example hopping on, around, or over the object it stands on.",
            f"Segment duration: {float(duration_seconds):.2f} seconds. Start the action in the first moment and keep the character moving energetically through the whole segment: anticipation, a big action with stretch and squash, then the same action chained into two or three connected moves while props and scene elements respond on every beat, still moving in the last frame. Do not jump directly to the ending frame.",
        ]
    if grounded_story_frame:
        beat_intent = {
            key: segment.get(key)
            for key in ("segment_id", "action", "cause", "effect", "narration")
            if str(segment.get(key) or "").strip()
        }
        if cross_episode_continuation:
            prompt_context = [
                "Write the final scene prompt for MiniMax H3 after visually inspecting <Picture 1>.",
                "Treat <Picture 1> as the exact visual starting state at 0.00 s (character identity, snow/mud/wear, palette, art style, and starting setting). In 0.00-3.00 s, act strictly from what IS visible in <Picture 1>; if the new episode's target prop or next zone is NOT visible in <Picture 1>, launch out of <Picture 1> in 0.00-3.00 s and use ONE crisp '[Shot 2] 3.00-6.00 s:' hard cut into the new zone/stage with the target prop clearly in view in the exact same art style and character design.",
                *motion_rules,
                "Return only plain scene description prose in prompt (no markdown headings, titles, or bullets), concrete environmental and physical-action sound in overall_soundscape, and a concrete playful score in non_diegetic_music (never N/A).",
                f"Character: {goal.constraints.get('character', '')}",
                _serial_cast_instruction(goal),
                f"Selected style: {goal.style}",
                f"Beat story intent (bridge honestly from <Picture 1> at 0.00 s into this episode's new zone/prop): {json.dumps(beat_intent, ensure_ascii=False)}",
                f"Existing soundscape: {overall_soundscape}",
                f"Existing score direction: {non_diegetic_music}",
                *image_context,
            ]
        else:
            prompt_context = [
                "Write the final scene prompt for MiniMax H3 after visually inspecting <Picture 1>.",
                "Treat <Picture 1> as the sole source of truth for character identity, palette, art style, camera framing, background landmarks, and every visible object. The beat intent below supplies ONLY the intended story action to perform using what is visibly present in <Picture 1>. Never copy unseen objects or different framing from text.",
                "Keep the visible starting pose and subject-to-object relationship from <Picture 1> readable, and keep every visible landmark fixed in its exact position in the frame with a 100% locked static camera (no pan, no follow, no cut, no zoom).",
                *motion_rules,
                "Return only plain scene description prose in prompt (no markdown headings, titles, or bullets), concrete environmental and physical-action sound in overall_soundscape, and a concrete playful score in non_diegetic_music (never N/A).",
                f"Character: {goal.constraints.get('character', '')}",
                _serial_cast_instruction(goal),
                f"Selected style: {goal.style}",
                f"Beat story intent (adapt strictly to what is visible in <Picture 1>): {json.dumps(beat_intent, ensure_ascii=False)}",
                f"Existing soundscape: {overall_soundscape}",
                f"Existing score direction: {non_diegetic_music}",
                *image_context,
            ]
    else:
        prompt_context = [
            "Write the final scene prompt for MiniMax H3 after inspecting the attached conditioning image(s).",
            (
                "Treat the attached pictures as the source of truth for character identity, design and colours only. The segment plan and the written draft supply the place, the objects and the action."
                if identity_only
                else "Treat the visible image(s) as the source of truth for character identity and design, palette, art style, location, camera framing, and important visible objects. The segment plan supplies intended story action. When details conflict, preserve the image's exact framing, identity, setting, and visible objects and adapt the action to them."
            ),
            "For a comic page, contact sheet, collage, or other image with repeated depictions, interpret those poses as successive views of the same subject. Write one continuous scene with one instance of each requested character; do not turn gutters or repeated poses into extra characters or a persistent split-screen layout unless the brief explicitly asks for that."
            + ("" if identity_only else " Keep the visible starting pose and subject-to-object relationship readable."),
            (
                "Keep the opening description concise and specific; remove redundant style adjectives and invented details. Do not add characters, props, costume changes, scene changes, text, or actions unsupported by the image, the source draft or the segment plan."
                if identity_only
                else "Keep one continuous shot with a locked camera matching the attached image; never cut, zoom, or change shot distance. Describe the visible starting state, timed physical action adapted to the visible objects, and readable ending state. Keep the H3 scene concise and specific; remove redundant style adjectives and invented details. Do not add characters, props, costume changes, scene changes, text, or actions unsupported by the attached image."
            ),
            *motion_rules,
            "Return only scene description in prompt, concrete environmental and physical-action sound in overall_soundscape, and an audience-only score in non_diegetic_music (or N/A). Do not put prompt-writing instructions, source analysis, or serialized objects inside prompt.",
            f"Character: {goal.constraints.get('character', '')}",
            _serial_cast_instruction(goal),
            f"Selected style: {goal.style}",
            f"Scene draft: {source_prompt}",
            f"Segment plan: {json.dumps(segment, ensure_ascii=False)}",
            f"Existing soundscape: {overall_soundscape}",
            f"Existing score direction: {non_diegetic_music}",
            *image_context,
        ]
    if identity_only:
        prompt_context.insert(
            2,
            "This is a serial episode. Preserve the character identity. The segment plan decides what happens next; show the characters, props and locations it names in the opening description with comfortable open space around the protagonist (about one-third of frame height) so big moves stay unclipped.",
        )
    news_context = goal.constraints.get("news_context")
    if isinstance(news_context, dict) and news_context:
        # Ahead of the source facts: the season is depicted, the facts are not.
        prompt_context.append(season_theme_clause(news_context))
        prompt_context.append(
            "Source facts for semantic boundaries (do not depict this metadata): "
            + json.dumps(news_context, ensure_ascii=False)
        )

    cast_names = _serial_cast_names(goal) if grounded_story_frame else []

    def validate_h3_scene(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("H3 scene response must be an object.")
        payload = validate_scene_response(payload)
        for key in ("overall_soundscape", "non_diegetic_music"):
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string.")
            payload[key] = value.strip()
        if grounded_story_frame:
            scene_text = str(payload.get("prompt") or "")
            if re.search(r"(?:^|\s)#{1,6}\s", scene_text):
                raise ValueError("H3 scene prompt must be plain prose without markdown headings (###).")
            freeze_match = _SERIAL_GROUNDED_FREEZE_PHRASE.search(scene_text)
            if freeze_match:
                raise ValueError(
                    f"Grounded H3 scene prompt must not freeze or hold motionless ('{freeze_match.group(0)}'); "
                    "replace any static hold or midair hover with continuous animated body acting (hopping, flailing, stomping, wiping face, wobbling)."
                )
            if float(duration_seconds) >= 10.0:
                beats = _serial_timed_beats(scene_text)
                min_beats = 3
                if len(beats) < min_beats:
                    raise ValueError(
                        f"Grounded H3 scene prompt for a {float(duration_seconds):.0f} s clip must include at least {min_beats} balanced explicit timed beats "
                        "(e.g., '0.00-3.50 s: ... 3.50-7.50 s: ... 7.50-11.50 s: ... 11.50-15.00 s: ...') so H3 maintains natural pacing without stalling."
                    )
                if not _serial_moves(beats[0][1]):
                    raise ValueError(
                        "The opening timed beat of a grounded serial H3 scene must start with concrete physical movement."
                    )
                active_beats = sum(1 for _, beat_text in beats if _serial_moves(beat_text))
                if active_beats < max(2, len(beats) - 1):
                    raise ValueError(
                        f"Grounded serial H3 scene needs active motion in at least {max(2, len(beats) - 1)} of {len(beats)} timed beats while allowing one living calm reaction beat."
                    )
            missing = [name for name in cast_names if name.casefold() not in scene_text.casefold()]
            if missing:
                raise ValueError(
                    f"H3 grounded scene must name every recurring character: {', '.join(missing)}."
                )
        return payload

    try:
        payload = client.generate_json(
            manager,
            _video_system_prompt(goal),
            "\n".join(prompt_context),
            schema_name="h3_scene_prompt",
            output_contract=H3_SEGMENT_RESPONSE_CONTRACT,
            model="vision",
            validate_response=validate_h3_scene,
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "overall_soundscape": {"type": "string"},
                    "non_diegetic_music": {"type": "string"},
                },
                "required": ["prompt", "overall_soundscape", "non_diegetic_music"],
                "additionalProperties": False,
            },
            images=image_paths or None,
        )
        raw_prompt = require_h3_prompt(payload.get("prompt"))
        if grounded_story_frame:
            final_prompt = " ".join(re.sub(r"\[shot\s*1\]\s*", " ", raw_prompt, flags=re.IGNORECASE).split())
        else:
            final_prompt = _compose_serial_scene(raw_prompt, goal, segment)
        return client.mark_payload(
            {
                "segment_id": str(segment.get("segment_id") or ""),
                "prompt": final_prompt,
                "overall_soundscape": payload["overall_soundscape"],
                "non_diegetic_music": payload["non_diegetic_music"],
                "image_references": image_references,
            }
        )
    except Exception as exc:
        raise client.generation_error("prepare_h3_segment", exc) from exc


def refine_prompt_from_review(
    client: PromptClient,
    goal: GoalRequest,
    original_prompt: str,
    review_notes: str,
    media_paths: list[str] | None = None,
) -> dict[str, Any]:
    fallback = {
        "prompt": ", ".join(
            part
            for part in (
                original_prompt,
                f"revision notes: {review_notes}" if review_notes else "",
            )
            if part
        ),
        "negative_prompt": str(goal.constraints.get("negative_prompt") or ""),
    }
    try:
        manager = client.require_manager()
        user_prompt = "\n".join(
            [
                f"Goal: {goal.prompt}",
                f"Media type: {goal.media_type}",
                f"Original prompt: {original_prompt}",
                f"Review notes: {review_notes}",
                f"Selected media count: {len(media_paths or [])}",
                "Return JSON with key: prompt.",
                "Apply the review notes while following the original prompt.",
            ]
        )
        payload = client.generate_json(
            manager,
            LONG_VIDEO_SYSTEM_PROMPT,
            user_prompt,
            schema_name="review_prompt_refinement",
            schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        )
        return client.mark_payload(
            {
                "prompt": str(payload.get("prompt") or fallback["prompt"]),
                "negative_prompt": fallback["negative_prompt"],
            }
        )
    except Exception as exc:
        return client.template_fallback(
            fallback, exc, fallback_reason="json_parse_failed"
        )
