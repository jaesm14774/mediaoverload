from __future__ import annotations


# H3 draws a mouth for any named change of expression, even on a character whose profile says it has none
# (12-16 loops: "eyes widen, then look delighted" gave Kracko and Bandana Waddle Dee teeth), so feeling
# is asked of the body and never of a part the description says is missing. Only what a description says is
# missing is forbidden: descriptions leave parts out (Kirby's names no mouth), and a rule limited to the listed
# parts took away Kirby's smile and inhale.
FEELING_IN_THE_BODY = (
    "Feeling is carried by the whole body, and no face feature the character's description says it lacks is drawn or used."
)
_NO_WRITING = "Any sign, board, paper, or screen in the scene stays blank or shows only a simple icon, with no writing."

VIDEO_MOTION_DIRECTION = (
    "Honor an explicitly still or solemn brief. Otherwise make the clip a lively, charming, readable loop. "
    "The camera stays locked, with no push-in, pan, orbit, or cut, and the speed comes from the character's fast, big movement; "
    "the character and the visible result stay fully inside the frame. "
    "The illustrated look of the frame stays exactly the same, with the same colors, line quality, and painted surfaces; "
    "nothing morphs and no new objects appear. The character is in constant, energetic motion for the whole clip with no "
    "still pause: anticipation with a squat or wind-up, a big action with stretch and squash, then the same action chained "
    f"into two or three connected moves. {FEELING_IN_THE_BODY} Props and the "
    "scene's existing elements, such as ripples, rain, leaves, or a swaying umbrella, respond on every beat. The character "
    "is still moving in the last frame. The action stays inside the visible scene: the character bounces, hops, or "
    "moves around within the frame and never travels to a new place that the opening frame does not show. "
    "The character keeps the same size and faces the camera: its hops and moves go up, down, and side to side, "
    "never toward or away from the camera, so it never shrinks into the distance or turns its back. "
    f"{_NO_WRITING} "
    "Do not add a second goal, obstacle, or subplot. "
    "Ground the action in the brief and the character identity."
)

# The replayable loop is a want -> accident -> reset-event gag: the character may cross the frame, leave and
# re-enter, inflate or transform, so it gets none of the chained-bounce, stay-put, or no-obstacle rules above.
# The place still never changes: a 12-18 loop told only that the camera was locked cut to a new snowy forest
# at 2.5 s and came back at 8 s (run 5d6ae215381f). The render prompt carries this text after the last shot.
# Props stay objects: in a 12-18 lab loop the giant cat plush that squashed Kracko grew angry brows.
LOOP_MOTION_DIRECTION = (
    "Make the clip a lively, charming, readable loop. The camera stays locked, with no push-in, pan, orbit, or cut, "
    "and the speed comes from the character's fast, big movement. The place, the background, and the illustrated look "
    "stay exactly the opening frame's for the whole clip, with the same colors, line quality, and painted surfaces; "
    "only the character and the props and reset event that the story names change. Props stay lifeless objects that "
    "move only when something pushes them; no prop comes alive or changes its expression. "
    "The character is in constant, energetic motion for the whole clip with no still pause, and props and the scene's "
    f"existing elements respond on every beat. {FEELING_IN_THE_BODY} The character keeps facing the camera and moves "
    "up, down, and side to side, never toward or away from the camera, so it never shrinks into the distance or turns "
    f"its back. {_NO_WRITING} Ground the action in the character identity."
)

# The four story plays (native_h3_plays). Each ends on the state its last shot describes. "Constant, energetic motion" with
# moves only "up, down, and side to side" left hopping in place as the one thing a character could do after the turn, and
# every 2026-12-22 clip ended that way. Naming hopping here to forbid it would draw it.
_ENDS_AS_WRITTEN = "The clip ends exactly as the last shot describes and adds nothing after it."

# An ability-caused turn that leaves a lasting change, so the props and the thing the story names may change, and the place
# and the look never do.
STORY_MOTION_DIRECTION = (
    "Make the clip a readable story with one clear turn. The camera stays locked, with no push-in, pan, "
    "orbit, or cut, and the speed comes from the character's fast, big, whole-body action up to the turn. The place, the "
    "background, and the illustrated look stay exactly the opening frame's for the whole clip, with the same colors, line "
    "quality, and painted surfaces; only the character and the props and the lasting change that the story names change. "
    "Props stay lifeless objects that move only when something acts on them; no prop comes alive or changes its expression. "
    f"{FEELING_IN_THE_BODY} The character keeps about the same size in the frame and its face stays toward us. "
    f"{_ENDS_AS_WRITTEN} {_NO_WRITING} Ground the action in the character identity."
)

# Between an approved first and last picture of one place.
TIME_PASSING_MOTION_DIRECTION = (
    "One unbroken view from one fixed camera, with time running fast the way a time-lapse does. The change moves steadily from the "
    "first picture to the last, and each stage grows out of the one before it. The place, its landmarks, and the illustrated look stay "
    f"the same; only what the story names changes. {FEELING_IN_THE_BODY} {_ENDS_AS_WRITTEN} {_NO_WRITING}"
)

# Toward an approved last picture that explains everything before it.
REVEAL_MOTION_DIRECTION = (
    "One unbroken shot. Each part shows only what its own description names, and the last part uncovers the whole final picture, "
    "which then holds long enough to be read. The final picture's illustrated look is there from the first second. "
    f"{FEELING_IN_THE_BODY} {_NO_WRITING}"
)

# Reference pictures hold the character and the thing, not a frame, so this is the one story that may cut.
FILM_MOTION_DIRECTION = (
    "A short edited film of one event, told in separate shots joined by hard cuts, and the action carries across every cut. Each "
    "character and the thing the story is about look exactly like their reference pictures in every shot, and the place and the "
    f"illustrated look are the same in every shot. {FEELING_IN_THE_BODY} {_ENDS_AS_WRITTEN} {_NO_WRITING}"
)

VIDEO_MOTION_DIRECTION_MARKER = "Video action and camera direction:"
VIDEO_OPENING_FRAME_DIRECTION = (
    "When the brief requests a contemplative still composition, preserve it. For a character-led video, depict the split "
    "second before the action begins: the character small and clearly visible in its world, the prop or place "
    "the action involves nearby, and open space around it so nothing crops as it jumps and moves. Build the frame from "
    "objects in the brief and source, and keep every source detail factual."
)
VIDEO_OPENING_FRAME_DIRECTION_MARKER = "Opening-frame action staging:"
VIDEO_SEGMENT_DIRECTION_FIELDS = (
    ("action", "Action"),
    ("cause", "Physical cause"),
    ("effect", "Visible result"),
    ("camera", "Camera"),
)


def requires_video_motion_direction(media_type: str) -> bool:
    normalized = str(media_type or "").strip().casefold()
    return (
        "video" in normalized
        or normalized.startswith("native_h3_")
        or normalized in {"i2v", "t2v", "fl2va", "l2va", "animated_sticker"}
    )


def apply_video_motion_direction(prompt: str, media_type: str) -> str:
    return _prioritize_direction(
        prompt,
        media_type,
        VIDEO_MOTION_DIRECTION_MARKER,
        VIDEO_MOTION_DIRECTION,
    )


def apply_video_opening_frame_direction(prompt: str, media_type: str) -> str:
    return _prioritize_direction(
        prompt,
        media_type,
        VIDEO_OPENING_FRAME_DIRECTION_MARKER,
        VIDEO_OPENING_FRAME_DIRECTION,
    )


def _prioritize_direction(prompt: str, media_type: str, marker: str, direction: str) -> str:
    prompt_text = str(prompt or "").strip()
    if not requires_video_motion_direction(media_type):
        return prompt_text
    clause = f"{marker} {direction}"
    folded_clause = clause.casefold()
    folded_prompt = prompt_text.casefold()
    start = folded_prompt.find(folded_clause)
    while start >= 0:
        prompt_text = f"{prompt_text[:start]} {prompt_text[start + len(clause):]}".strip()
        folded_prompt = prompt_text.casefold()
        start = folded_prompt.find(folded_clause)
    return f"{clause}\n\n{prompt_text}" if prompt_text else clause
