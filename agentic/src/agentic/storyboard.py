from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from agentic.character_anatomy import anatomy_canon
from agentic.minimax_prompting import as_sentence, clean_prompt_text, compose_minimax_h3_prompt
from agentic.native_h3_plays import story_play
from agentic.video_directing import LOOP_MOTION_DIRECTION

try:
    import yaml
except ImportError:  # pragma: no cover - requirements.txt includes PyYAML
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[3]


class StoryboardError(ValueError):
    """Raised when a reusable story preset cannot produce a valid story plan."""


def resolve_storyboard_path(path_or_name: str | Path) -> Path:
    raw = str(path_or_name).strip()
    if not raw:
        raise StoryboardError("storyboard path or preset name cannot be empty")
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, REPO_ROOT / path]
    if not path.suffix:
        candidates.extend(
            [
                REPO_ROOT / "configs" / "storyboards" / f"{raw}.yaml",
                REPO_ROOT / "configs" / "storyboards" / f"{raw}.yml",
                REPO_ROOT / "configs" / "storyboards" / f"{raw}.json",
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise StoryboardError(f"Storyboard preset not found: {path_or_name}")


def load_storyboard(path_or_name: str | Path) -> dict[str, Any]:
    path = resolve_storyboard_path(path_or_name)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        if yaml is None:
            raise StoryboardError("PyYAML is required to load YAML storyboard presets")
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise StoryboardError(f"Storyboard root must be a mapping: {path}")
    payload["_path"] = str(path)
    return payload


def merge_native_h3_storyboard(
    base_storyboard: dict[str, Any],
    generated_story: dict[str, Any],
) -> dict[str, Any]:
    """Apply a flexible LLM story to the reusable character rules.

    The base preset supplies renderer settings and character identity. Model
    shot count and descriptive fields stay flexible; the application assigns
    valid render timing and fills optional presentation details.
    """
    if not isinstance(base_storyboard, dict):
        raise StoryboardError("Native H3 base storyboard must be a mapping")
    if not isinstance(generated_story, dict):
        raise StoryboardError("Native H3 generated story must be a mapping")
    shots = generated_story.get("native_shots")
    if not isinstance(shots, list):
        shots = generated_story.get("shots") or generated_story.get("beats")
    if not isinstance(shots, list):
        shots = generated_story.get("storyboard")
    if not isinstance(shots, list):
        shots = []

    def first_text(mapping: dict[str, Any], *keys: str) -> str:
        for key in keys:
            value = str(mapping.get(key) or "").strip()
            if value:
                return value
        return ""

    def first_camera_text(mapping: dict[str, Any]) -> str:
        for key in ("camera", "camera_direction", "camera_movement", "shot"):
            value = mapping.get(key)
            if isinstance(value, dict):
                parts = [
                    f"{field.replace('_', ' ')}: {str(detail).strip()}"
                    for field, detail in value.items()
                    if isinstance(detail, str) and detail.strip()
                ]
                if parts:
                    return "; ".join(parts)
            else:
                text = str(value or "").strip()
                if text:
                    return text
        return ""

    duration_seconds = float(
        base_storyboard.get("native_duration_seconds")
        or 15
    )
    generated_description = first_text(
        generated_story,
        "base_prompt",
        "visual_anchor",
        "summary",
        "description",
        "creative_brief",
        "title",
        "name",
    ) or str(base_storyboard.get("base_prompt") or "").strip()
    renderable_shots = [
        dict(raw_shot) if isinstance(raw_shot, dict) else {"action": str(raw_shot).strip()}
        for raw_shot in shots
        if isinstance(raw_shot, (dict, str))
    ]
    base_shots = base_storyboard.get("native_shots")
    base_shots = base_shots if isinstance(base_shots, list) else []
    if not renderable_shots:
        renderable_shots = [{"action": generated_description}]

    boundaries = [duration_seconds * index / len(renderable_shots) for index in range(len(renderable_shots) + 1)]
    render_times = [f"{start:g}-{end:g}s" for start, end in zip(boundaries, boundaries[1:])]

    normalized_shots: list[dict[str, Any]] = []
    for index, raw_shot in enumerate(renderable_shots):
        base_shot = base_shots[index] if index < len(base_shots) and isinstance(base_shots[index], dict) else {}
        action = first_text(
            raw_shot,
            "action",
            "visible_action",
            "subject_action",
            "primary_action",
            "visual_action",
            "visual",
            "description",
            "shot_description",
        )
        if not action:
            action = first_text(
                base_shot,
                "action",
                "visible_action",
                "subject_action",
                "primary_action",
                "visual_action",
                "visual",
                "description",
            )
        if not action:
            action = first_text(
                generated_story,
                "base_prompt",
                "visual_anchor",
                "summary",
                "description",
                "creative_brief",
            ) or str(base_storyboard.get("base_prompt") or "").strip()
        title = first_text(raw_shot, "title", "name", "beat") or first_text(base_shot, "title", "name", "beat")
        camera = first_camera_text(raw_shot) or first_camera_text(base_shot)
        cause = first_text(raw_shot, "cause", "physical_cause") or first_text(base_shot, "cause", "physical_cause")
        effect = first_text(raw_shot, "effect", "physical_effect") or first_text(base_shot, "effect", "physical_effect")
        state_change = first_text(
            raw_shot,
            "state_change",
            "visible_effect_or_state_change",
            "visible_effect",
            "end_state",
            "effect",
            "result",
        )
        if not state_change:
            state_change = first_text(
                base_shot,
                "state_change",
                "visible_effect_or_state_change",
                "visible_effect",
                "end_state",
                "effect",
                "result",
            )
        normalized = {**raw_shot, "time": render_times[index]}
        for key, value in (("title", title), ("action", action), ("camera", camera), ("state_change", state_change)):
            if value:
                normalized[key] = value
        for key, value in (("cause", cause), ("effect", effect)):
            if value:
                normalized[key] = value
        normalized_shots.append(normalized)

    raw_world = generated_story.get("world")
    generated_world = raw_world if isinstance(raw_world, dict) else {}
    base_world = dict(base_storyboard.get("world") or {})
    world = {
        **base_world,
        **deepcopy(generated_world),
    }
    for key in ("setting", "visual_language"):
        if str(world.get(key) or "").strip().lower().startswith("generated "):
            world[key] = ""
    generated_rules = generated_world.get("continuity_rules")
    if not isinstance(generated_rules, list) or not generated_rules:
        generated_rules = base_world.get("continuity_rules") or []
    world["continuity_rules"] = [str(rule).strip() for rule in generated_rules if str(rule).strip()]

    character = str(base_storyboard.get("character") or "the protagonist").strip()

    def clean_runtime_placeholder(value: Any) -> str:
        text = str(value or "").strip()
        return "" if text.lower().startswith("generated ") else text

    base_spine = {
        key: clean_runtime_placeholder(value)
        for key, value in dict(base_storyboard.get("story_spine") or {}).items()
    }
    generated_spine = generated_story.get("story_spine")
    if isinstance(generated_spine, dict):
        generated_spine = dict(generated_spine)
        if not clean_runtime_placeholder(generated_spine.get("stakes")):
            generated_spine["stakes"] = generated_spine.get("character_scale_stakes") or ""
        if not clean_runtime_placeholder(generated_spine.get("resolution")):
            generated_spine["resolution"] = generated_spine.get("visible_resolution") or ""
    spine = {
        **base_spine,
        **(
            {
                key: clean_runtime_placeholder(value)
                for key, value in generated_spine.items()
                if clean_runtime_placeholder(value)
            }
            if isinstance(generated_spine, dict)
            else {}
        ),
    }
    if normalized_shots:
        last_index = len(normalized_shots) - 1
        stakes_index = min(1, last_index)
        climax_index = min(last_index, max(stakes_index + 1, len(normalized_shots) - 2))
        premise_shot = normalized_shots[0]
        stakes_shot = normalized_shots[stakes_index]
        climax_shot = normalized_shots[climax_index]
        resolution_shot = normalized_shots[-1]
        shot_fallbacks = {
            "premise": first_text(premise_shot, "action", "state_change"),
            "stakes": first_text(stakes_shot, "state_change", "action"),
            "climax": first_text(climax_shot, "action", "state_change"),
            "resolution": first_text(resolution_shot, "state_change", "action"),
        }
        explicit_spine = generated_spine if isinstance(generated_spine, dict) else {}
        for key, fallback in shot_fallbacks.items():
            if not clean_runtime_placeholder(explicit_spine.get(key)) and fallback:
                spine[key] = fallback
    generated_base_prompt = first_text(generated_story, "base_prompt", "visual_anchor")
    base_prompt = generated_base_prompt or str(base_storyboard.get("base_prompt") or "").strip()
    style_description = first_text(generated_story, "style_description", "visual_style")
    if not generated_base_prompt and style_description:
        base_prompt = f"{base_prompt} {style_description}".strip()
    opening_prompt = first_text(
        generated_story,
        "opening_keyframe_prompt",
        "opening_prompt",
        "first_frame_prompt",
    )
    if not opening_prompt:
        opening_prompt = base_prompt
    negative_prompt = str(base_storyboard.get("negative_prompt") or "").strip()
    native_audio = generated_story.get("native_audio")
    if isinstance(native_audio, dict):
        native_audio = {
            "overall_soundscape": str(native_audio.get("overall_soundscape") or "").strip(),
            "non_diegetic_music": str(native_audio.get("non_diegetic_music") or "N/A").strip(),
        }
    elif isinstance(native_audio, str):
        native_audio = native_audio.strip()
    else:
        native_audio = ""
    if not native_audio or (
        isinstance(native_audio, dict)
        and not native_audio.get("overall_soundscape")
    ):
        existing_music = (
            str(native_audio.get("non_diegetic_music") or "").strip()
            if isinstance(native_audio, dict)
            else ""
        )
        native_audio = {
            "overall_soundscape": "; ".join(
                first_text(shot, "audio_direction", "audio")
                for shot in shots
                if isinstance(shot, dict) and first_text(shot, "audio_direction", "audio")
            ),
            "non_diegetic_music": existing_music or "N/A",
        }

    gag_card = generated_story.get("gag_card")
    news_trace = generated_story.get("news_trace")
    if isinstance(news_trace, dict):
        news_trace = deepcopy(news_trace)
        if not str(news_trace.get("news_consequence") or "").strip():
            news_trace["news_consequence"] = first_text(
                news_trace,
                "source_consequence",
                "consequence",
                "impact",
            )
    # Stills the writer described: a loop's one frame, or the pictures that hold a story's clip.
    pictures = {
        key: text
        for key in ("opening_frame", "opening_picture", "ending_picture", "material_look")
        if (text := first_text(generated_story, key))
    }
    merged = deepcopy(base_storyboard)
    merged.update(
        {
            "name": first_text(generated_story, "name", "title", "story_name") or f"{character} native H3 story",
            "base_prompt": base_prompt,
            "opening_keyframe_prompt": opening_prompt,
            **pictures,
            "negative_prompt": negative_prompt,
            **({"news_trace": deepcopy(news_trace)} if isinstance(news_trace, dict) else {}),
            **({"gag_card": deepcopy(gag_card)} if isinstance(gag_card, dict) else {}),
            "story_spine": spine,
            "world": world,
            "native_audio": native_audio,
            "native_shots": normalized_shots,
            "story_source": "news_llm",
        }
    )
    return merged


def format_native_h3_prompt(
    storyboard: dict[str, Any],
    *,
    style: str = "cinematic 2D anime",
    creative_brief: str = "",
    duration_seconds: int | None = None,
    render_mode: str | None = None,
    replayable_loop: bool = False,
) -> str:
    """Build a native H3 prompt from the user's story and optional shot notes.

    H3 can model a longer continuous clip, so this deliberately avoids repeating
    long-video segment fields. The formatter turns available shot notes into
    one prompt for the automated runner and manifests.
    """
    shots = storyboard.get("native_shots")
    if not isinstance(shots, list):
        shots = []
    world = dict(storyboard.get("world") or {})
    character = str(storyboard.get("character") or "the protagonist").strip()
    duration = int(duration_seconds or storyboard.get("native_duration_seconds") or 15)
    render_mode = str(render_mode or storyboard.get("render_mode") or "").strip()
    shot_payloads: list[dict[str, Any]] = []
    # Only a play that asks its writer for a camera moves it; elsewhere a per-shot camera note
    # ("a move that reveals ...") only invites the push-in a 12-18 lab loop made.
    played = bool(storyboard.get("twist_story"))
    play = story_play(render_mode)
    locked_camera = replayable_loop or (played and not play.camera_moves)
    for index, shot in enumerate(shots, start=1):
        payload = dict(shot) if isinstance(shot, dict) else {"action": str(shot or "")}
        if locked_camera:
            payload.pop("camera", None)
        shot_payloads.append(payload)
    native_audio = storyboard.get("native_audio")
    if isinstance(native_audio, dict):
        overall_soundscape = str(native_audio.get("overall_soundscape") or "").strip()
        non_diegetic_music = str(native_audio.get("non_diegetic_music") or "N/A").strip()
    else:
        overall_soundscape = str(native_audio or "").strip()
        non_diegetic_music = "N/A"
    if not overall_soundscape:
        overall_soundscape = "Sound follows the scene's visible physical actions and setting."
    prompt = compose_minimax_h3_prompt(
        duration_seconds=duration,
        character=character,
        style=style,
        setting=str(world.get("setting") or ""),
        visual_language=str(world.get("visual_language") or ""),
        shots=shot_payloads,
        overall_soundscape=overall_soundscape,
        non_diegetic_music=non_diegetic_music,
        render_mode=render_mode,
        subject_context=dict(storyboard.get("subject_context") or {}),
        media_type=render_mode or "native_h3_story",
        # How the clip moves and ends reaches the video model itself, not only the story writer.
        closing=LOOP_MOTION_DIRECTION if replayable_loop else play.motion_direction if played else "",
        cuts=played and play.cuts,
        reveals_in_last_shot=played and play.reveals_in_last_shot,
    )
    return f"Duration: {duration} seconds\n\n{prompt.strip()}"


def _visual_identities(context: dict[str, Any], character: str) -> list[str]:
    """Each selected character's look as 'Name: appearance', taken from its profile."""

    def appearance(profile: Any) -> str:
        profile = dict(profile) if isinstance(profile, dict) else {}
        return str(
            profile.get("visual_description") or profile.get("visual_keywords") or profile.get("keywords") or ""
        ).strip()

    identities = [
        f"{str(subject.get('name') or '').strip()}: {appearance(subject.get('profile'))}"
        for subject in context.get("subjects", [])
        if isinstance(subject, dict) and str(subject.get("name") or "").strip() and appearance(subject.get("profile"))
    ]
    if not identities and character and appearance(context.get("character_profile")):
        identities.append(f"{character}: {appearance(context.get('character_profile'))}")
    return identities


def _anatomy_canons(context: dict[str, Any], character: str) -> str:
    """The canon sentence of every selected character whose description says it lacks a part."""
    subjects = [subject for subject in context.get("subjects", []) if isinstance(subject, dict)]
    named_profiles = [(str(subject.get("name") or ""), subject.get("profile")) for subject in subjects] or [
        (character, context.get("character_profile"))
    ]
    canons = (
        anatomy_canon(name, str(profile.get("role_description") or ""))
        for name, profile in named_profiles
        if isinstance(profile, dict)
    )
    return " ".join(canon for canon in canons if canon)


def _format_loop_opening_still(storyboard: dict[str, Any], *, style: str) -> str:
    """The loop's first and last frame: the place at rest a split second before the gag, not a beat in motion.

    The loop starts and ends on this one picture, so it must show the arrangement the reset returns to. The
    story keyframe drew shot one's action and its later reaction, which put a 12-18 loop's start mid-gust.
    """
    shots = storyboard.get("native_shots") or []
    first_shot = shots[0] if isinstance(shots[0], dict) else {"action": str(shots[0] or "")}
    opening_frame = " ".join(str(storyboard.get("opening_frame") or "").split()).strip()
    first_action = " ".join(str(first_shot.get("action") or "").split()).strip()
    still = opening_frame or (
        f"the split second before this first action, with nothing yet moving: {first_action}"
        if first_action
        else "the split second before the gag begins, with nothing yet moving"
    )
    return _format_still(
        storyboard,
        style=style,
        lead="Draw one still of the split second before the gag begins: one scene, everything at rest.",
        label="Opening still",
        still=still,
        camera="a straight-on view; the character faces the camera, and its whole body, the prop it is about to "
        "use, and the place are inside the frame, with open space around the character so nothing crops when it moves.",
    )


def _still_cast(storyboard: dict[str, Any]) -> str:
    context = dict(storyboard.get("subject_context") or {})
    subjects = [
        str(subject.get("name") or "").strip()
        for subject in context.get("subjects", [])
        if isinstance(subject, dict) and str(subject.get("name") or "").strip()
    ]
    return ", ".join(subjects) or str(storyboard.get("character") or "").strip()


def _still_style(storyboard: dict[str, Any], style: str) -> str:
    world = dict(storyboard.get("world") or {})
    return clean_prompt_text(" ".join((style or str(world.get("visual_language") or "")).split()).strip())


def _format_still(
    storyboard: dict[str, Any], *, style: str, lead: str, label: str, still: str, camera: str
) -> str:
    """One picture the clip is held to, drawn from the sentence the writer wrote for it."""
    context = dict(storyboard.get("subject_context") or {})
    character = _still_cast(storyboard)
    world = dict(storyboard.get("world") or {})
    parts = [lead]
    for name, value in (
        ("Selected characters", character),
        ("Visual identity", "; ".join(_visual_identities(context, character))),
    ):
        if value:
            parts.append(f"{name}: {as_sentence(clean_prompt_text(value))}")
    canons = _anatomy_canons(context, character)
    if canons:
        parts.append(canons)
    parts.append(f"{label}: {as_sentence(clean_prompt_text(still))}")
    setting = " ".join(str(world.get("setting") or "").split()).strip()
    if setting:
        parts.append(f"Setting: {as_sentence(clean_prompt_text(setting))}")
    parts.append(f"Camera: {camera}")
    parts.append(
        "Only the selected cast are characters; props are lifeless objects. Preserve each character's supplied "
        f"appearance and face design; no hats or accessories that the {label.lower()} does not name."
    )
    visual_style = _still_style(storyboard, style)
    if visual_style:
        parts.append(f"Visual style: {as_sentence(visual_style)}")
    parts.append("No readable text, letters, pseudo-writing, or logo.")
    return " ".join(parts)


def format_native_h3_ending_prompt(storyboard: dict[str, Any], *, style: str) -> str:
    """The picture the clip is held to at its last frame, or nothing for a clip that has none.

    With a first frame too, this edits the approved opening, so it says only what is different and what must stay:
    describing the scene again makes the edit model draw a new one (H3 then dissolves between two places).
    """
    ending = clean_prompt_text(storyboard.get("ending_picture"))
    render_mode = str(storyboard.get("render_mode") or "")
    if render_mode == "last_frame_to_video":
        return _format_still(
            storyboard,
            style=style,
            lead="Draw the one picture that explains everything: one scene, one glance to understand it.",
            label="Final still",
            still=ending,
            camera="the whole subject inside the frame, and the character recognisable at a glance.",
        )
    if render_mode != "first_last_frame_to_video":
        return ""
    character = _still_cast(storyboard)
    canons = _anatomy_canons(dict(storyboard.get("subject_context") or {}), character)
    return " ".join(
        [
            f"Change this picture to the same place after a long time has passed: {as_sentence(ending)}",
            f"{character} appears once, only where and how this describes it, with the same face design and colors.",
            *([canons] if canons else []),
            "Keep the same viewpoint and framing, the same background landmarks, and the same drawing style, "
            "line quality, and colors as the picture. No readable text or logo.",
        ]
    )


def format_native_h3_reference_cards(storyboard: dict[str, Any], *, style: str) -> list[dict[str, Any]]:
    """One plain picture per character and one of the news thing, each naming the reference role it plays in the clip.

    The scene is left out on purpose: six pictures of the opening scene, the earlier route, gave the video model six
    copies of the character standing in one place (2026-12-22).
    """
    context = dict(storyboard.get("subject_context") or {})
    visual_style = _still_style(storyboard, style)
    look = f" Visual style: {as_sentence(visual_style)}" if visual_style else ""
    plain = "on an empty light background, evenly lit, with nothing else in the picture. No readable text, letters, or logo."
    cards = []
    subjects = [
        subject for subject in context.get("subjects", []) if isinstance(subject, dict) and str(subject.get("name") or "").strip()
    ] or [{"name": _still_cast(storyboard), "profile": context.get("character_profile")}]
    for index, subject in enumerate(subjects, start=1):
        name = str(subject["name"]).strip()
        alone = {"subjects": [subject]}
        description = "; ".join(_visual_identities(alone, name)) or clean_prompt_text(
            dict(subject.get("profile") or {}).get("role_description")
        )
        canon = _anatomy_canons(alone, name)
        cards.append(
            {
                "label": f"cast-{index}",
                "presentation": f"{name} on its own",
                "prompt": (
                    f"One character, {name}, full body, standing in a lively three-quarter front pose with its face clearly "
                    f"visible, large in the frame {plain}{f' Visual identity: {as_sentence(clean_prompt_text(description))}' if description else ''}"
                    f"{f' {canon}' if canon else ''}{look}"
                ),
                "role": "identity",
                "notes": f"This is {name}, the only {name} in the clip.",
                "self_contained": True,
            }
        )
    material = clean_prompt_text(storyboard.get("material_look"))
    cards.append(
        {
            "label": "news-material",
            "presentation": "the news thing on its own",
            "prompt": (
                f"One thing on its own, whole and large in the frame {plain} "
                f"The thing: {as_sentence(material)}{look}"
            ),
            "role": "subject",
            "notes": f"The thing the story is about: {as_sentence(material)}",
            "self_contained": True,
        }
    )
    return cards


def format_native_h3_keyframe_prompt(
    storyboard: dict[str, Any],
    *,
    style: str = "",
    replayable_loop: bool = False,
) -> str:
    """Describe the clip's first frame as one source-grounded still image."""
    shots = storyboard.get("native_shots")
    if not isinstance(shots, list) or not shots:
        raise StoryboardError("Native H3 keyframe prompts require at least one story shot.")
    if replayable_loop:
        return _format_loop_opening_still(storyboard, style=style)
    if storyboard.get("opening_picture"):
        return _format_still(
            storyboard,
            style=style,
            lead="Draw one still: one scene, one glance to understand it.",
            label="Opening still",
            still=str(storyboard["opening_picture"]),
            camera="the character faces the camera with its whole body inside the frame, and the place around it is plain to see.",
        )
    shot = shots[0]
    if not isinstance(shot, dict):
        shot = {"action": str(shot or "")}

    world = dict(storyboard.get("world") or {})
    context = dict(storyboard.get("subject_context") or {})
    raw_news_trace = storyboard.get("news_trace")
    news_trace = dict(raw_news_trace) if isinstance(raw_news_trace, dict) else {}
    news_category = str(news_trace.get("source_category") or "").strip().casefold()
    is_product_news = news_category == "product_or_service"
    is_human_interest = news_category == "human_interest"
    fit_assessment = news_trace.get("fit_assessment")
    fit_assessment = dict(fit_assessment) if isinstance(fit_assessment, dict) else {}
    emotion = str(fit_assessment.get("best_fitting_emotion") or "").strip().casefold()
    if not emotion and isinstance(storyboard.get("gag_card"), dict):
        emotion = "comedy"
    subjects = [
        str(subject.get("name") or "").strip()
        for subject in context.get("subjects", [])
        if isinstance(subject, dict) and str(subject.get("name") or "").strip()
    ]
    character = str(storyboard.get("character") or "").strip()
    if character.casefold() in {"selected protagonist", "the protagonist", "protagonist"} and subjects:
        character = ", ".join(subjects)
    if not character and subjects:
        character = ", ".join(subjects)
    mood_subjects = subjects or [name.strip() for name in character.split(",") if name.strip()]
    kirby_name = next((name for name in mood_subjects if "kirby" in name.casefold()), "")
    waddle_name = next((name for name in mood_subjects if "waddle dee" in name.casefold()), "")

    parts = ["Draw one still at the exact opening instant: one scene, one readable moment."]
    source_context_values = [
        news_trace.get(key)
        for key in (
            "source_title",
            "source_fact",
            "source_category",
            "source_concepts",
            "news_mechanism",
            "news_consequence",
        )
    ]
    source_context_text = " ".join(
        " ".join(str(part) for part in value if str(part).strip())
        if isinstance(value, list)
        else str(value or "")
        for value in source_context_values
    ).casefold()
    source_action_sequence = news_trace.get("source_action_sequence")
    repeated_presence_context = " ".join(
        str(item) for item in source_action_sequence
    ).casefold() if isinstance(source_action_sequence, list) else ""
    repeated_presence_terms = (
        "repeat", "return", "again", "revisit", "ongoing", "over time", "long-term", "trust",
        "多次", "反覆", "持續", "長期", "逐漸", "信任", "回訪", "一次又一次",
    )
    frame_text = " ".join(
        str(shot.get(key) or "") for key in ("action", "physical_cause", "state_change")
    ).casefold()
    visual_translation = " ".join(str(news_trace.get("visual_translation") or "").split()).strip()
    raw_anchors = news_trace.get("visual_anchors")
    anchors = raw_anchors if isinstance(raw_anchors, list) else [raw_anchors] if isinstance(raw_anchors, str) else []
    has_repeated_presence = any(term in repeated_presence_context for term in repeated_presence_terms)
    if character:
        parts.append(f"Selected characters: {character}.")

    def append_labeled_detail(label: str, value: Any) -> None:
        text = str(value or "").strip()
        if not text:
            return
        if text.endswith(".."):
            text = text.rstrip(".") + "."
        elif not text.endswith((".", "!", "?", "…")):
            text += "."
        parts.append(f"{label}: {text}")

    visual_identities = _visual_identities(context, character)
    canons = _anatomy_canons(context, character)

    if visual_identities:
        append_labeled_detail("Visual identity", "; ".join(visual_identities))
    if canons:
        parts.append(canons)

    append_labeled_detail("Main action", shot.get("action"))
    append_labeled_detail("Opening reaction", shot.get("state_change"))
    planned_camera = " ".join(str(shot.get("camera") or "").split()).strip()
    camera_detail = (
        f"Camera: {planned_camera}; keep the selected characters' faces and the source-linked action readable in this composition."
        if planned_camera
        else "Camera: medium-wide view; keep the selected cast and named action inside frame."
    )
    mood_detail = ""
    if emotion == "comedy":
        if kirby_name and waddle_name:
            mood_detail = (
                f"Freeze on the funny reversal: {kirby_name} is unmistakably caught mid-laugh, with lifted cheeks and a large "
                "open oval mouth whose dark interior is clearly visible and unobstructed; show laughter, not only startled eyes. "
                f"{waddle_name} has bright eyes and rosy cheeks, answering with the named comic lean, bounce, or lifted hand. Preserve "
                "Waddle Dee's familiar simple face without added human eyebrows or a forced laugh mouth. "
                "If cheek or shoulder contact is named, show the shared contact seam visibly flattened. Add no new gag or prop."
            )
        else:
            mood_detail = (
                "Make the named punchline obvious through one surprised face with huge bright eyes and a clearly open laugh, "
                "plus the partner's distinct physical reaction. Avoid angry furrowed brows. If cheek or shoulder contact is named, "
                "show the shared contact seam visibly flattened. Add no new gag or prop."
            )
    elif emotion == "sadness":
        if kirby_name and waddle_name:
            mood_detail = (
                f"Show source-honest sadness: {kirby_name} has lowered eyelids and a small downturned mouth; "
                f"{waddle_name} has downcast eyes and a visibly drooping, close-to-the-friend posture. Preserve "
                "Waddle Dee's familiar simple face without adding human eyebrows or forcing a mouth. Keep tears only if the held pose names them; do not force a smile or cheerful recovery."
            )
        else:
            mood_detail = (
                "Show source-honest sadness through downcast eyes, lowered eyelids, a downturned mouth only where it fits the "
                "character's face design, and slumped shoulders. Keep tears only if the held pose names them; do not force a smile or cheerful recovery."
            )
    elif emotion == "tenderness":
        if kirby_name and waddle_name:
            mood_detail = (
                f"Show tenderness through softened eyes and a small content smile on {kirby_name}; {waddle_name} answers with "
                "soft eyes, rosy cheeks, and a gentle lean against the friend. Preserve Waddle Dee's familiar simple face "
                "without adding human eyebrows or forcing a mouth. Keep the named reciprocal gesture; avoid a broad grin or invented prop."
            )
        elif len(mood_subjects) >= 2:
            mood_detail = (
                "Show tenderness through softened attentive expressions and the specific reciprocal gesture already named in "
                "the held pose. Preserve each character's face design and named body positions; do not invent contact, a prop, or a broad grin."
            )
        else:
            mood_detail = (
                "For this solo character, show tenderness only through softened attentive eyes and the named posture. Preserve "
                "its face design; add no second person, unseen reciprocal gesture, contact, prop, or broad grin."
            )
    elif emotion == "curiosity":
        if kirby_name and waddle_name:
            mood_detail = (
                f"Make curiosity readable at a glance: {kirby_name} has wide bright eyes and lifted cheeks. Draw its tiny nose "
                "above a separate, clearly open dark O-mouth roughly as tall as one blue eye; keep visible space between nose and "
                "mouth so the opening reads as an expression, not a dot or smile line. Leave the whole "
                "mouth unobstructed. Preserve the exact body pose named in Held final pose and keep both eye-lines on its named "
                "story event; do not add any contact or gesture beyond the pose named there. "
                f"{waddle_name} shows curiosity through bright attentive eyes and lifted cheeks while "
                "keeping its familiar simple face; include only a mouth detail named in Held final pose, without human eyebrows "
                "or an invented expression."
            )
        elif waddle_name:
            mood_detail = (
                f"Make curiosity readable on {waddle_name} through bright attentive eyes, rosy cheeks, a head tilt, and a "
                "forward lean with lifted hands. Preserve its familiar simple face without adding human eyebrows or a broad grin; "
                "direct its gaze to the named event."
            )
        elif len(mood_subjects) >= 2:
            mood_detail = (
                f"Make curiosity visible on both named faces: {mood_subjects[0]} has wide sparkling eyes and a clearly open "
                f"O-shaped mouth; {mood_subjects[1]} has bright attentive eyes, lifted cheeks, and a distinct forward lean or "
                "small lifted-hand reaction. Avoid angry furrowed brows; direct both gazes to the named event."
            )
        else:
            mood_detail = (
                "Make curiosity visible with wide sparkling eyes, lifted cheeks, and a clearly open O-shaped mouth where it fits "
                "the character's face design; tilt the head or lean toward the named event. Avoid angry furrowed brows."
            )
    elif emotion in {"awe", "concern", "tension", "solemnity", "relief"}:
        mood_detail = {
            "awe": (
                "Keep the character small against a spacious, source-true environment; show wonder through a lifted gaze and "
                "quiet open posture, with scale and light carrying the feeling. Do not invent spectacle or a comic reaction."
            ),
            "concern": (
                "Use a restrained, attentive expression and grounded posture; let the named distance or supportive closeness "
                "show care. Add no panic, forced smile, tears, or unreported person in danger."
            ),
            "tension": (
                "Hold the character in a still, attentive pose with a steady gaze and slight forward lean; use environmental "
                "shadow or negative space to carry uncertainty. Add no frantic action, violence, or comic surprise."
            ),
            "solemnity": (
                "Use a quiet, composed posture and a restrained gaze; let open space, subdued color, and soft directional light "
                "carry the weight. Do not force tears, a smile, or a dramatic collapse."
            ),
            "relief": (
                "Show a small easing of the shoulders and a softened, attentive gaze; keep relief restrained and do not imply "
                "the situation is resolved beyond what the source reports."
            ),
        }[emotion]
    elif "kirby" in character.casefold() or "bandana waddle dee" in character.casefold():
        mood_detail = "Use readable faces and active posture; keep the story's emotion honest and never force a smile."
    append_labeled_detail("Mood", mood_detail)
    parts.append(camera_detail)
    parts.append(
        "Only the selected cast are characters; keep props inanimate. Preserve each character's supplied appearance "
        "and face design; no unlisted hats or accessories."
    )
    world_visual_language = str(world.get("visual_language") or "").strip()
    normalized_style = style.strip()
    if normalized_style:
        append_labeled_detail("Visual style", normalized_style)
        if world_visual_language and world_visual_language.casefold() != normalized_style.casefold():
            append_labeled_detail("Story-specific art direction", world_visual_language)
    elif world_visual_language:
        append_labeled_detail("Visual style", world_visual_language)
    setting = str(world.get("setting") or "").strip()
    append_labeled_detail("Setting", setting)
    integration = " ".join(str(news_trace.get("integration") or "").split()).strip()
    source_limit = " ".join(str(news_trace.get("source_limit") or "").split()).strip()
    if visual_translation:
        append_labeled_detail("Source-to-character visual thesis", visual_translation)
    if integration:
        append_labeled_detail("Character's role in the visual thesis", integration)
    if source_limit:
        append_labeled_detail("Fictional-scene boundary", source_limit)
    if source_context_text.strip():
        parts.append(
            "News visual relationship: make the selected news mechanism part of the main scene the character occupies, "
            "acts within, or visibly responds to; do not pose the character beside a separate news icon. Preserve the "
            "reported trigger, actor, and cause in their actual order. Never turn a language or policy trigger into an "
            "invented numeric code, keypad, or manual button press. If the reported change is automatic, show it acting "
            "on its own and the character responding without causing it. Keep the source mechanism and the character's "
            "readable face in the same focal composition. Use one coherent medium, a story-specific palette and camera, "
            "layered depth, and one article-specific physical relationship; let the profile supply texture while the article "
            "sets palette, light, and composition. The central image should encode this article's cause and reveal rather than "
            "merely label its topic. When a platform or default drives a change across many endpoints, show that source-owned "
            "change spreading across a connected environment; the character witnesses it instead of operating a control."
        )
    if is_human_interest:
        parts.append(
            "Human-interest dignity: for stories about disability, illness, caregiving, poverty, or trauma, do not represent "
            "people receiving care as animals, monsters, props, or cute-character stand-ins. Show only source-supported "
            "actions and outcomes; add no invented client behavior, body condition, visit count, or timeline. Let the "
            "character witness the helper's documented action or represent that helper in a clearly fictional analogy."
        )
        if has_repeated_presence:
            parts.append(
                "This source says progress followed recurring presence: do not suggest one visit or a short wait caused "
                "acceptance. Keep the opening outcome unresolved and show only the source-grounded evidence of sustained "
                "effort selected by this story; do not prescribe a spatial motif or invent a recipient response."
            )
    character_names = [*subjects, *(name.strip() for name in character.split(",") if name.strip())]
    normalized_character_names = [name.casefold() for name in character_names if name]
    source_context_known = bool(source_context_text.strip())
    term_aliases = {
        "conversion": "convert",
        "conversions": "convert",
        "converted": "convert",
        "converting": "convert",
        "converts": "convert",
        "transform": "convert",
        "transformed": "convert",
        "transforming": "convert",
        "transformation": "convert",
        "transformations": "convert",
        "transforms": "convert",
    }

    def canonical_terms(value: str) -> set[str]:
        # Treat hyphenated forms like "route-update" as the same concepts as
        # the source's "route update" wording so article anchors can match.
        tokens = (term for term in re.findall(r"\w+", value.casefold()) if len(term) > 2)
        return {
            term_aliases.get(term, term[:-1] if term.endswith("s") and len(term) > 4 else term)
            for term in tokens
        }

    source_terms = canonical_terms(source_context_text)
    non_news_visual_terms = {
        "background", "color", "colors", "colour", "colours", "composition", "detail", "details",
        "expressive", "foreground", "layered", "light", "lighting", "linework", "paper", "palette",
        "pastel", "silhouette", "texture", "visual", "warm", "watercolor", "watercolour",
    }
    visual_candidates: list[tuple[int, int, int, str]] = []
    for index, raw_anchor in enumerate(anchors):
        anchor = " ".join(str(raw_anchor or "").split()).strip()
        if not anchor or len(anchor) > 140:
            continue
        if any(name in anchor.casefold() for name in normalized_character_names):
            continue
        terms = canonical_terms(anchor)
        if terms and terms.issubset(non_news_visual_terms):
            continue
        source_score = sum(1 for term in terms if term in source_terms)
        if source_context_known and source_score == 0:
            continue
        frame_score = sum(1 for term in terms if term in frame_text)
        visual_candidates.append((source_score, frame_score, -index, anchor))
    if visual_candidates:
        _, _, _, anchor = max(visual_candidates)
        is_star_cue = re.search(r"\bstars?\b", anchor, re.IGNORECASE) is not None
        if is_star_cue and not re.search(r"\bstar\s+icon\b", anchor, re.IGNORECASE):
            anchor = re.sub(r"\bstar\b", "star icon", anchor, count=1, flags=re.IGNORECASE)
        anchor_terms = canonical_terms(anchor)
        frame_terms = canonical_terms(frame_text)
        cue_terms = anchor_terms - non_news_visual_terms
        cue_already_present = bool(cue_terms.intersection(frame_terms))
        if cue_already_present:
            cue_detail = (
                f"News visual cue: {anchor} is part of the main action; "
                "render it distinctly from ordinary set dressing with a recognizable silhouette, pattern, or color contrast. "
                "Preserve its described relationship to the character; do not omit it or replace it with a generic lookalike."
            )
            cue_position = next(
                (index for index, part in enumerate(parts) if part.startswith("Visual identity:")),
                next(index for index, part in enumerate(parts) if part.startswith("Camera:")),
            )
            parts.insert(cue_position, cue_detail)
        else:
            if is_product_news:
                parts.append(
                    f"News visual cue: {anchor}, once as the single unbranded analogy integrated into the main cause-and-effect; "
                    "show how the selected character acts on it or responds to its reported change, and keep both faces unobstructed."
                )
            else:
                parts.append(
                    f"News visual cue: {anchor}, once as part of the main environment, action, or visible consequence; "
                    "integrate it with the selected character's action or response instead of placing it as a separate background icon."
                )
    contact_terms = (
        "觸碰", "接觸", "按壓", "擦拭", "擦", "握住", "拍", "戳",
    )
    contact_pattern = re.compile(
        r"\b(?:touch\w*|contact\w*|press\w*|wipe\w*|rub\w*|grasp\w*|grip\w*|tap\w*|nudge\w*|poke\w*|scrub\w*|brush\w*)\b"
        r"|\bagainst\b|"
        + "|".join(re.escape(term) for term in contact_terms),
        re.IGNORECASE,
    )
    tool_pattern = re.compile(
        r"\b(?:tool|spear|brush|spoon|fork|knife|chopstick|stick|wand|pole|bat|pencil|pen|cloth|towel|tissue|utensil|sword|staff)\b",
        re.IGNORECASE,
    )
    active_tool_contact_pattern = re.compile(
        r"\b(?:touch\w*|contact\w*|press\w*|wipe\w*|rub\w*|grasp\w*|grip\w*|tap\w*|nudge\w*|poke\w*|scrub\w*|brush\w*|catch\w*)\b",
        re.IGNORECASE,
    )
    tool_tip_against_pattern = re.compile(
        r"\b(?:tool|spear|brush|spoon|fork|knife|chopstick|stick|wand|pole|bat|pencil|pen|cloth|towel|tissue|utensil|sword|staff)\b"
        r"[^.!?;]{0,24}\b(?:tip|end|butt)\b[^.!?;]{0,28}\bagainst\b",
        re.IGNORECASE,
    )
    has_contact = contact_pattern.search(frame_text) is not None
    clauses = re.split(r"[.!?;]+", frame_text)
    has_named_tool_contact = False
    for clause in clauses:
        tool_matches = list(tool_pattern.finditer(clause))
        if not tool_matches:
            continue
        if tool_tip_against_pattern.search(clause):
            has_named_tool_contact = True
            break
        action_matches = list(active_tool_contact_pattern.finditer(clause))
        if any(
            0 <= action.start() - tool.end() <= 45 or 0 <= tool.start() - action.end() <= 45
            for tool in tool_matches
            for action in action_matches
        ):
            has_named_tool_contact = True
            break
    if has_contact:
        if has_named_tool_contact:
            parts.append("Contact: keep the named tool in hand with its working end on the exact target.")
    appliance_terms = (
        "appliance", "microwave", "oven", "interior", "cavity", "container", "微波爐", "烤箱", "內壁", "容器",
    )
    if any(term in frame_text for term in appliance_terms):
        parts.append("For an appliance/container action, only the named hand and tool enter; keep the character outside.")
    parts.append(
        "Opening cold open: show the selected lead character clearly performing the reported role or responding to the "
        "article-specific mechanism in the same thumbnail-readable composition. Do not let the environment-only cue carry "
        "the frame or delay the character until a later shot. Freeze the clearest source-specific tension before the later payoff."
    )
    parts.append(
        "Keep characters recognizable. No promotional packaging, extra characters, readable text, pseudo-writing, interface, or logo; "
        "keep the story's single news analogy visible and unbranded."
    )
    return " ".join(parts)
