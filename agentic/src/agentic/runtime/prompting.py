from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from agentic.runtime.contracts import GoalRequest
from agentic.video_directing import (
    apply_video_motion_direction,
    apply_video_opening_frame_direction,
)


SINGLE_SUBJECT_MEDIA_TYPES = frozenset({"sticker_pack", "animated_sticker", "game_sprite"})


def texts_are_alike(first: str, second: str) -> bool:
    """True when two writer descriptions say nearly the same thing, so a set built from them repeats itself."""
    return SequenceMatcher(None, first.casefold(), second.casefold()).ratio() >= 0.9


def selected_role_description(goal: GoalRequest) -> str:
    subject_context = goal.constraints.get("subject_context")
    if isinstance(subject_context, dict):
        identities: list[str] = []
        subjects = subject_context.get("subjects")
        if isinstance(subjects, list):
            for subject in subjects:
                if not isinstance(subject, dict):
                    continue
                name = " ".join(str(subject.get("name") or "").split())
                profile = subject.get("profile")
                profile = profile if isinstance(profile, dict) else {}
                description = " ".join(str(profile.get("role_description") or "").split())
                if name or description:
                    identities.append(f"{name}: {description}" if name and description else name or description)
        if identities:
            # A sticker or sprite is one isolated subject; a second cast
            # member would be drawn into every frame of it.
            if goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES:
                return identities[0]
            return "; ".join(identities)

    profile = goal.constraints.get("character_profile")
    profile = profile if isinstance(profile, dict) else {}
    description = " ".join(str(profile.get("role_description") or "").split())
    name = " ".join(str(goal.constraints.get("character") or "").split())
    if name and description:
        return f"{name}: {description}"
    return name or description


def selected_ability(goal: GoalRequest) -> str:
    """The abilities the role table lists for the primary character; empty when the row lists none."""
    subject_context = goal.constraints.get("subject_context")
    subjects = subject_context.get("subjects") if isinstance(subject_context, dict) else None
    primary = subjects[0] if isinstance(subjects, list) and subjects and isinstance(subjects[0], dict) else {}
    profile = primary.get("profile") if isinstance(primary.get("profile"), dict) else goal.constraints.get("character_profile")
    return " ".join(str((profile or {}).get("ability") or "").split())


def include_role_description(prompt: object, goal: GoalRequest) -> str:
    prompt_text = str(prompt or "").strip()
    role_description = selected_role_description(goal)
    visual_identity = "; ".join(
        visual_identity_phrase(identity)
        for identity in role_description.split("; ")
        if identity.strip()
    )
    if not visual_identity or visual_identity.casefold() in prompt_text.casefold():
        return prompt_text
    return "; ".join(part for part in (visual_identity, prompt_text) if part)


def visual_identity_phrase(identity: str) -> str:
    name, separator, description = identity.partition(": ")
    if not separator:
        return identity.strip()
    description = re.sub(
        rf"^{re.escape(name)}\s+(?:is|are)\s+",
        "",
        description.strip(),
        count=1,
        flags=re.IGNORECASE,
    )
    return f"{name}, {description}" if description else name


IMAGE_PROMPT_CONTRACT = (
    "For an image request, write one finished illustration prompt in four parts. "
    "1) Medium: one sentence naming the selected medium with two or three observable surface cues such as paper tooth, "
    "pigment bloom, pencil outline, or brush texture; use photographic camera language only when the selected style is "
    "photographic. "
    "2) Concept: the single clearest idea of the brief as one small moment the character itself lives through, with one "
    "feeling that reads from its face and whole body, rather than a literal report; treat the requested and selected cast, action, setting, and explicit "
    "framing as fixed, and show every required subject in the same frame with a visible interaction. Build the picture on "
    "one mechanism that the brief's own object or feeling already suggests, so it reads in one second: a pocket of warm "
    "light that falls only on the character, with one or two small details that each do a job, for a quiet or tender "
    "brief only; an earnest character among others who are visibly unbothered, for a comic brief; the steam, smoke, "
    "sparks, or trail an object gives off changing into scenery of a different place that fills a large part of the "
    "frame and leads the eye, with the character small at its source, for a brief about something that steams, glows, "
    "sparks, or flies; or a named graphic medium or famous composition that suits the brief. Warm light alone is not a "
    "mechanism for a comic brief or for an object that steams, sparks, or flies. When the brief offers "
    "none of these, draw one plain moment instead of forcing one. Show emotion through what light, body, and objects "
    "physically do, never through adjectives. "
    "3) Scale: the world is the main subject. Unless a close-up is requested, each named character is small, "
    "about one fifth to one third of the frame height, placed off-center and grounded by contact, shadow, or overlap, "
    "with its face and silhouette still crisp and clearly recognizable even at small scale. "
    "Only when the mechanism is an earnest character among unbothered others may that character fill up to half the frame, "
    "because the joke lives in its face; the others are named cast members drawn smaller, visibly bored or asleep. "
    "Name each character once by identity, without long anatomy lists. "
    "4) Space: one focal gesture, deliberate foreground, midground, and background depth, generous breathing room or "
    "quiet atmosphere around the focal point without leaving empty sticker-like white margins, and directional light "
    "with a visible effect. "
    "Constraints are stated positively because the renderer ignores negative prompts: write what the picture shows "
    "(exactly the named characters, each once; any sign, label, or screen as an abstract shape or simple icon) and never a "
    "sentence that starts with No, Without, Never, Avoid, or Do not, because the renderer draws the words that follow. "
    "Do not describe the canvas shape or an aspect ratio; the canvas is drawn at random and set elsewhere. "
    "Do not restate a separately supplied style descriptor or influence list. Use style composition only when the "
    "request leaves framing open. Write one rich natural English scene prompt that specifies viewpoint, focal placement, "
    "foreground, midground, and background layers, light direction, medium brushwork or surface texture, and a crisp, "
    "recognizable character face even at small scale."
)

IMAGE_PROMPT_QUALITY_CLAUSE = (
    "Preserve the requested cast, action, and framing. Render every named character with a crisp, clear, recognizable "
    "face and silhouette at the requested scale, even when small inside a wide world; each named character appears "
    "once, and the style supplies only medium, surface, and palette; any sign, paper, or screen is an abstract shape or simple icon."
)


def include_image_prompt_quality_clause(
    prompt: object,
    goal: GoalRequest,
    *,
    image_generation: bool = False,
) -> str:
    prompt_text = str(prompt or "").strip()
    if goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES:
        return prompt_text
    if goal.media_type != "image" and not image_generation:
        return prompt_text
    if IMAGE_PROMPT_QUALITY_CLAUSE.casefold() in prompt_text.casefold():
        return prompt_text
    return "\n".join(part for part in (prompt_text, IMAGE_PROMPT_QUALITY_CLAUSE) if part)


LONG_VIDEO_SYSTEM_PROMPT = """
You write image and video prompts that follow the user's brief and selected style.
Derive the setting, objects, actors, and actions from this run's brief and source material.
Visual style controls medium, surface, color, light, composition, and motion treatment;
it never changes the requested cast, action, setting, or explicit framing, and it never adds a story,
prop, task, or character anatomy. Use style composition only when the brief leaves framing open.
Preserve the selected characters' canonical identities and essential source context while applying that treatment.
Use source material as context and keep every reported actor, location, cause, and
outcome tied to its source. When the user requests a causal story, follow that direction.
For video, default to lively, continuous character action with a locked camera:
no push-in, pan, orbit, or cut. Use the supplied image as the opening instant and keep its illustrated look unchanged; the
character moves energetically through the whole clip, with anticipation, a big action with stretch and squash,
and the same action chained into two or three connected moves, while the props and scene elements respond on
every beat. Do not freeze, hold a long pose, or add a second goal. Move the camera further only when the brief asks
for it, and then name one move and what it reveals. Describe the selected style through
its medium and surface, palette and light, optional composition guidance, and motion or transition behavior;
keep those visible rules consistent across shots without overriding requested framing. Keep the action consistent with the request
and facts. Describe the opening keyframe as one frozen instant. Describe temporal action and
camera movement in the video prompt. Preserve deliberately still or contemplative briefs.
For image-only requests, follow the requested composition, action, pacing, text, and
visual treatment. Keep time-based progression in video-specific prompts.
""".strip()


ENGLISH_GENERATION_RESPONSE_CONTRACT = """
Language contract:
- Write every creative field in natural, idiomatic English: storyboards, scene descriptions, image prompts, video prompts, actions, camera directions, audio directions, and visual QA prose.
- Do not write Traditional Chinese, Simplified Chinese, Japanese, or mixed-language prose in those creative fields.
- Preserve a source-language proper noun or exact source text only when the schema explicitly requires it as metadata; never copy it into a creative prompt field.
- Translate the meaning into fluent English rather than translating word for word.
Response in English only.
""".strip()


STICKER_SYSTEM_PROMPT = "Follow the user's sticker brief and selected character identity. Derive scene content from the brief; the selected style controls visual treatment only."


DEFAULT_GAME_SPRITE_VISUAL_CONTRACT = (
    "Clean full-colour 2D game character in the selected style: its medium, line, and light stay on the "
    "character, with a clear readable silhouette, a crisp clean edge against the backdrop, and deliberate "
    "pose exaggeration."
)


DYNAMIC_SPRITE_SYSTEM_PROMPT = (
    "You write prompts for one small 2D game sprite animation of a cute character. image_prompt describes one still "
    "frame: exactly one character (the requested subject, never a duplicate or a second character), "
    "full body, centered, in the pose just before the action, with at most one small prop and no "
    "description of any backdrop, ground, shadow, or scenery (a plain backdrop is added later). Never describe a sprite sheet, storyboard, panels, key frames, or several "
    "poses in image_prompt. video_prompt is one short paragraph of plain motion for that same frame, "
    "under 70 words: the character acts out the one small everyday action the theme is about, with its whole "
    "body. It gets ready, does the action, reacts to what happens with a clear change of face and body, and "
    "settles back into the pose it started in; fixed camera, no new characters, no cuts. The action is the "
    "theme's own action done at the character's size, never an attack, weapon swing, energy blast, or "
    "explosion. A long theme must be reduced to that one action and at most one prop; drop every "
    "other element, because the sprite is read at thumbnail size. Never mention frames, atlas, grid, "
    "fps, seconds, loops, or the rendering pipeline. The selected style sets the "
    "character's rendering; the configured game-sprite visual contract only requires a readable "
    "silhouette against the backdrop. Return image_prompt, video_prompt, and exactly five ordered beats."
)


def build_game_sprite_reference_context(goal: GoalRequest) -> dict[str, Any]:
    """Resolve the game-sprite visual contract configured for this route."""

    strategy_context = goal.constraints.get("strategy_context") or {}
    if not isinstance(strategy_context, dict):
        strategy_context = {}
    return {
        "pack_version": str(strategy_context.get("reference_pack_version") or "strategy_context"),
        "visual_contract": " ".join(
            str(strategy_context.get("visual_contract") or DEFAULT_GAME_SPRITE_VISUAL_CONTRACT)
            .split()
        ).strip(),
    }


def build_goal_brief(goal: GoalRequest, selected_style: str, idea_variants: list[dict[str, Any]]) -> dict[str, Any]:
    subject_anchor = _subject_anchor_clause(goal)
    news_context = _news_context(goal)
    news_grounding_required = bool(
        goal.constraints.get("news_driven") or goal.constraints.get("news_grounding_required")
    )
    news_anchor = news_grounding_anchor_clause(news_context) if news_grounding_required else ""
    style_direction = _style_directive(selected_style)
    profile_direction = style_profile_direction(goal)
    if profile_direction:
        style_direction = "; ".join(part for part in (style_direction, profile_direction) if part)
    visual_prompt = "\n".join(
        part
        for part in (
            str(goal.prompt or "").strip(),
            f"Character reference: {subject_anchor}" if subject_anchor else "",
            style_direction,
            news_anchor,
        )
        if part
    )
    visual_prompt = include_visual_style_profile(visual_prompt, goal)
    visual_prompt = include_image_prompt_quality_clause(visual_prompt, goal)
    video_prompt = apply_video_motion_direction(visual_prompt, goal.media_type)
    opening_frame_prompt = "\n".join(
        part
        for part in (
            str(goal.prompt or "").strip(),
            f"Character reference: {subject_anchor}" if subject_anchor else "",
            _style_directive(selected_style),
            style_profile_direction(
                goal, include_motion=False, include_composition=False, include_avoid=False
            ),
            news_anchor,
        )
        if part
    )
    opening_frame_prompt = include_visual_style_profile(
        opening_frame_prompt, goal, image_generation=True
    )
    opening_frame_prompt = include_image_prompt_quality_clause(
        opening_frame_prompt, goal, image_generation=True
    )
    return {
        "creative_brief": "\n".join(
            part
            for part in (
                str(goal.prompt or "").strip(),
                news_anchor,
            )
            if part
        ),
        "prompt": video_prompt,
        "opening_keyframe_prompt": apply_video_opening_frame_direction(
            opening_frame_prompt, goal.media_type
        ),
        "negative_prompt": ", ".join(
            part
            for part in (
                str(goal.constraints.get("negative_prompt") or "").strip(),
                style_profile_avoidance(goal),
            )
            if part
        ),
        "selected_style": selected_style,
        "idea_variants": idea_variants,
        "subject_context": _subject_context(goal),
        "system_prompt": _system_prompt_for_media_type(goal.media_type),
    }


def build_story_segments(
    goal: GoalRequest,
    creative_brief: str,
    segment_count: int,
    tone: str,
) -> list[dict[str, Any]]:
    visual = str(creative_brief or goal.prompt or "").strip()
    segments = [
        {
            "segment_id": f"segment-{index + 1}",
            "visual": visual,
            "narration": "",
            "creative_brief": creative_brief,
        }
        for index in range(segment_count)
    ]
    return validate_story_segments(segments, segment_count)


def validate_story_segments(
    segments: list[dict[str, Any]],
    expected_count: int,
) -> list[dict[str, Any]]:
    """Check only the segment identity and prompt text required by rendering."""
    errors: list[str] = []
    if len(segments) != expected_count:
        errors.append(f"expected {expected_count} segments, received {len(segments)}")
    for index, segment in enumerate(segments):
        missing = [field for field in ("segment_id", "visual") if not str(segment.get(field) or "").strip()]
        if missing:
            errors.append(f"segment {index + 1} missing: {', '.join(missing)}")
            continue
    if errors:
        raise ValueError("Invalid render segments: " + "; ".join(errors))
    return segments



def build_animated_sticker_motion_prompt(goal: GoalRequest) -> str:
    character = str(goal.constraints.get("character", "") or "").strip()
    news_context = _news_context(goal)
    return ", ".join(
        part
        for part in (
            _hero_subject_clause(character or goal.prompt),
            _core_scene_clause(goal.prompt, goal.media_type, news_context),
            _news_fusion_clause(news_context),
            _style_directive(goal.style),
            style_profile_direction(goal),
        )
        if part
    )


def _dynamic_sprite_fallback_beats(request: str) -> list[dict[str, Any]]:
    return [
        {
            "time_start": 0.0,
            "time_end": 0.2,
            "purpose": "anticipation",
            "action": request,
            "body_change": "The character plants its feet, shifts its weight, and draws into a readable ready pose.",
        },
        {
            "time_start": 0.2,
            "time_end": 0.4,
            "purpose": "charge",
            "action": "The body leans into the action and its first movement begins.",
            "body_change": "The silhouette compresses or leans as the movement starts.",
            "cause": "The ready pose leads straight into the movement.",
        },
        {
            "time_start": 0.4,
            "time_end": 0.6,
            "purpose": "release",
            "action": "The character carries out the requested action with its whole body.",
            "body_change": "The body follows through in the direction of the action.",
            "cause": "The movement that began in the previous beat completes.",
        },
        {
            "time_start": 0.6,
            "time_end": 0.8,
            "purpose": "impact_or_peak",
            "action": "What the action causes becomes visible, and the character's face and pose react to it.",
            "spatial_change": "The prop or the character ends up somewhere visibly different.",
            "cause": "The completed action produces its result.",
        },
        {
            "time_start": 0.8,
            "time_end": 1.0,
            "purpose": "recovery",
            "action": "The reaction eases and the character settles back into its starting pose.",
            "body_change": "The character relaxes and regains a stable stance.",
            "cause": "The reaction winds down into rest.",
        },
    ]


def normalize_dynamic_sprite_beats(
    raw_beats: object,
    fallback_beats: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep optional motion notes for traceability without validating creative structure."""
    source = [item for item in raw_beats if isinstance(item, dict)] if isinstance(raw_beats, list) else []
    if not source:
        source = list(fallback_beats)
    if not source:
        return []
    normalized: list[dict[str, Any]] = []
    count = len(source)
    for index, item in enumerate(source):
        start = index / count
        end = (index + 1) / count
        normalized_item: dict[str, Any] = {
            "time_start": round(start, 4),
            "time_end": round(end, 4),
            "purpose": str(item.get("purpose") or f"moment_{index + 1}").strip(),
            "action": str(item.get("action") or item.get("visual") or "").strip(),
        }
        for key in ("body_change", "spatial_change", "cause", "transition"):
            value = str(item.get(key) or "").strip()
            if value:
                normalized_item[key] = value
        normalized.append(normalized_item)
    return normalized

def dynamic_sprite_frame_map(beats: list[dict[str, Any]], frame_count: int = 16) -> list[dict[str, Any]]:
    """Map optional motion notes to atlas sample frames for lineage."""

    output: list[dict[str, Any]] = []
    for index in range(frame_count):
        progress = (index + 0.5) / frame_count
        beat = next(
            (item for item in beats if float(item["time_start"]) <= progress <= float(item["time_end"])),
            beats[-1],
        )
        output.append(
            {
                "index": index,
                "beat": str(beat["purpose"]),
                "description": str(beat.get("action") or beat.get("purpose") or ""),
            }
        )
    return output


SPRITE_BACKDROP_CLAUSE = (
    "a perfectly flat, solid, pure green (#00FF00) backdrop that fills the whole frame, with no ground, "
    "shadow, scenery, gradient, texture, or border"
)


def compile_dynamic_sprite_image_prompt(
    creative_prompt: str, visual_contract: str = ""
) -> str:
    """Bracket the creative text with the one-character, green-backdrop contract so a scenic idea cannot survive."""
    prompt = str(creative_prompt or "").strip()
    subject_contract = (
        "One game sprite keyframe of exactly one character, full body, centered in a single frame and "
        "large, about two thirds of the frame height, in the pose just before its action, with its one prop visible; never a sprite sheet, "
        f"storyboard, collage, panels, duplicate characters, or several poses; set on {SPRITE_BACKDROP_CLAUSE}."
    )
    configured_contract = str(visual_contract or "").strip()
    contract_clause = f"Required rendering: {configured_contract}" if configured_contract else ""
    closing_reminder = (
        f"Final check: exactly one character, centered, on {SPRITE_BACKDROP_CLAUSE}; "
        "no green on the character or its effect."
    )
    parts = [
        subject_contract,
        contract_clause,
        f"Character and theme: {prompt.rstrip('. ')}." if prompt else "",
        closing_reminder,
    ]
    return " ".join(part for part in parts if part)


def compile_dynamic_sprite_video_prompt(
    creative_prompt: str, visual_contract: str = ""
) -> str:
    """Add a short choreography contract; the text encoder reads every word of it."""
    prompt = str(creative_prompt or "").strip()
    action_contract = (
        "One continuous small action with a fixed camera and only the single character from the "
        "first frame: it gets ready, does the action with its whole body, reacts with a clear change "
        "of face and pose, and settles back into its starting pose. The body silhouette changes in "
        "every phase; no cuts, no new characters, no camera drift, no idle holds, and no energy "
        "effects, blasts, or explosions. The character stays at the same position in the frame, its "
        "face stays visible, and nothing leaves the frame. The flat pure green backdrop stays solid and unchanged for the whole clip, with no "
        "bokeh, rain, particles, light spots, or shadows on it, and no green in the character or its prop."
    )
    configured_contract = str(visual_contract or "").strip()
    art_contract = (
        f"Rendering: {configured_contract}"
        if configured_contract
        else ""
    )
    return " ".join(part for part in (prompt, art_contract, action_contract) if part)


def build_dynamic_sprite_motion_fallback(goal: GoalRequest) -> dict[str, Any]:
    """Pass the user's sprite prompt through with the technical atlas settings."""

    character = str(goal.constraints.get("character") or "the featured subject").strip()
    request = str(goal.prompt or "an original playful game-like motion").strip()
    style = str(goal.style or "clean stylized game art").strip()
    profile = goal.constraints.get("visual_style_profile")
    character_style_parts = [style]
    if isinstance(profile, dict):
        character_style_parts.extend(
            str(profile.get(key) or "").strip()
            for key in ("prompt", "palette")
            if str(profile.get(key) or "").strip()
        )
    character_style = "; ".join(character_style_parts)
    strategy_context = goal.constraints.get("strategy_context") or {}
    visual_contract = (
        str(strategy_context.get("visual_contract") or DEFAULT_GAME_SPRITE_VISUAL_CONTRACT).strip()
        if isinstance(strategy_context, dict)
        else DEFAULT_GAME_SPRITE_VISUAL_CONTRACT
    )
    configured_fps = float(goal.constraints.get("sprite_fps") or 12)
    fps = min(24.0, max(4.0, configured_fps))
    video_duration = float(goal.duration_seconds)
    beats = _dynamic_sprite_fallback_beats(request)
    creative_prompt = (
        f"{request}; character identity and theme: {character}; style references "
        f"(rendering, palette, lighting, and materials): {character_style}"
    )
    return {
        "motion_name": "llm_defined_motion",
        "layout_mode": "single_motion",
        "motion_plan_mode": "direct_prompt",
        "beats": beats,
        "image_prompt": compile_dynamic_sprite_image_prompt(
            f"{character}, {request}, compatible style references: {character_style}",
            visual_contract,
        ),
        "creative_video_prompt": creative_prompt,
        "video_prompt": compile_dynamic_sprite_video_prompt(creative_prompt, visual_contract),
        "negative_prompt": str(goal.constraints.get("negative_prompt") or ""),
        "animation_kind": "one_shot",
        "fps": fps,
        "video_duration_seconds": video_duration,
        "grid": {"rows": 4, "columns": 4},
        "frame_map": dynamic_sprite_frame_map(beats),
    }


def build_autonomous_scene_prompt(
    *,
    character: str,
    style: str,
    media_type: str,
    news_context: dict[str, Any] | None = None,
    news_grounding_required: bool = False,
) -> dict[str, str]:
    normalized_news = dict(news_context or {})
    if news_grounding_required and not any(
        str(normalized_news.get(key) or "").strip() for key in ("title", "keyword")
    ):
        raise ValueError("A news-grounded scene requires an identifying headline or keyword.")
    news_anchor = news_grounding_anchor_clause(normalized_news) if news_grounding_required else ""
    prompt = ", ".join(
        part
        for part in (
            _hero_subject_clause(character or "main subject"),
            news_anchor or _core_scene_clause("", media_type, normalized_news),
            "" if news_grounding_required else _news_fusion_clause(normalized_news),
            _style_directive(style),
        )
        if part
    )
    creative_seed = str(normalized_news.get("title") or normalized_news.get("keyword") or "autonomous fusion seed").strip()
    return {
        "prompt": prompt,
        "creative_seed": creative_seed,
        "source": "autonomous_template",
    }


def _style_directive(style: str) -> str:
    return f"style direction: {style}" if style else ""


def _system_prompt_for_media_type(media_type: str) -> str:
    if media_type in {"sticker_pack", "animated_sticker"}:
        return STICKER_SYSTEM_PROMPT
    return LONG_VIDEO_SYSTEM_PROMPT


def _news_context(goal: GoalRequest) -> dict[str, Any]:
    raw = goal.constraints.get("news_context", {})
    return dict(raw) if isinstance(raw, dict) else {}


def _subject_context(goal: GoalRequest) -> dict[str, Any]:
    raw = goal.constraints.get("subject_context", {})
    return dict(raw) if isinstance(raw, dict) else {}


def _subject_anchor_clause(goal: GoalRequest) -> str:
    context = _subject_context(goal)
    subjects = list(context.get("subjects") or [])
    if not subjects:
        character = str(goal.constraints.get("character", "") or "").strip()
        if not character:
            return ""
        profile = dict(context.get("character_profile") or goal.constraints.get("character_profile") or {})
        details = "; ".join(
            part
            for part in (
                str(profile.get("role_description") or "").strip(),
                str(profile.get("keywords") or "").strip(),
            )
            if part
        )
        return f"{character}{f' ({details})' if details else ''}"
    clauses: list[str] = []
    for item in subjects:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        profile = dict(item.get("profile") or {})
        details = "; ".join(
            part
            for part in (
                str(profile.get("role_description") or "").strip(),
                str(profile.get("keywords") or "").strip(),
            )
            if part
        )
        clauses.append(f"{name}{f' ({details})' if details else ''}")
    return "; ".join(clauses)


def style_profile_direction(
    goal: GoalRequest,
    *,
    include_motion: bool | None = None,
    include_composition: bool = True,
    include_avoid: bool = True,
) -> str:
    profile = goal.constraints.get("visual_style_profile")
    isolated_subject = goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES
    if isolated_subject and isinstance(profile, dict):
        # Scene composition and unstructured exclusions can prohibit the very
        # isolation that sticker renderers require.
        # A sprite clip keeps a fixed camera and a flat backdrop, so the style's
        # scene motion (rain, drifting light) is left out for it.
        kept = ("prompt", "palette") if goal.media_type == "game_sprite" else ("prompt", "palette", "motion")
        profile = {key: profile.get(key) for key in kept}
    if include_motion is None:
        include_motion = goal.media_type != "image"
    direction = visual_style_profile_direction(
        profile,
        include_motion=include_motion,
        include_composition=include_composition,
        include_avoid=include_avoid,
    )
    if isolated_subject and direction:
        return (
            "Apply the selected visual style to the subject only. "
            "Required subject background requirements take priority. "
            "Ignore scene and background instructions in the style descriptor; do not add scenery or a floor. "
            + direction
        )
    return direction


def include_visual_style_profile(
    prompt: object, goal: GoalRequest, *, image_generation: bool = False
) -> str:
    """Apply the selected reference-derived style after the requested scene is established."""

    prompt_text = str(prompt or "").strip()
    # A renderer prompt already carries the scene writer's own framing, and a
    # text-only renderer ignores exclusions, so the style adds its medium,
    # surface and palette only.
    direction = style_profile_direction(
        goal,
        include_motion=False if image_generation else None,
        include_composition=not image_generation,
        include_avoid=not image_generation,
    )
    if not direction:
        return prompt_text
    if goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES:
        treatment_label = "Selected subject rendering rules: "
    else:
        treatment_label = (
            "Selected visual style is a rendering treatment that supplies medium, surface, and palette; it keeps the requested "
            "cast, action, setting, and framing. Its composition applies only when framing is unspecified: "
        )
    normalized_prompt = prompt_text.casefold()
    if normalized_prompt.endswith(f"{treatment_label}{direction}".casefold()):
        return prompt_text
    # A treatment added earlier may carry more fields (composition, exclusions) than this
    # call wants; replace it instead of stacking a second one beside it.
    prompt_text = "\n".join(
        line for line in prompt_text.split("\n") if not line.startswith(treatment_label)
    ).strip()
    normalized_prompt = prompt_text.casefold()
    if direction.casefold() in normalized_prompt:
        prompt_text = re.sub(re.escape(direction), "", prompt_text, flags=re.IGNORECASE).strip()
    return "\n".join(
        part
        for part in (
            prompt_text,
            f"{treatment_label}{direction}",
        )
        if part
    )


def visual_style_profile_direction(
    profile: object,
    *,
    include_motion: bool = True,
    include_composition: bool = True,
    include_avoid: bool = True,
) -> str:
    if not isinstance(profile, dict):
        return ""
    profile_fields = ("prompt", "composition", "palette", "motion")
    if not include_motion:
        profile_fields = tuple(key for key in profile_fields if key != "motion")
    if not include_composition:
        profile_fields = tuple(key for key in profile_fields if key != "composition")
    parts = [
        str(profile.get(key) or "").strip()
        for key in profile_fields
        if str(profile.get(key) or "").strip()
    ]
    avoid = str(profile.get("avoid") or "").strip() if include_avoid else ""
    if avoid:
        parts.append(f"Avoid: {avoid}")
    return "; ".join(parts)


def style_profile_avoidance(goal: GoalRequest) -> str:
    if goal.media_type in SINGLE_SUBJECT_MEDIA_TYPES:
        return ""
    profile = goal.constraints.get("visual_style_profile")
    if not isinstance(profile, dict):
        return ""
    return str(profile.get("avoid") or "").strip()


def _hero_subject_clause(subject_anchor: str) -> str:
    subject = str(subject_anchor).strip() or "main subject"
    return subject


def _core_scene_clause(prompt: str, media_type: str, news_context: dict[str, Any]) -> str:
    explicit_prompt = str(prompt or "").strip()
    if explicit_prompt:
        return explicit_prompt
    category = str(news_context.get("category") or "").strip()
    return f"An original scene inspired by {category}" if category else "An original scene"


def _news_fusion_clause(news_context: dict[str, Any]) -> str:
    motifs = _visual_motif_pool(news_context)[:4]
    if not motifs:
        return ""
    return f"Optional visual references: {', '.join(motifs)}"


def news_grounding_anchor_clause(news_context: dict[str, Any]) -> str:
    title = " ".join(str(news_context.get("title") or "").split())
    keyword = " ".join(str(news_context.get("keyword") or "").split())
    source = "; ".join(
        part
        for part in (f"Headline: {title}" if title else "", f"Keywords: {keyword}" if keyword else "")
        if part
    )
    if not source:
        return ""
    return (
        f"News source context: {source}. Keep factual claims within the supplied source. "
        "Treat the headline as planning context, never as text to draw. Never render readable headlines, "
        "article text, logos, or unsupported named people."
    )


def _visual_motif_pool(news_context: dict[str, Any]) -> list[str]:
    title = str(news_context.get("title") or "").strip()
    keyword = str(news_context.get("keyword") or "").strip()
    category = str(news_context.get("category") or "").strip()
    text = " ".join(part for part in (title, keyword, category) if part)
    lowered = text.lower()
    motif_rules = [
        (("ship", "shipping", "航運", "航道", "船", "海峽", "港", "tanker"), "cargo ship silhouettes and navigational beacons"),
        (("oil", "原油", "石油", "天然氣", "gas"), "amber industrial reflections and slick metallic highlights"),
        (("war", "戰爭", "conflict", "military", "missile"), "tense warning glow and distant smoke on the horizon"),
        (("market", "economy", "政經", "stock", "trade", "tariff"), "abstract trade-route graphics translated into props and signage shapes"),
        (("tech", "ai", "chip", "robot", "科技", "晶片"), "glowing interfaces, modular panels, and futuristic machinery"),
        (("storm", "颱風", "rain", "flood", "weather", "風暴"), "heavy sky layers, wind streaks, and turbulent water"),
        (("fire", "wildfire", "火", "爆炸"), "orange ember haze and emergency light contrast"),
        (("health", "醫", "hospital", "virus", "disease"), "clean medical lights, protective gear shapes, and controlled sterile props"),
        (("election", "politics", "選舉", "government", "總統"), "podium geometry, banners without text, and crowd-barrier shapes"),
    ]
    motifs: list[str] = []
    for keywords, motif in motif_rules:
        if any(token in lowered or token in text for token in keywords):
            motifs.append(motif)
    extracted_keywords = _extract_keywords(keyword or title)
    for item in extracted_keywords[:3]:
        motifs.append(f"symbolic prop inspired by {item}")
    if category:
        motifs.append(f"{category} mood translated into stylized background design")
    deduped: list[str] = []
    for item in motifs:
        normalized = item.strip()
        if normalized and normalized not in deduped:
            deduped.append(normalized)
    return deduped[:5]


def _extract_keywords(text: str) -> list[str]:
    pieces = re.split(r"[;,/|、，\s]+", text)
    cleaned: list[str] = []
    for piece in pieces:
        candidate = piece.strip()
        if len(candidate) < 2:
            continue
        if candidate.upper() == "TOP":
            continue
        if candidate not in cleaned:
            cleaned.append(candidate)
    return cleaned
