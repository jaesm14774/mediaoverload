from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any

from agentic.h3_reference import (
    build_reference_lineage,
    format_ref2va_prompt,
    normalize_reference_manifest,
)
from agentic.minimax_prompting import (
    extract_h3_scene_description,
    format_h3_video_prompt,
    require_h3_prompt,
)
from agentic.runtime.contracts import (
    MIN_VIDEO_DURATION_SECONDS,
    SkillContext,
    SkillResult,
)
from agentic.runtime.reference_video import format_reference_video_directive
from agentic.runtime.prompting import include_visual_style_profile
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.story_service import NativeH3StoryService
from agentic.runtime.strategies import REPLAYABLE_LOOP_GENERATION_TYPES
from agentic.runtime.serial_video import store_from_constraints
from agentic.skills.news_fusion import register_news_fusion_skills
from agentic.skills.notebook import register_notebook_skills
from agentic.skills.game_sprite import register_game_sprite_skills
from agentic.skills.media_prompt import register_media_prompt_skills
from agentic.skills.real_world_intruder import register_real_world_intruder_skills
from agentic.skills.shared import build_run_dir, slug_path_component
from agentic.storyboard import (
    format_native_h3_ending_prompt,
    format_native_h3_keyframe_prompt,
    format_native_h3_prompt,
    format_native_h3_reference_cards,
    load_storyboard,
)


def _bounded_int(value: object, *, name: str, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Native H3 {name} must be an integer") from exc
    if parsed < minimum or parsed > maximum:
        raise RuntimeError(f"Native H3 {name} must be between {minimum} and {maximum}; received {parsed}")
    return parsed


def _format_native_h3_video_prompt(
    story: dict[str, Any],
    *,
    mode: str,
    duration_seconds: float,
    references: list[dict[str, Any]] | None = None,
) -> str:
    source = require_h3_prompt(story.get("prompt"))
    scene = extract_h3_scene_description(source)
    audio = story.get("native_audio")
    if isinstance(audio, dict):
        overall_soundscape = str(audio.get("overall_soundscape") or "").strip()
        non_diegetic_music = str(audio.get("non_diegetic_music") or "N/A").strip()
    else:
        raw_audio = str(audio or "").strip()
        match = re.search(
            r"Overall soundscape:\s*(.*?)\s*Non-diegetic music:\s*(.*)$",
            raw_audio,
            re.IGNORECASE,
        )
        if match:
            overall_soundscape, non_diegetic_music = match.group(1).strip(), match.group(2).strip()
        else:
            overall_soundscape, non_diegetic_music = raw_audio, "N/A"
    if not overall_soundscape:
        overall_soundscape = "Sound follows the scene's visible physical actions and setting."
    if mode == "ref2va":
        return format_ref2va_prompt(
            scene,
            references or [],
            camera_moves=False,
            overall_soundscape=overall_soundscape,
            non_diegetic_music=non_diegetic_music,
        )
    return format_h3_video_prompt(
        scene,
        mode=mode,
        duration_seconds=duration_seconds,
        overall_soundscape=overall_soundscape,
        non_diegetic_music=non_diegetic_music,
    )


def _apply_selected_character_to_storyboard(
    storyboard: dict[str, Any],
    *,
    selected_character: str,
    character_profile: dict[str, Any] | None = None,
    subject_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_character = str(storyboard.get("character") or "").strip()
    selected = str(selected_character or base_character or "the protagonist").strip()

    def replace_identity(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: replace_identity(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace_identity(child) for child in value]
        if isinstance(value, str) and base_character and base_character.casefold() != selected.casefold():
            return re.sub(
                rf"(?<!\w){re.escape(base_character)}(?!\w)",
                selected,
                value,
                flags=re.IGNORECASE,
            )
        return value

    resolved = replace_identity(dict(storyboard))
    resolved["character"] = selected
    profile = dict(character_profile or {})
    context = dict(subject_context or {})
    subjects = [item for item in (context.get("subjects") or []) if isinstance(item, dict)]
    interaction_required = bool(context.get("interaction_contract", {}).get("required", False))
    if interaction_required and len(subjects) == 2:
        resolved["subject_context"] = context
        resolved["characters"] = [str(item.get("name") or "").strip() for item in subjects]
        subject_lines = []
        for item in subjects:
            name = str(item.get("name") or "").strip()
            item_profile = dict(item.get("profile") or {})
            details = "; ".join(
                part
                for part in (
                    str(item_profile.get("role_description") or "").strip(),
                    str(item_profile.get("keywords") or "").strip(),
                )
                if part
            )
            subject_lines.append(
                f"{item.get('role', 'subject')}: {name}{f' ({details})' if details else ''}"
            )
        resolved["base_prompt"] = "; ".join(
            part for part in (str(resolved.get("base_prompt") or "").strip(), "Configured subjects: " + "; ".join(subject_lines)) if part
        )
        return resolved
    role_description = str(profile.get("role_description") or "").strip()
    keywords = str(profile.get("keywords") or "").strip()
    if role_description or keywords:
        profile_text = "; ".join(
            item
            for item in (
                f"{selected} role profile: {role_description}" if role_description else "",
                f"keywords: {keywords}" if keywords else "",
            )
            if item
        )
        resolved["base_prompt"] = "; ".join(
            part
            for part in (
                str(resolved.get("base_prompt") or "").strip(),
                f"Character reference: {profile_text}",
            )
            if part
        )
    return resolved


@dataclass(frozen=True, slots=True)
class _NativeH3Render:
    """Mode-specific render data consumed by the shared H3 execution boundary."""

    tool_name: str
    payload: dict[str, Any]
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    log: str = ""


class LongVideoSkills:
    def __init__(
        self,
        tools: ToolRegistry,
        output_root: Path,
        story_service: NativeH3StoryService | None = None,
    ) -> None:
        self.tools = tools
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)
        # The application composition root injects shared services; defaults
        # keep this skill usable in focused unit tests.
        self.story_service = story_service or NativeH3StoryService()




    def prepare_native_h3_story(self, context: SkillContext) -> SkillResult:
        storyboard_path = str(
            context.node.inputs.get("storyboard_path")
            or context.plan.goal.constraints.get("native_h3_storyboard_path")
            or context.plan.goal.constraints.get("storyboard_path")
            or ""
        )
        storyboard = load_storyboard(storyboard_path)
        selected_character = str(
            context.plan.goal.constraints.get("character") or storyboard.get("character") or "the protagonist"
        ).strip()
        storyboard = _apply_selected_character_to_storyboard(
            storyboard,
            selected_character=selected_character,
            character_profile=dict(context.plan.goal.constraints.get("character_profile") or {}),
            subject_context=dict(context.plan.goal.constraints.get("subject_context") or {}),
        )
        duration_seconds = int(
            context.node.inputs.get("duration_seconds")
            or context.plan.goal.constraints.get("native_h3_duration_seconds")
            or storyboard.get("native_duration_seconds")
            or 15
        )
        style = str(context.node.inputs.get("style") or context.plan.goal.style)
        configured_brief = str(
            context.plan.goal.constraints.get("native_h3_creative_brief") or ""
        ).strip()
        user_brief = str(context.plan.goal.prompt or "").strip()
        # When no user prompt was supplied, the character workflow has already
        # selected news and may have produced an autonomous scene brief. That
        # brief is optional inspiration, not a second user objective. Passing
        # it into the news-grounding validator makes harmless scene details
        # look like mandatory constraints and can reject a valid news story.
        if str(context.plan.goal.constraints.get("prompt_source") or "").strip().lower() != "user":
            user_brief = ""
        creative_brief = configured_brief
        arc_guidance = str(
            context.plan.goal.constraints.get("native_h3_arc_instruction") or ""
        ).strip()
        if user_brief:
            creative_brief = (
                f"{configured_brief}\nUser objective: {user_brief}"
                if configured_brief
                else user_brief
            )
        context_state = getattr(context, "state", None)
        state_outputs = getattr(context_state, "node_outputs", {}) or {}
        reference_analysis = state_outputs.get("reference-video-analysis")
        reference_directive = format_reference_video_directive(reference_analysis, max_chars=2200)
        if reference_directive:
            creative_brief = "\n".join(
                part
                for part in (creative_brief, reference_directive)
                if part
            )
        news_context = context.plan.goal.constraints.get("news_context") or {}
        if not isinstance(news_context, dict):
            raise RuntimeError("Native H3 news_context must be a mapping")
        render_mode = str(context.node.inputs.get("render_mode") or "").strip()
        if render_mode:
            storyboard["render_mode"] = render_mode
        replayable_loop = context.plan.goal.media_type in REPLAYABLE_LOOP_GENERATION_TYPES
        storyboard, story_payload = self.story_service.resolve(
            storyboard,
            character=selected_character,
            subject_context=dict(context.plan.goal.constraints.get("subject_context") or {}),
            style=style,
            duration_seconds=duration_seconds,
            news_context=news_context,
            creative_brief=creative_brief,
            arc_guidance=arc_guidance,
            reference_analysis=reference_analysis if isinstance(reference_analysis, dict) else None,
            replayable_loop=replayable_loop,
        )
        prompt = format_native_h3_prompt(
            storyboard,
            style=style,
            duration_seconds=duration_seconds,
            replayable_loop=replayable_loop,
        )
        # Each strategy draws only the pictures its clip is held to.
        pictures: dict[str, Any] = {}
        if render_mode == "reference_to_video":
            pictures["prompt_sets"] = format_native_h3_reference_cards(storyboard, style=style)
        elif render_mode != "last_frame_to_video":
            pictures["opening_keyframe_prompt"] = format_native_h3_keyframe_prompt(
                storyboard, style=style, replayable_loop=replayable_loop
            )
        ending_prompt = format_native_h3_ending_prompt(storyboard, style=style)
        if ending_prompt:
            pictures["ending_keyframe_prompt"] = ending_prompt
        negative_prompt = str(storyboard.get("negative_prompt") or "").strip()
        return SkillResult(
            status="success",
            outputs={
                "storyboard_path": str(storyboard.get("_path") or storyboard_path),
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                **pictures,
                "story_spine": dict(storyboard.get("story_spine") or {}),
                "gag_card": dict(storyboard.get("gag_card") or {}),
                "native_audio": dict(storyboard.get("native_audio") or {})
                if isinstance(storyboard.get("native_audio"), dict)
                else str(storyboard.get("native_audio") or ""),
                "duration_seconds": duration_seconds,
                "prompt_mode": str(story_payload["prompt_mode"]),
                "story_source": str(story_payload["source"]),
                "creative_seed": str(story_payload["creative_seed"]),
                "news_context": dict(story_payload["news_context"]),
                "generated_storyboard": storyboard,
                "creative_brief": creative_brief,
                "reference_video_analysis": reference_analysis if isinstance(reference_analysis, dict) else {},
            },
            metrics={"duration_seconds": duration_seconds, "native_shot_count": len(storyboard.get("native_shots") or [])},
            logs=[
                f"Prepared news-grounded native H3 story '{storyboard.get('name')}' from '{storyboard_path}'.",
                f"News source: {story_payload['news_context'].get('title', '')}",
            ],
        )


    def render_segment_video(self, context: SkillContext) -> SkillResult:
        segment = self._segment(context)
        segment_slug = slug_path_component(segment.get("segment_id"), default="segment")
        run_dir = self._build_run_dir(context.plan.goal.prompt, f"{segment_slug}_video")
        recipe = str(context.node.inputs.get("recipe") or "anchor_first")
        workflow_name = str(
            context.node.inputs.get("workflow_name")
            or context.plan.goal.constraints.get("video_workflow_name")
            or ""
        ).strip()
        if not workflow_name:
            raise RuntimeError(f"Long-video recipe '{recipe}' has no workflow_name")

        def dependency_value(node_id: str, keys: tuple[str, ...]) -> str | None:
            if not node_id:
                return None
            output = context.state.node_outputs.get(node_id)
            if not isinstance(output, dict):
                return None
            for key in keys:
                value = output.get(key)
                if isinstance(value, list) and value:
                    first = value[0]
                    if isinstance(first, str):
                        return first
                elif isinstance(value, str) and value:
                    return value
            return None

        anchor_nodes = dict(context.node.inputs.get("anchor_nodes") or {})
        first_frame = dependency_value(str(anchor_nodes.get("first") or ""), ("frame_path", "selected_frame_path", "saved_files", "selected_assets"))
        last_frame = dependency_value(str(anchor_nodes.get("last") or ""), ("frame_path", "selected_frame_path", "saved_files", "selected_assets"))
        reference_node = str(context.node.inputs.get("reference_node") or "")
        reference_output = context.state.node_outputs.get(reference_node) if reference_node else {}
        reference_manifest = reference_output.get("reference_manifest", []) if isinstance(reference_output, dict) else []

        if recipe in {"anchor_first", "anchor_first_last"} and not first_frame:
            raise RuntimeError(f"Conditioning plan '{recipe}' did not resolve a first anchor")
        if recipe in {"anchor_last", "anchor_first_last"} and not last_frame:
            raise RuntimeError(f"Conditioning plan '{recipe}' did not resolve a last anchor")
        if recipe == "reference_bundle" and not reference_manifest:
            raise RuntimeError("Conditioning plan 'reference_bundle' did not resolve a reference manifest")

        constraints = context.plan.goal.constraints
        prompt_node_id = str(
            context.node.inputs.get("h3_prompt_node")
            or (context.node.depends_on[0] if context.node.depends_on else "")
        )
        prepared_prompt_output = context.state.node_outputs.get(prompt_node_id)
        prompt = ", ".join(
            part
            for part in (str(segment.get("visual") or "").strip(), context.plan.goal.style.strip())
            if part
        )
        if workflow_name.startswith("minimax_h3_"):
            scene_prompt = require_h3_prompt(
                prepared_prompt_output.get("prompt") if isinstance(prepared_prompt_output, dict) else None
            )
        else:
            prompt = include_visual_style_profile(prompt, context.plan.goal)

        width = context.node.inputs.get("width") or constraints.get("canvas_width") or constraints.get("longvideo_width") or constraints.get("longvideo_h3_width")
        height = context.node.inputs.get("height") or constraints.get("canvas_height") or constraints.get("longvideo_height") or constraints.get("longvideo_h3_height")
        length = context.node.inputs.get("length") or constraints.get("longvideo_length") or constraints.get("longvideo_h3_length")
        if workflow_name.startswith("minimax_h3_"):
            width = width or 512
            height = height or 288
            length = length or 124

        h3_mode = {
            "anchor_first": "i2va",
            "anchor_first_last": "fl2va",
            "anchor_last": "l2va",
            "reference_bundle": "ref2va",
        }.get(recipe, recipe)
        if workflow_name.startswith("minimax_h3_"):
            if not isinstance(prepared_prompt_output, dict):
                raise RuntimeError("H3 segment rendering requires a prepared scene and audio prompt")
            overall_soundscape = str(prepared_prompt_output.get("overall_soundscape") or "").strip()
            non_diegetic_music = str(prepared_prompt_output.get("non_diegetic_music") or "").strip()
            duration_seconds = float(
                context.node.inputs.get("target_duration_seconds")
                or float(length) / 24.0
            )
            if h3_mode == "ref2va":
                prompt = format_ref2va_prompt(
                    scene_prompt,
                    reference_manifest,
                    overall_soundscape=overall_soundscape,
                    non_diegetic_music=non_diegetic_music,
                )
            else:
                prompt = format_h3_video_prompt(
                    scene_prompt,
                    mode=h3_mode,
                    duration_seconds=duration_seconds,
                    overall_soundscape=overall_soundscape,
                    non_diegetic_music=non_diegetic_music,
                )
        idea_brief = context.state.node_outputs.get("idea-brief")
        if not isinstance(idea_brief, dict):
            idea_brief = {}
        payload: dict[str, object] = {
            "workflow_name": workflow_name,
            "run_dir": str(run_dir),
            "prompt": prompt,
            "negative_prompt": str(idea_brief.get("negative_prompt", "")),
            "character": str(constraints.get("character") or ""),
            "use_first_frame": bool(first_frame),
            "use_last_frame": bool(last_frame),
            "h3_mode": h3_mode,
            "width": width,
            "height": height,
            "length": length,
            "video_count": int(context.node.inputs.get("video_count") or 1),
        }
        if h3_mode == "ref2va":
            payload["model_profile"] = str(context.node.inputs.get("model_profile") or "q4")
        if first_frame:
            payload["image_path"] = first_frame
        if last_frame:
            payload["last_image_path"] = last_frame
        if reference_manifest:
            payload["reference_manifest"] = reference_manifest

        tool_name = str(context.node.inputs.get("render_tool") or "comfy.render_h3")
        serial_store = store_from_constraints(constraints)
        render_id = ""
        if serial_store is not None:
            episode_id = str(constraints.get("serial_episode_id") or "").strip()
            if not episode_id:
                raise RuntimeError("Serial H3 rendering requires a persisted episode ID")
            conditioning_paths = (
                [str(item["path"]) for item in reference_manifest if isinstance(item, dict)]
                if h3_mode == "ref2va"
                else ([first_frame] if first_frame else [])
            )
            render_id = serial_store.begin_render(
                episode_id,
                int(context.node.inputs.get("segment_index", 0)) + 1,
                workflow_name=workflow_name,
                h3_mode=h3_mode,
                conditioning_paths=conditioning_paths,
                render_inputs={
                    "prompt": prompt,
                    "negative_prompt": str(payload.get("negative_prompt") or ""),
                    "width": width,
                    "height": height,
                    "length": length,
                    "seed": constraints.get("seed"),
                },
            )
        try:
            result = self.tools.call(tool_name, payload)
            if serial_store is not None:
                saved_files = [str(path) for path in result.get("saved_files", []) if path]
                if len(saved_files) != 1:
                    raise RuntimeError("Serial H3 must produce exactly one MP4 for each planned segment")
                serial_store.complete_render(render_id, saved_files[0])
        except Exception as exc:
            if serial_store is not None and render_id:
                serial_store.fail_render(render_id, f"{type(exc).__name__}: {exc}")
            raise
        outputs: dict[str, object] = {
            **result,
            "recipe": recipe,
            "workflow_name": workflow_name,
            "h3_mode": h3_mode,
            "first_frame_path": first_frame or "",
            "last_frame_path": last_frame or "",
            "reference_manifest": reference_manifest,
            "conditioning_plan": dict(context.node.inputs.get("conditioning_plan") or {}),
        }
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"video_count": len(result.get("saved_files", [])), "recipe": recipe},
            logs=[f"Rendered {segment['segment_id']} clip with {recipe} conditioning."],
        )

    def render_native_h3(self, context: SkillContext) -> SkillResult:
        story = context.state["native-story-prompt"]
        source_check = context.state["native-keyframe-source-check"]
        if int(context.plan.goal.duration_seconds) > 15:
            raise RuntimeError(
                "Direct MiniMax H3 rendering supports at most 15 seconds (362 frames) in the local trained range; "
                "use an explicit continuation workflow for a longer story."
            )
        workflow_name = str(context.node.inputs.get("workflow_name") or context.plan.goal.constraints.get("video_workflow_name") or "")
        first_frame = str(source_check.get("first_frame_path") or "")
        use_last_frame = bool(
            context.node.inputs.get(
                "use_last_frame",
                context.plan.goal.constraints.get("native_h3_use_last_frame", False),
            )
        )
        last_frame = str(source_check.get("last_frame_path") or "") if use_last_frame else ""
        if not workflow_name or not first_frame:
            raise RuntimeError("Native H3 render requires workflow_name and first_frame_path")
        if use_last_frame and not last_frame:
            raise RuntimeError("Native H3 render with use_last_frame=true requires last_frame_path")
        mode = "fl2va" if use_last_frame else "i2va"
        prompt_length = int(
            context.node.inputs.get("length")
            or context.plan.goal.constraints.get("native_h3_length")
            or 362
        )
        prompt = _format_native_h3_video_prompt(
            story,
            mode=mode,
            duration_seconds=prompt_length / 24.0,
        )
        payload = {
            "workflow_name": workflow_name,
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "native_h3")),
            "image_path": first_frame,
            "use_last_frame": use_last_frame,
            "h3_mode": mode,
            "prompt": prompt,
            "negative_prompt": str(story.get("negative_prompt") or ""),
            "character": str(context.plan.goal.constraints.get("character") or ""),
            "subject_context": dict(context.plan.goal.constraints.get("subject_context") or {}),
            "width": _bounded_int(
                context.node.inputs.get("width") or context.plan.goal.constraints.get("canvas_width") or 608,
                name="width",
                minimum=256,
                maximum=1024,
            ),
            "height": _bounded_int(
                context.node.inputs.get("height") or context.plan.goal.constraints.get("canvas_height") or 352,
                name="height",
                minimum=256,
                maximum=1024,
            ),
            "length": _bounded_int(
                context.node.inputs.get("length") or context.plan.goal.constraints.get("native_h3_length") or 362,
                name="length",
                minimum=17,
                maximum=362,
            ),
            "video_count": _bounded_int(
                context.node.inputs.get("video_count") or 1,
                name="video_count",
                minimum=1,
                maximum=4,
            ),
        }
        seed = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        if seed is not None:
            payload["seed"] = int(seed)
        if use_last_frame:
            payload["last_image_path"] = last_frame
        result = self.tools.call("comfy.render_h3", payload)
        outputs: dict[str, object] = {
            **result,
            "first_frame_path": first_frame,
            "last_frame_path": last_frame,
            "use_last_frame": use_last_frame,
            "native_h3_prompt": prompt,
            "creative_brief": story.get("creative_brief", ""),
            "story_source": story.get("story_source", "news_llm"),
            "creative_seed": story.get("creative_seed", ""),
            "news_context": story.get("news_context", {}),
            "generated_storyboard": story.get("generated_storyboard", {}),
        }
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"video_count": len(result.get("saved_files", [])), "length": payload["length"]},
            logs=[
                f"Rendered one continuous native H3 story with '{workflow_name}' ({'first + last frame' if use_last_frame else 'first frame only'})."
            ],
        )
    def validate_references(self, context: SkillContext) -> SkillResult:
        return self._validate_reference_manifest(context, label="workflow")

    def validate_native_h3_references(self, context: SkillContext) -> SkillResult:
        return self._validate_reference_manifest(context, label="H3")

    def _validate_reference_manifest(self, context: SkillContext, *, label: str) -> SkillResult:
        constraints = dict(getattr(context.plan.goal, "constraints", {}) or {})
        manifest = context.node.inputs.get("reference_manifest")
        selected_assets = self._collect_accepted_reference_assets(context)
        manifest_entries: list[object] = []
        if isinstance(manifest, (list, tuple)):
            manifest_entries.extend(manifest)
        elif manifest:
            manifest_entries.append(manifest)
        existing_paths: set[str] = set()
        for item in manifest_entries:
            if isinstance(item, dict):
                raw_path = item.get("path", item.get("source_path"))
            else:
                raw_path = item if isinstance(item, str) else None
            if raw_path:
                existing_paths.add(str(Path(str(raw_path)).expanduser().resolve()))
        for entry in self._accepted_reference_entries(context, selected_assets):
            canonical = str(Path(entry["path"]).expanduser().resolve())
            if canonical not in existing_paths:
                manifest_entries.append(entry)
                existing_paths.add(canonical)
        references = normalize_reference_manifest(
            manifest_entries or None,
            image_paths=context.node.inputs.get("reference_image_paths")
            or constraints.get("reference_image_paths")
            or constraints.get("native_h3_reference_image_paths"),
            video_paths=context.node.inputs.get("reference_video_paths")
            or constraints.get("reference_video_paths")
            or constraints.get("native_h3_reference_video_paths"),
            require_files=True,
            max_images=int(
                context.node.inputs.get("max_images")
                or constraints.get("longvideo_reference_max_images")
                or constraints.get("native_h3_reference_max_images")
                or 3
            ),
            max_videos=int(
                context.node.inputs.get("max_videos")
                or constraints.get("longvideo_reference_max_videos")
                or constraints.get("native_h3_reference_max_videos")
                or 1
            ),
        )
        selection_limit = int(context.node.inputs.get("selection_limit") or 0)
        if selection_limit and len(references) > selection_limit:
            raise ValueError(
                f"Reference bundle contains {len(references)} assets, exceeding the explicit selection limit {selection_limit}; "
                "select a smaller bundle instead of silently truncating it"
            )
        if len(references) < int(context.node.inputs.get("minimum_references") or 1):
            raise ValueError(
                f"Reference recipe requires at least {context.node.inputs.get('minimum_references') or 1} usable reference asset(s)"
            )
        return SkillResult(
            status="success",
            outputs={
                "reference_manifest": references,
                "reference_lineage": build_reference_lineage(references),
                "reference_audio_enabled": False,
            },
            metrics={
                "reference_image_count": sum(ref["type"] == "image" for ref in references),
                "reference_video_count": sum(ref["type"] == "video" for ref in references),
            },
            logs=[f"Validated {label} reference bundle ({len(references)} accepted image/video assets)."],
        )


    @staticmethod
    def _accepted_reference_entries(context: SkillContext, selected_assets: list[str]) -> list[dict[str, str]]:
        """Say what each accepted picture shows, when the run drew it as a labelled card.

        Two accepted pictures of one card are one subject; sent as two, the clip was told there are two of the character.
        """
        card_node = str(context.node.inputs.get("reference_card_node") or "")
        if not card_node:
            return [{"path": path} for path in selected_assets]
        label_by_path = {
            str(Path(path).expanduser().resolve()): item["label"]
            for item in context.state[card_node]["items"]
            for path in item["saved_files"]
        }
        accepted: dict[str, str] = {}
        for path in selected_assets:
            accepted.setdefault(label_by_path[str(Path(path).expanduser().resolve())], path)
        return [
            {"path": accepted[card["label"]], "role": card["role"], "retention": "fully_preserved", "notes": card["notes"]}
            for card in context.state["native-story-prompt"]["prompt_sets"]
            if card["label"] in accepted
        ]

    @staticmethod
    def _collect_accepted_reference_assets(context: SkillContext) -> list[str]:
        """Collect only assets selected by the preceding review node.

        Ref2VA is the multi-reference route. Other video workflows resolve a
        single first image elsewhere; this helper is intentionally local to
        the Ref2VA validation step so accepted review media cannot silently
        widen ordinary I2V inputs.
        """

        selected: list[str] = []
        for dependency in context.node.depends_on:
            output = context.state[dependency]
            if not isinstance(output, dict):
                continue
            for key in ("selected_assets", "media_paths", "saved_files"):
                value = output.get(key)
                if isinstance(value, list):
                    selected.extend(str(path) for path in value if path)
                elif isinstance(value, str) and value:
                    selected.append(value)
        return list(dict.fromkeys(selected))

    def render_native_h3_l2va(self, context: SkillContext) -> SkillResult:
        story = context.state["native-story-prompt"]
        source_check = context.state["native-l2va-frame-source-check"]
        if int(context.plan.goal.duration_seconds) > 15:
            raise RuntimeError(
                "Direct MiniMax H3 last-frame-to-video rendering supports at most 15 seconds (362 frames); "
                "use an explicit continuation workflow for a longer story."
            )
        workflow_name = str(
            context.node.inputs.get("workflow_name")
            or context.plan.goal.constraints.get("video_workflow_name")
            or ""
        )
        last_frame = str(source_check.get("last_frame_path") or "")
        if not workflow_name or not last_frame:
            raise RuntimeError("Native H3 L2VA render requires workflow_name and last_frame_path")
        prompt_length = int(
            context.node.inputs.get("length")
            or context.plan.goal.constraints.get("native_h3_length")
            or 362
        )
        prompt = _format_native_h3_video_prompt(
            story, mode="l2va", duration_seconds=prompt_length / 24.0
        )
        payload = {
            "workflow_name": workflow_name,
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "native_h3_l2va")),
            "last_image_path": last_frame,
            "use_first_frame": False,
            "use_last_frame": True,
            "h3_mode": "l2va",
            "prompt": prompt,
            "negative_prompt": str(story.get("negative_prompt") or ""),
            "character": str(context.plan.goal.constraints.get("character") or ""),
            "subject_context": dict(context.plan.goal.constraints.get("subject_context") or {}),
            "width": _bounded_int(
                context.node.inputs.get("width") or context.plan.goal.constraints.get("canvas_width") or 608,
                name="width",
                minimum=256,
                maximum=1024,
            ),
            "height": _bounded_int(
                context.node.inputs.get("height") or context.plan.goal.constraints.get("canvas_height") or 352,
                name="height",
                minimum=256,
                maximum=1024,
            ),
            "length": _bounded_int(
                context.node.inputs.get("length") or context.plan.goal.constraints.get("native_h3_length") or 362,
                name="length",
                minimum=17,
                maximum=362,
            ),
            "video_count": _bounded_int(context.node.inputs.get("video_count") or 1, name="video_count", minimum=1, maximum=4),
        }
        seed = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        if seed is not None:
            payload["seed"] = int(seed)
        return self._run_native_h3_render(
            _NativeH3Render(
                tool_name="comfy.render_h3",
                payload=payload,
                outputs={
                "first_frame_path": "",
                "last_frame_path": last_frame,
                "use_first_frame": False,
                "use_last_frame": True,
                "render_mode": "last_frame_to_video",
                **self._native_h3_story_outputs(
                    story,
                    prompt=prompt,
                    render_mode="last_frame_to_video",
                ),
                },
                log="Rendered native H3 L2VA with an approved last frame and no first-frame connection.",
            )
        )

    def render_native_h3_ref2va(self, context: SkillContext) -> SkillResult:
        story = context.state["native-story-prompt"]
        validation = context.state["native-ref2va-reference-check"]
        references = list(validation.get("reference_manifest") or [])
        if int(context.plan.goal.duration_seconds) > 15:
            raise RuntimeError(
                "Direct MiniMax H3 Ref2VA rendering supports at most 15 seconds (362 frames); "
                "use an explicit continuation workflow for a longer story."
            )
        workflow_name = str(
            context.node.inputs.get("workflow_name")
            or context.plan.goal.constraints.get("video_workflow_name")
            or ""
        )
        if not workflow_name:
            raise RuntimeError("Native H3 Ref2VA render requires workflow_name")
        prompt_length = int(
            context.node.inputs.get("length")
            or context.plan.goal.constraints.get("native_h3_length")
            or 124
        )
        prompt = _format_native_h3_video_prompt(
            story,
            mode="ref2va",
            duration_seconds=prompt_length / 24.0,
            references=references,
        )
        payload = {
            "workflow_name": workflow_name,
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "native_h3_ref2va")),
            "prompt": prompt,
            "h3_mode": "ref2va",
            "negative_prompt": str(story.get("negative_prompt") or ""),
            "subject_context": dict(context.plan.goal.constraints.get("subject_context") or {}),
            "reference_manifest": references,
            "ref_image_size": str(
                context.node.inputs.get("ref_image_size")
                or context.plan.goal.constraints.get("native_h3_reference_image_size")
                or "match"
            ),
            "model_profile": str(
                context.node.inputs.get("model_profile")
                or context.plan.goal.constraints.get("native_h3_model_profile")
                or "q4"
            ),
            "width": _bounded_int(
                context.node.inputs.get("width") or context.plan.goal.constraints.get("canvas_width") or 608,
                name="width",
                minimum=256,
                maximum=1024,
            ),
            "height": _bounded_int(
                context.node.inputs.get("height") or context.plan.goal.constraints.get("canvas_height") or 352,
                name="height",
                minimum=256,
                maximum=1024,
            ),
            "length": _bounded_int(
                context.node.inputs.get("length") or context.plan.goal.constraints.get("native_h3_length") or 124,
                name="length",
                minimum=17,
                maximum=362,
            ),
            "video_count": _bounded_int(context.node.inputs.get("video_count") or 1, name="video_count", minimum=1, maximum=4),
        }
        seed = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        if seed is not None:
            payload["seed"] = int(seed)
        return self._run_native_h3_render(
            _NativeH3Render(
                tool_name="comfy.render_h3",
                payload=payload,
                outputs={
                "reference_manifest": references,
                "reference_lineage": list(validation.get("reference_lineage") or build_reference_lineage(references)),
                "reference_audio_enabled": False,
                "render_mode": "reference_to_video",
                **self._native_h3_story_outputs(story, prompt=prompt, render_mode="reference_to_video"),
                },
                metrics={
                "reference_count": len(references),
                },
                log=f"Rendered native H3 Ref2VA with {len(references)} image/video references and native generated audio only.",
            )
        )

    def render_native_h3_t2v(self, context: SkillContext) -> SkillResult:
        story = context.state["native-story-prompt"]
        if int(context.plan.goal.duration_seconds) > 15:
            raise RuntimeError(
                "Direct MiniMax H3 text-to-video supports at most 15 seconds (362 frames) in the local trained range; "
                "use an explicit continuation workflow for a longer story."
            )
        workflow_name = str(
            context.node.inputs.get("workflow_name")
            or context.plan.goal.constraints.get("video_workflow_name")
            or ""
        )
        if not workflow_name:
            raise RuntimeError("Native H3 T2V render requires workflow_name")
        constraints = context.plan.goal.constraints
        prompt_length = int(
            context.node.inputs.get("length")
            or constraints.get("native_h3_length")
            or 362
        )
        prompt = _format_native_h3_video_prompt(
            story, mode="t2va", duration_seconds=prompt_length / 24.0
        )
        payload = {
            "workflow_name": workflow_name,
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "native_h3_t2v")),
            "prompt": prompt,
            "h3_mode": "t2va",
            "negative_prompt": str(story.get("negative_prompt") or ""),
            "subject_context": dict(context.plan.goal.constraints.get("subject_context") or {}),
            "width": _bounded_int(
                context.node.inputs.get("width")
                or constraints.get("canvas_width")
                or 608,
                name="width",
                minimum=256,
                maximum=1024,
            ),
            "height": _bounded_int(
                context.node.inputs.get("height")
                or constraints.get("canvas_height")
                or 352,
                name="height",
                minimum=256,
                maximum=1024,
            ),
            "length": _bounded_int(
                context.node.inputs.get("length") or context.plan.goal.constraints.get("native_h3_length") or 362,
                name="length",
                minimum=17,
                maximum=362,
            ),
            "video_count": _bounded_int(
                context.node.inputs.get("video_count") or 1,
                name="video_count",
                minimum=1,
                maximum=4,
            ),
        }
        seed = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        if seed is not None:
            payload["seed"] = int(seed)
        return self._run_native_h3_render(
            _NativeH3Render(
                tool_name="comfy.render_h3",
                payload=payload,
                outputs=self._native_h3_story_outputs(story, prompt=prompt, render_mode="text_to_video"),
                log=f"Rendered one continuous native H3 text-to-video story with '{workflow_name}'.",
            )
        )

    @staticmethod
    def _native_h3_story_outputs(story: dict[str, Any], *, prompt: str, render_mode: str) -> dict[str, Any]:
        return {
            "native_h3_prompt": prompt,
            "story_source": story.get("story_source", "news_llm"),
            "creative_seed": story.get("creative_seed", ""),
            "news_context": story.get("news_context", {}),
            "generated_storyboard": story.get("generated_storyboard", {}),
            "render_mode": render_mode,
        }

    def _run_native_h3_render(self, render: _NativeH3Render) -> SkillResult:
        result = self.tools.call(render.tool_name, render.payload)
        outputs = {**result, **render.outputs}
        metrics = {
            "video_count": len(result.get("saved_files", [])),
            "length": render.payload["length"],
            **render.metrics,
        }
        return SkillResult(status="success", outputs=outputs, metrics=metrics, logs=[render.log])

    def qa_native_h3(self, context: SkillContext) -> SkillResult:
        render = context.state[str(context.node.inputs.get("render_node") or "native-h3-render")]
        video_node = context.state[str(context.node.inputs.get("video_node") or "native-h3-render")]
        saved_files = [str(path) for path in video_node.get("saved_files", []) if path]
        if not saved_files and video_node.get("video_path"):
            saved_files = [str(video_node["video_path"])]
        if not saved_files:
            raise RuntimeError("Native H3 QA requires at least one generated video")
        video_path = saved_files[0]
        constraints = dict(getattr(context.plan.goal, "constraints", {}) or {})
        native_recipe = dict(constraints.get("native_h3_recipe") or {})
        h3_mode = str(render.get("h3_mode") or constraints.get("native_h3_mode") or "")
        target_duration = context.node.inputs.get("target_duration")
        duration_tolerance = float(context.node.inputs.get("duration_tolerance") or 0.75)
        expected_fps = float(
            context.node.inputs.get("expected_fps")
            or constraints.get("native_h3_frame_rate")
            or native_recipe.get("frame_rate")
            or 24
        )
        render_dir = Path(str(render.get("run_dir") or Path(video_path).parent))
        contact_sheet_path = render_dir / "qa" / "contact_sheet.jpg"
        technical_qa = self.tools.call(
            "media.video_qa",
            {
                "video_path": video_path,
                "target_duration": target_duration,
                "minimum_duration": context.node.inputs.get(
                    "minimum_duration", MIN_VIDEO_DURATION_SECONDS
                ),
                "duration_tolerance": duration_tolerance,
                "warn_if_no_audio": True,
                "expected_fps": expected_fps,
                "require_audio": bool(
                    context.node.inputs.get("require_audio", native_recipe.get("require_audio", False))
                ),
                "require_stereo_audio": bool(
                    context.node.inputs.get(
                        "require_stereo_audio", native_recipe.get("require_stereo_audio", False)
                    )
                ),
                "analyze_audio": bool(
                    context.node.inputs.get("analyze_audio", native_recipe.get("analyze_audio", False))
                ),
                "contact_sheet_path": str(contact_sheet_path),
                "frame_count": int(context.node.inputs.get("frame_count") or 6),
                "columns": int(context.node.inputs.get("columns") or 3),
                "scale_width": int(context.node.inputs.get("scale_width") or 320),
            },
        )
        technical_passed = technical_qa.get("passed") is True
        failures = [str(item) for item in (technical_qa.get("errors") or []) if str(item)]
        return SkillResult(
            status="success",
            outputs={
                "passed": technical_passed,
                "video_path": video_path,
                "h3_mode": h3_mode,
                "technical_qa": {
                    **technical_qa,
                    "automatic_gate_applied": False,
                    "failures": failures,
                },
                "contact_sheet_path": str(technical_qa.get("contact_sheet_path") or contact_sheet_path),
            },
            metrics={
                "video_count": len(saved_files),
                "technical_qa_passed": int(technical_passed),
            },
            logs=["Recorded native H3 video inspection for Discord review; automatic DQ is disabled."],
        )

    def package_native_h3(self, context: SkillContext) -> SkillResult:
        render = context.state[str(context.node.inputs.get("render_node") or "native-h3-render")]
        video_node = context.state[str(context.node.inputs.get("video_node") or "native-h3-render")]
        qa = context.state[str(context.node.inputs.get("qa_node") or "native-h3-qa")]
        preview = context.state[str(context.node.inputs.get("preview_node") or "native-h3-preview")]
        saved_files = [str(path) for path in video_node.get("saved_files", []) if path]
        video_path = str(qa.get("video_path") or (saved_files[0] if saved_files else ""))
        if not saved_files and video_path:
            saved_files = [video_path]
        if not video_path:
            raise RuntimeError("Native H3 package has no final video path")
        return SkillResult(
            status="success",
            outputs={
                "video_path": video_path,
                "saved_files": saved_files,
                "gif_path": str(preview.get("gif_path") or ""),
                "contact_sheet_path": str(qa.get("contact_sheet_path") or ""),
                "qa": qa,
                "first_frame_path": str(render.get("first_frame_path") or ""),
                "last_frame_path": str(render.get("last_frame_path") or ""),
                "workflow_name": str(render.get("workflow_name") or ""),
                "story_source": str(render.get("story_source") or ""),
                "creative_seed": str(render.get("creative_seed") or ""),
                "news_context": dict(render.get("news_context") or {}),
                "generated_storyboard": dict(render.get("generated_storyboard") or {}),
                "reference_manifest": list(render.get("reference_manifest") or []),
                "reference_lineage": list(render.get("reference_lineage") or []),
                "reference_audio_enabled": bool(render.get("reference_audio_enabled", False)),
                "render_mode": str(render.get("render_mode") or "image_to_video"),
                "native_h3": True,
            },
            metrics={"artifact_count": len(saved_files) + 2},
            logs=["Packaged native H3 video, GIF preview, and manual-review metadata."],
        )



    def _segment(self, context: SkillContext) -> dict[str, object]:
        segment_index = int(context.node.inputs["segment_index"])
        return context.state["script-plan"]["segments"][segment_index]

    def _build_run_dir(self, prompt: str, suffix: str) -> Path:
        return build_run_dir(self.output_root, prompt, suffix, default_slug="longvideo")

def register_longvideo_skills(
    skill_registry: SkillRegistry,
    tool_registry: ToolRegistry,
    output_root: Path,
    story_service: NativeH3StoryService | None = None,
) -> None:
    register_news_fusion_skills(
        skill_registry,
        tool_registry,
        output_root,
        llm_engine=story_service.llm_engine if story_service else None,
    )
    register_real_world_intruder_skills(
        skill_registry,
        tool_registry,
        output_root,
        llm_engine=story_service.llm_engine if story_service else None,
    )
    register_media_prompt_skills(
        skill_registry,
        tool_registry,
        output_root,
        llm_engine=story_service.llm_engine if story_service else None,
    )
    register_game_sprite_skills(
        skill_registry,
        tool_registry,
        output_root,
        llm_engine=story_service.llm_engine if story_service else None,
    )
    register_notebook_skills(
        skill_registry,
        tool_registry,
        output_root,
        llm_engine=story_service.llm_engine if story_service else None,
    )
    skills = LongVideoSkills(
        tool_registry,
        output_root,
        story_service=story_service,
    )
    skill_registry.register("longvideo.prepare_native_h3_story", skills.prepare_native_h3_story, "Prepare a native H3 prompt from the selected story source")
    skill_registry.register("longvideo.render_segment_video", skills.render_segment_video, "Render one long-video segment")
    skill_registry.register("longvideo.validate_references", skills.validate_references, "Validate a typed long-video reference bundle")
    skill_registry.register("longvideo.render_native_h3", skills.render_native_h3, "Render one continuous native H3 story clip")
    skill_registry.register("longvideo.render_native_h3_t2v", skills.render_native_h3_t2v, "Render one continuous native H3 text-to-video story clip")
    skill_registry.register("longvideo.validate_native_h3_references", skills.validate_native_h3_references, "Validate H3 Ref2VA image/video references and provenance")
    skill_registry.register("longvideo.render_native_h3_l2va", skills.render_native_h3_l2va, "Render one continuous native H3 last-frame-to-video story clip")
    skill_registry.register("longvideo.render_native_h3_ref2va", skills.render_native_h3_ref2va, "Render one continuous native H3 reference-image/video story clip")
    skill_registry.register("longvideo.qa_native_h3", skills.qa_native_h3, "Run shared technical and semantic native H3 media QA")
    skill_registry.register("longvideo.package_native_h3", skills.package_native_h3, "Package native H3 artifacts and QA evidence")
