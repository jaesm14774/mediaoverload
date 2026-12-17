from __future__ import annotations

import json
import uuid
from dataclasses import replace
from pathlib import Path

from agentic.editorial_pacing import fit_speeds_to_minimum_duration
from agentic.runtime.contracts import MIN_VIDEO_DURATION_SECONDS, SkillContext, SkillResult
from agentic.runtime.illustration_style import apply_isolated_subject_art_direction
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.reference_video import format_reference_video_directive
from agentic.minimax_prompting import format_h3_video_prompt
from agentic.runtime.story_cards import (
    STORY_CARD_DEFAULT_HEIGHT,
    STORY_CARD_DEFAULT_WIDTH,
    STORY_CARD_SEED_MAX,
    resolve_story_card_visual_seed,
    render_story_card_images,
    story_card_vignette_size,
    validate_story_card_payload,
)
from agentic.runtime.prompting import (
    include_image_prompt_quality_clause,
    include_visual_style_profile,
    include_role_description,
    style_profile_avoidance,
    validate_story_segments,
)
from agentic.video_directing import apply_video_opening_frame_direction
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.serial_video import store_from_constraints
from agentic.skills.shared import (
    asset_check_result,
    build_run_dir,
    collect_output_values,
    resolve_dependency_negative_prompt,
    resolve_dependency_prompt,
    resolve_dependency_value,
    slug_path_component,
)


class AgentPlanningSkills:
    def __init__(self, prompt_engine: LLMPromptEngine | None = None) -> None:
        self.prompt_engine = prompt_engine or LLMPromptEngine(mode="template")

    def expand_goal(self, context: SkillContext) -> SkillResult:
        str(context.node.inputs["prompt"])
        style = str(context.node.inputs.get("style", context.plan.goal.style))
        idea_variants = list(context.node.inputs.get("idea_variants", []))
        selected_variant = idea_variants[0] if idea_variants else {"style": style}
        selected_style = str(selected_variant.get("style", style))
        reference_analysis = context.state.node_outputs.get("reference-video-analysis")
        outputs = self.prompt_engine.expand_goal(
            context.plan.goal,
            selected_style,
            idea_variants,
            reference_analysis=reference_analysis if isinstance(reference_analysis, dict) else None,
            prompt_variant_count=int(context.node.inputs.get("prompt_variant_count", 6)),
        )
        reference_directive = format_reference_video_directive(reference_analysis, max_chars=2200)
        if reference_directive and reference_directive not in str(outputs.get("creative_brief") or ""):
            outputs["creative_brief"] = "\n".join(
                part for part in (str(outputs.get("creative_brief") or "").strip(), reference_directive) if part
            )
        return SkillResult(
            status="success",
            outputs=outputs,
            logs=["Expanded the goal into an agent-ready brief."],
        )

    def expand_image_prompt_variants(self, context: SkillContext) -> SkillResult:
        source_node = str(
            context.node.inputs.get("source_node")
            or (context.node.depends_on[0] if context.node.depends_on else "")
        )
        source = context.state.node_outputs.get(source_node, {}) if source_node else {}
        if not isinstance(source, dict):
            raise ValueError("Opening-frame prompt source must be an object.")
        prompt_key = str(context.node.inputs.get("prompt_key") or "opening_keyframe_prompt")
        base_prompt = str(source.get(prompt_key) or "").strip()
        if not base_prompt:
            raise ValueError(f"Opening-frame source is missing {prompt_key!r}.")
        motion_node = str(context.node.inputs.get("motion_prompt_node") or source_node)
        motion_source = context.state.node_outputs.get(motion_node, {})
        related_motion_prompt = (
            str(motion_source.get("prompt") or "")
            if isinstance(motion_source, dict)
            else ""
        )
        outputs = self.prompt_engine.expand_image_prompt_variants(
            context.plan.goal,
            base_prompt,
            int(context.node.inputs.get("variant_count", 6)),
            prompt_role=str(context.node.inputs.get("prompt_role") or "opening frame"),
            related_motion_prompt=related_motion_prompt,
            review_guidance=str(context.node.inputs.get("review_guidance") or ""),
        )
        outputs["negative_prompt"] = str(source.get("negative_prompt") or "")
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"prompt_count": len(outputs.get("prompt_sets", []))},
            logs=["Prepared distinct still compositions for the video opening frame."],
        )

    def compose_prompt(self, context: SkillContext) -> SkillResult:
        prompt = str(context.node.inputs["prompt"])
        style = str(context.node.inputs.get("style", context.plan.goal.style))
        prefix = str(context.node.inputs.get("prefix", "")).strip()
        suffix = str(context.node.inputs.get("suffix", "")).strip()
        negative_prompt = str(
            context.node.inputs.get(
                "negative_prompt",
                "",
            )
        )
        bundle = self.prompt_engine.compose_prompt(
            context.plan.goal,
            prompt=prompt,
            style=style,
            prefix=prefix,
            suffix=suffix,
            negative_prompt=negative_prompt,
        )
        return SkillResult(
            status="success",
            outputs=bundle,
            logs=["Composed a reusable prompt bundle."],
        )

    def segment_story(self, context: SkillContext) -> SkillResult:
        segment_count = int(context.node.inputs["segment_count"])
        brief_source = context.state[context.node.depends_on[0]] if context.node.depends_on else {}
        brief = str(brief_source.get("creative_brief", context.plan.goal.prompt))
        tone = str(context.node.inputs.get("tone", "coherent progression"))
        reference_analysis = context.state.node_outputs.get("reference-video-analysis")
        segments = self.prompt_engine.segment_story(
            context.plan.goal,
            brief,
            segment_count,
            tone,
            reference_analysis=reference_analysis if isinstance(reference_analysis, dict) else None,
        )
        validate_story_segments(segments, segment_count)
        serial_store = store_from_constraints(context.plan.goal.constraints)
        if serial_store is not None:
            episode_id = str(context.plan.goal.constraints.get("serial_episode_id") or "").strip()
            if not episode_id:
                raise RuntimeError("Serial story planning requires a persisted episode ID")
            serial_store.record_story(episode_id, segments)
        return SkillResult(
            status="success",
            outputs={"segments": segments, "segment_count": segment_count},
            metrics={"segment_count": segment_count},
            logs=[f"Planned {segment_count} reusable story segments."],
        )

    def prepare_segment(self, context: SkillContext) -> SkillResult:
        segment_index = int(context.node.inputs["segment_index"])
        segment = context.state["script-plan"]["segments"][segment_index]
        previous_segment = context.state["script-plan"]["segments"][segment_index - 1] if segment_index > 0 else None
        # Only a review node may inject a revision direction. The idea-brief
        # dependency also exposes ``prompt``, which must not enter keyframes.
        review_direction = self._resolve_first_value(context, ("revised_prompt",))
        outputs = self.prompt_engine.prepare_segment(
            context.plan.goal,
            segment,
            str(context.state["idea-brief"].get("negative_prompt", "")),
            previous_segment=previous_segment,
        )
        if segment_index == 0:
            opening_frame_prompt = str(
                context.state["idea-brief"].get("opening_keyframe_prompt") or ""
            ).strip()
            if opening_frame_prompt:
                if context.plan.goal.constraints.get("serial_mode"):
                    # Keep the still opening frame clean and poised on the first instant only;
                    # appending the full multi-beat 15 s motion timeline causes image models to draw later events or back-facing poses.
                    visual_continuity = str(
                        context.plan.goal.constraints.get("serial_visual_continuity") or ""
                    ).strip()
                    opening_ref_mode = str(
                        context.plan.goal.constraints.get("serial_opening_reference_mode") or ""
                    ).strip()
                    continuity_note = (
                        f"Preserve recurring prop colors, patterns, and design details from the previous episode: {visual_continuity}"
                        if visual_continuity
                        else ""
                    )
                    tail_bridge_note = (
                        "Visual bridge directly from the previous episode's ending frame: keep the same recognizable world, "
                        "lighting, architectural landmarks, and unresolved prop state visible at the prior episode's end—start "
                        "from the exact moment before the protagonist initiates this episode's action, never teleporting into an "
                        "unrelated closed room or pre-completing the action."
                        if opening_ref_mode == "prior_episode_tail"
                        else ""
                    )
                    opening_frame_prompt = "\n\n".join(
                        part
                        for part in (
                            opening_frame_prompt,
                            continuity_note,
                            tail_bridge_note,
                            "Single frozen opening instant on one clear, grounded spatial stage that makes the episode's emotional goal "
                            "and setting readable in 1 second with the sound off: full-bleed richly colored illustration filling the "
                            "entire frame edge-to-edge (NEVER a vignette oval, NEVER blank paper borders or margins). Stage the "
                            "protagonist prominently at roughly 35-45% of frame height in an expressive three-quarter front view with "
                            "clear, vivid eyes looking purposefully toward the episode's key subject or prop right in frame (strong "
                            "visual presence, natural proportions, consistent design, clear spatial separation and physical grounding), "
                            "matching the protagonist's expression strictly to the dominant visible situation right now (never smiling "
                            "happily if a crisis or leak is actively happening), with comfortable breathing room for movement on any "
                            "screen shape. Keep every sign, arch, banner, and surface completely blank—NEVER draw any letters, words, "
                            "logos, or garbled text. Include ONLY the named cast—NEVER add unnamed background bystanders, spectators, "
                            "or extra people.",
                        )
                        if part
                    )
                else:
                    opening_action = str(segment.get("action") or "").strip()
                    if opening_action:
                        opening_frame_prompt = "\n\n".join(
                            part
                            for part in (
                                opening_frame_prompt,
                                f"Frozen anticipation before the first segment's action: {opening_action}. Show the poised moment before it begins.",
                            )
                            if part
                        )
                outputs["opening_keyframe_prompt"] = apply_video_opening_frame_direction(
                    opening_frame_prompt,
                    context.plan.goal.media_type,
                )
        if review_direction and review_direction not in outputs["prompt"]:
            outputs["original_prompt"] = outputs["prompt"]
            outputs["prompt"] = ", ".join(part for part in (outputs["prompt"], f"revision direction: {review_direction}") if part)
            outputs["revised_prompt"] = outputs["prompt"]
        return SkillResult(status="success", outputs=outputs, logs=[f"Prepared prompt package for {segment['segment_id']}."])

    def prepare_h3_segment(self, context: SkillContext) -> SkillResult:
        segment_index = int(context.node.inputs["segment_index"])
        segment = context.state["script-plan"]["segments"][segment_index]
        scene_node = str(context.node.inputs["scene_prompt_node"])
        draft = context.state.node_outputs.get(scene_node)
        if not isinstance(draft, dict):
            raise RuntimeError(f"H3 scene draft '{scene_node}' is missing")

        image_references: list[dict[str, str]] = []
        anchor_nodes = dict(context.node.inputs.get("anchor_nodes") or {})
        recipe = str(context.node.inputs.get("recipe") or "")
        anchor_labels = {
            "first": "<Picture 1>",
            "last": "<Picture 1>" if recipe == "anchor_last" else "<Picture 2>",
        }
        for position, role in (("first", "first-frame input"), ("last", "last-frame input")):
            node_id = str(anchor_nodes.get(position) or "")
            if not node_id:
                continue
            output = context.state.node_outputs.get(node_id)
            path = self._first_path_from_output(
                output,
                ("frame_path", "selected_frame_path", "selected_assets", "saved_files", "media_paths"),
            )
            if path:
                image_references.append({"path": path, "label": anchor_labels[position], "role": role})

        reference_node = str(context.node.inputs.get("reference_node") or "")
        reference_output = context.state.node_outputs.get(reference_node) if reference_node else None
        if isinstance(reference_output, dict):
            references = reference_output.get("reference_manifest") or []
            if isinstance(references, list):
                for reference in references:
                    if not isinstance(reference, dict) or reference.get("type") == "video":
                        continue
                    path = str(reference.get("path") or "").strip()
                    if path:
                        image_references.append(
                            {
                                "path": path,
                                "label": str(reference.get("prompt_label") or "reference image"),
                                "role": str(reference.get("role") or "visual reference"),
                            }
                        )

        outputs = self.prompt_engine.prepare_h3_segment(
            context.plan.goal,
            segment,
            draft_prompt=str(draft.get("prompt") or ""),
            overall_soundscape=str(draft.get("overall_soundscape") or ""),
            non_diegetic_music=str(draft.get("non_diegetic_music") or "N/A"),
            duration_seconds=float(context.node.inputs.get("duration_seconds") or 10.0),
            image_references=image_references,
        )
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"conditioning_image_count": len(image_references)},
            logs=[f"Prepared the final H3 prompt after inspecting {len(image_references)} conditioning image(s)."],
        )

    @staticmethod
    def _first_path_from_output(output: object, keys: tuple[str, ...]) -> str:
        if not isinstance(output, dict):
            return ""
        for key in keys:
            value = output.get(key)
            candidates = value if isinstance(value, list) else [value]
            for candidate in candidates:
                if isinstance(candidate, dict):
                    candidate = candidate.get("path") or candidate.get("file_path")
                path = str(candidate or "").strip()
                if path:
                    return path
        return ""

    def generate_sticker_expressions(self, context: SkillContext) -> SkillResult:
        character = str(context.node.inputs.get("character", "")).strip()
        prompt = str(context.node.inputs.get("prompt", context.plan.goal.prompt)).strip()
        expression_count = int(
            context.node.inputs.get("expression_count")
            or context.plan.goal.constraints.get("sticker_expression_count")
            or 8
        )
        written = self.prompt_engine.sticker_expressions(context.plan.goal, prompt, character, expression_count)
        expressions = written["expressions"]
        return SkillResult(
            status="success",
            outputs={
                "subject": written["subject"],
                "expressions": expressions,
                "expression_count": len(expressions),
            },
            metrics={"expression_count": len(expressions)},
            logs=["Generated a reusable sticker expression set for the agent."],
        )

    def build_sticker_prompt_set(self, context: SkillContext) -> SkillResult:
        written = context.state[context.node.depends_on[0]]
        bundle = self.prompt_engine.build_sticker_prompt_set(
            context.plan.goal, list(written["expressions"]), str(written["subject"])
        )
        return SkillResult(
            status="success",
            outputs=bundle,
            metrics={"prompt_count": int(bundle.get("prompt_count", 0))},
            logs=["Prepared a reusable sticker prompt set."],
        )

    def build_sticker_motion_prompt(self, context: SkillContext) -> SkillResult:
        sticker_batch = context.state[context.node.depends_on[0]]
        items = list(sticker_batch.get("items", []))
        selected_path = ""
        selected_expression = ""
        if items:
            selected_path = str(items[0].get("saved_file", ""))
            selected_expression = str(items[0].get("expression", ""))
        base_prompt = str(items[0].get("prompt", context.plan.goal.prompt)) if items else context.plan.goal.prompt
        character = str(context.plan.goal.constraints.get("character", "") or context.node.inputs.get("character", "")).strip()
        prompt_bundle = self.prompt_engine.build_sticker_motion_prompt(
            context.plan.goal,
            base_prompt=base_prompt,
            character=character,
            selected_expression=selected_expression,
        )
        return SkillResult(
            status="success",
            outputs={
                "image_path": selected_path,
                "prompt": str(prompt_bundle["prompt"]),
                "prompt_mode": str(prompt_bundle.get("prompt_mode", "template")),
            },
            logs=["Prepared an animated sticker motion prompt from the rendered sticker batch."],
        )

    def build_dynamic_sprite_motion_plan(self, context: SkillContext) -> SkillResult:
        plan = self.prompt_engine.build_dynamic_sprite_motion_plan(context.plan.goal)
        frame_map = list(plan.get("frame_map") or [])
        if len(frame_map) != 16:
            raise ValueError("Dynamic sprite motion plan must contain exactly sixteen frame-map entries")
        return SkillResult(
            status="success",
            outputs=plan,
            metrics={"frame_count": len(frame_map)},
            logs=[f"Generated open-ended sprite motion plan '{plan.get('motion_name', '')}'."],
        )

    def build_series_prompt_set(self, context: SkillContext) -> SkillResult:
        members = list(context.plan.goal.constraints.get("series_members") or [])
        if not members:
            raise ValueError("Series carousel requires a resolved cast in series_members")
        bundle = self.prompt_engine.build_series_template(context.plan.goal, members)
        return SkillResult(
            status="success",
            outputs=bundle,
            metrics={"prompt_count": len(bundle["prompt_sets"])},
            logs=["Wrote one shared world with a moment and a spot per cast member."],
        )

    def write_story_card(self, context: SkillContext) -> SkillResult:
        goal = context.plan.goal
        if "page_count" in context.node.inputs:
            goal = replace(
                goal,
                constraints={
                    **goal.constraints,
                    "story_card_page_count": context.node.inputs["page_count"],
                },
            )
        bundle = self.prompt_engine.build_story_card(goal)
        return SkillResult(
            status="success",
            outputs=bundle,
            metrics={"page_count": int(bundle.get("page_count", len(bundle.get("pages", []))))},
            logs=["Wrote a dedicated writing-first story-card draft."],
        )

    def refine_prompt_after_review(self, context: SkillContext) -> SkillResult:
        source = context.state[context.node.depends_on[0]] if context.node.depends_on else {}
        original_prompt = str(source.get("prompt") or context.node.inputs.get("prompt") or context.plan.goal.prompt)
        review_notes = str(context.node.inputs.get("review_notes") or context.plan.goal.constraints.get("review_notes", ""))
        media_paths = context.node.inputs.get("media_paths") or source.get("media_paths") or source.get("saved_files") or []
        selected_assets = self._resolve_many_values(context, ("media_paths", "saved_files", "video_path", "gif_path"))
        if selected_assets:
            media_paths = selected_assets
        outputs = self.prompt_engine.refine_prompt_from_review(
            context.plan.goal,
            original_prompt=original_prompt,
            review_notes=review_notes,
            media_paths=[str(path) for path in media_paths],
        )
        outputs["original_prompt"] = original_prompt
        outputs["revised_prompt"] = str(outputs.get("prompt", original_prompt))
        outputs["review_notes"] = review_notes
        outputs["selected_assets"] = [str(path) for path in media_paths]
        outputs["retry_count"] = int(context.node.inputs.get("retry_count", 1))
        return SkillResult(status="success", outputs=outputs, logs=["Refined prompt after review feedback."])

    @staticmethod
    def _resolve_first_value(context: SkillContext, candidate_keys: tuple[str, ...]) -> str | None:
        return resolve_dependency_value(context, candidate_keys)

    @staticmethod
    def _resolve_many_values(context: SkillContext, candidate_keys: tuple[str, ...]) -> list[str]:
        return list(dict.fromkeys(collect_output_values(context, candidate_keys)))


class AgentMediaSkills:
    def __init__(
        self,
        tools: ToolRegistry,
        output_root: Path,
        prompt_engine: LLMPromptEngine | None = None,
    ) -> None:
        self.tools = tools
        self.output_root = output_root
        self.prompt_engine = prompt_engine or LLMPromptEngine(mode="template")
        self.output_root.mkdir(parents=True, exist_ok=True)

    def ensure_workflow(self, context: SkillContext) -> SkillResult:
        result = self.tools.call(
            "asset.ensure_workflow_ready",
            {
                "workflow_name": context.node.inputs["workflow_name"],
            },
        )
        return asset_check_result(result, "Checked workflow assets for an agent step.")

    def refine_image(self, context: SkillContext) -> SkillResult:
        workflow_name = str(
            context.node.inputs.get("workflow_name")
            or context.plan.goal.constraints.get("refine_workflow_name")
            or context.plan.goal.constraints.get("identity_refine_workflow_name")
            or ""
        )
        prompt_key = str(context.node.inputs.get("prompt_key") or "").strip()
        prompt = ""
        if prompt_key:
            for dependency in reversed(context.node.depends_on):
                dependency_output = context.state[dependency]
                resolved_prompt = dependency_output.get(prompt_key)
                if isinstance(resolved_prompt, str) and resolved_prompt.strip():
                    prompt = resolved_prompt.strip()
                    break
        prompt = include_role_description(prompt or self._resolve_prompt(context), context.plan.goal)
        payload = {
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "img2img")),
            "image_path": self._resolve_image_path(context),
            "prompt": prompt,
            "negative_prompt": self._resolve_negative_prompt(context),
        }
        if workflow_name:
            payload["workflow_name"] = workflow_name
        result = self.tools.call(
            "comfy.workflow.image_to_image",
            payload,
        )
        return SkillResult(
            status="success",
            outputs=result,
            metrics={"image_count": len(result.get("saved_files", []))},
            logs=["Refined an input image with an agent media primitive."],
        )

    def generate_keyframe(self, context: SkillContext) -> SkillResult:
        media_type = str(context.plan.goal.media_type or "").strip().lower()

        def apply_art_direction(prompt: str) -> str:
            prompt = include_role_description(prompt, context.plan.goal)
            if media_type in {"sticker_pack", "animated_sticker"}:
                prompt = apply_isolated_subject_art_direction(prompt)
            prompt = include_visual_style_profile(
                prompt, context.plan.goal, image_generation=True
            )
            return include_image_prompt_quality_clause(
                prompt, context.plan.goal, image_generation=True
            )

        use_prior_frame = bool(context.node.inputs.get("use_prior_frame", True))
        prior_frame_path = context.node.inputs.get("prior_frame_path") if use_prior_frame else None
        if use_prior_frame and not prior_frame_path:
            prior_frame_path = resolve_dependency_value(
                context,
                ("prior_frame_path", "frame_path", "selected_frame_path", "selected_assets", "saved_files"),
            )
        if isinstance(prior_frame_path, str) and prior_frame_path:
            workflow_name = str(
                context.node.inputs.get("identity_refine_workflow_name")
                or context.plan.goal.constraints.get("refine_workflow_name")
                or context.plan.goal.constraints.get("identity_refine_workflow_name")
                or "flux3_image_klein_img2img"
            )
            payload = {
                "workflow_name": workflow_name,
                "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "segment_keyframe")),
                "image_path": prior_frame_path,
                "prompt": apply_art_direction(self._resolve_prompt(context)),
                "negative_prompt": self._resolve_negative_prompt(context),
                # Continuity refinement is also the source of auto-generated
                # Ref2VA candidates. Preserve the requested bundle size
                # instead of collapsing every planned-anchor refinement to one
                # image before reference validation.
                "image_count": max(1, int(context.node.inputs.get("image_count", 1))),
            }
            seed = context.node.inputs.get("seed")
            if seed is not None:
                payload["seed"] = int(seed)
            denoise = context.node.inputs.get("denoise")
            if denoise is not None:
                payload["denoise"] = float(denoise)
            result = self.tools.call("comfy.workflow.image_to_image", payload)
            log = "Generated a continuity keyframe from a prior frame."
        else:
            workflow_name = str(
                context.plan.goal.constraints.get("keyframe_workflow_name")
                or context.node.inputs["workflow_name"]
            )
            prompt = apply_art_direction(self._resolve_prompt(context))
            negative_prompt = self._resolve_negative_prompt(context)
            payload = {
                "workflow_name": workflow_name,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": int(context.node.inputs.get("width", 1024)),
                "height": int(context.node.inputs.get("height", 1024)),
                "image_count": max(1, int(context.node.inputs.get("image_count", 1))),
                "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "segment_keyframe")),
            }
            seed = context.node.inputs.get("seed")
            if seed is not None:
                payload["seed"] = int(seed)
            result = self.tools.call("comfy.workflow.text_to_image", payload)
            log = "Generated keyframe candidates."
        generated_paths = self._output_paths(result)
        result = dict(result)
        result["generated_files"] = list(generated_paths)
        result["saved_files"] = list(generated_paths)
        result["rejected_files"] = []
        result["rejected_asset_details"] = []
        return SkillResult(
            status="success",
            outputs=result,
            metrics={"image_count": len(generated_paths)},
            logs=[log],
        )

    def confirm_keyframe_source_files(self, context: SkillContext) -> SkillResult:
        opening_node = str(context.node.inputs.get("opening_node") or context.node.depends_on[0])
        use_last_frame = bool(context.node.inputs.get("use_last_frame", False))
        ending_node = str(
            context.node.inputs.get("ending_node")
            or (context.node.depends_on[1] if len(context.node.depends_on) > 1 else "")
        )
        frame_specs = [("opening", opening_node)]
        if use_last_frame:
            if not ending_node:
                raise ValueError("Native H3 use_last_frame=true requires an ending_node")
            frame_specs.append(("ending", ending_node))

        source_checks: list[dict[str, object]] = []
        final_paths: dict[str, str] = {}
        for label, node_id in frame_specs:
            frame_path = self._first_output_path(context.state.node_outputs.get(node_id, {}))
            if not frame_path:
                raise ValueError(f"{label} frame output is missing")
            if not Path(frame_path).is_file():
                raise ValueError(f"{label} frame file is missing: {frame_path}")
            source_checks.append({"path": frame_path, "check": "file_exists"})
            final_paths[label] = frame_path

        outputs: dict[str, object] = {
            "first_frame_path": final_paths["opening"],
            "character": str(
                context.node.inputs.get("character")
                or context.plan.goal.constraints.get("character")
                or ""
            ).strip().lower(),
            "source_checks": source_checks,
            "identity_check": "not_applied",
            "use_last_frame": use_last_frame,
            "regenerated_count": 0,
        }
        if use_last_frame:
            outputs["last_frame_path"] = final_paths["ending"]
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"source_frame_count": len(frame_specs), "regenerated_count": 0},
            logs=[
                f"Confirmed {'opening and ending' if use_last_frame else 'opening'} frame source file(s); "
                "identity review was not applied and Discord owns creative review."
            ],
        )

    def confirm_last_frame_source(self, context: SkillContext) -> SkillResult:
        frame_node = str(context.node.inputs.get("frame_node") or context.node.depends_on[0])
        frame_path = self._first_output_path(context.state.node_outputs.get(frame_node, {}))
        if not frame_path:
            raise ValueError("Native H3 L2VA input gate requires a last-frame output")
        if not Path(frame_path).is_file():
            raise ValueError(f"Native H3 L2VA last-frame file is missing: {frame_path}")

        character = str(
            context.node.inputs.get("character")
            or context.plan.goal.constraints.get("character")
            or ""
        ).strip().lower()
        preserve = bool(context.node.inputs.get("preserve_last_frame", True))
        return SkillResult(
            status="success",
            outputs={
                "first_frame_path": "",
                "last_frame_path": frame_path,
                "character": character,
                "source_checks": [{"path": frame_path, "check": "file_exists"}],
                "identity_check": "not_applied",
                "preserve_last_frame": preserve,
                "regenerated_count": 0,
            },
            metrics={"source_frame_count": 1, "regenerated_count": 0},
            logs=[
                "Confirmed the selected last-frame source file; identity review was not applied "
                "and Discord owns creative review."
            ],
        )

    def animate_image(self, context: SkillContext) -> SkillResult:
        workflow_name = str(context.node.inputs.get("workflow_name", ""))
        raw_prompt = self._resolve_prompt(context)
        if workflow_name == "minimax_h3_i2va":
            brief = context.state.node_outputs.get("idea-brief", {})
            length = context.node.inputs.get("length")
            duration_seconds = (
                float(length) / 24.0
                if length is not None
                else float(context.plan.goal.duration_seconds or 10)
            )
            i2va_description = (
                "The attached image is the exact opening frame. Preserve its visible subject identity, "
                "pose, silhouette, colors, composition, and existing props. Keep the frame's look "
                "unchanged, with no morphing or new objects, and keep the camera locked with no push-in, pan, or cut. "
                "Continue immediately from this frame through the following motion: "
                f"{raw_prompt}"
            )
            prompt = format_h3_video_prompt(
                i2va_description,
                mode="i2va",
                duration_seconds=duration_seconds,
                overall_soundscape=str(
                    brief.get("overall_soundscape")
                    or "Sound follows the scene's visible physical actions and setting."
                ),
                non_diegetic_music=str(brief.get("non_diegetic_music") or "N/A"),
            )
        else:
            prompt = include_visual_style_profile(raw_prompt, context.plan.goal)
        payload: dict[str, object] = {
            "workflow_name": workflow_name,
            "run_dir": str(self._build_run_dir(context.plan.goal.prompt, "i2v")),
            "prompt": prompt,
            "video_count": int(
                context.node.inputs.get("video_count")
                or context.plan.goal.constraints.get("video_count")
                or 1
            ),
            "width": context.node.inputs.get("width"),
            "height": context.node.inputs.get("height"),
        }
        # Text-to-video may have a generated cover upstream. Its cover is not
        # an H3 starting frame; only the image-conditioned workflow consumes it.
        if workflow_name != "minimax_h3_t2va":
            payload["image_path"] = self._resolve_image_path(context)
        seed = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        if seed is not None:
            payload["seed"] = int(seed)
        if context.plan.goal.media_type == "long_video" and workflow_name.startswith("minimax_h3_"):
            constraints = context.plan.goal.constraints
            payload.update(
                {
                    "width": int(constraints.get("longvideo_h3_width", 512)),
                    "height": int(constraints.get("longvideo_h3_height", 288)),
                    "length": int(constraints.get("longvideo_h3_length", 124)),
                }
            )
        elif workflow_name.startswith("minimax_h3_") and context.node.inputs.get("length") is not None:
            payload["length"] = int(context.node.inputs["length"])
        result = self.tools.call("comfy.render_h3", payload)
        return SkillResult(
            status="success",
            outputs=result,
            metrics={"video_count": len(result.get("saved_files", []))},
            logs=["Animated an image with an agent media primitive."],
        )

    def render_image_batch(self, context: SkillContext) -> SkillResult:
        prompt_sets = list(context.state[context.node.depends_on[0]].get("prompt_sets", []))
        if not prompt_sets:
            raise ValueError("Image batch rendering requires at least one prompt variant.")
        workflow_name = str(context.node.inputs["workflow_name"])
        width = int(context.node.inputs.get("width", 1024))
        height = int(context.node.inputs.get("height", 1024))
        negative_prompt = str(context.node.inputs.get("negative_prompt") or self._resolve_negative_prompt(context))
        images_per_prompt = int(
            context.node.inputs.get("images_per_prompt")
            or context.plan.goal.constraints.get("images_per_prompt")
            or 1
        )
        requested_image_count = context.node.inputs.get("image_count")
        if requested_image_count is not None:
            requested_image_count = max(1, int(requested_image_count))
            if requested_image_count < len(prompt_sets):
                raise ValueError(
                    "Image batch candidate count cannot be smaller than its prompt count."
                )
            base_count, extra_count = divmod(requested_image_count, len(prompt_sets))
            image_counts = [
                base_count + (1 if index < extra_count else 0)
                for index in range(len(prompt_sets))
            ]
        else:
            image_counts = [images_per_prompt] * len(prompt_sets)
        media_type = str(context.plan.goal.media_type or "").strip().lower()
        native_h3_keyframe = media_type in {
            "native_h3_story",
            "native_h3_fl2va_story",
            "native_h3_loop_story",
        }
        run_dir = self._build_run_dir(context.plan.goal.prompt, str(context.node.inputs.get("suffix", "batch_images")))
        saved_files: list[str] = []
        item_runs: list[dict[str, str]] = []
        seed_value = context.node.inputs.get("seed", context.plan.goal.constraints.get("seed"))
        seed_base = int(seed_value) if seed_value is not None else None
        rendered_count = 0
        reference_image_path = str(context.node.inputs.get("reference_image_path") or "").strip()
        reference_mode = str(
            context.node.inputs.get("reference_mode")
            or context.plan.goal.constraints.get("serial_opening_reference_mode")
            or "identity"
        ).strip()
        for index, (prompt_set, prompt_image_count) in enumerate(
            zip(prompt_sets, image_counts, strict=True), start=1
        ):
            label = slug_path_component(
                prompt_set.get("label", f"item_{index:02d}"),
                default=f"item-{index:02d}",
            )
            item_dir = run_dir / label
            prompt = str(prompt_set["prompt"])
            # A self-contained prompt already carries its identity and look;
            # anything appended would bury the pose it leads with.
            if not prompt_set.get("self_contained"):
                if not native_h3_keyframe:
                    prompt = include_role_description(prompt, context.plan.goal)
                if media_type in {"sticker_pack", "animated_sticker"}:
                    prompt = apply_isolated_subject_art_direction(prompt)
                prompt = include_visual_style_profile(
                    prompt, context.plan.goal, image_generation=True
                )
                prompt = include_image_prompt_quality_clause(
                    prompt, context.plan.goal, image_generation=True
                )
            if reference_image_path:
                if reference_mode == "prior_episode_tail":
                    edit_prompt = (
                        "Continue directly from the attached ending frame of the previous episode as the immediate next "
                        "moment in the SAME recognizable world. Preserve the EXACT protagonist identity, facial design, "
                        "proportions, art style, linework, color palette, lighting, architectural landmarks, and recurring "
                        "props from the reference frame (re-rendering cleanly with sharp crisp detail, never switching art "
                        "medium, never teleporting into an unrelated room, and never drawing any text, letters, logos, or "
                        f"words on any sign or surface), advancing naturally into this opening instant and pose: {prompt}"
                    )
                else:
                    edit_prompt = (
                        "Keep the EXACT protagonist identity, facial design, proportions, linework, shading, and art style "
                        "from the reference image unchanged (never switch to 3D CGI if the reference is 2D, and never draw "
                        "any text, letters, logos, or words on any sign or arch), while placing the protagonist in this "
                        f"brand-new scene and pose: {prompt}"
                    )
                render_payload = {
                    "workflow_name": workflow_name,
                    "image_path": reference_image_path,
                    "prompt": edit_prompt,
                    "negative_prompt": negative_prompt,
                    "image_count": prompt_image_count,
                    "run_dir": str(item_dir),
                }
                if seed_base is not None:
                    render_payload["seed"] = (seed_base + rendered_count) % (2**64)
                result = self.tools.call(
                    "comfy.workflow.image_to_image", render_payload
                )
            else:
                render_payload = {
                    "workflow_name": workflow_name,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "width": width,
                    "height": height,
                    "image_count": prompt_image_count,
                    "run_dir": str(item_dir),
                }
                if seed_base is not None:
                    render_payload["seed"] = (seed_base + rendered_count) % (2**64)
                result = self.tools.call(
                    "comfy.workflow.text_to_image", render_payload
                )
            generated = [str(path) for path in result.get("saved_files", [])]
            saved_files.extend(generated)
            rendered_count += prompt_image_count
            item_runs.append(
                {
                    "label": label,
                    "presentation": str(prompt_set.get("presentation", "")),
                    "prompt": prompt,
                    "expression": str(prompt_set.get("expression", "")),
                    "run_dir": str(item_dir),
                    "saved_file": generated[0] if generated else "",
                }
            )
        return SkillResult(
            status="success",
            outputs={
                "run_dir": str(run_dir),
                "saved_files": saved_files,
                "items": item_runs,
            },
            metrics={"image_count": len(saved_files)},
            logs=[f"Rendered {len(saved_files)} images as a reusable batch primitive."],
        )
    def render_story_card_vignette(self, context: SkillContext) -> SkillResult:
        """Render one small vignette for each story-card page."""

        story_output = context.state[context.node.inputs.get("story_node", "story-card-write")]
        story = validate_story_card_payload(dict(story_output))
        workflow_name = str(context.node.inputs["workflow_name"])
        render_tool = str(context.node.inputs.get("render_tool") or "comfy.workflow.text_to_image")
        width, height = story_card_vignette_size(
            int(context.node.inputs.get("width", STORY_CARD_DEFAULT_WIDTH)),
            int(context.node.inputs.get("height", STORY_CARD_DEFAULT_HEIGHT)),
        )
        run_dir = self._build_run_dir(context.plan.goal.prompt, "story_card_vignette")
        goal_style = context.plan.goal.constraints.get("visual_style_profile")
        # The card owns its cream-paper look (STORY_CARD_VIGNETTE_STYLE); a catalog
        # style appended last would override it, so the style lends colours only.
        palette_only = {"palette": goal_style.get("palette")} if isinstance(goal_style, dict) else None
        image_goal = replace(
            context.plan.goal,
            media_type="image",
            constraints={**context.plan.goal.constraints, "visual_style_profile": palette_only},
        )
        negative_prompt = "; ".join(
            part for part in (str(story["negative_prompt"]), style_profile_avoidance(image_goal)) if part
        )
        # The writer already resolved the pinned or random seed, so the recorded lineage is what renders.
        base_seed = resolve_story_card_visual_seed(story.get("visual_seed"))
        vignette_paths: list[str] = []
        prompts: list[str] = []
        for page in story["pages"]:
            prompt = include_visual_style_profile(page["vignette_prompt"], image_goal)
            prompt = include_image_prompt_quality_clause(prompt, image_goal, image_generation=True)
            result = self.tools.call(
                render_tool,
                {
                    "workflow_name": workflow_name,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "width": width,
                    "height": height,
                    "image_count": 1,
                    "run_dir": str(run_dir / f"page_{int(page['page']):02d}"),
                    # A different seed per page keeps compositions from repeating.
                    "seed": (base_seed + int(page["page"]) - 2) % STORY_CARD_SEED_MAX + 1,
                },
            )
            generated = [str(path) for path in result.get("saved_files", []) if str(path)]
            if not generated:
                raise RuntimeError(f"Story-card vignette render for page {page['page']} produced no image")
            vignette_paths.append(generated[0])
            prompts.append(prompt)
        return SkillResult(
            status="success",
            outputs={
                "run_dir": str(run_dir),
                "vignette_paths": vignette_paths,
                "prompts": prompts,
                "visual_seed": base_seed,
            },
            metrics={"vignette_count": len(vignette_paths)},
            logs=[f"Rendered {len(vignette_paths)} text-to-image vignettes, one per story-card page."],
        )

    def compose_story_card(self, context: SkillContext) -> SkillResult:
        story_output = context.state[context.node.inputs.get("story_node", "story-card-write")]
        vignette_output = context.state[context.node.inputs.get("vignette_node", "story-card-vignette")]
        story = validate_story_card_payload(dict(story_output))
        output_dir = Path(str(vignette_output.get("run_dir") or self._build_run_dir(context.plan.goal.prompt, "story_card"))) / "cards"
        render_result = render_story_card_images(
            vignette_paths=[str(path) for path in vignette_output["vignette_paths"]],
            story=story,
            output_dir=output_dir,
            width=int(context.node.inputs.get("width", STORY_CARD_DEFAULT_WIDTH)),
            height=int(context.node.inputs.get("height", STORY_CARD_DEFAULT_HEIGHT)),
            font_path=str(context.node.inputs.get("font_path") or context.plan.goal.constraints.get("story_card_font_path") or "") or None,
            brand_label=str(context.node.inputs.get("brand_label", "STORY NOTE")),
        )
        summary_path = output_dir / "story_card_summary.json"
        summary = {
            "goal": context.plan.goal.prompt,
            "media_type": context.plan.goal.media_type,
            "story": story,
            "vignette_paths": vignette_output["vignette_paths"],
            "render": render_result,
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_files = [*render_result["saved_files"], str(summary_path)]
        return SkillResult(
            status="success",
            outputs={
                **render_result,
                "summary_path": str(summary_path),
                "saved_files": saved_files,
                "story": story,
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
            },
            metrics={"page_count": len(render_result["saved_files"])},
            logs=["Composed exact Traditional-Chinese text on cream paper above a faded vignette."],
        )

    def narrate_text(self, context: SkillContext) -> SkillResult:
        output_name = str(context.node.inputs.get("output_name", "narration.mp3"))
        run_dir = self._build_run_dir(context.plan.goal.prompt, "tts")
        audio_dir = run_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        text = str(context.node.inputs.get("text") or self._resolve_text(context))
        result = self.tools.call(
            "audio.generate_tts_real",
            {
                "text": text,
                "output_path": str(audio_dir / output_name),
                "voice": str(context.node.inputs.get("voice", "en-US-AriaNeural")),
                "rate": str(context.node.inputs.get("rate", "+0%")),
            },
        )
        return SkillResult(status="success", outputs=result, logs=["Generated narration audio for an agent step."])

    def concat_audio_tracks(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "audio_concat")
        audio_dir = run_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        result = self.tools.call(
            "audio.concat_tracks",
            {
                "audio_paths": context.node.inputs.get("audio_paths") or self._resolve_many(context, ("audio_path",)),
                "output_path": str(audio_dir / "merged.mp3"),
            },
        )
        return SkillResult(status="success", outputs=result, logs=["Concatenated audio tracks for an agent step."])

    def concat_videos(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "concat")
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        video_node_ids = context.node.inputs.get("video_node_ids")
        if not isinstance(video_node_ids, list) or not video_node_ids:
            raise RuntimeError("Video concatenation requires its ordered video_node_ids")
        video_paths: list[str] = []
        for node_id in video_node_ids:
            output = context.state.node_outputs.get(str(node_id))
            if not isinstance(output, dict):
                raise RuntimeError(f"Video concatenation has no output for node '{node_id}'")
            path_value = (
                output.get("video_path")
                or output.get("final_video_path")
                or output.get("saved_files")
            )
            if isinstance(path_value, list):
                path_value = next((value for value in path_value if value), "")
            path = str(path_value or "").strip()
            if not path:
                raise RuntimeError(f"Video concatenation has no video path for node '{node_id}'")
            video_paths.append(path)
        result = self.tools.call(
            "media.concat_videos",
            {
                "video_paths": video_paths,
                "output_path": str(video_dir / "merged.mp4"),
                "method": str(context.node.inputs.get("method", "demuxer")),
            },
        )
        return SkillResult(status="success", outputs=result, logs=["Concatenated videos for an agent step."])

    def apply_editorial_pacing(self, context: SkillContext) -> SkillResult:
        video_node = str(context.node.inputs.get("video_node") or "").strip()
        video_output = context.state.node_outputs.get(video_node)
        if not isinstance(video_output, dict):
            raise RuntimeError("Editorial pacing requires the assembled video output")
        video_path_value = (
            video_output.get("video_path")
            or video_output.get("final_video_path")
            or video_output.get("saved_files")
        )
        if isinstance(video_path_value, list):
            video_path_value = next((value for value in video_path_value if value), "")
        video_path = str(video_path_value or "").strip()
        if not video_path:
            raise RuntimeError("The source video has no output path")

        pacing_plan = self.tools.call(
            "media.analyze_editorial_pacing", {"video_path": video_path}
        )
        segments = pacing_plan.get("segments") if isinstance(pacing_plan, dict) else None
        if not isinstance(segments, list) or not segments:
            raise RuntimeError("Automatic editorial pacing returned no timeline")
        segments = [dict(segment) for segment in segments if isinstance(segment, dict)]
        if not segments:
            raise RuntimeError("Automatic editorial pacing returned no usable timeline")
        method = str(pacing_plan.get("method") or "motion_energy")

        source_duration = sum(
            float(segment["end_seconds"]) - float(segment["start_seconds"])
            for segment in segments
        )
        minimum_duration = min(
            MIN_VIDEO_DURATION_SECONDS,
            float(context.plan.goal.duration_seconds)
            if context.plan.goal.duration_seconds > 0
            else MIN_VIDEO_DURATION_SECONDS,
        )
        fitted_speeds = fit_speeds_to_minimum_duration(
            [
                float(segment["end_seconds"]) - float(segment["start_seconds"])
                for segment in segments
            ],
            [float(segment["speed_factor"]) for segment in segments],
            minimum_duration,
        )
        for segment, speed in zip(segments, fitted_speeds):
            segment["speed_factor"] = speed

        run_dir = self._build_run_dir(context.plan.goal.prompt, "editorial_pacing")
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        result = self.tools.call(
            "media.apply_editorial_pacing",
            {
                "video_path": video_path,
                "output_path": str(video_dir / "editorial.mp4"),
                "segments": segments,
            },
        )
        result["pacing_method"] = method
        result["pacing_segments"] = segments
        result["final_video_path"] = result.get("video_path", "")
        actual_speed_factors = [float(segment["speed_factor"]) for segment in segments]
        return SkillResult(
            status="success",
            outputs=result,
            metrics={
                "segment_count": len(segments),
                "speed_factors": actual_speed_factors,
                "source_duration": source_duration,
                "minimum_duration": minimum_duration,
            },
            logs=[
                f"Rendered automatic editorial pacing using {method}: "
                + ", ".join(f"{speed:g}x" for speed in actual_speed_factors)
                + "; quiet beats are compressed, slowed action uses interpolation and audio stays synchronized."
            ],
        )

    def nvidia_vfx_postprocess(self, context: SkillContext) -> SkillResult:
        video_paths = context.node.inputs.get("video_paths")
        if isinstance(video_paths, str):
            source_paths = [video_paths]
        elif isinstance(video_paths, list):
            source_paths = [str(path) for path in video_paths if str(path)]
        else:
            source_paths = []
        if not source_paths:
            video_path = str(
                context.node.inputs.get("video_path") or ""
            )
            if video_path:
                source_paths = [video_path]
            else:
                video_path = self._resolve_first(
                    context, ("video_path", "final_video_path")
                )
                if video_path:
                    source_paths = [video_path]
                else:
                    source_paths = self._resolve_many(
                        context, ("saved_files", "media_paths")
                    )

        video_extensions = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}
        source_paths = [
            path
            for path in source_paths
            if Path(path).suffix.lower() in video_extensions
        ]
        if not source_paths:
            raise RuntimeError(
                f"No video paths available for node '{context.node.node_id}'"
            )

        run_suffix = f"nvidia_vfx_postprocess_{uuid.uuid4().hex[:12]}"
        run_dir = self._build_run_dir(context.plan.goal.prompt, run_suffix)
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, object]] = []
        for index, source_path in enumerate(source_paths, start=1):
            source = Path(source_path)
            output_stem = f"{source.stem}_nvidia_vfx"
            if len(source_paths) > 1:
                output_stem += f"_{index:02d}"
            result = self.tools.call(
                "comfy.nvidia_vfx_postprocess",
                {
                    "video_path": str(source),
                    "output_path": str(video_dir / f"{output_stem}.mp4"),
                },
            )
            results.append(result)
        output_paths = [str(result["video_path"]) for result in results]
        summary_paths = [str(result["summary_path"]) for result in results]
        first = results[0]
        return SkillResult(
            status="success",
            outputs={
                "video_path": output_paths[0],
                "final_video_path": output_paths[0],
                "saved_files": output_paths,
                "summary_paths": summary_paths,
                "video_results": results,
            },
            metrics={
                "video_count": len(results),
                "chunk_count": sum(int(result["chunk_count"]) for result in results),
                "wall_seconds": sum(float(result["wall_seconds"]) for result in results),
                "fps": float(first["result"]["fps"]),
                "width": int(first["result"]["width"]),
                "height": int(first["result"]["height"]),
            },
            logs=[
                "Upscaled final video 3x with NVIDIA ULTRA and doubled its frame rate with NVIDIA MEDIUM interpolation."
            ],
        )

    def normalize_video_canvas(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "video_canvas")
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(
            context.node.inputs.get("video_path")
            or self._resolve_first(context, ("video_path", "saved_files", "media_paths"))
            or ""
        )
        if not video_path:
            raise RuntimeError(f"No video path available for node '{context.node.node_id}'")
        width = int(context.node.inputs["target_width"])
        height = int(context.node.inputs["target_height"])
        result = self.tools.call(
            "media.normalize_video_canvas",
            {
                "video_path": video_path,
                "output_path": str(video_dir / f"{Path(video_path).stem}_{width}x{height}.mp4"),
                "target_width": width,
                "target_height": height,
                "background": str(context.node.inputs.get("background", "#15151f")),
            },
        )
        outputs = dict(result)
        if outputs.get("video_path"):
            outputs["final_video_path"] = outputs["video_path"]
        return SkillResult(
            status="success",
            outputs=outputs,
            metrics={"width": width, "height": height},
            logs=[f"Normalized final video canvas to {width}x{height} without changing its aspect ratio."],
        )

    def trim_video(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "video_trim")
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(
            context.node.inputs.get("video_path")
            or self._resolve_first(context, ("video_path", "saved_files", "media_paths"))
            or ""
        )
        if not video_path:
            raise RuntimeError(f"No video path available for node '{context.node.node_id}'")
        output_name = str(
            context.node.inputs.get("output_name")
            or f"{Path(video_path).stem}_trimmed.mp4"
        )
        if Path(output_name).name != output_name:
            raise ValueError("video trim output_name must be a filename")
        duration_seconds = float(
            context.node.inputs.get("duration_seconds")
            or context.plan.goal.duration_seconds
        )
        result = self.tools.call(
            "media.trim_video",
            {
                "video_path": video_path,
                "output_path": str(video_dir / output_name),
                "duration_seconds": duration_seconds,
                "normalize_audio": bool(context.node.inputs.get("normalize_audio", False)),
            },
        )
        serial_store = store_from_constraints(context.plan.goal.constraints)
        if serial_store is not None and context.node.inputs.get("segment_index") is not None:
            episode_id = str(context.plan.goal.constraints.get("serial_episode_id") or "").strip()
            if not episode_id:
                raise RuntimeError("Serial segment delivery requires a persisted episode ID")
            delivered_path = result.get("final_video_path") or result.get("video_path")
            if isinstance(delivered_path, list):
                delivered_path = next((path for path in delivered_path if path), "")
            if not delivered_path:
                delivered_path = next(
                    (path for path in result.get("saved_files", []) if path), ""
                )
            if not delivered_path:
                raise RuntimeError("Video trim did not expose its delivered MP4 path")
            serial_store.bind_delivered_video(
                episode_id,
                int(context.node.inputs.get("segment_index", 0)) + 1,
                str(delivered_path),
            )
        return SkillResult(
            status="success",
            outputs=result,
            metrics={"duration_seconds": duration_seconds},
            logs=[f"Trimmed final video to {duration_seconds:g} seconds."],
        )

    def merge_audio_video(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "mux")
        video_dir = run_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        result = self.tools.call(
            "media.merge_audio_video",
            {
                "video_path": str(context.node.inputs.get("video_path") or self._resolve_first(context, ("video_path", "saved_files"))),
                "audio_path": str(context.node.inputs.get("audio_path") or self._resolve_first(context, ("audio_path",))),
                "output_path": str(video_dir / "muxed.mp4"),
            },
        )
        return SkillResult(status="success", outputs=result, logs=["Muxed audio and video for an agent step."])

    def video_to_gif(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "gif")
        gif_dir = run_dir / "gif"
        gif_dir.mkdir(parents=True, exist_ok=True)
        result = self.tools.call(
            "media.video_to_gif",
            {
                "video_path": str(context.node.inputs.get("video_path") or self._resolve_first(context, ("video_path", "saved_files"))),
                "output_path": str(gif_dir / "preview.gif"),
                "fps": int(context.node.inputs.get("fps", 12)),
                "scale_width": int(context.node.inputs.get("scale_width", 512)),
            },
        )
        return SkillResult(status="success", outputs=result, logs=["Created a GIF preview for an agent step."])

    def qa_video(self, context: SkillContext) -> SkillResult:
        video_path = str(
            context.node.inputs.get("video_path")
            or self._resolve_first(context, ("video_path", "saved_files", "media_paths"))
            or ""
        )
        if not video_path:
            raise RuntimeError(f"No video path available for node '{context.node.node_id}'")
        qa_dir = self._build_run_dir(context.plan.goal.prompt, "video_qa")
        payload = {
            "video_path": video_path,
            "target_duration": context.node.inputs.get("target_duration"),
            "minimum_duration": context.node.inputs.get(
                "minimum_duration", MIN_VIDEO_DURATION_SECONDS
            ),
            "duration_tolerance": float(context.node.inputs.get("duration_tolerance", 0.6)),
            "expected_fps": context.node.inputs.get("expected_fps"),
            "require_audio": bool(context.node.inputs.get("require_audio", False)),
            "require_stereo_audio": bool(context.node.inputs.get("require_stereo_audio", False)),
            "analyze_audio": bool(context.node.inputs.get("analyze_audio", False)),
            "contact_sheet_path": str(qa_dir / "contact_sheet.jpg"),
            "frame_count": int(context.node.inputs.get("frame_count", 6)),
            "columns": int(context.node.inputs.get("columns", 3)),
            "scale_width": int(context.node.inputs.get("scale_width", 480)),
        }
        result = self.tools.call("media.video_qa", payload)
        observed_passed = bool(result.get("passed", False))
        result["automatic_gate_applied"] = False
        result["observed_passed"] = observed_passed
        serial_store = store_from_constraints(context.plan.goal.constraints)
        if serial_store is not None:
            segment_index = context.node.inputs.get("segment_index")
            episode_id = str(context.plan.goal.constraints.get("serial_episode_id") or "").strip()
            if not episode_id:
                raise RuntimeError("Serial technical QA requires a persisted episode ID")
            if segment_index is not None:
                serial_store.record_technical_qa(
                    episode_id,
                    int(segment_index) + 1,
                    video_path,
                    observed_passed,
                    result,
                )
            elif observed_passed:
                serial_store.complete_episode(episode_id, "success", video_path)
            if not observed_passed:
                return SkillResult(
                    status="failed",
                    outputs=result,
                    metrics={
                        "observed_passed": False,
                        "duration": result.get("duration", 0),
                    },
                    logs=["Stopped serial continuation because the segment failed technical QA."],
                )
        return SkillResult(
            status="success",
            outputs=result,
            metrics={
                "observed_passed": observed_passed,
                "duration": result.get("duration", 0),
            },
            logs=["Recorded video inspection for Discord review; automatic DQ is disabled."],
        )

    def extract_last_frame(self, context: SkillContext) -> SkillResult:
        run_dir = self._build_run_dir(context.plan.goal.prompt, "frame")
        frame_dir = run_dir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        output_name = str(context.node.inputs.get("output_name", "last_frame.png"))
        video_path = str(
            context.node.inputs.get("video_path")
            or self._resolve_first(context, ("video_path", "saved_files", "media_paths"))
        )
        serial_store = store_from_constraints(context.plan.goal.constraints)
        episode_id = str(context.plan.goal.constraints.get("serial_episode_id") or "").strip()
        segment_number = int(context.node.inputs.get("segment_index", 0)) + 1
        if serial_store is not None:
            if not episode_id:
                raise RuntimeError("Serial tail extraction requires a persisted episode ID")
            serial_store.assert_can_continue(episode_id, segment_number, video_path)
        frame_path = frame_dir / output_name
        result = self.tools.call(
            "media.extract_last_frame",
            {
                "video_path": video_path,
                "output_path": str(frame_path),
            },
        )
        if serial_store is not None:
            serial_store.record_tail(
                episode_id,
                segment_number,
                video_path,
                str(result.get("frame_path") or frame_path),
                episode_end=bool(context.node.inputs.get("episode_end", False)),
            )
        return SkillResult(status="success", outputs=result, logs=["Extracted a tail frame for an agent step."])

    def collect_outputs(self, context: SkillContext) -> SkillResult:
        keys = tuple(context.node.inputs.get("keys", ["saved_files", "video_path", "audio_path", "gif_path", "frame_path"]))
        collected: dict[str, list[str]] = {}
        for dependency in context.node.depends_on:
            dependency_output = context.state[dependency]
            for key in keys:
                value = dependency_output.get(key)
                if isinstance(value, list) and value:
                    collected.setdefault(key, []).extend(str(item) for item in value)
                elif isinstance(value, str) and value:
                    collected.setdefault(key, []).append(value)
        preferred_video_node = str(context.node.inputs.get("preferred_video_node") or "").strip()
        if preferred_video_node:
            preferred_output = context.state.node_outputs.get(preferred_video_node, {})
            if isinstance(preferred_output, dict):
                preferred_video = preferred_output.get("video_path") or preferred_output.get("final_video_path")
                if isinstance(preferred_video, list):
                    preferred_video = next((item for item in preferred_video if item), "")
                if preferred_video:
                    preferred_path = str(preferred_video)
                    collected["final_video_path"] = [preferred_path]
                    collected["video_path"] = [preferred_path]
        collected = {key: list(dict.fromkeys(values)) for key, values in collected.items()}
        collected["prompt_lineage"] = self._collect_prompt_lineage(context)
        collected["node_prompt_modes"] = self._collect_node_prompt_modes(context)
        return SkillResult(status="success", outputs=collected, logs=["Collected upstream artifacts for an agent step."])

    def persist_workflow_summary(self, context: SkillContext) -> SkillResult:
        summary_name = str(context.node.inputs.get("summary_name") or f"{context.plan.workflow_name}_summary.json")
        summary_scope = str(context.node.inputs.get("summary_scope") or context.plan.workflow_name)
        preferred_dir = self._resolve_first(context, ("run_dir",))
        if preferred_dir:
            run_dir = Path(preferred_dir)
        else:
            run_dir = self._build_run_dir(context.plan.goal.prompt, "summary")
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / summary_name

        dependencies = {dependency: dict(context.state[dependency]) for dependency in context.node.depends_on}
        review_outputs = {}
        for dependency in reversed(context.node.depends_on):
            if dependency.startswith("review-"):
                review_outputs = dependencies[dependency]
                break

        summary = {
            "goal": context.plan.goal.prompt,
            "media_type": context.plan.goal.media_type,
            "style": context.plan.goal.style,
            "workflow_name": context.plan.workflow_name,
            "summary_scope": summary_scope,
            "metadata": dict(context.node.inputs.get("summary_metadata") or {}),
            "dependency_outputs": dependencies,
            "final_outputs": self._flatten_summary_outputs(dependencies),
            "review_summary": {
                "selected_assets": review_outputs.get("selected_assets", review_outputs.get("media_paths", [])),
                "rejected_assets": review_outputs.get("rejected_assets", []),
                "rejected_asset_details": review_outputs.get("rejected_asset_details", []),
                "selection_rationale": review_outputs.get("selection_rationale", ""),
            },
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_files = [str(summary_path)]
        final_outputs = summary["final_outputs"]
        for key in ("saved_files", "media_paths"):
            for item in final_outputs.get(key, []):
                if item not in saved_files:
                    saved_files.append(str(item))
        return SkillResult(
            status="success",
            outputs={
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "saved_files": saved_files,
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
                "review_summary": summary["review_summary"],
            },
            logs=["completed"],
        )

    def package_sticker_outputs(self, context: SkillContext) -> SkillResult:
        sticker_batch = context.state[context.node.depends_on[0]]
        run_dir = Path(str(sticker_batch["run_dir"]))
        summary_path = run_dir / "sticker_pack_summary.json"
        items = list(sticker_batch.get("items", []))
        summary = {
            "goal": context.plan.goal.prompt,
            "media_type": context.plan.goal.media_type,
            "style": context.plan.goal.style,
            "item_count": len(items),
            "items": items,
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return SkillResult(
            status="success",
            outputs={
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "saved_files": [item["saved_file"] for item in items if item.get("saved_file")],
                "items": items,
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
            },
            metrics={"sticker_count": len(items)},
            logs=["Packaged sticker outputs for downstream agent use."],
        )

    def package_carousel_outputs(self, context: SkillContext) -> SkillResult:
        rendered = context.state[context.node.depends_on[0]]
        run_dir = Path(str(rendered["run_dir"]))
        summary_path = run_dir / "carousel_summary.json"
        items = list(rendered.get("items", []))
        missing = [item["label"] for item in items if not item.get("saved_file")]
        if missing:
            raise ValueError(f"Carousel pages rendered no image: {', '.join(missing)}")
        summary = {
            "goal": context.plan.goal.prompt,
            "media_type": context.plan.goal.media_type,
            "style": context.plan.goal.style,
            "slide_count": len(items),
            "slides": items,
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return SkillResult(
            status="success",
            outputs={
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "saved_files": [item["saved_file"] for item in items if item.get("saved_file")],
                "slides": items,
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
            },
            metrics={"slide_count": len(items)},
            logs=["Packaged carousel outputs for downstream agent use."],
        )

    def package_game_sprite_outputs(self, context: SkillContext) -> SkillResult:
        motion_node = str(context.node.inputs.get("motion_node") or "sprite-motion-plan")
        video_node = str(context.node.inputs.get("video_node") or "sprite-motion-video")
        image_node = str(context.node.inputs.get("image_node") or "sprite-master-image")
        motion_plan = context.state.node_outputs.get(motion_node, {})
        video_output = context.state.node_outputs.get(video_node, {})
        image_output = context.state.node_outputs.get(image_node, {})
        if not isinstance(motion_plan, dict) or not isinstance(video_output, dict):
            raise RuntimeError("Game sprite packaging requires motion-plan and video outputs")

        video_paths = [
            str(path)
            for path in video_output.get("saved_files", [])
            if Path(str(path)).suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
        ]
        video_path = video_paths[0] if video_paths else str(video_output.get("video_path") or "")
        if not video_path:
            raise RuntimeError("Game sprite packaging could not resolve a generated motion video")

        run_dir = self._build_run_dir(context.plan.goal.prompt, "game_sprite")
        result = self.tools.call(
            "media.video_to_sprite",
            {
                "video_path": video_path,
                "output_dir": str(run_dir),
                "cell_width": int(context.node.inputs.get("cell_width", 128)),
                "cell_height": int(context.node.inputs.get("cell_height", 128)),
                "fps": float(context.node.inputs.get("fps", motion_plan.get("fps", 12))),
                "loop": str(motion_plan.get("animation_kind") or "periodic") == "periodic",
                "frame_map": motion_plan.get("frame_map", []),
            },
        )
        image_paths = [
            str(path)
            for path in image_output.get("saved_files", [])
            if Path(str(path)).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ] if isinstance(image_output, dict) else []
        summary_path = run_dir / "game_sprite_summary.json"
        summary = {
            "asset_kind": "game_sprite",
            "goal": context.plan.goal.prompt,
            "style": context.plan.goal.style,
            "motion_plan": motion_plan,
            "master_image_path": image_paths[0] if image_paths else "",
            "source_video": video_path,
            "outputs": result,
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_files = [str(summary_path), *[str(item) for item in result.get("saved_files", [])]]
        if image_paths:
            saved_files.insert(1, image_paths[0])
        saved_files = list(dict.fromkeys(path for path in saved_files if path))
        return SkillResult(
            status="success",
            outputs={
                **result,
                # The raw clip still has its green backdrop; the showcase is
                # the cut-out sprite and is what review and publishing use.
                "final_video_path": str(result["showcase_path"]),
                "source_video_path": video_path,
                "master_image_path": image_paths[0] if image_paths else "",
                "summary_path": str(summary_path),
                "saved_files": saved_files,
                "motion_plan": motion_plan,
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
            },
            metrics={"frame_count": len(result.get("frame_paths", []))},
            logs=["Cut the sprite out of its green backdrop into a 4x4 atlas and a looping showcase clip."],
        )

    def package_animated_sticker_outputs(self, context: SkillContext) -> SkillResult:
        video_node = str(
            context.node.inputs.get("video_node") or context.node.depends_on[0]
        )
        gif_node = str(
            context.node.inputs.get("gif_preview_node") or context.node.depends_on[1]
        )
        rendered = context.state[video_node]
        gif_preview = context.state[gif_node]
        saved_files = list(rendered.get("saved_files", []))
        video_path = str(
            rendered.get("video_path")
            or rendered.get("final_video_path")
            or (saved_files[0] if saved_files else "")
        )
        gif_path = str(gif_preview.get("gif_path", ""))
        run_dir = self._build_run_dir(context.plan.goal.prompt, "animated_sticker_package")
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_path = run_dir / "animated_sticker_summary.json"
        summary = {
            "goal": context.plan.goal.prompt,
            "media_type": context.plan.goal.media_type,
            "style": context.plan.goal.style,
            "video_path": video_path,
            "gif_path": gif_path,
            "saved_files": [item for item in (gif_path, video_path, *saved_files) if item],
            "prompt_lineage": self._collect_prompt_lineage(context),
            "node_prompt_modes": self._collect_node_prompt_modes(context),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return SkillResult(
            status="success",
            outputs={
                "video_path": summary["video_path"],
                "gif_path": summary["gif_path"],
                "saved_files": summary["saved_files"],
                "summary_path": str(summary_path),
                "prompt_lineage": summary["prompt_lineage"],
                "node_prompt_modes": summary["node_prompt_modes"],
            },
            metrics={"artifact_count": len(saved_files) + (1 if gif_preview.get("gif_path") else 0)},
            logs=["Packaged animated sticker outputs for downstream agent use."],
        )

    def _build_run_dir(self, prompt: str, suffix: str) -> Path:
        return build_run_dir(self.output_root, prompt, suffix, default_slug="agent")

    def _resolve_prompt(self, context: SkillContext) -> str:
        prompt_key = str(context.node.inputs.get("prompt_key") or "").strip()
        if prompt_key:
            resolved = resolve_dependency_value(context, (prompt_key,))
            if resolved is not None:
                return resolved
        return resolve_dependency_prompt(context)

    @staticmethod
    def _first_output_path(outputs: dict[str, object]) -> str | None:
        for key in ("image_path", "frame_path", "selected_assets", "saved_files", "media_paths"):
            value = outputs.get(key)
            if isinstance(value, list) and value:
                return str(value[0])
            if isinstance(value, str) and value:
                return value
        return None

    @staticmethod
    def _output_paths(outputs: dict[str, object]) -> list[str]:
        """Return every image output so batch candidates are validated individually."""
        for key in ("saved_files", "selected_assets", "media_paths"):
            value = outputs.get(key)
            if isinstance(value, list):
                return list(dict.fromkeys(str(item) for item in value if str(item)))
        first = AgentMediaSkills._first_output_path(outputs)
        return [first] if first else []

    def _resolve_negative_prompt(self, context: SkillContext) -> str:
        return resolve_dependency_negative_prompt(context)

    def _resolve_image_path(self, context: SkillContext) -> str:
        image_path = context.node.inputs.get("image_path") or context.node.inputs.get("input_image_path")
        if isinstance(image_path, str) and image_path:
            return image_path
        resolved = self._resolve_first(
            context, ("image_path", "frame_path", "saved_files", "selected_assets", "media_paths")
        )
        if not resolved:
            raise RuntimeError(f"No image path available for node '{context.node.node_id}'")
        return resolved

    def _resolve_text(self, context: SkillContext) -> str:
        for dependency in reversed(context.node.depends_on):
            dependency_output = context.state[dependency]
            narration = dependency_output.get("narration")
            if isinstance(narration, str) and narration:
                return narration
            text = dependency_output.get("text")
            if isinstance(text, str) and text:
                return text
        return context.plan.goal.constraints.get("text", "") or context.plan.goal.prompt

    @staticmethod
    def _resolve_first(context: SkillContext, candidate_keys: tuple[str, ...]) -> str | None:
        return resolve_dependency_value(context, candidate_keys)

    @staticmethod
    def _resolve_many(context: SkillContext, candidate_keys: tuple[str, ...]) -> list[str]:
        values = collect_output_values(context, candidate_keys, first_key_only=True)
        if not values:
            raise RuntimeError(f"No dependency outputs found for node '{context.node.node_id}'")
        return values

    @staticmethod
    def _collect_prompt_lineage(context: SkillContext) -> list[dict[str, object]]:
        relevant_node_ids = {context.node.node_id, *context.node.depends_on}
        return [
            dict(entry)
            for entry in context.state.prompt_lineage
            if str(entry.get("node_id", "")) in relevant_node_ids
        ]

    @staticmethod
    def _collect_node_prompt_modes(context: SkillContext) -> dict[str, str]:
        relevant_node_ids = {context.node.node_id, *context.node.depends_on}
        return {
            node_id: prompt_mode
            for node_id, prompt_mode in context.state.node_prompt_modes.items()
            if node_id in relevant_node_ids
        }

    @staticmethod
    def _flatten_summary_outputs(dependencies: dict[str, dict[str, object]]) -> dict[str, list[str]]:
        tracked_keys = ("saved_files", "media_paths", "video_path", "audio_path", "gif_path", "frame_path")
        flattened: dict[str, list[str]] = {}
        for outputs in dependencies.values():
            for key in tracked_keys:
                value = outputs.get(key)
                if isinstance(value, list):
                    flattened.setdefault(key, []).extend(str(item) for item in value if item)
                elif isinstance(value, str) and value:
                    flattened.setdefault(key, []).append(value)
        return {key: list(dict.fromkeys(values)) for key, values in flattened.items()}


def register_agent_primitive_skills(
    skill_registry: SkillRegistry,
    tool_registry: ToolRegistry,
    output_root: Path,
    prompt_engine: LLMPromptEngine | None = None,
) -> None:
    planning = AgentPlanningSkills(prompt_engine=prompt_engine)
    media = AgentMediaSkills(tool_registry, output_root, prompt_engine=prompt_engine)
    skill_registry.register("agent.goal.expand", planning.expand_goal, "Expand a goal into an agent-ready brief")
    skill_registry.register("agent.image.prompt_variants", planning.expand_image_prompt_variants, "Write distinct compositions for one still image")
    skill_registry.register("agent.prompt.compose", planning.compose_prompt, "Compose a reusable prompt bundle")
    skill_registry.register("agent.story.segment", planning.segment_story, "Break a story into reusable segments")
    skill_registry.register("agent.segment.prepare", planning.prepare_segment, "Prepare one segment prompt bundle")
    skill_registry.register("agent.segment.prepare_h3", planning.prepare_h3_segment, "Prepare a final H3 prompt from the scene draft and conditioning images")
    skill_registry.register("agent.review.refine_prompt", planning.refine_prompt_after_review, "Refine a prompt using review feedback")
    skill_registry.register("agent.sticker.expressions", planning.generate_sticker_expressions, "Generate sticker expression ideas")
    skill_registry.register("agent.sticker.prompt_set", planning.build_sticker_prompt_set, "Build sticker prompt sets")
    skill_registry.register("agent.sticker.motion_prompt", planning.build_sticker_motion_prompt, "Build an animated sticker motion prompt")
    skill_registry.register("agent.sprite.motion_plan", planning.build_dynamic_sprite_motion_plan, "Generate an open-ended game sprite motion plan")
    skill_registry.register("agent.series.prompt_set", planning.build_series_prompt_set, "Write one fixed series scene and fill it per cast member")
    skill_registry.register("agent.story_card.write", planning.write_story_card, "Write a dedicated story-card article")
    skill_registry.register("media.ensure_workflow", media.ensure_workflow, "Check workflow assets for any agent step")
    skill_registry.register("media.image.refine", media.refine_image, "Refine an image as an agent media primitive")
    skill_registry.register("media.image.generate_keyframe", media.generate_keyframe, "Generate a keyframe from text or a prior frame")
    skill_registry.register("media.image.confirm_keyframe_sources", media.confirm_keyframe_source_files, "Confirm keyframe source files exist without assessing character identity")
    skill_registry.register("media.image.confirm_last_frame_source", media.confirm_last_frame_source, "Confirm the native H3 L2VA last-frame source file exists without assessing character identity")
    skill_registry.register("media.image.animate", media.animate_image, "Animate an image as an agent media primitive")
    skill_registry.register("media.image.render_batch", media.render_image_batch, "Render a batch of images as an agent media primitive")
    skill_registry.register("media.story_card.vignette", media.render_story_card_vignette, "Render one story-card vignette per page")
    skill_registry.register("media.story_card.compose", media.compose_story_card, "Compose exact story-card text on cream paper above each page's own vignette")
    skill_registry.register("media.audio.narrate", media.narrate_text, "Generate narration audio as an agent media primitive")
    skill_registry.register("media.audio.concat", media.concat_audio_tracks, "Concatenate audio tracks as an agent media primitive")
    skill_registry.register("media.video.concat", media.concat_videos, "Concatenate videos as an agent media primitive")
    skill_registry.register("media.video.editorial_pacing", media.apply_editorial_pacing, "Analyze and render automatic per-segment editorial pacing")
    skill_registry.register("media.video.nvidia_vfx_postprocess", media.nvidia_vfx_postprocess, "Upscale and interpolate a final video with NVIDIA VFX")
    skill_registry.register("media.video.normalize_canvas", media.normalize_video_canvas, "Normalize a final video to the requested canvas")
    skill_registry.register("media.video.trim", media.trim_video, "Trim final video to the requested duration")
    skill_registry.register("media.video.merge_audio", media.merge_audio_video, "Mux audio and video as an agent media primitive")
    skill_registry.register("media.video.gif_preview", media.video_to_gif, "Create a GIF preview as an agent media primitive")
    skill_registry.register("media.video.inspect", media.qa_video, "Record technical media observations and create a contact sheet")
    skill_registry.register("media.video.extract_last_frame", media.extract_last_frame, "Extract the last frame as an agent media primitive")
    skill_registry.register("agent.sticker.package", media.package_sticker_outputs, "Package sticker artifacts for downstream agent use")
    skill_registry.register("agent.sticker.animate.package", media.package_animated_sticker_outputs, "Package animated sticker artifacts for downstream agent use")
    skill_registry.register("agent.sprite.package", media.package_game_sprite_outputs, "Package dynamic game sprite artifacts")
    skill_registry.register("agent.carousel.package", media.package_carousel_outputs, "Package carousel artifacts for downstream agent use")
    skill_registry.register("agent.output.collect", media.collect_outputs, "Collect upstream artifacts for downstream agent steps")
    skill_registry.register("agent.summary.persist", media.persist_workflow_summary, "Persist a structured workflow summary artifact")
