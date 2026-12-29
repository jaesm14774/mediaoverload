"""Media-prompt graphs: one template cast with our characters, drawn as stills or as the first frame of one clip."""

from __future__ import annotations

import math

from agentic.assets.registry import WorkflowManifest
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest
from agentic.runtime.planning.common import PlanningContext
from agentic.runtime.prompt_tasks.media_prompt import CLIP_SECONDS

# H3 lengths are 17k+5 frames; this is the shortest one that reaches CLIP_SECONDS at 24 fps.
CLIP_LENGTH = math.ceil((CLIP_SECONDS * 24 - 5) / 17) * 17 + 5
KEYFRAME_SCALE = 2  # Krea draws at twice the video canvas; the video model downsizes it
TAGS = ["media-prompt"]


def _image_manifests(context: PlanningContext, goal: GoalRequest) -> tuple[WorkflowManifest, WorkflowManifest]:
    """Krea draws a template anew; Klein puts the character into a picture the template already has."""
    draw = context.manifest_from_goal_constraints(
        goal, *context.DEFAULT_IMAGE_WORKFLOWS, constraint_keys=("image_workflow_name",), allowed_media_types={"image"}
    )
    edit = context.manifest_from_goal_constraints(
        goal, *context.DEFAULT_REFINE_WORKFLOWS, constraint_keys=("refine_workflow_name",), allowed_media_types={"image_refine"}
    )
    return draw, edit


def _opening_nodes(
    draw: WorkflowManifest, edit: WorkflowManifest, *, film: bool, width: int, height: int, candidates: int
) -> list[ExecutionNode]:
    """Cast one template, then render the same finished prompt from several seeds so a person can pick the one that lands."""
    return [
        ExecutionNode(
            node_id="media-prompt-write",
            skill_name="media_prompt.write",
            inputs={"film": film, "width": width, "height": height},
            tags=["creative", *TAGS],
            stage="prompting",
        ),
        *(
            ExecutionNode(
                node_id=f"media-prompt-{role}-asset-check",
                skill_name="media.ensure_workflow",
                inputs={"workflow_name": manifest.name},
                depends_on=["media-prompt-write"],
                tags=["assets", *TAGS],
                tool_name="asset.ensure_workflow_ready",
                stage="assets",
            )
            for role, manifest in (("image", draw), ("edit", edit))
        ),
        ExecutionNode(
            node_id="media-prompt-cast",
            skill_name="media_prompt.draw_cast",
            inputs={"workflow_name": draw.name, "story_node": "media-prompt-write"},
            depends_on=["media-prompt-write", "media-prompt-image-asset-check"],
            tags=["render", "image", *TAGS],
            tool_name="comfy.workflow.text_to_image",
            stage="render",
        ),
        ExecutionNode(
            node_id="media-prompt-picture",
            skill_name="media.image.render_batch",
            inputs={
                "workflow_name": draw.name,
                "edit_workflow_name": edit.name,
                "width": width,
                "height": height,
                "image_count": candidates,
                "suffix": "media_prompt",
            },
            depends_on=["media-prompt-cast", "media-prompt-edit-asset-check"],
            tags=["render", "image", *TAGS],
            stage="render",
        ),
    ]


def build_media_prompt(context: PlanningContext, goal: GoalRequest) -> ExecutionPlan:
    """Stills: the reviewer picks among several draws of one cast template."""
    image, edit = _image_manifests(context, goal)
    width, height = context.canvas_dimensions(goal, image)
    nodes = _opening_nodes(
        image, edit, film=False, width=width, height=height, candidates=context.constraint_int(goal, "image_count", 4)
    )
    return ExecutionPlan(
        goal=goal,
        workflow_name=image.name,
        nodes=nodes,
        metadata={
            "recipe": "media_prompt",
            "selected_workflow": image.name,
            "required_assets": [asset.to_dict() for manifest in (image, edit) for asset in manifest.required_assets],
            "width": width,
            "height": height,
            "graph_overview": [node.node_id for node in nodes],
        },
        description="Media prompt: a template from the AIMediaPrompt collection drawn with our own characters",
    )


def build_media_prompt_video(context: PlanningContext, goal: GoalRequest) -> ExecutionPlan:
    """One clip: a cast template is the first frame, approved by a person before the slow video render."""
    image, edit = _image_manifests(context, goal)
    video = context.manifest_from_goal_constraints(
        goal,
        "minimax_h3_i2va",
        constraint_keys=("video_workflow_name",),
        allowed_media_types={"image_to_video", "image_to_video_audio", "long_video"},
    )
    render_config = context.native_h3_render_config(goal, video)
    width, height = render_config["width"], render_config["height"]
    reviewed = bool(goal.constraints.get("pre_video_review_require_human", False))
    nodes = _opening_nodes(
        image,
        edit,
        film=True,
        width=width * KEYFRAME_SCALE,
        height=height * KEYFRAME_SCALE,
        candidates=context.constraint_int(goal, "image_count", 4) if reviewed else 1,
    )
    nodes.append(
        ExecutionNode(
            node_id="media-prompt-video-asset-check",
            skill_name="media.ensure_workflow",
            inputs={"workflow_name": video.name},
            depends_on=["media-prompt-write"],
            tags=["assets", *TAGS],
            tool_name="asset.ensure_workflow_ready",
            stage="assets",
        )
    )
    anchor = "media-prompt-picture"
    if reviewed:
        anchor = "media-prompt-frame-review"
        nodes.append(
            ExecutionNode(
                node_id=anchor,
                skill_name="review.assets.select",
                inputs={
                    "limit": 1,
                    "review_all_candidates": True,
                    "review_scope": "first_frame",
                    "review_phase": "media_prompt_frame",
                    "require_human_review": True,
                    "review_notes": "Media prompt first frame: approve before any video renders.",
                },
                depends_on=["media-prompt-picture"],
                tags=["review", *TAGS],
                stage="review",
            )
        )
    nodes.append(
        ExecutionNode(
            node_id="media-prompt-clip",
            skill_name="media_prompt.render_clip",
            inputs={
                "workflow_name": video.name,
                "story_node": "media-prompt-write",
                "anchor_node": anchor,
                "width": width,
                "height": height,
                "length": CLIP_LENGTH,
            },
            depends_on=["media-prompt-write", "media-prompt-video-asset-check", anchor],
            tags=["render", "video", *TAGS],
            tool_name="comfy.render_h3",
            stage="render",
        )
    )
    nodes.extend(
        context.native_h3_finalize_nodes(
            goal,
            tags=TAGS,
            include_keyframe_source_check=False,
            render_node="media-prompt-clip",
            source_node="media-prompt-clip",
            qa_inputs={"expected_fps": 24},
        )
    )
    return ExecutionPlan(
        goal=goal,
        workflow_name=video.name,
        nodes=nodes,
        metadata={
            "recipe": "media_prompt_video",
            "selected_workflow": video.name,
            "keyframe_workflow": image.name,
            "required_assets": [asset.to_dict() for manifest in (image, edit, video) for asset in manifest.required_assets],
            "media_prompt": {"width": width, "height": height, "clip_length": CLIP_LENGTH, "backend": "comfyui"},
            "graph_overview": [node.node_id for node in nodes],
        },
        description="Media prompt: a template from the AIMediaPrompt collection played out by our own characters in one clip",
    )
