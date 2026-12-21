"""Game sprite graph: a skill invented from the news, one opening frame, one locked-camera H3 clip."""

from __future__ import annotations

import math

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest
from agentic.runtime.planning.common import PlanningContext
from agentic.runtime.prompt_tasks.game_sprite import CLIP_SECONDS

# H3 lengths are 17k+5 frames; this is the shortest one that reaches CLIP_SECONDS at 24 fps.
CLIP_LENGTH = math.ceil((CLIP_SECONDS * 24 - 5) / 17) * 17 + 5
KEYFRAME_SCALE = 2  # Krea draws at twice the video canvas; the video model downsizes it
TAGS = ["game-sprite"]


def build_game_sprite(context: PlanningContext, goal: GoalRequest) -> ExecutionPlan:
    """One news item becomes one new skill: the character uses it on a target in a single clip."""
    image = context.manifest_from_goal_constraints(
        goal,
        *context.DEFAULT_IMAGE_WORKFLOWS,
        constraint_keys=("keyframe_workflow_name", "image_workflow_name"),
        allowed_media_types={"image"},
    )
    video = context.manifest_from_goal_constraints(
        goal,
        "minimax_h3_i2va",
        constraint_keys=("video_workflow_name",),
        allowed_media_types={"image_to_video", "image_to_video_audio", "long_video"},
    )
    render_config = context.native_h3_render_config(goal, video)
    width, height = render_config["width"], render_config["height"]

    nodes = [
        ExecutionNode(
            node_id="sprite-story",
            skill_name="game_sprite.prepare_story",
            tags=["creative", "story", *TAGS],
            stage="prompting",
        )
    ]
    for node_id, manifest in (("sprite-image-asset-check", image), ("sprite-video-asset-check", video)):
        nodes.append(
            ExecutionNode(
                node_id=node_id,
                skill_name="media.ensure_workflow",
                inputs={"workflow_name": manifest.name},
                depends_on=["sprite-story"],
                tags=["assets", *TAGS],
                tool_name="asset.ensure_workflow_ready",
                stage="assets",
            )
        )
    nodes.append(
        ExecutionNode(
            node_id="sprite-keyframe",
            skill_name="game_sprite.render_image",
            inputs={
                "workflow_name": image.name,
                "story_node": "sprite-story",
                "width": width * KEYFRAME_SCALE,
                "height": height * KEYFRAME_SCALE,
            },
            depends_on=["sprite-story", "sprite-image-asset-check"],
            tags=["render", "image", *TAGS],
            tool_name="comfy.workflow.text_to_image",
            stage="render",
        )
    )
    nodes.append(
        ExecutionNode(
            node_id="sprite-clip",
            skill_name="game_sprite.render_clip",
            inputs={
                "workflow_name": video.name,
                "story_node": "sprite-story",
                "anchor_node": "sprite-keyframe",
                "width": width,
                "height": height,
                "length": CLIP_LENGTH,
            },
            depends_on=["sprite-story", "sprite-video-asset-check", "sprite-keyframe"],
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
            render_node="sprite-clip",
            source_node="sprite-clip",
            qa_inputs={"expected_fps": 24},
        )
    )
    return ExecutionPlan(
        goal=goal,
        workflow_name=video.name,
        nodes=nodes,
        metadata={
            "recipe": "game_sprite",
            "selected_workflow": video.name,
            "keyframe_workflow": image.name,
            "required_assets": [
                asset.to_dict() for manifest in (image, video) for asset in manifest.required_assets
            ],
            "game_sprite": {"width": width, "height": height, "clip_length": CLIP_LENGTH, "backend": "comfyui"},
            "graph_overview": [node.node_id for node in nodes],
        },
        description="Game sprite: one new skill made from a news item, used by the character on a target in one clip",
    )
