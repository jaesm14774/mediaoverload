"""Stickers strategy graph assembly."""

from __future__ import annotations

from agentic.runtime.contracts import (
    ExecutionNode,
    ExecutionPlan,
    GoalRequest,
)
from agentic.runtime.planning.common import PlanningContext
from agentic.runtime.prompt_tasks.graphics import STICKER_SHEET_GRID



def sticker_canvas(width: int, height: int, expression_count: int) -> tuple[int, int]:
    """Canvas with a square space per sticker, holding the same pixel budget as width x height.

    A chat sticker is a square die-cut subject, so it is not rendered on a
    poster-shaped canvas: a sheet is columns x rows of square cells, and a
    count without a grid is one square picture per sticker. The run's
    configured resolution still decides how many pixels a render may cost.
    Cells are rounded to a multiple of 16 for the latent.
    """
    rows, cols = STICKER_SHEET_GRID.get(expression_count, (1, 1))
    cell = max(16, round((width * height / (rows * cols)) ** 0.5 / 16) * 16)
    return cols * cell, rows * cell


def build_sticker_pack(context: PlanningContext, goal: GoalRequest) -> ExecutionPlan:
    image_manifest = context.manifest_from_goal_constraints(
        goal,
        *context.DEFAULT_IMAGE_WORKFLOWS,
        constraint_keys=("image_workflow_name", "workflow_name"),
        allowed_media_types={"image"},
    )
    character = goal.constraints.get("character", "")
    expression_count = context.constraint_int(goal, "sticker_expression_count", 8)
    images_per_prompt = context.constraint_int(goal, "images_per_prompt", 1)
    canvas_width, canvas_height = sticker_canvas(
        *context.canvas_dimensions(goal, image_manifest), expression_count
    )
    nodes = [
        ExecutionNode(
            node_id="sticker-expressions",
            skill_name="agent.sticker.expressions",
            inputs={
                "prompt": goal.prompt,
                "character": character,
                "expression_count": expression_count,
            },
            tags=["creative", "sticker"],
            stage="prompting",
        ),
        ExecutionNode(
            node_id="sticker-prompts",
            skill_name="agent.sticker.prompt_set",
            inputs={"character": character},
            depends_on=["sticker-expressions"],
            tags=["creative", "sticker"],
            stage="prompting",
        ),
        ExecutionNode(
            node_id="image-asset-check",
            skill_name="image.ensure_workflow",
            inputs={
                "workflow_name": image_manifest.name,
            },
            depends_on=["sticker-prompts"],
            tags=["assets", "sticker"],
            stage="assets",
        ),
        ExecutionNode(
            node_id="render-stickers",
            skill_name="media.image.render_batch",
            inputs={
                "workflow_name": image_manifest.name,
                "width": canvas_width,
                "height": canvas_height,
                "images_per_prompt": images_per_prompt,
                "suffix": "stickers",
            },
            depends_on=["sticker-prompts", "image-asset-check"],
            tags=["render", "sticker", "batch"],
            stage="render",
        ),
        ExecutionNode(
            node_id="package-stickers",
            skill_name="agent.sticker.package",
            inputs={},
            depends_on=["render-stickers"],
            tags=["artifact", "sticker"],
            stage="package",
        ),
    ]
    metadata = {
        "selected_workflow": image_manifest.name,
        "required_assets": [
            asset.to_dict() for asset in image_manifest.required_assets
        ],
        "graph_overview": [node.node_id for node in nodes],
        "character": character,
    }
    return ExecutionPlan(
        goal=goal,
        workflow_name=image_manifest.name,
        nodes=nodes,
        metadata=metadata,
        description=f"Agentic sticker pack chain for goal '{goal.prompt}'",
    )


def build_animated_sticker(
    context: PlanningContext, goal: GoalRequest
) -> ExecutionPlan:
    image_manifest = context.manifest_from_goal_constraints(
        goal,
        *context.DEFAULT_IMAGE_WORKFLOWS,
        constraint_keys=("image_workflow_name", "workflow_name"),
        allowed_media_types={"image"},
    )
    video_manifest = context.manifest_from_goal_constraints(
        goal,
        *context.DEFAULT_I2V_WORKFLOWS,
        constraint_keys=("video_workflow_name",),
        allowed_media_types={"image_to_video", "image_to_video_audio", "long_video"},
    )
    character = goal.constraints.get("character", "")
    review_loop_enabled = context.review_loop_enabled(goal)
    review_notes = str(goal.constraints.get("review_notes", "") or "")
    selection_limit = context.review_selection_limit(
        goal, default=context.constraint_int(goal, "review_selection_limit", 2)
    )
    expression_count = context.constraint_int(goal, "sticker_expression_count", 8)
    images_per_prompt = context.constraint_int(goal, "images_per_prompt", 1)
    nodes = [
        ExecutionNode(
            node_id="sticker-expressions",
            skill_name="agent.sticker.expressions",
            inputs={
                "prompt": goal.prompt,
                "character": character,
                "expression_count": expression_count,
            },
            tags=["creative", "sticker", "animated"],
            stage="prompting",
        ),
        ExecutionNode(
            node_id="sticker-prompts",
            skill_name="agent.sticker.prompt_set",
            inputs={"character": character},
            depends_on=["sticker-expressions"],
            tags=["creative", "sticker"],
            stage="prompting",
        ),
        ExecutionNode(
            node_id="image-asset-check",
            skill_name="image.ensure_workflow",
            inputs={
                "workflow_name": image_manifest.name,
            },
            depends_on=["sticker-prompts"],
            tags=["assets", "sticker"],
            tool_name="asset.ensure_workflow_ready",
            stage="assets",
        ),
        ExecutionNode(
            node_id="render-stickers",
            skill_name="media.image.render_batch",
            inputs={
                "workflow_name": image_manifest.name,
                "width": context.canvas_dimensions(goal, image_manifest)[0],
                "height": context.canvas_dimensions(goal, image_manifest)[1],
                "images_per_prompt": images_per_prompt,
                "suffix": "animated_stickers",
            },
            depends_on=["sticker-prompts", "image-asset-check"],
            tags=["render", "sticker", "batch"],
            stage="render",
        ),
        ExecutionNode(
            node_id="motion-prompt",
            skill_name="agent.sticker.motion_prompt",
            inputs={},
            depends_on=["render-stickers"],
            tags=["creative", "sticker", "motion"],
            stage="prompting",
        ),
        ExecutionNode(
            node_id="video-asset-check",
            skill_name="media.ensure_workflow",
            inputs={
                "workflow_name": video_manifest.name,
            },
            depends_on=["motion-prompt"],
            tags=["assets", "sticker", "video"],
            tool_name="asset.ensure_workflow_ready",
            stage="assets",
        ),
        ExecutionNode(
            node_id="animate-sticker",
            skill_name="media.image.animate",
            inputs={
                "workflow_name": video_manifest.name,
                "width": context.canvas_dimensions(goal, image_manifest)[0],
                "height": context.canvas_dimensions(goal, image_manifest)[1],
                "video_count": context.constraint_int(goal, "video_count", 1),
            },
            depends_on=["motion-prompt", "video-asset-check"],
            tags=["render", "video", "sticker"],
            tool_name="comfy.render_h3",
            stage="render",
        ),
        ExecutionNode(
            node_id="gif-preview",
            skill_name="media.video.gif_preview",
            inputs={"fps": 12, "scale_width": 512},
            depends_on=["animate-sticker"],
            tags=["preview", "gif", "sticker"],
            tool_name="media.video_to_gif",
            stage="package",
        ),
        ExecutionNode(
            node_id="package-animated-sticker",
            skill_name="agent.sticker.animate.package",
            inputs={},
            depends_on=["animate-sticker", "gif-preview"],
            tags=["artifact", "sticker", "animated"],
            stage="package",
        ),
    ]
    editorial_node = context.append_editorial_pacing_node(
        nodes,
        source_node="animate-sticker",
        node_id="sticker-editorial-pacing",
    )
    gif_node = next(node for node in nodes if node.node_id == "gif-preview")
    gif_node.depends_on = [editorial_node]
    package_node = next(
        node for node in nodes if node.node_id == "package-animated-sticker"
    )
    package_node.inputs = {
        "video_node": editorial_node,
        "gif_preview_node": "gif-preview",
    }
    package_node.depends_on = [editorial_node, "gif-preview"]

    if review_loop_enabled:
        nodes.extend(
            [
                ExecutionNode(
                    node_id="review-select",
                    skill_name="review.assets.select",
                    inputs={"limit": selection_limit, "review_notes": review_notes},
                    depends_on=[
                        "render-stickers",
                        "animate-sticker",
                        "gif-preview",
                        "package-animated-sticker",
                    ],
                    tags=["review", "sticker", "retry"],
                    stage="review",
                ),
                ExecutionNode(
                    node_id="review-refine-prompt",
                    skill_name="agent.review.refine_prompt",
                    inputs={"review_notes": review_notes, "retry_count": 1},
                    depends_on=["motion-prompt", "review-select"],
                    tags=["review", "creative", "retry"],
                    stage="review",
                ),
                ExecutionNode(
                    node_id="review-animate-sticker",
                    skill_name="media.image.animate",
                    inputs={
                        "workflow_name": video_manifest.name,
                        "width": context.canvas_dimensions(goal, image_manifest)[0],
                        "height": context.canvas_dimensions(goal, image_manifest)[1],
                        "video_count": context.constraint_int(goal, "video_count", 1),
                    },
                    depends_on=[
                        "review-refine-prompt",
                        "render-stickers",
                        "video-asset-check",
                    ],
                    tags=["render", "video", "sticker", "retry"],
                    tool_name="comfy.render_h3",
                    stage="render",
                ),
                ExecutionNode(
                    node_id="review-gif-preview",
                    skill_name="media.video.gif_preview",
                    inputs={"fps": 12, "scale_width": 512},
                    depends_on=["review-animate-sticker"],
                    tags=["preview", "gif", "sticker", "retry"],
                    tool_name="media.video_to_gif",
                    stage="package",
                ),
                ExecutionNode(
                    node_id="review-package-animated-sticker",
                    skill_name="agent.sticker.animate.package",
                    inputs={},
                    depends_on=["review-animate-sticker", "review-gif-preview"],
                    tags=["artifact", "sticker", "animated", "retry"],
                    stage="package",
                ),
                ExecutionNode(
                    node_id="review-final-select",
                    skill_name="review.assets.select",
                    inputs={"limit": selection_limit, "review_notes": review_notes},
                    depends_on=["review-package-animated-sticker"],
                    tags=["review", "sticker", "retry"],
                    stage="review",
                ),
            ]
        )
        review_editorial_node = context.append_editorial_pacing_node(
            nodes,
            source_node="review-animate-sticker",
            node_id="review-sticker-editorial-pacing",
            retry=True,
        )
        review_gif_node = next(
            node for node in nodes if node.node_id == "review-gif-preview"
        )
        review_gif_node.depends_on = [review_editorial_node]
        review_package_node = next(
            node
            for node in nodes
            if node.node_id == "review-package-animated-sticker"
        )
        review_package_node.inputs = {
            "video_node": review_editorial_node,
            "gif_preview_node": "review-gif-preview",
        }
        review_package_node.depends_on = [
            review_editorial_node,
            "review-gif-preview",
        ]
    metadata = {
        "selected_workflows": [image_manifest.name, video_manifest.name],
        "required_assets": [
            *[asset.to_dict() for asset in image_manifest.required_assets],
            *[asset.to_dict() for asset in video_manifest.required_assets],
        ],
        "graph_overview": [node.node_id for node in nodes],
        "character": character,
        "review_loop_enabled": review_loop_enabled,
        "review_notes": review_notes,
    }
    return ExecutionPlan(
        goal=goal,
        workflow_name="animated_sticker_v1",
        nodes=nodes,
        metadata=metadata,
        description=f"Agentic animated sticker chain for goal '{goal.prompt}'",
    )
