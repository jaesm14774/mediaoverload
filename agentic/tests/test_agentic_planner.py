from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_primitives import AgentMediaSkills


class AgenticPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[1]
        cls.asset_registry = AssetRegistry(
            cls.project_root,
            models_root=cls.project_root,
        )
        cls.planner = TaskPlanner(asset_registry=cls.asset_registry)

    def test_user_given_a_text_to_image_edit_when_planned_then_flux_is_the_selected_refiner_after_krea2(self) -> None:
        """User Given a request to change a generated still When the image-edit plan is built Then Krea2 creates the source and FLUX performs the requested reference edit."""
        goal = self.planner.create_goal(
            prompt="Keep Kirby's identity and paper-book style; open the closed seed pod into a bright flower.",
            media_type="text2img2img",
            duration_seconds=30,
            style="hand-drawn paper storybook animation",
            constraints={
                "image_workflow_name": "krea2_turbo",
                "refine_workflow_name": "flux3_image_klein_img2img",
            },
        )

        plan = self.planner.build_plan(goal)
        source = next(node for node in plan.nodes if node.node_id == "render-image")
        refine = next(node for node in plan.nodes if node.node_id == "refine-image")

        self.assertEqual(source.inputs["workflow_name"], "krea2_turbo")
        self.assertEqual(refine.inputs["workflow_name"], "flux3_image_klein_img2img")
        self.assertIn("render-image", refine.depends_on)

    def test_user_given_any_canvas_profile_when_a_sticker_pack_is_planned_then_every_sticker_gets_a_square_space(self) -> None:
        """User Given a run whose creative profile picked a portrait or a landscape canvas When a sticker pack is planned Then the canvas is shaped so every sticker gets a square space, whether the pack is one sheet or separate pictures, without spending a different pixel budget."""
        # (expression count, rows, columns); five has no sheet grid, so each sticker is its own picture.
        for count, rows, cols in ((4, 2, 2), (6, 2, 3), (8, 2, 4), (12, 3, 4), (5, 1, 1)):
            for width, height in ((1024, 1280), (640, 360), (1024, 1024)):
                with self.subTest(count=count, canvas=f"{width}x{height}"):
                    goal = self.planner.create_goal(
                        prompt="cute reaction pack for rainy ramen shop",
                        media_type="sticker_pack",
                        duration_seconds=30,
                        style="sticker illustration",
                        constraints={
                            "character": "Kirby",
                            "canvas_width": width,
                            "canvas_height": height,
                            "sticker_expression_count": count,
                        },
                    )
                    plan = self.planner.build_plan(goal)
                    render = next(node for node in plan.nodes if node.node_id == "render-stickers").inputs

                    self.assertEqual(render["width"] / cols, render["height"] / rows)
                    self.assertAlmostEqual(render["width"] * render["height"] / (width * height), 1.0, delta=0.15)

    def test_user_given_a_larger_still_canvas_when_a_sticker_pack_is_planned_then_the_sheet_spends_the_still_budget(self) -> None:
        """User Given a character with a small video canvas and a larger still canvas When a sticker pack is planned Then the sheet is rendered at the still canvas's pixel budget, so each sticker keeps its detail."""
        goal = self.planner.create_goal(
            prompt="cute reaction pack for rainy ramen shop",
            media_type="sticker_pack",
            duration_seconds=30,
            style="sticker illustration",
            constraints={
                "character": "Kirby",
                "canvas_width": 512,
                "canvas_height": 512,
                "still_canvas_width": 896,
                "still_canvas_height": 1120,
            },
        )

        plan = self.planner.build_plan(goal)

        render = next(node for node in plan.nodes if node.node_id == "render-stickers").inputs
        self.assertAlmostEqual(render["width"] * render["height"] / (896 * 1120), 1.0, delta=0.15)

    def test_sticker_pack_plan_respects_routed_workflow_constraint(self) -> None:
        goal = self.planner.create_goal(
            prompt="Kirby LINE sticker reactions with clean white outline",
            media_type="sticker_pack",
            duration_seconds=30,
            style="LINE sticker",
            constraints={
                "character": "Kirby",
                "workflow_name": "krea2_turbo",
                "image_workflow_name": "krea2_turbo",
            },
        )
        plan = self.planner.build_plan(goal)
        render_node = next(node for node in plan.nodes if node.node_id == "render-stickers")

        self.assertEqual(plan.workflow_name, "krea2_turbo")
        self.assertEqual(plan.metadata["selected_workflow"], "krea2_turbo")
        self.assertEqual(render_node.inputs["workflow_name"], "krea2_turbo")

    def test_user_given_a_five_second_i2v_request_when_planned_then_delivery_keeps_the_ten_second_minimum(self) -> None:
        """User Given a five-second I2V request When its plan is built Then the public duration is clamped to the ten-second delivery minimum."""
        goal = self.planner.create_goal(
            prompt="Kirby swats one glowing orb into a target",
            media_type="text2img2video",
            duration_seconds=5,
            style="anime key visual",
            constraints={"duration_override_seconds": 5, "video_frame_rate": 24},
        )
        plan = self.planner.build_plan(goal)
        animate = next(node for node in plan.nodes if node.node_id == "animate-video")
        self.assertEqual(goal.duration_seconds, 10)
        self.assertEqual(goal.constraints["duration_override_seconds"], 10)
        self.assertGreaterEqual(animate.inputs["length"] / 24, 10)

    def test_user_given_an_i2v_video_when_its_plan_is_built_then_the_shared_editorial_stage_replaces_fixed_speed(self) -> None:
        """User Given an I2V request When its plan is built Then the final video passes through automatic editorial pacing without a character speed setting."""
        goal = self.planner.create_goal(
            prompt="Kirby deflects one runaway toy scooter with a broom",
            media_type="text2img2video",
            duration_seconds=10,
            style="anime key visual",
            constraints={},
        )

        plan = self.planner.build_plan(goal)

        by_id = {node.node_id: node for node in plan.nodes}
        qa = next(node for node in plan.nodes if node.node_id == "video-qa")
        pacing = by_id["video-editorial-pacing"]
        self.assertEqual(pacing.skill_name, "media.video.editorial_pacing")
        self.assertIn("video-canvas", pacing.depends_on)
        self.assertNotIn("video-speed", by_id)
        self.assertNotIn("video_speed", plan.metadata)
        self.assertNotIn("video_speed", goal.constraints)
        self.assertNotIn("target_duration", qa.inputs)
        self.assertEqual(qa.inputs["minimum_duration"], 10.0)
        self.assertIn("video-editorial-pacing", by_id["video-nvidia-vfx"].depends_on)
        self.assertIn("video-nvidia-vfx", qa.depends_on)

    def test_user_given_a_serial_episode_when_its_final_edit_is_planned_then_the_same_visual_analyzer_sets_its_pacing(self) -> None:
        """User Given a serial episode When its final edit is planned Then it uses the same frame-analysis pacing stage as every other video."""
        with TemporaryDirectory() as temporary:
            identity = Path(temporary) / "identity.png"
            identity.write_bytes(b"identity")
            goal = GoalRequest(
                prompt="A hero carries a moon seed to a quiet garden",
                media_type="long_video",
                duration_seconds=30,
                style="cinematic animation",
                constraints={
                    "serial_mode": True,
                    "series_id": "garden",
                    "character": "Hero",
                    "reference_manifest": [
                        {"path": str(identity), "type": "image", "role": "subject"}
                    ],
                    "longvideo_review_policy": "every_segment",
                    "require_human_review": True,
                    "segment_count": 3,
                },
            )

            plan = self.planner.build_plan(goal)

            by_id = {node.node_id: node for node in plan.nodes}
            self.assertEqual(plan.metadata["editorial_pacing"], "automatic")
            self.assertIn("video-editorial-pacing", by_id)
            self.assertEqual(
                by_id["video-editorial-pacing"].depends_on,
                ["concat-final-video"],
            )
            self.assertNotIn("video-speed", by_id)
            self.assertNotIn("video-trim", by_id)
            self.assertNotIn("target_duration", by_id["longvideo-video-qa"].inputs)
            concat = by_id["concat-final-video"]
            review_nodes = {
                node_id for node_id in by_id if node_id.startswith("segment-review-")
            }
            planned_video_nodes = [by_id[node_id].depends_on[0] for node_id in sorted(review_nodes)]
            self.assertEqual(concat.inputs["video_node_ids"], planned_video_nodes)
            self.assertTrue(
                review_nodes.issubset(concat.depends_on)
            )

    def test_shared_pre_video_gate_does_not_change_t2v_conditioning(self) -> None:
        goal = self.planner.create_goal(
            prompt="Kirby protects a glowing seed",
            media_type="text2video",
            duration_seconds=15,
            style="anime key visual",
            constraints={
                "pre_video_review_enabled": True,
                "pre_video_candidate_count": 6,
                "pre_video_review_require_human": True,
                "video_workflow_name": "minimax_h3_t2va",
            },
        )
        plan = self.planner.build_plan(goal)
        render = next(node for node in plan.nodes if node.node_id == "render-image")
        animate = next(node for node in plan.nodes if node.node_id == "animate-video")

        self.assertEqual(render.inputs["image_count"], 1)
        self.assertNotIn("stage-review-select", [node.node_id for node in plan.nodes])
        self.assertEqual(animate.inputs["workflow_name"], "minimax_h3_t2va")
        self.assertNotIn("stage-review-select", animate.depends_on)

    def test_text2img2video_review_loop_retries_from_the_rendered_frame(self) -> None:
        """User Given review is enabled, When the graph is validated, Then all review and retry dependencies exist and retry I2V consumes the re-rendered frame."""
        goal = self.planner.create_goal(
            prompt="Kirby taps one jelly cube",
            media_type="text2img2video",
            duration_seconds=5,
            style="anime key visual",
            constraints={
                "enable_review_loop": True,
            },
        )
        plan = self.planner.build_plan(goal)
        retry_animate = next(node for node in plan.nodes if node.node_id == "review-animate-video")

        plan.as_graph().topological_order()

        self.assertIn("review-render-image", retry_animate.depends_on)

    def test_image_plan_render_node_depends_on_idea_brief(self) -> None:
        # Regression test: render-image must depend on idea-brief so that the
        # LLM-generated prompt is passed to ComfyUI instead of the raw user prompt.
        goal = self.planner.create_goal(
            prompt="kirby on a floating cloud",
            media_type="image",
            duration_seconds=0,
            style="anime key visual",
        )
        plan = self.planner.build_plan(goal)
        render_node = next(node for node in plan.nodes if node.node_id == "render-image")
        self.assertIn("idea-brief", render_node.depends_on)










    def test_user_given_an_accepted_segment_review_when_its_tail_is_extracted_then_the_accepted_video_is_used(self) -> None:
        """User Given Discord accepted a segment and exposed its media path, When the tail frame is extracted, Then the accepted video is sent to the media extraction tool."""
        accepted_video_path = r"C:\runs\segment_01.mp4"
        goal = GoalRequest(
            prompt="Continue the meadow story",
            media_type="long_video",
            style="anime",
        )
        review_node = ExecutionNode(
            node_id="segment-review-01",
            skill_name="review.assets.select",
            inputs={},
        )
        tail_node = ExecutionNode(
            node_id="segment-tail-01",
            skill_name="media.video.extract_last_frame",
            depends_on=[review_node.node_id],
            inputs={},
        )
        plan = ExecutionPlan(goal=goal, workflow_name="long_video", nodes=[review_node, tail_node])
        state = RunState(
            goal={"prompt": goal.prompt},
            metadata={},
            node_outputs={review_node.node_id: {"media_paths": [accepted_video_path]}},
        )
        context = SkillContext(plan=plan, node=tail_node, state=state)
        captured_payload: dict[str, object] = {}
        tools = ToolRegistry()

        def extract_last_frame(payload: dict[str, object]) -> dict[str, object]:
            captured_payload.update(payload)
            return {"frame_path": str(payload["output_path"])}

        tools.register(
            "media.extract_last_frame",
            extract_last_frame,
            "Extract the last frame from a video",
        )
        with TemporaryDirectory() as temp_dir:
            skills = AgentMediaSkills(tools, Path(temp_dir))
            result = skills.extract_last_frame(context)

        self.assertEqual(captured_payload["video_path"], accepted_video_path)
        self.assertEqual(result.outputs["frame_path"], captured_payload["output_path"])


if __name__ == "__main__":
    unittest.main()
