from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.registry import ToolRegistry
from agentic.skills.longvideo import LongVideoSkills


class VideoConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.registry = AssetRegistry(cls.repo_root / "agentic", models_root=cls.repo_root)

    def test_last_frame_recipe_binds_only_last_anchor_to_h3_renderer(self) -> None:
        captured: dict[str, object] = {}
        tools = ToolRegistry()

        def fake_render(payload: dict[str, object]) -> dict[str, object]:
            captured.update(payload)
            return {"saved_files": ["C:/tmp/segment.mp4"]}

        tools.register("comfy.render_h3", fake_render, "test renderer")
        with tempfile.TemporaryDirectory() as temp_dir:
            skills = LongVideoSkills(tools, Path(temp_dir))
            plan = ExecutionPlan(
                goal=GoalRequest(
                    prompt="Kirby crosses a rainy meadow",
                    style="anime cinematic",
                    constraints={"character": "Kirby"},
                ),
                workflow_name="longvideo_real_v2",
                nodes=[],
            )
            node = ExecutionNode(
                node_id="segment-video-01",
                skill_name="longvideo.render_segment_video",
                inputs={
                    "segment_index": 0,
                    "recipe": "anchor_last",
                    "workflow_name": "minimax_h3_fl2va",
                    "render_tool": "comfy.render_h3",
                    "anchor_nodes": {"last": "ending-frame"},
                    "conditioning_plan": {"recipe": "anchor_last", "anchors": {"last": "ending-frame"}},
                    "width": 512,
                    "height": 288,
                    "length": 81,
                },
                depends_on=["segment-prompt-01"],
            )
            state = RunState(
                goal={"prompt": plan.goal.prompt},
                metadata={},
                node_outputs={
                    "script-plan": {
                        "segments": [
                            {
                                "segment_id": "segment/01:opening",
                                "visual": "Kirby takes one determined step",
                                "action": "walks through the rain",
                                "camera": "slow tracking shot",
                            }
                        ]
                    },
                    "idea-brief": {"negative_prompt": "blurry"},
                    "segment-prompt-01": {
                        "prompt": "Kirby takes one determined step through the rain. The camera tracks alongside him.",
                        "overall_soundscape": "Rain taps the harbor awning and the buoy chain rattles in the gust.",
                        "non_diegetic_music": "N/A",
                    },
                    "ending-frame": {"selected_assets": ["C:/tmp/ending.png"]},
                },
            )

            result = skills.render_segment_video(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(captured["h3_mode"], "l2va")
        self.assertFalse(captured["use_first_frame"])
        self.assertTrue(captured["use_last_frame"])
        self.assertNotIn("image_path", captured)
        self.assertEqual(captured["last_image_path"], "C:/tmp/ending.png")
        self.assertIn("Kirby takes one determined step through the rain", captured["prompt"])
        self.assertIn("overall_soundscape: Rain taps the harbor awning", captured["prompt"])
        self.assertIn("non_diegetic_music: N/A", captured["prompt"])
        self.assertEqual(captured["length"], 81)
        self.assertIn("segment-01-opening_video", str(captured["run_dir"]))
