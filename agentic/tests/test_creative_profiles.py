from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import yaml

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.style_catalog import StyleLibrary
from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.planner import TaskPlanner
from character_workflow_helpers import make_character_workflow_request


class CreativeProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.kirby_config = cls.repo_root / "configs" / "characters" / "kirby.yaml"
        cls.asset_registry = AssetRegistry(cls.repo_root / "agentic", models_root=cls.repo_root)
        cls.planner = TaskPlanner(asset_registry=cls.asset_registry)

    def test_user_given_a_selected_group_character_when_style_profiles_are_applied_then_style_stays_generic_and_the_brief_preserves_the_selected_identity(self) -> None:
        """User Given a group-selected character and any configured visual style When the goal payload is built Then style stays identity-independent and the creative brief preserves the selected role profile."""
        original = self.kirby_config.read_text(encoding="utf-8")
        profile_ids = list(StyleLibrary().profiles())[:1]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.yaml"
            for profile_id in profile_ids:
                with self.subTest(profile_id=profile_id):
                    config = yaml.safe_load(original)
                    config["generation"]["subject_mode"] = "single"
                    config["generation"]["creative_profile"]["style"].update(mode="fixed", fixed=profile_id)
                    path.write_text(yaml.safe_dump(config), encoding="utf-8")
                    selection = {
                        "mode": "group", "subject_mode": "single", "selected_character": "MetaKnight",
                        "selected_profile": {"role_description": "a masked knight", "keywords": "mask, sword, cape"},
                    }
                    payload = build_goal_payload_from_character_config(make_character_workflow_request(
                        self.repo_root, path, prompt="Kirby protects one glowing mechanism",
                        preferred_generation_type="native_h3_story", selected_character_name="MetaKnight",
                        character_selection=selection, publish_after_generate=False,
                    ))
                    style = payload["constraints"]["visual_style_profile"]
                    self.assertEqual(style["id"], profile_id)
                    self.assertNotIn("MetaKnight", " ".join(str(value) for value in style.values()))
                    brief = payload["constraints"]["native_h3_creative_brief"]
                    self.assertIn("MetaKnight", brief)
                    self.assertIn("a masked knight", brief)
                    self.assertNotIn("Kirby protects", brief)

    def test_text2img2video_plan_passes_shared_canvas_to_image_and_video(self) -> None:
        goal = GoalRequest(
            prompt="Kirby in a layered neon sky landscape",
            media_type="text2img2video",
            duration_seconds=5,
            style="graphic color pop",
            constraints={
                "canvas_width": 512,
                "canvas_height": 640,
                "duration_override_seconds": 5,
                "video_frame_rate": 24,
            },
        )

        plan = self.planner.build_plan(goal)
        image = next(node for node in plan.nodes if node.node_id == "render-image")
        video = next(node for node in plan.nodes if node.node_id == "animate-video")

        self.assertEqual((image.inputs["width"], image.inputs["height"]), (512, 640))
        self.assertEqual((video.inputs["width"], video.inputs["height"]), (512, 640))

    def test_user_given_both_video_and_still_canvas_when_planning_routes_then_only_still_routes_use_still_canvas(
        self,
    ) -> None:
        """User Given a goal with both small video canvas and larger still_canvas When planning a still image route versus a native H3 video route Then the still route renders at still_canvas dimensions while native H3 keeps the small video canvas."""
        image_goal = GoalRequest(
            prompt="Kirby holds a glowing lantern under autumn leaves",
            media_type="image",
            style="storybook watercolor",
            constraints={
                "canvas_width": 512,
                "canvas_height": 640,
                "canvas_aspect_ratio": "4:5",
                "still_canvas_width": 896,
                "still_canvas_height": 1120,
                "still_canvas_aspect_ratio": "4:5",
            },
        )
        video_goal = GoalRequest(
            prompt="Kirby protects a glowing seed in a storm",
            media_type="native_h3_story",
            duration_seconds=15,
            style="storybook watercolor",
            constraints={
                "canvas_width": 640,
                "canvas_height": 360,
                "canvas_aspect_ratio": "16:9",
                "still_canvas_width": 1280,
                "still_canvas_height": 720,
                "still_canvas_aspect_ratio": "16:9",
                "native_h3_storyboard_path": "configs/storyboards/native_h3_15s.yaml",
            },
        )

        image_plan = self.planner.build_plan(image_goal)
        render_node = next(node for node in image_plan.nodes if node.node_id == "render-image")
        self.assertEqual((render_node.inputs["width"], render_node.inputs["height"]), (896, 1120))

        video_plan = self.planner.build_plan(video_goal)
        opening = next(node for node in video_plan.nodes if node.node_id == "native-opening-keyframe")
        video = next(node for node in video_plan.nodes if node.node_id == "native-h3-render")
        self.assertEqual((opening.inputs["width"], opening.inputs["height"]), (640, 360))
        self.assertEqual((video.inputs["width"], video.inputs["height"]), (640, 360))


if __name__ == "__main__":
    unittest.main()
