from __future__ import annotations

import unittest
from pathlib import Path


from agentic.assets.registry import AssetRegistry
from agentic.minimax_prompting import compose_minimax_h3_prompt


class ImageConditioningWorkflowTests(unittest.TestCase):


    def test_keyframe_and_reference_edit_workflows_are_registered(self) -> None:
        """User Given image-assisted H3 When workflows are resolved Then opening
        and reference-edit recipes validate.
        """
        repo_root = Path(__file__).resolve().parents[2]
        registry = AssetRegistry(repo_root / "agentic", models_root=repo_root)
        for workflow_name in ("krea2_turbo", "flux3_image_klein_img2img"):
            validation = registry.validate_workflow(workflow_name)
            self.assertTrue(validation["valid"], validation)


class MiniMaxH3PromptTests(unittest.TestCase):

    def test_user_given_multi_beat_story_in_one_clip_when_prompt_is_composed_then_later_beats_continue_the_same_shot(self) -> None:
        """User Given a story of several beats that H3 renders as one clip, When the prompt is composed, Then every beat is present in order and none asks the camera to cut away, so the locked-camera look of the opening frame survives."""
        prompt = compose_minimax_h3_prompt(
            duration_seconds=15,
            character="Kirby",
            style="flat hand-painted picture book",
            shots=[
                {"time": "0-5s", "action": "Kirby crouches on the pudding"},
                {"time": "5-10s", "action": "Kirby springs up and spins"},
                {"time": "10-15s", "action": "Kirby lands with a squish"},
            ],
            render_mode="i2va",
            prior_frame=True,
        )

        lowered = prompt.lower()
        self.assertNotIn("camera cuts", lowered)
        self.assertLess(prompt.index("crouches on the pudding"), prompt.index("springs up and spins"))
        self.assertLess(prompt.index("springs up and spins"), prompt.index("lands with a squish"))
        self.assertIn("00:05.000", prompt)
        self.assertIn("00:10.000", prompt)


if __name__ == "__main__":
    unittest.main()
