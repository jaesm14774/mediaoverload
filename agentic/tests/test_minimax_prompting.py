from __future__ import annotations

import re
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

    def test_user_given_beats_written_as_full_sentences_when_prompt_is_composed_then_h3_reads_clean_sentences(self) -> None:
        """User Given a story writer that answers every beat field with a full sentence, When the H3 prompt is composed, Then each field stays a sentence of its own with no capital stranded mid-sentence, each beat shows its action before its cause, an unchanged locked camera is stated once, and a result identical to the action is not repeated."""
        locked = "Fixed framing, intentional lock, no move"
        shots = [
            {
                "time": "0-3s",
                "action": "Kirby lands on the platform's near edge",
                "physical_cause": "The landing compresses the platform's spring.",
                "state_change": "The platform tilts down at the near edge.",
                "camera": locked,
            },
            {
                "time": "3-6s",
                "action": "The compressed spring flings Kirby upward in a stretchy arc",
                "physical_cause": "The spring releases the stored force.",
                "state_change": "The compressed spring flings Kirby upward in a stretchy arc.",
                "camera": locked,
            },
            {
                "time": "6-8s",
                "action": "Kirby drops back onto the near edge",
                "cause": "Gravity pulls Kirby down.",
                "state_change": "Does the platform tilt down again, as at the opening?",
                "camera": locked,
            },
        ]
        prompt = compose_minimax_h3_prompt(
            duration_seconds=8,
            character="Kirby",
            style="flat hand-painted picture book",
            setting="A quiet attic with one springy platform",
            visual_language="Soft paper grain and warm lamplight",
            story_spine={"objective": "Reach the high shelf", "obstacle": "The platform throws Kirby off balance"},
            shots=shots,
            render_mode="i2va",
            prior_frame=True,
        )

        scene = prompt.split("integrated_multimodal_description:", 1)[1].split("overall_soundscape:", 1)[0]
        stranded = re.findall(r"(?:,|\b(?:is|to|but|because))\s+(?:The|A|An|Gravity)\b", scene)
        self.assertEqual(stranded, [], scene)
        for shot in shots:
            cause = (shot.get("physical_cause") or shot.get("cause")).rstrip(".")
            self.assertIn(cause, scene)
            self.assertLess(scene.index(shot["action"]), scene.index(cause))
        self.assertNotRegex(scene, r"[!?]\.")
        self.assertEqual(scene.count(locked), 1)
        self.assertEqual(scene.count("flings Kirby upward in a stretchy arc"), 1)
        for opening_part in ("flat hand-painted picture book", "A quiet attic with one springy platform", "Soft paper grain and warm lamplight"):
            self.assertIn(f"{opening_part}.", scene)
        self.assertIn("Reach the high shelf", scene)
        self.assertIn("The platform throws Kirby off balance", scene)


if __name__ == "__main__":
    unittest.main()
