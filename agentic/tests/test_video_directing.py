from __future__ import annotations

import unittest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.prompting import build_goal_brief
from agentic.video_directing import (
    VIDEO_MOTION_DIRECTION_MARKER,
    apply_video_motion_direction,
    apply_video_opening_frame_direction,
)


class VideoDirectingTests(unittest.TestCase):
    def test_user_video_is_lively_all_the_way_with_a_locked_camera(self) -> None:
        """User wants a fast, lively clip nobody finds slow. Given a drifting-camera source, When directed, Then the character moves constantly through the last frame and the camera never pushes in slowly."""
        source = "Kracko slowly rotates as the camera slowly pushes in to a serene close-up."

        result = apply_video_motion_direction(source, "text2img2video")

        self.assertLess(result.index(VIDEO_MOTION_DIRECTION_MARKER), result.index(source))
        self.assertIn("constant, energetic motion for the whole clip", result)
        self.assertIn("still moving in the last frame", result)
        self.assertIn("camera stays locked", result)
        self.assertIn("no push-in, pan, orbit, or cut", result)
        self.assertNotIn("slow gentle push-in", result)
        self.assertEqual(apply_video_motion_direction(result, "text2img2video"), result)

    def test_user_still_image_prompt_keeps_video_staging_out(self) -> None:
        """User wants a still image. Given an image-only prompt, When prepared, Then video direction is absent."""
        source = "A watercolor cloud creature centered in a pastel sky."

        self.assertEqual(apply_video_motion_direction(source, "text2image"), source)
        self.assertEqual(apply_video_opening_frame_direction(source, "text2image"), source)

    def test_user_text_to_video_brief_separates_action_from_opening_still(self) -> None:
        """User wants an action-led clip. Given a video goal, When expanded, Then motion and keyframe directions stay separate."""
        goal = GoalRequest(
            prompt="A cloud creature floats in a pastel sky.",
            media_type="text2img2video",
            style="tactile storybook watercolor",
        )

        brief = build_goal_brief(goal, goal.style, [])

        self.assertTrue(brief["prompt"].startswith(VIDEO_MOTION_DIRECTION_MARKER))
        self.assertTrue(brief["opening_keyframe_prompt"].startswith("Opening-frame action staging:"))
        self.assertNotIn(VIDEO_MOTION_DIRECTION_MARKER, brief["opening_keyframe_prompt"])

if __name__ == "__main__":
    unittest.main()
