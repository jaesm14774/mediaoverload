from __future__ import annotations

import unittest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.prompting import (
    build_story_segments,
    validate_story_segments,
)


class StoryboardContractTests(unittest.TestCase):

    def test_user_given_long_video_when_story_planner_falls_back_then_it_keeps_the_brief(self) -> None:
        """User Given a long video brief When story planning falls back Then each renderer segment uses the brief without a forced plot outline."""
        goal = GoalRequest(
            prompt="Waddle Dee follows a changing signal",
            media_type="long_video",
            duration_seconds=30,
            style="cinematic animation",
            constraints={"character": "Waddle Dee"},
        )

        brief = "current news-derived delivery brief"
        segments = build_story_segments(goal, brief, 6, "curious")

        self.assertEqual(len(segments), 6)
        self.assertEqual(segments[0]["visual"], brief)
        self.assertTrue(all("edit_pacing" not in segment for segment in segments))
        self.assertNotIn("shots", segments[0])
        self.assertEqual(segments[-1]["segment_id"], "segment-6")
        self.assertNotIn("cause", segments[0])
        self.assertNotIn("action", segments[0])

    def test_user_given_minimal_long_video_segment_when_renderer_validates_then_missing_story_fields_are_optional(self) -> None:
        """User Given a segment with prompt text When render inputs are validated Then optional action and causal fields do not block it."""
        segments = validate_story_segments(
            [{"segment_id": "segment-1", "visual": "Kirby looks at the prop"}],
            1,
        )
        self.assertEqual(segments[0]["visual"], "Kirby looks at the prop")

if __name__ == "__main__":
    unittest.main()
