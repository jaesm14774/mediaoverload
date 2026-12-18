from __future__ import annotations

import unittest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.platform_content import build_platform_bundle


class PostStrategyTests(unittest.TestCase):

    def test_empty_hashtags_are_a_valid_publish_package(self) -> None:
        bundle = build_platform_bundle(
            goal=GoalRequest(prompt="publish a quiet crystal scene", media_type="publish_review"),
            caption="Kirby rests beside a blue crystal.",
            hashtags="",
            platform_captions={"instagram": "Kirby rests beside a blue crystal."},
            platforms=["instagram"],
            media_paths=["crystal.png"],
        )

        self.assertEqual(bundle["instagram"]["hashtags"], "")
        self.assertTrue(bundle["instagram"]["validation"]["is_publish_ready"])

    def test_youtube_tags_do_not_mine_the_production_prompt(self) -> None:
        bundle = build_platform_bundle(
            goal=GoalRequest(
                prompt="publish remote access security animation with cinematic metadata",
                media_type="publish_review",
            ),
            caption="A blue crystal catches the light.",
            hashtags="",
            platform_captions={"youtube": "A blue crystal catches the light."},
            platforms=["youtube"],
            media_paths=["crystal.mp4"],
        )

        self.assertEqual(bundle["youtube"]["additional_params"]["youtube_tags"], [])


if __name__ == "__main__":
    unittest.main()
