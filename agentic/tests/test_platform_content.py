from __future__ import annotations

import unittest

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.platform_content import build_platform_bundle


class PlatformContentTests(unittest.TestCase):
    def test_user_given_six_relevant_topics_when_packaging_social_posts_then_five_tags_reach_instagram_and_facebook(self) -> None:
        """User Given six relevant topic tags When preparing Instagram and Facebook posts Then five tags remain on each platform."""
        bundle = build_platform_bundle(
            goal=GoalRequest(prompt="Taiwan road safety post", media_type="publish_review"),
            caption="A source-backed post about a Taiwan road safety issue.",
            hashtags=(
                "#交通安全 #道路事故 #國道一號 #行車安全 #通勤生活 #第六個標籤"
            ),
            platform_captions={
                "instagram_graph": "The Instagram version opens with the road safety angle.",
                "facebook": "The Facebook version explains why the road safety issue matters.",
            },
            platforms=["instagram_graph", "facebook"],
            media_paths=["road-safety.png"],
        )

        expected = "#交通安全 #道路事故 #國道一號 #行車安全 #通勤生活"
        self.assertEqual(bundle["instagram_graph"]["hashtags"], expected)
        self.assertEqual(bundle["facebook"]["hashtags"], expected)

    def test_youtube_requires_video_but_keeps_structural_dispatch_ready_state(self) -> None:
        goal = GoalRequest(prompt="Kirby image post", media_type="publish_review")
        bundle = build_platform_bundle(
            goal=goal,
            caption="Kirby waves beside a blue crystal.",
            hashtags="#Kirby",
            platform_captions={"youtube": "Kirby waves beside a blue crystal."},
            platforms=["youtube"],
            media_paths=["crystal.png"],
        )

        validation = bundle["youtube"]["validation"]
        self.assertFalse(validation["is_platform_eligible"])
        self.assertTrue(validation["is_publish_ready"])
        self.assertIn("requires_video_media", validation["issues"])

    def test_public_packaging_removes_internal_hashtag(self) -> None:
        goal = GoalRequest(prompt="Kirby neon short", media_type="publish_review")
        bundle = build_platform_bundle(
            goal=goal,
            caption="星星落下。Kirby閃身躲過，最後留下藍色光芒。",
            hashtags="#Kirby #mediaoverload #Neon",
            platform_captions={"youtube": "星星落下。Kirby閃身躲過，最後留下藍色光芒。"},
            platforms=["youtube"],
            media_paths=["clip.mp4"],
        )

        youtube = bundle["youtube"]
        self.assertEqual(youtube["hashtags"], "#Kirby #Neon")
        self.assertNotIn("mediaoverload", youtube["additional_params"]["youtube_tags"])


if __name__ == "__main__":
    unittest.main()
