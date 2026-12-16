from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import yaml
import pytest

from agentic.app.character_publishing import _effective_publish_after_generate, _publish_selection_limit, _resolve_publish_prompt, collect_media_paths_from_run_result
from agentic.app.generation_routing import _asset_qualified_workflow_candidates
from agentic.app.character_config import load_character_config
from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_selection import resolve_character_selection
from character_workflow_helpers import make_character_workflow_request


class CharacterWorkflowRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.kirby_config = cls.repo_root / "configs" / "characters" / "kirby.yaml"

    def test_user_given_threads_enabled_in_character_config_when_building_publish_payload_then_threads_is_an_available_target(self) -> None:
        """User Given Threads is enabled in a character profile When building a publish request Then Threads is retained as a configured target."""
        config = load_character_config(self.kirby_config)
        social_media = dict(config.get("social_media", {}) or {})
        social_media["platforms"] = {
            "threads": {
                "config_folder_path": "configs/social_media/credentials/kirby",
                "enabled": True,
            }
        }
        config["social_media"] = social_media

        with tempfile.TemporaryDirectory() as directory:
            temporary_config = Path(directory) / "kirby.yaml"
            temporary_config.write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            payload = build_goal_payload_from_character_config(
                make_character_workflow_request(
                    self.repo_root,
                    temporary_config,
                    prompt="Kirby finds a glowing star",
                    preferred_generation_type="text2image2video",
                    publish_platforms=["threads"],
                    publish_after_generate=False,
                )
            )

        self.assertEqual(payload["constraints"]["platforms"], ["threads"])
        self.assertIn("threads", payload["constraints"]["platform_configs"])

    def test_user_given_kirby_config_when_requesting_story_cards_then_the_card_is_a_portrait_that_leaves_room_to_read(self) -> None:
        """User Given a run canvas that is drawn at random When requesting story cards repeatedly Then every card has the same portrait size with room for a full page of text."""
        sizes = set()
        for _ in range(12):
            constraints = build_goal_payload_from_character_config(
                make_character_workflow_request(
                    self.repo_root,
                    self.kirby_config,
                    prompt="寫一篇關於父親早餐的安靜故事",
                    preferred_generation_type="story_card",
                    publish_after_generate=False,
                )
            )["constraints"]
            sizes.add((constraints["story_card_width"], constraints["story_card_height"]))
        self.assertEqual(len(sizes), 1)
        width, height = sizes.pop()
        self.assertGreater(height, width)
        self.assertGreaterEqual(width, 800)

    # Needs the maintainer's own MySQL (anime.anime_roles group data), which CI cannot have.
    @pytest.mark.integration
    def test_user_given_named_character_when_single_subject_is_resolved_then_group_randomization_is_bypassed(self) -> None:
        """User Given a named Kirby protagonist When a single subject is resolved Then the requested profile remains selected."""
        request = make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="",
            preferred_generation_type="native_h3_t2v_story",
            subject_mode="single",
            selected_character_name="Kirby",
            rng=random.Random(17),
            publish_after_generate=False,
        )

        selection = resolve_character_selection(request)

        self.assertEqual(selection["subject_mode"], "single")
        self.assertEqual(selection["selected_character"], "Kirby")
        self.assertEqual(selection["selection_source"], "fixed_config_role")

    # Needs the maintainer's own MySQL (anime.anime_roles group data), which CI cannot have.
    @pytest.mark.integration
    def test_user_given_a_random_subject_config_when_the_real_world_intruder_is_requested_then_it_always_has_one_protagonist_and_no_extra_subject(self) -> None:
        """User Given a config that draws two-character interactions at random When the real-world intruder is requested many times Then every run has exactly one protagonist, so no unrelated creature's description reaches the writer or the video prompt."""
        for seed in range(25):
            request = make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="",
                preferred_generation_type="real_world_intruder",
                rng=random.Random(seed),
                publish_after_generate=False,
            )
            selection = resolve_character_selection(request)
            self.assertEqual(selection["subject_mode"], "single", f"seed {seed}")
            self.assertFalse(selection.get("subjects") and len(selection["subjects"]) > 1, f"seed {seed}")

    def test_user_given_a_selected_canvas_and_requested_sprite_duration_when_payload_is_built_then_sprite_uses_the_run_canvas_and_resolved_duration(self) -> None:
        """User Given a game-sprite route and selected run canvas When its payload is built Then the source image uses that canvas, the clip never exceeds it, and frame count follows the resolved duration."""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config_path = root / "sprite.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "character": {"name": "Kirby"},
                        "generation": {
                            "game_sprite": {
                                "video_length": 600,
                            }
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            payload = build_goal_payload_from_character_config(
                make_character_workflow_request(
                    self.repo_root,
                    config_path,
                    prompt="Kirby crosses a changing sprite world",
                    preferred_generation_type="game_sprite",
                    duration_seconds=2,
                    publish_after_generate=False,
                )
            )

        constraints = payload["constraints"]
        self.assertEqual(
            constraints["sprite_video_length"],
            max(1, round(payload["duration_seconds"] * 24.0)),
        )
        self.assertNotEqual(constraints["sprite_video_length"], 600)
        self.assertEqual(
            constraints["sprite_source_width"], constraints["canvas_width"]
        )
        self.assertEqual(
            constraints["sprite_source_height"], constraints["canvas_height"]
        )
        self.assertLessEqual(
            constraints["sprite_video_width"] * constraints["sprite_video_height"],
            constraints["canvas_width"] * constraints["canvas_height"],
        )

    def test_collect_media_paths_prefers_the_last_editorial_output_for_publish(self) -> None:
        paths = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "animate-video": {"video_path": r"C:\raw.mp4"},
                        "video-editorial-pacing": {
                            "video_path": r"C:\paced.mp4",
                            "final_video_path": r"C:\paced.mp4",
                        },
                        "review-animate-video": {"video_path": r"C:\retry.mp4"},
                        "review-video-editorial-pacing": {
                            "video_path": r"C:\retry-paced.mp4",
                            "final_video_path": r"C:\retry-paced.mp4",
                        },
                    }
                }
            }
        )

        self.assertEqual(paths, [r"C:\retry-paced.mp4"])

    def test_user_selects_several_final_images_when_publish_review_resolves_then_every_candidate_may_be_published(
        self,
    ) -> None:
        """User Given six rendered image candidates When the publish review resolves its selection cap Then the cap never truncates the images the user may pick."""
        image_paths = [rf"C:\runs\candidate_{index:02d}.png" for index in range(1, 7)]

        self.assertGreaterEqual(
            _publish_selection_limit(image_paths), len(image_paths)
        )

    def test_user_reviews_final_video_when_publish_review_resolves_then_exactly_one_video_is_published(
        self,
    ) -> None:
        """User Given several rendered video candidates When the publish review resolves its selection cap Then only one video can be published."""
        video_paths = [rf"C:\runs\candidate_{index:02d}.mp4" for index in range(1, 4)]

        self.assertEqual(_publish_selection_limit(video_paths), 1)

    def test_empty_asset_manifest_is_not_treated_as_ready_for_routing(self) -> None:
        class Registry:
            def ensure_workflow_ready(self, name):
                if name == "ready":
                    return {"asset_status": [{"status": "ready"}]}
                return {"asset_status": []}

        self.assertEqual(
            _asset_qualified_workflow_candidates(["unverified", "ready"], Registry()),
            ["ready"],
        )

    def test_user_given_a_non_fifteen_second_native_story_when_requested_then_the_fixed_duration_is_rejected(self) -> None:
        """User Given the fixed fifteen-second native H3 route When a shorter or longer duration is requested Then routing reports the supported duration instead of silently changing it."""
        for duration in (5, 20):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, "supports duration_seconds=15"):
                    build_goal_payload_from_character_config(make_character_workflow_request(
                        self.repo_root,
                        self.kirby_config,
                        prompt="Kirby swats one glowing orb into a target",
                        preferred_generation_type="native_h3_story",
                        duration_seconds=duration,
                        publish_after_generate=False,
                    ))

    def test_publish_prompt_uses_compact_story_and_news_context(self) -> None:
        prompt, source = _resolve_publish_prompt(
            {
                "state": {
                    "node_outputs": {
                        "native-story-prompt": {
                            "news_context": {"title": "AI companion robot arrives"},
                            "generated_storyboard": {
                                "name": "Kirby and the Robot Seed",
                                "story_spine": {
                                    "premise": "A robot reaches for Kirby's seed.",
                                    "objective": "Kirby must keep the seed safe.",
                                    "resolution": "The seed is planted safely.",
                                },
                                "news_trace": {
                                    "source_title": "AI companion robot arrives",
                                    "visual_translation": "a gentle AI companion robot follows the seed",
                                    "visual_anchors": ["AI companion robot", "glowing seed"],
                                },
                            },
                            "prompt": "the full production prompt should not be used for captions",
                        }
                    }
                }
            },
            fallback_prompt="fallback",
        )

        self.assertEqual(source, "native_h3_story")
        self.assertIn("News headline: AI companion robot arrives", prompt)
        self.assertIn("News visual translation:", prompt)
        self.assertNotIn("the full production prompt should not be used", prompt)

    def test_publish_review_collects_only_packaged_final_video(self) -> None:
        video_path = r"C:\runs\Kirby_H3.mp4"
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "native-opening-keyframe": {
                            "saved_files": [r"C:\frames\opening_1.png", r"C:\frames\opening_2.png"]
                        },
                        "native-ending-keyframe": {"saved_files": [r"C:\frames\ending.png"]},
                        "native-h3-render": {
                            "saved_files": [video_path],
                            "gif_path": r"C:\preview\preview.gif",
                        },
                        "native-h3-package": {
                            "video_path": video_path,
                            "saved_files": [video_path, r"C:\frames\ending.png"],
                        },
                    }
                }
            }
        )

        self.assertEqual(result, [video_path])

    def test_publish_review_prefers_explicit_final_video_over_segment_videos(self) -> None:
        """User Given a publishable final video and its segment clips When candidates are collected Then only the final video is returned."""
        final_video_path = r"C:\runs\longvideo_final.mp4"
        segment_paths = [r"C:\runs\segment_01.mp4", r"C:\runs\segment_02.mp4"]
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "collect-longvideo-outputs": {
                            "final_video_path": [final_video_path],
                            "video_path": [final_video_path, *segment_paths],
                        }
                    }
                }
            }
        )

        self.assertEqual(result, [final_video_path])

    def test_publish_review_collects_final_images_from_image_generation(self) -> None:
        image_paths = [r"C:\runs\Kirby_1.png", r"C:\runs\Kirby_2.png"]
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "render-image": {"saved_files": image_paths},
                    }
                }
            }
        )

        self.assertEqual(result, image_paths)

    def test_publish_review_collects_story_card_pages_without_vignette_or_summary(self) -> None:
        vignette_path = r"C:\runs\story_card_vignette.png"
        page_paths = [r"C:\runs\story_card_01.png", r"C:\runs\story_card_02.png"]
        summary_path = r"C:\runs\story_card_summary.json"
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "story-card-vignette": {"vignette_paths": [vignette_path]},
                        "story-card-compose": {"saved_files": [*page_paths, summary_path]},
                    }
                }
            }
        )

        self.assertEqual(result, page_paths)

    def test_user_given_explicit_news_context_when_native_story_is_built_then_exact_source_is_preserved(self) -> None:
        """User Given a sourced article When a Native H3 story is built Then it keeps that article instead of selecting another."""
        news = {
            "title": "NASA field-tests an AI robot fleet",
            "keyword": "NASA ASTRA robot fleet",
            "category": "science",
            "created_at": "2026-09-15T16:43:00Z",
            "content": "Three robots assessed targets, risks, and follow-up opportunities during a field test.",
            "url": "https://science.nasa.gov/example-article",
        }

        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Tell a short story grounded only in the supplied article.",
            preferred_generation_type="native_h3_t2v_story",
            duration_seconds=15,
            news_driven=True,
            news_context=news,
            publish_after_generate=False,
        ))

        self.assertEqual(payload["constraints"]["news_context"], news)
        self.assertEqual(payload["constraints"]["prompt_source"], "news")
        self.assertEqual(payload["source_generation_type"], "native_h3_t2v_story")

    def test_user_given_native_h3_arc_brief_when_news_story_is_built_then_brief_reaches_story_planner(self) -> None:
        """User Given an article and optional arc brief When a news story is built Then the exact source and brief reach Native H3."""
        news = {
            "title": "NASA expands commercial satellite data for forecasting",
            "keyword": "commercial satellite data forecasting",
            "category": "science",
            "content": "Commercial environmental observations will feed NOAA operational prediction models.",
            "url": "https://www.noaa.gov/news-release/noaa-expands-use-of-commercial-satellite-data-to-enhance-weather-forecasting",
        }
        arc_brief = "Use a three beat how_it_works arc: show the observation, data flow, and forecast consequence in order."

        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            preferred_generation_type="native_h3_t2v_story",
            duration_seconds=15,
            news_driven=True,
            news_context=news,
            native_h3_creative_brief=arc_brief,
            publish_after_generate=False,
        ))

        self.assertEqual(payload["constraints"]["news_context"], news)
        self.assertIn(arc_brief, payload["constraints"]["native_h3_creative_brief"])

    def test_user_given_story_arc_guidance_when_news_story_is_built_then_guidance_reaches_story_planner(self) -> None:
        """User Given a source article and arc guidance When a news story is built Then the guidance reaches Native H3 separately from the creative brief."""
        news = {
            "title": "A new wild cat species is confirmed",
            "keyword": "Bolivia wild cat species genetic evidence",
            "category": "science",
            "content": "Researchers identified a distinct living wild cat species after comparing genetic evidence.",
            "url": "https://apnews.com/example-wild-cat",
        }
        arc_guidance = "Open on a spotted cat, reveal one genetic clue, and resolve with the newly confirmed species."

        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            preferred_generation_type="native_h3_t2v_story",
            duration_seconds=15,
            news_driven=True,
            news_context=news,
            native_h3_arc_instruction=arc_guidance,
            publish_after_generate=False,
        ))

        self.assertEqual(payload["constraints"]["news_context"], news)
        self.assertEqual(payload["constraints"]["native_h3_arc_instruction"], arc_guidance)

    def test_stage_probe_cannot_publish_auto_selected_artifact(self) -> None:
        self.assertFalse(_effective_publish_after_generate(requested=True, stage_probe=True))
        self.assertTrue(_effective_publish_after_generate(requested=True, stage_probe=False))
        self.assertFalse(_effective_publish_after_generate(requested=False, stage_probe=False))


if __name__ == "__main__":
    unittest.main()
