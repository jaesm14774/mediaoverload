from __future__ import annotations

import os
import random
import logging
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
import pytest

from agentic.app.character_publishing import _effective_publish_after_generate, _publish_selection_limit, _resolve_publish_prompt, collect_media_paths_from_run_result
from agentic.app.character_workflow import _extract_failure_details, run_character_workflow
from agentic.app.generation_routing import _collect_count_policies, _asset_qualified_workflow_candidates, _route_generation_from_character_config
from agentic.app.character_config import _resolve_output_dir, load_character_config
from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_selection import resolve_character_selection
from character_workflow_helpers import make_character_workflow_request
from agentic.tools.context_services import NewsSelection
from agentic.app.main import _allow_runtime_output_for_visual_evidence


class CharacterWorkflowRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.kirby_config = cls.repo_root / "configs" / "characters" / "kirby.yaml"

    def test_runtime_output_root_is_allowed_for_vision_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ,
            {"AGENTIC_ALLOWED_IMAGE_ROOTS": ""},
            clear=False,
        ):
            output_root = Path(temp_dir) / "generated"
            _allow_runtime_output_for_visual_evidence(output_root)
            self.assertIn(str(output_root.resolve()), os.environ["AGENTIC_ALLOWED_IMAGE_ROOTS"])

    def test_character_output_defaults_to_project_output_root(self) -> None:
        self.assertEqual(
            _resolve_output_dir(self.repo_root, None, "Kirby"),
            self.repo_root / "output" / "kirby",
        )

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

    def test_user_given_kirby_config_when_requesting_story_cards_then_selected_style_replaces_fixed_visual_overrides(self) -> None:
        """User Given the Kirby config When requesting story cards Then the shared selected style is available without a fixed scene style or invented supporting cast."""
        payload = build_goal_payload_from_character_config(
            make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="寫一篇關於父親早餐的安靜故事",
                preferred_generation_type="story_card",
                publish_after_generate=False,
            )
        )

        self.assertEqual(payload["source_generation_type"], "story_card")
        self.assertEqual(payload["media_type"], "story_card")
        self.assertEqual(payload["constraints"]["story_card_page_count"], "auto")
        self.assertEqual(payload["constraints"]["image_workflow_name"], "krea2_turbo")
        self.assertEqual(payload["constraints"]["refine_workflow_name"], "")
        self.assertEqual(payload["constraints"]["story_card_brand_label"], "CHARACTER NOTE")
        self.assertNotIn("scene_style", payload["constraints"]["story_card_visual"])
        self.assertNotIn("supporting_cast", payload["constraints"]["story_card_visual"])
        self.assertTrue(payload["constraints"]["visual_style_profile"]["prompt"])
        self.assertNotIn("story_card_refine_denoise", payload["constraints"])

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

    def test_user_given_a_five_second_request_when_routed_then_the_single_action_contract_keeps_the_minimum_duration(self) -> None:
        """User Given a short character-video request When routing selects a single-action workflow Then the request remains on that route and carries the ten-second minimum."""
        short = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby swats one glowing orb into a target",
            duration_seconds=5,
            publish_after_generate=False,
        ))
        self.assertEqual(short["source_generation_type"], "text2image2video")
        self.assertEqual(short["media_type"], "text2img2video")
        self.assertEqual(short["duration_seconds"], 10)
        self.assertEqual(short["constraints"]["duration_profile"], "single_action")
        self.assertEqual(short["constraints"]["duration_override_seconds"], 10)

        native = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby protects one glowing orb from a sudden gust",
            duration_seconds=15,
            publish_after_generate=False,
        ))
        self.assertEqual(native["source_generation_type"], "native_h3_story")
        self.assertEqual(native["duration_seconds"], 15)
        self.assertTrue(native["constraints"]["native_h3_storyboard_path"].endswith("native_h3_15s.yaml"))
        self.assertEqual(native["constraints"]["duration_profile"], "compact_story")

        fl2va = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Native H3 first and last frame story with a clear payoff",
            preferred_generation_type="native_h3_fl2va_story",
            publish_after_generate=False,
        ))
        self.assertNotIn("video_speed", native["constraints"])
        self.assertNotIn("video_speed", fl2va["constraints"])

        default_short = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby taps one glowing jelly cube",
            preferred_generation_type="text2image2video",
            publish_after_generate=False,
        ))
        self.assertEqual(default_short["duration_seconds"], 10)
        self.assertEqual(default_short["constraints"]["max_i2v_frames"], 240)


    # Needs the maintainer's own MySQL (anime.anime_roles group data), which CI cannot have.
    @pytest.mark.integration
    def test_explicit_subject_mode_override_keeps_benchmark_subject_count_stable(self) -> None:
        request = make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="one pink hero pushes one glowing cube",
            preferred_generation_type="text2image2video",
            subject_mode="single",
            publish_after_generate=False,
        )
        selection = resolve_character_selection(request)
        payload = build_goal_payload_from_character_config(
            replace(
                request,
                generation=replace(
                    request.generation,
                    selected_character_name=str(selection.get("selected_character") or ""),
                    character_selection=selection,
                ),
            )
        )

        self.assertEqual(selection["subject_mode"], "single")
        self.assertEqual(payload["constraints"]["subject_mode"], "single")
        self.assertEqual(len(payload["constraints"]["subjects"]), 1)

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

    def test_user_given_reference_video_preferences_when_payload_is_built_then_requested_analysis_settings_are_retained(self) -> None:
        """User provides reference-video preferences Given an explicit video route When its payload is built Then requested depth and keyframe limits are retained."""
        payload = build_goal_payload_from_character_config(
            make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby follows the visual rhythm of a reference clip",
                preferred_generation_type="text2image2video",
                reference_video_source="C:/references/reference.mp4",
                reference_video_depth="deep",
                reference_video_max_keyframes=16,
                publish_after_generate=False,
            )
        )

        self.assertEqual(
            payload["constraints"]["reference_video_source"],
            "C:/references/reference.mp4",
        )
        self.assertEqual(payload["constraints"]["reference_video_depth"], "deep")
        self.assertEqual(payload["constraints"]["reference_video_max_keyframes"], 16)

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

    def test_no_review_text2image2video_uses_one_keyframe_without_pre_video_gate(self) -> None:
        """User Given a text-to-image-to-video request skips review When a goal payload is built Then it schedules one keyframe and no pre-video review gate."""
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby taps one glowing jelly cube and it wobbles back into place",
            preferred_generation_type="text2image2video",
            no_review=True,
            publish_after_generate=False,
        ))

        self.assertEqual(payload["routing"]["count_plan"]["image_count"], 1)
        self.assertEqual(payload["constraints"]["image_count"], 1)
        self.assertFalse(payload["constraints"]["pre_video_review_enabled"])
        self.assertFalse(payload["constraints"]["enable_stage_review"])
        self.assertTrue(payload["constraints"]["skip_upscale_for_i2v"])

    def test_reviewed_text2image2video_keeps_six_candidates_but_skips_unconsumed_upscale(self) -> None:
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby taps one glowing jelly cube and it wobbles back into place",
            preferred_generation_type="text2image2video",
            publish_after_generate=False,
        ))

        self.assertEqual(payload["routing"]["count_plan"]["image_count"], 6)
        self.assertTrue(payload["constraints"]["pre_video_review_enabled"])
        self.assertTrue(payload["constraints"]["skip_upscale_for_i2v"])

    def test_user_given_a_short_image_to_video_route_when_stage_workflows_are_selected_then_krea2_and_h3_remain_fixed(self) -> None:
        """User Given an explicit short I2V request with different random seeds When its stage workflows are selected Then Krea2 remains the image source and H3 remains the video renderer."""
        first = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby taps one glowing jelly cube",
            preferred_generation_type="text2image2video",
            publish_after_generate=False,
            rng=random.Random(0),
        ))
        second = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.kirby_config,
            prompt="Kirby taps one glowing jelly cube",
            preferred_generation_type="text2image2video",
            publish_after_generate=False,
            rng=random.Random(1),
        ))

        self.assertEqual(first["constraints"]["routing_selection_source"], "explicit_override")
        self.assertEqual(first["routing"]["workflow_selection_mode"], "weighted_random")
        self.assertEqual(first["routing"]["workflow_plan"]["image_workflow_name"], "krea2_turbo")
        self.assertEqual(second["routing"]["workflow_plan"]["image_workflow_name"], "krea2_turbo")
        self.assertEqual(first["routing"]["workflow_plan"]["video_workflow_name"], "minimax_h3_i2va")
        self.assertEqual(second["routing"]["workflow_plan"]["video_workflow_name"], "minimax_h3_i2va")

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

    def test_weighted_route_selects_strategy_before_content_prompt(self) -> None:
        config = load_character_config(self.kirby_config)
        config["generation"]["generation_type_weights"] = {"story_card": 1}
        with patch("agentic.app.character_payload.load_character_config", return_value=config):
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby protects a glowing orb in a clear three-beat story",
                rng=random.Random(0),
                publish_after_generate=False,
            ))

        self.assertEqual(payload["source_generation_type"], "story_card")
        self.assertEqual(payload["constraints"]["routing_selection_source"], "weighted_random")
        self.assertEqual(payload["constraints"]["routing_prompt_mode"], "weighted_random")
        self.assertEqual(payload["prompt"], "Kirby protects a glowing orb in a clear three-beat story")

    def test_bare_character_command_uses_generation_type_weights(self) -> None:
        config = load_character_config(self.kirby_config)
        config["generation"]["generation_type_weights"] = {"sticker_pack": 1}

        result = _route_generation_from_character_config(
            self.repo_root,
            config,
            character_name="Kirby",
            style="polished 2D anime",
            prompt="",
            preferred_generation_type=None,
            requested_duration_seconds=None,
            rng=random.Random(0),
        )

        self.assertEqual(result["generation_type"], "sticker_pack")
        self.assertEqual(result["selection_source"], "weighted_random")
        self.assertEqual(result["prompt_mode"], "weighted_random")

    def test_weighted_route_can_select_sticker_without_llm_strategy_routing(self) -> None:
        config = load_character_config(self.kirby_config)
        config["generation"]["generation_type_weights"] = {"sticker_pack": 1}

        with patch("agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy") as route:
            result = _route_generation_from_character_config(
                self.repo_root,
                config,
                character_name="Kirby",
                style="polished 2D anime",
                prompt="Kirby chat sticker reactions",
                preferred_generation_type=None,
                requested_duration_seconds=None,
                rng=random.Random(0),
            )

        route.assert_not_called()
        self.assertEqual(result["generation_type"], "sticker_pack")
        self.assertEqual(result["selection_source"], "weighted_random")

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

    def test_extract_failure_details_promotes_node_log(self) -> None:
        details = _extract_failure_details(
            {
                "status": "failed",
                "records": [
                    {
                        "node_id": "native-story-prompt",
                        "skill_name": "longvideo.prepare_native_h3_story",
                        "status": "failed",
                        "logs": [
                            "PromptGenerationError: Native H3 story contains forbidden readable-text visual cues: reads"
                        ],
                    }
                ],
            }
        )

        self.assertEqual(
            details["failure_reason"],
            "PromptGenerationError: Native H3 story contains forbidden readable-text visual cues: reads",
        )
        self.assertEqual(details["failure_node"], "native-story-prompt")
        self.assertEqual(details["failure_skill"], "longvideo.prepare_native_h3_story")

    def test_count_policies_ignore_stages_not_used_by_text2img(self) -> None:
        policies = _collect_count_policies(
            {
                "count_policies": {
                    "text2img": {
                        "image_count": {"min": 1, "max": 4},
                        "video_count": {"min": 1, "max": 1},
                        "segment_count": {"min": 1, "max": 1},
                        "review_selection_limit": {"min": 1, "max": 4},
                        "sticker_expression_count": {"min": 1, "max": 1},
                        "images_per_prompt": {"min": 1, "max": 1},
                    }
                }
            },
            ["text2img"],
            workflow_stage_candidates={
                "text2img": {"image_workflow_name": ["nova-anime-xl"]}
            },
        )

        self.assertEqual(set(policies["text2img"]), {"image_count", "review_selection_limit"})

    def test_run_manifest_exposes_failure_reason_at_top_level(self) -> None:
        """User receives a failed render Given a node reports diagnostics When the workflow completes Then the run manifest promotes the originating error."""
        payload = {
            "prompt": "Kirby story",
            "duration_seconds": 15,
            "style": "polished 2D anime",
            "source_generation_type": "native_h3_story",
            "media_type": "native_h3_story",
            "selected_workflow_name": "native-h3-test",
            "character_name": "Kirby",
            "resolved_output_dir": "output",
            "constraints": {},
            "routing_summary": {},
            "routing": {},
            "character_config_summary": {},
        }

        class FakePlan:
            workflow_name = "native-h3-test"
            nodes: list[object] = []

            def to_dict(self) -> dict[str, object]:
                return {"workflow_name": self.workflow_name, "nodes": []}

        class FakePlanner:
            def create_goal(self, **_kwargs: object) -> object:
                return object()

            def build_plan(self, _goal: object) -> FakePlan:
                return FakePlan()

        class FakeRunner:
            def run(self, _plan: FakePlan) -> SimpleNamespace:
                return SimpleNamespace(
                    status="failed",
                    to_dict=lambda: {
                        "workflow_name": "native-h3-test",
                        "status": "failed",
                        "records": [
                            {
                                "node_id": "native-story-prompt",
                                "skill_name": "longvideo.prepare_native_h3_story",
                                "status": "failed",
                                "logs": ["PromptGenerationError: hook motion missing"],
                            }
                        ],
                        "state": {},
                    },
                )

        class FakeRecorder:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self.finalized: dict[str, object] | None = None

            def finalize(self, result: dict[str, object]) -> None:
                self.finalized = result

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch(
                "agentic.app.character_workflow.build_goal_payload_from_character_config",
                return_value=payload,
            ), patch(
                "agentic.app.character_workflow.RunRecorder",
                FakeRecorder,
            ), patch(
                "agentic.app.character_workflow.create_run_logger",
                return_value=(logging.getLogger("test-character-workflow"), root / "lifecycle.log"),
            ), patch(
                "agentic.app.character_workflow.build_runtime",
                return_value=(FakePlanner(), FakeRunner(), SimpleNamespace(as_serializable=lambda: {})),
            ):
                result = run_character_workflow(make_character_workflow_request(root, root / "kirby.yaml", publish_after_generate=False))

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure_reason"], "PromptGenerationError: hook motion missing")
        self.assertEqual(result["failure_node"], "native-story-prompt")
        self.assertEqual(result["failure_skill"], "longvideo.prepare_native_h3_story")
        self.assertEqual(result["stage_status"]["render"]["status"], "failed")
        self.assertEqual(result["stage_status"]["publish"]["status"], "not_requested")
        self.assertEqual(result["artifacts"]["media_paths"], [])

    def test_publish_stage_reads_review_options_from_request(self) -> None:
        """User requests a dry-run review Given publishing is configured When generation succeeds Then review options reach the publish stage without public visibility."""
        payload = {
            "prompt": "Kirby story",
            "duration_seconds": 15,
            "style": "polished 2D anime",
            "source_generation_type": "native_h3_story",
            "media_type": "native_h3_story",
            "selected_workflow_name": "native-h3-test",
            "character_name": "Kirby",
            "resolved_output_dir": "output",
            "constraints": {
                "platform_configs": {"instagram_graph": {"enabled": True}},
            },
            "routing_summary": {},
            "routing": {},
            "character_config_summary": {},
        }

        class FakePlan:
            workflow_name = "native-h3-test"
            nodes: list[object] = []

            def to_dict(self) -> dict[str, object]:
                return {"workflow_name": self.workflow_name, "nodes": []}

        class FakePlanner:
            def __init__(self) -> None:
                self.goals: list[dict[str, object]] = []

            def create_goal(self, **kwargs: object) -> object:
                self.goals.append(kwargs)
                return object()

            def build_plan(self, _goal: object) -> FakePlan:
                return FakePlan()

        class FakeRunner:
            def __init__(self) -> None:
                self.calls = 0

            def run(self, _plan: FakePlan) -> SimpleNamespace:
                self.calls += 1
                if self.calls == 1:
                    result = {
                        "workflow_name": "native-h3-test",
                        "status": "success",
                        "records": [],
                        "state": {
                            "node_outputs": {
                                "package-outputs": {"media_paths": [r"C:\temp\kirby.mp4"]},
                            },
                        },
                    }
                else:
                    result = {
                        "workflow_name": "publish-review",
                        "status": "success",
                        "records": [],
                        "state": {
                            "node_outputs": {
                                "dispatch-publish": {
                                    "status": "dry_run",
                                    "publication_state": "dry_run",
                                    "publicly_visible": False,
                                    "results": {},
                                    "errors": {},
                                },
                            },
                        },
                    }
                return SimpleNamespace(status="success", to_dict=lambda: result)

        class FakeRecorder:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                pass

            def finalize(self, _result: dict[str, object]) -> None:
                pass

        planner = FakePlanner()
        runner = FakeRunner()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch(
                "agentic.app.character_workflow.build_goal_payload_from_character_config",
                return_value=payload,
            ), patch(
                "agentic.app.character_workflow.RunRecorder",
                FakeRecorder,
            ), patch(
                "agentic.app.character_workflow.create_run_logger",
                return_value=(logging.getLogger("test-character-workflow-publish"), root / "lifecycle.log"),
            ), patch(
                "agentic.app.character_workflow.build_runtime",
                return_value=(planner, runner, SimpleNamespace(as_serializable=lambda: {})),
            ), patch(
                "agentic.app.character_workflow.DiscordRunNotificationService",
                return_value=SimpleNamespace(notify=lambda _message: {"status": "skipped"}),
            ):
                result = run_character_workflow(make_character_workflow_request(
                    root,
                    root / "kirby.yaml",
                    dry_run_publish=True,
                    publish_after_generate=True,
                    review_notes="keep this run dry",
                ))

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["stage_status"]["publish"]["status"], "success")
        dispatch_outputs = result["publish"]["result"]["state"]["node_outputs"]["dispatch-publish"]
        self.assertEqual(dispatch_outputs["publication_state"], "dry_run")
        self.assertFalse(dispatch_outputs["publicly_visible"])
        self.assertEqual(result["discord_notification"]["status"], "skipped")
        self.assertEqual(len(planner.goals), 2)
        publish_constraints = planner.goals[1]["constraints"]
        self.assertIsInstance(publish_constraints, dict)
        self.assertTrue(publish_constraints["dry_run"])
        self.assertEqual(publish_constraints["review_notes"], "keep this run dry")

    def test_build_goal_payload_uses_llm_routed_strategy_and_workflow(self) -> None:
        with patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            return_value={
                "generation_type": "sticker_pack",
                "workflow_plan": {
                    "image_workflow_name": "nova-anime-xl",
                    "video_workflow_name": "minimax_h3_i2va",
                    "refine_workflow_name": "",
                    "upscale_workflow_name": "",
                },
                "count_plan": {
                    "image_count": 1,
                    "video_count": 2,
                    "segment_count": 1,
                    "review_selection_limit": 5,
                    "sticker_expression_count": 8,
                    "images_per_prompt": 2,
                },
                "reason": "Sticker wording and clean outline fit sticker_pack best.",
                "prompt_mode": "llm",
            },
        ):
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby sticker emotions: happy, angry, crying, sleepy",
            ))

        self.assertEqual(payload["source_generation_type"], "sticker_pack")
        self.assertEqual(payload["media_type"], "sticker_pack")
        self.assertEqual(payload["selected_workflow_name"], "nova-anime-xl")
        self.assertEqual(payload["constraints"]["workflow_name"], "nova-anime-xl")
        self.assertEqual(payload["constraints"]["video_workflow_name"], "minimax_h3_i2va")
        self.assertEqual(payload["constraints"]["video_count"], 2)
        self.assertEqual(payload["constraints"]["selection_limit"], 5)
        self.assertEqual(payload["constraints"]["images_per_prompt"], 2)
        self.assertEqual(payload["constraints"]["routing_prompt_mode"], "llm")
        self.assertEqual(payload["routing_summary"]["strategy"], "sticker_pack")
        self.assertEqual(payload["routing_summary"]["primary_workflow"], "nova-anime-xl")
        self.assertEqual(payload["routing_summary"]["workflow_plan"]["video_workflow_name"], "minimax_h3_i2va")
        self.assertEqual(payload["routing_summary"]["count_plan"]["review_selection_limit"], 5)

    def test_publish_prompt_inherits_rendered_native_h3_story(self) -> None:
        prompt, source = _resolve_publish_prompt(
            {
                "state": {
                    "node_outputs": {
                        "native-story-prompt": {
                            "prompt": "Kirby reaches the blue orb, survives the energy surge, and restores balance."
                        }
                    }
                }
            },
            fallback_prompt="Original news brief",
        )

        self.assertEqual(
            prompt,
            "Kirby reaches the blue orb, survives the energy surge, and restores balance.",
        )
        self.assertEqual(source, "native_h3_story")

    def test_publish_prompt_falls_back_when_generation_has_no_native_story(self) -> None:
        prompt, source = _resolve_publish_prompt({"state": {"node_outputs": {}}}, fallback_prompt="News brief")

        self.assertEqual(prompt, "News brief")
        self.assertEqual(source, "goal_prompt")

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

    def test_publish_review_prefers_director_trimmed_video_over_raw_video(self) -> None:
        raw_video_path = r"C:\runs\director_raw.mp4"
        trimmed_video_path = r"C:\runs\director_trimmed.mp4"
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "director-video": {
                            "raw_video_path": raw_video_path,
                            "saved_files": [raw_video_path],
                        },
                        "collect-longvideo-outputs": {
                            "saved_files": [raw_video_path],
                            "video_path": [trimmed_video_path],
                        },
                    }
                }
            }
        )

        self.assertEqual(result, [trimmed_video_path])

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

    def test_user_given_final_canvas_when_publish_review_collects_then_raw_video_is_excluded(self) -> None:
        """User Given a raw and normalized video When publish review collects Then only the normalized video remains."""
        raw_video_path = r"C:\runs\raw_i2v.mp4"
        final_video_path = r"C:\runs\normalized_i2v.mp4"
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "animate-video": {"video_path": [raw_video_path]},
                        "video-canvas": {
                            "video_path": final_video_path,
                            "final_video_path": final_video_path,
                        },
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

    def test_publish_review_excludes_intermediate_frames_and_gif_preview_when_video_exists(self) -> None:
        video_path = r"C:\runs\Kirby_H3.mp4"
        result = collect_media_paths_from_run_result(
            {
                "state": {
                    "node_outputs": {
                        "render-image": {"saved_files": [r"C:\frames\opening.png"]},
                        "animate-video": {"video_path": video_path, "saved_files": [video_path]},
                        "gif-preview": {"gif_path": r"C:\preview\preview.gif", "saved_files": [r"C:\preview\preview.gif"]},
                    }
                }
            }
        )

        self.assertEqual(result, [video_path])

    def test_build_goal_payload_raises_on_invalid_routed_workflow(self) -> None:
        with patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            side_effect=ValueError("invalid route"),
        ):
            with self.assertRaises(ValueError):
                build_goal_payload_from_character_config(make_character_workflow_request(
                    self.repo_root,
                    self.kirby_config,
                    prompt="Kirby sticker emotions: happy, angry, crying, sleepy",
                ))

    def test_user_given_blank_prompt_when_random_news_is_selected_then_payload_marks_news_driven_and_grounded(self) -> None:
        """User Given an empty brief When this workflow selects a random article Then that selected article becomes the required creative source."""
        with patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            return_value={
                "generation_type": "text2video",
                "workflow_plan": {
                    "image_workflow_name": "nova-anime-xl",
                    "video_workflow_name": "minimax_h3_t2va",
                    "refine_workflow_name": "",
                    "upscale_workflow_name": "",
                },
                "count_plan": {
                    "image_count": 2,
                    "video_count": 1,
                    "segment_count": 1,
                    "review_selection_limit": 3,
                    "sticker_expression_count": 1,
                    "images_per_prompt": 1,
                },
                "reason": "Short animated scene fits text2video.",
                "prompt_mode": "llm",
            },
        ), patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            return_value=type(
                "_News",
                (),
                {"to_dict": lambda self: {"title": "Taipei panda steals zongzi", "keyword": "panda"}}  # noqa: ARG005
            )(),
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            return_value={
                "prompt": "Kirby turns a panda zongzi headline into a playful rainy-night chase scene",
                "source": "autonomous_llm",
                "prompt_mode": "llm",
                "creative_seed": "Taipei panda steals zongzi",
                "news_context": {"title": "Taipei panda steals zongzi", "keyword": "panda"},
            },
        ) as generate_prompt:
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="",
                preferred_generation_type="text2video",
            ))

        self.assertEqual(
            payload["prompt"],
            "Kirby turns a panda zongzi headline into a playful rainy-night chase scene",
        )
        self.assertEqual(payload["constraints"]["prompt_source"], "autonomous_llm")
        self.assertEqual(payload["constraints"]["creative_seed"], "Taipei panda steals zongzi")
        self.assertEqual(payload["constraints"]["news_context"]["keyword"], "panda")
        self.assertTrue(payload["constraints"]["news_driven"])
        self.assertTrue(payload["constraints"]["news_grounding_required"])
        self.assertTrue(generate_prompt.call_args.kwargs["news_grounding_required"])

    def test_user_given_optional_news_context_when_news_driven_is_false_then_context_does_not_promote_mode(self) -> None:
        """User Given an optional supplied article When an autonomous prompt is generated with news-driven mode off Then the article remains optional context."""
        news = {
            "title": "NASA field-tests an AI robot fleet",
            "keyword": "NASA ASTRA robot fleet",
        }
        with patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            return_value={
                "generation_type": "text2video",
                "workflow_plan": {
                    "image_workflow_name": "",
                    "video_workflow_name": "minimax_h3_t2va",
                    "refine_workflow_name": "",
                    "upscale_workflow_name": "",
                },
                "count_plan": {
                    "image_count": 1,
                    "video_count": 1,
                    "segment_count": 1,
                    "review_selection_limit": 1,
                    "sticker_expression_count": 1,
                    "images_per_prompt": 1,
                },
                "reason": "Short animated scene fits text2video.",
                "prompt_mode": "llm",
            },
        ), patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            side_effect=AssertionError("an explicitly supplied context should be reused"),
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            return_value={
                "prompt": "Kirby watches a robot fleet cross a field",
                "source": "autonomous_llm",
                "prompt_mode": "llm",
                "creative_seed": "robot fleet field test",
                "news_context": news,
            },
        ) as generate_prompt:
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="",
                preferred_generation_type="text2video",
                news_driven=False,
                news_context=news,
            ))

        self.assertEqual(payload["constraints"]["news_context"], news)
        self.assertFalse(payload["constraints"]["news_driven"])
        self.assertFalse(payload["constraints"]["news_grounding_required"])
        self.assertFalse(generate_prompt.call_args.kwargs["news_grounding_required"])

    def test_native_h3_news_mode_does_not_create_a_second_autonomous_prompt(self) -> None:
        news = type(
            "_News",
            (),
            {"to_dict": lambda self: {"title": "Taipei panda steals zongzi", "keyword": "panda"}},  # noqa: ARG005
        )()
        with tempfile.TemporaryDirectory(), patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            return_value=news,
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            side_effect=AssertionError("native H3 must not create an autonomous scene prompt"),
        ):
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="",
                preferred_generation_type="native_h3_story",
                publish_after_generate=False,
            ))

        self.assertEqual(payload["prompt"], "")
        self.assertEqual(payload["constraints"]["prompt_source"], "news")
        self.assertEqual(payload["constraints"]["prompt_mode"], "news")
        self.assertEqual(payload["constraints"]["news_context"]["keyword"], "panda")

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

    def test_user_given_news_driven_random_mode_when_news_is_available_then_generic_prompt_is_overridden(self) -> None:
        """User Given usable news When news-driven generation runs Then it uses the news without storing selection history."""
        news = NewsSelection(
            title="Taipei panda steals zongzi",
            keyword="panda",
            category="technology",
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            return_value=news,
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            return_value={
                "prompt": "Kirby turns the panda news into a playful rescue scene",
                "source": "autonomous_llm",
                "prompt_mode": "llm",
                "creative_seed": "Taipei panda steals zongzi",
                "news_context": news.to_dict(),
            },
        ) as generate_prompt:
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="隨機產生一個有角色動作的作品",
                preferred_generation_type="text2video",
                news_driven=True,
                output_dir=str(Path(temp_dir) / "output"),
                publish_after_generate=False,
            ))

        self.assertEqual(payload["constraints"]["prompt_source"], "autonomous_llm")
        self.assertEqual(payload["constraints"]["news_context"]["title"], news.title)
        self.assertEqual(generate_prompt.call_args.kwargs["news_context"]["title"], news.title)

    def test_weighted_news_run_selects_strategy_before_news_content_generation(self) -> None:
        """User Given a news request with only native H3 weight When routing runs Then that route owns story generation from the selected news context."""
        news = NewsSelection(
            title="Taipei panda steals zongzi",
            keyword="panda",
            category="technology",
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            return_value=news,
        ):
            # Candidate additions must not change what this news-boundary
            # scenario exercises through an incidental seeded random pick.
            config = yaml.safe_load(self.kirby_config.read_text(encoding="utf-8"))
            config["generation"]["generation_type_weights"] = {"native_h3_story": 1}
            weighted_config = Path(temp_dir) / "kirby.yaml"
            weighted_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                weighted_config,
                prompt="",
                news_driven=True,
                rng=random.Random(3),
                output_dir=str(Path(temp_dir) / "output"),
                publish_after_generate=False,
            ))

        self.assertEqual(payload["source_generation_type"], "native_h3_story")
        self.assertEqual(payload["constraints"]["routing_selection_source"], "weighted_random")
        self.assertEqual(payload["prompt"], "")
        self.assertEqual(payload["constraints"]["news_context"]["title"], news.title)

    def test_build_goal_payload_merges_global_social_config_and_surfaces_summary(self) -> None:
        with tempfile.TemporaryDirectory(), patch(
            "agentic.app.character_payload.load_global_social_config",
            return_value={
                "social_media": {
                    "default_hashtags": ["global_tag"],
                    "platforms": {
                        "youtube": {
                            "config_folder_path": "/app/configs/social_media/credentials/kirby",
                            "enabled": True,
                        },
                        "twitter": {
                            "config_folder_path": "/app/configs/social_media/credentials/kirby",
                            "enabled": True,
                        }
                    },
                }
            },
        ), patch(
            "agentic.tools.context_services.NewsContextService.select_news",
            return_value=NewsSelection(
                title="CI fixture headline",
                keyword="fixture",
                category="technology",
            ),
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            return_value={
                "generation_type": "text2video",
                "workflow_plan": {
                    "image_workflow_name": "nova-anime-xl",
                    "video_workflow_name": "minimax_h3_t2va",
                    "refine_workflow_name": "",
                    "upscale_workflow_name": "",
                },
                "count_plan": {
                    "image_count": 1,
                    "video_count": 1,
                    "segment_count": 1,
                    "review_selection_limit": 3,
                    "sticker_expression_count": 1,
                    "images_per_prompt": 1,
                },
                "reason": "text2video",
                "prompt_mode": "llm",
            },
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            return_value={"prompt": "kirby prompt", "source": "autonomous_llm", "prompt_mode": "llm", "news_context": {}},
        ):
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
            ))

        self.assertNotIn("twitter", payload["constraints"]["platforms"])
        self.assertIn("instagram_graph", payload["constraints"]["platforms"])
        self.assertIn("youtube", payload["constraints"]["platforms"])
        self.assertEqual(payload["character_config_summary"]["character_name"], "Kirby")
        self.assertNotIn("twitter", payload["character_config_summary"]["enabled_platforms"])

    def test_image_only_route_removes_youtube_from_publish_platforms(self) -> None:
        with patch(
            "agentic.app.character_payload.load_global_social_config",
            return_value={
                "social_media": {
                    "platforms": {
                        "youtube": {
                            "config_folder_path": "/app/configs/social_media/credentials/kirby",
                            "enabled": True,
                        },
                        "instagram_graph": {
                            "config_folder_path": "/app/configs/social_media/credentials/kirby",
                            "enabled": True,
                        },
                    }
                }
            },
        ), patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.generate_autonomous_scene_prompt",
            return_value={"prompt": "Kirby portrait", "source": "template", "prompt_mode": "template", "news_context": {}},
        ):
            payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                preferred_generation_type="text2img",
                publish_after_generate=True,
            ))

        self.assertNotIn("youtube", payload["constraints"]["platforms"])
        self.assertIn("youtube:image_only_route", payload["constraints"]["skipped_platforms"])
        self.assertIn("instagram_graph", payload["constraints"]["platforms"])

    def test_stage_probe_cannot_publish_auto_selected_artifact(self) -> None:
        self.assertFalse(_effective_publish_after_generate(requested=True, stage_probe=True))
        self.assertTrue(_effective_publish_after_generate(requested=True, stage_probe=False))
        self.assertFalse(_effective_publish_after_generate(requested=False, stage_probe=False))

    def test_build_goal_payload_skips_disabled_and_unsupported_platforms(self) -> None:
        temp_dir = self.repo_root / ".tmp-tests" / "character-workflow"
        shutil.rmtree(temp_dir, ignore_errors=True)
        temp_dir.mkdir(parents=True, exist_ok=True)
        config_path = temp_dir / "character.yaml"
        try:
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "character": {"name": "Kirby"},
                        "generation": {"output_dir": "/app/output"},
                        "social_media": {
                            "platforms": {
                                "instagram_graph": {
                                    "config_folder_path": "configs/social_media/credentials/kirby",
                                    "enabled": True,
                                },
                                "facebook": {
                                    "config_folder_path": "configs/social_media/credentials/kirby",
                                    "enabled": False,
                                },
                                "mastodon": {
                                    "config_folder_path": "configs/social_media/credentials/kirby",
                                    "enabled": True,
                                },
                                "twitter": {
                                    "config_folder_path": "/app/configs/social_media/credentials/kirby",
                                    "enabled": True,
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
                return_value={
                    "generation_type": "text2video",
                    "workflow_plan": {
                        "image_workflow_name": "nova-anime-xl",
                        "video_workflow_name": "minimax_h3_t2va",
                        "refine_workflow_name": "",
                        "upscale_workflow_name": "",
                    },
                    "count_plan": {
                        "image_count": 1,
                        "video_count": 1,
                        "segment_count": 1,
                        "review_selection_limit": 3,
                        "sticker_expression_count": 1,
                        "images_per_prompt": 1,
                    },
                    "reason": "text2video",
                    "prompt_mode": "llm",
                },
            ), patch("agentic.app.character_payload.load_global_social_config", return_value={}):
                payload = build_goal_payload_from_character_config(make_character_workflow_request(
                    self.repo_root,
                    config_path,
                    prompt="kirby social clip",
                ))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        self.assertEqual(payload["constraints"]["platforms"], ["instagram_graph", "twitter"])
        self.assertEqual(payload["constraints"]["skipped_platforms"], ["mastodon"])
        self.assertNotIn("facebook", payload["constraints"]["platform_configs"])
        self.assertEqual(
            Path(payload["constraints"]["platform_configs"]["instagram_graph"]["config_folder_path"]).parts[-4:],
            ("configs", "social_media", "credentials", "kirby"),
        )

    def test_build_goal_payload_enables_stage_review_when_discord_env_is_present(self) -> None:
        with patch(
            "agentic.runtime.llm_engine.LLMPromptEngine.route_generation_strategy",
            return_value={
                "generation_type": "text2image2video",
                "workflow_plan": {
                    "image_workflow_name": "nova-anime-xl",
                        "video_workflow_name": "minimax_h3_i2va",
                    "refine_workflow_name": "",
                    "upscale_workflow_name": "Tile Upscaler SDXL",
                },
                "count_plan": {
                    "image_count": 1,
                    "video_count": 1,
                    "segment_count": 1,
                    "review_selection_limit": 3,
                    "sticker_expression_count": 1,
                    "images_per_prompt": 1,
                },
                "reason": "text2image2video",
                "prompt_mode": "llm",
            },
        ), patch.dict(
            os.environ,
            {"discord_review_bot_token": "token", "discord_review_channel_id": "123"},
            clear=False,
        ):
            automatic_payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby short rainy alley clip",
            ))
            reviewed_payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby short rainy alley clip",
                enable_review_loop=True,
            ))
            probe_payload = build_goal_payload_from_character_config(make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby text to video stage probe",
                preferred_generation_type="text2video",
                stage_probe=True,
            ))

        self.assertEqual(automatic_payload["media_type"], "text2img2video")
        self.assertFalse(automatic_payload["constraints"]["enable_stage_review"])
        self.assertTrue(reviewed_payload["constraints"]["enable_stage_review"])
        self.assertEqual(probe_payload["source_generation_type"], "text2video")
        self.assertTrue(probe_payload["constraints"]["enable_stage_review"])


if __name__ == "__main__":
    unittest.main()
