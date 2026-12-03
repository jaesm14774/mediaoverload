from __future__ import annotations

from agentic.runtime.prompt_tasks.publishing import normalize_hashtag_text

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic.runtime.contracts import GoalRequest
from agentic.video_directing import VIDEO_MOTION_DIRECTION
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.prompt_requests import GenerationRoutingRequest, JsonChatRequest
from agentic.runtime.structured_chat import chat_json, parse_json
from agentic.runtime.prompting import ENGLISH_GENERATION_RESPONSE_CONTRACT
from agentic.runtime.observability import RunRecorder


class _FakeTextModel:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def chat_completion(self, messages: list[dict], **kwargs) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return self.responses.pop(0)


class _FakeManager:
    def __init__(self, responses: list[str], vision_responses: list[str] | None = None) -> None:
        self.text_model = _FakeTextModel(responses)
        self.vision_model = _FakeTextModel(list(vision_responses or []))


def _unavailable_manager(backend):
    raise ValueError("OpenRouter API key missing; KeyError: gemini_api_token")


class LLMEngineTests(unittest.TestCase):

    def test_run_recorder_sanitizes_run_id_before_creating_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = RunRecorder(Path(temp_dir), "../escape/run")

            self.assertEqual(recorder.run_id, "escape_run")
            self.assertEqual(recorder.run_dir.parent, Path(temp_dir))

    def test_expand_goal_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"creative_brief":"llm brief","prompt":"llm prompt","negative_prompt":"llm negative"}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        result = engine.expand_goal(goal, "anime", [])

        self.assertEqual(result["creative_brief"], "llm brief")
        self.assertIn("llm prompt", result["prompt"])
        self.assertEqual(result["prompt"], "llm prompt")
        self.assertEqual(result["negative_prompt"], "")
        self.assertEqual(result["prompt_mode"], "llm")

    def test_expand_goal_follows_the_user_brief_without_invented_action_rules(self) -> None:
        manager = _FakeManager(
            [
                '{"creative_brief":"llm brief","prompt":"llm prompt","negative_prompt":"llm negative"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="a paper boat rides a sudden gust into a safe harbor",
            media_type="image_to_video",
            duration_seconds=6,
            style="storybook animation",
        )

        engine.expand_goal(goal, "storybook animation", [])

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("a paper boat rides a sudden gust into a safe harbor", user_prompt)
        self.assertIn("Preserve the requested scene", user_prompt)
        self.assertNotIn("action contract", user_prompt.lower())
        self.assertNotIn("one dominant physical mechanism", user_prompt)
        self.assertNotIn("9:16", user_prompt)
        self.assertNotIn("vertical", user_prompt.lower())

    def test_user_given_selected_style_when_goal_is_expanded_then_llm_receives_its_visual_rules(
        self,
    ) -> None:
        """User: Given a selected reference style,
        When an image or video goal is expanded,
        Then the LLM receives its medium, composition, palette, motion, and exclusions.
        """
        manager = _FakeManager(
            [
                '{"creative_brief":"brief","prompt":"finished scene","opening_keyframe_prompt":"opening"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        profile = {
            "label": "textured-paper watercolor storybook",
            "prompt": "watercolor pigment blooms with colored-pencil accents",
            "composition": "one readable central gesture with breathing room",
            "palette": "luminous blue, leaf green, cream, and coral",
            "motion": "stable paper grain with gentle movement in water and leaves",
            "avoid": "unrequested text, logos, and interface overlays",
        }
        goal = GoalRequest(
            prompt="A paper boat reaches a safe harbor",
            media_type="text2img2video",
            style=profile["label"],
            constraints={"visual_style_profile": profile},
        )

        engine.expand_goal(goal, profile["label"], [])

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        for key in ("prompt", "composition", "palette", "motion", "avoid"):
            self.assertIn(profile[key], user_prompt)

    def test_user_given_action_video_and_slow_style_notes_when_goal_is_expanded_then_the_first_h3_scene_prioritizes_visible_action(self) -> None:
        """User Given an action video and a style profile with gentle motion notes When the first scene prompt is written Then the model is told to write the action path from the selected image and not let style pacing replace the requested movement."""
        manager = _FakeManager(
            [
                json.dumps(
                    {
                        "creative_brief": "Kirby bursts toward the fuel can and lands on its rim.",
                        "prompt": "Kirby coils, rockets diagonally to the can, strikes the rim, and lands.",
                        "opening_keyframe_prompt": "Kirby crouches, facing the can.",
                    }
                )
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        profile = {
            "prompt": "wobbly ballpoint lines and flat color",
            "composition": "a clear travel lane to the upper right",
            "palette": "pale beige with one warm accent",
            "motion": "gentle brush drift and quiet breathing",
        }
        goal = GoalRequest(
            prompt="Kirby springs to the fuel can, hits its rim, and lands balanced.",
            media_type="text2img2video",
            duration_seconds=10,
            style="simple doodle",
            constraints={"character": "Kirby", "visual_style_profile": profile},
        )

        engine.expand_goal(goal, "simple doodle", [])

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("motion-only", user_prompt)
        self.assertIn("the selected image will be the exact opening frame", user_prompt)
        self.assertIn("Begin the action in the first tenth", user_prompt)
        self.assertIn("reach the resolved endpoint only in the final tenth", user_prompt)
        self.assertIn("the character is still moving in the last frame", user_prompt)
        self.assertIn("Style controls medium, line, surface, and palette", user_prompt)
        self.assertIn("do not let style-profile motion language slow or replace", user_prompt)
        self.assertIn("Do not invent anatomy, props, locations", user_prompt)

    def test_user_given_optional_news_context_when_goal_expands_then_article_remains_optional_inspiration(self) -> None:
        """User Given an optional article context When the H3 brief is expanded Then the article can shape the scene without becoming a required source anchor."""
        manager = _FakeManager(
            [
                '{"creative_brief":"a grounded allegory","prompt":"Kirby reacts to an empty fuel can","negative_prompt":"text"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="Kirby responds to fuel protests reported in multiple countries",
            media_type="text2img2video",
            style="cel animation",
            constraints={
                "news_driven": False,
                "news_grounding_required": False,
                "news_context": {
                    "title": "Fuel protests and shortages affect several countries",
                    "keyword": "fuel protests",
                    "content": "Distinct events occurred in Guatemala and the Philippines.",
                },
                "news_source_anchors": [
                    {
                        "source_excerpt": "fuel protests",
                        "visual_mapping": "Kirby responds to fuel protests",
                    }
                ],
            },
        )

        engine.expand_goal(goal, "cel animation", [])

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("The supplied article is optional creative inspiration", user_prompt)
        self.assertIn("make their visual relationship to the scene recognizable", user_prompt)
        self.assertIn("Fuel protests and shortages affect several countries", user_prompt)
        self.assertNotIn("Carry the validated source-to-scene mappings", user_prompt)

    def test_user_given_news_driven_goal_when_expanded_then_source_events_and_anchors_are_required(self) -> None:
        """User Given a news-driven goal with source anchors When the H3 brief is expanded Then the event and validated mappings remain required."""
        manager = _FakeManager(
            [
                '{"creative_brief":"a grounded allegory","prompt":"Kirby reacts to an empty fuel can","negative_prompt":"text"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="Kirby responds to fuel protests reported in multiple countries",
            media_type="text2img2video",
            style="cel animation",
            constraints={
                "news_driven": True,
                "news_grounding_required": True,
                "news_context": {
                    "title": "Fuel protests and shortages affect several countries",
                    "keyword": "fuel protests",
                    "content": "Distinct events occurred in Guatemala and the Philippines.",
                },
                "news_source_anchors": [
                    {
                        "source_excerpt": "fuel protests",
                        "visual_mapping": "Kirby responds to fuel protests",
                    }
                ],
            },
        )

        engine.expand_goal(goal, "cel animation", [])

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("Preserve each documented location, actor, and event relationship", user_prompt)
        self.assertIn("do not merge events from different places", user_prompt)
        self.assertIn("use an unlocated metaphor", user_prompt)
        self.assertIn("Carry the validated source-to-scene mappings", user_prompt)
        self.assertIn("Kirby responds to fuel protests", user_prompt)

    def test_expand_goal_uses_reference_as_optional_visual_inspiration(self) -> None:
        manager = _FakeManager(
            [
                '{"creative_brief":"llm brief","prompt":"llm prompt","negative_prompt":"llm negative"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="Kirby bounces one mochi off a lunchbox",
            media_type="text2img2video",
            duration_seconds=6,
            style="polished 2D anime",
        )
        engine.expand_goal(goal, "polished 2D anime", [], reference_analysis={"keyframes": []})
        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("Use the supplied reference for visual inspiration", user_prompt)
        self.assertNotIn("Reference motion contract", user_prompt)
        self.assertNotIn("first frame must already contain the hook", user_prompt)

    def test_compose_prompt_follows_the_user_brief_without_invented_action_rules(self) -> None:
        manager = _FakeManager(
            [
                '{"prompt":"llm composed prompt","negative_prompt":"llm negative"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="a paper boat rides a sudden gust into a safe harbor",
            media_type="text2img2video",
            duration_seconds=5,
            style="storybook animation",
        )

        engine.compose_prompt(goal, "a paper boat rides a sudden gust", "storybook animation")

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("a paper boat rides a sudden gust", user_prompt)
        self.assertIn("storybook animation", user_prompt)
        self.assertNotIn("action contract", user_prompt.lower())
        self.assertNotIn("Qixi", user_prompt)

    def test_segment_story_uses_llm_array_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"segments":[{"segment_id":"segment-1","visual":"shot one","narration":"line one","action":"runs forward","camera":"tracks the run","start_state":"at the start","end_state":"near the obstacle","cause":"the path narrows","effect":"the subject changes direction"},{"segment_id":"segment-2","visual":"shot two","narration":"line two","action":"turns and finishes","camera":"pushes in","start_state":"near the obstacle","end_state":"at the finish","cause":"the subject changes direction","effect":"the subject reaches the finish"}]}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        segments = engine.segment_story(goal, "brief", 2, "playful")

        self.assertEqual(segments[0]["visual"], "shot one")
        self.assertEqual(segments[1]["narration"], "line two")

    def test_user_given_video_segment_has_camera_and_action_when_story_is_normalized_then_direction_survives(self) -> None:
        """User: Given a video segment has an action and camera decision, When the story is normalized, Then both decisions remain available to rendering."""
        manager = _FakeManager(
            [
                '{"segments":[{"segment_id":"segment-1","visual":"the hero hops over a puddle","narration":"a little leap","action":"leans, hops, and lands beyond the puddle","cause":"the umbrella catches a gust","effect":"the hero lands safely and blinks with delight","camera":"start wide, track alongside the hop, end with the puddle behind"}]}'
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="a character hops over a puddle", media_type="long_video")

        segments = engine.segment_story(goal, "brief", 1, "playful")

        self.assertEqual(segments[0]["action"], "leans, hops, and lands beyond the puddle")
        self.assertEqual(segments[0]["camera"], "start wide, track alongside the hop, end with the puddle behind")
        self.assertEqual(segments[0]["effect"], "the hero lands safely and blinks with delight")
        story_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("each segment must include action, cause, effect, camera", story_prompt.casefold())
        self.assertIn("a locked camera and what stays in frame", story_prompt.casefold())
        self.assertNotIn("slow push-in", story_prompt.casefold())
        self.assertIn("never plans a push-in, pan, tilt, dolly, tracking move, orbit, zoom, close-up cut, or crane", story_prompt.casefold())
        self.assertIn(VIDEO_MOTION_DIRECTION.casefold(), story_prompt.casefold())
        self.assertIn("every story-critical object within frame with clear edge margins", story_prompt.casefold())
        self.assertIn("one visible goal, one obstacle, and one turn that changes the outcome", story_prompt.casefold())
        self.assertIn("stable visible rules for medium and surface, palette and light, and motion or transitions", story_prompt.casefold())

    def test_user_given_a_serial_episode_when_segments_are_planned_then_the_writer_is_asked_for_movement_and_stillness_from_the_plot(self) -> None:
        """User: Given a serial episode where a good plot needs both movement and stillness, When its segments are planned, Then the writer is asked for a big move in every segment with the opening already in trouble, is allowed held moments, and is never asked for a nonstop chain or given sleeping as the action."""
        manager = _FakeManager(
            [
                '{"segments":[{"segment_id":"segment-1","visual":"the hero bursts awake","narration":"wake up","action":"jolts up, sprints across the hill, and bounces over a rock","cause":"a boing shakes the hill","effect":"the hero is wide awake","camera":"locked wide"}]}'
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="a hero wakes",
            media_type="long_video",
            constraints={"serial_mode": True},
        )

        engine.segment_story(goal, "brief", 1, "playful")

        story_prompt = manager.text_model.calls[0]["messages"][1]["content"].casefold()
        self.assertIn("at least one big physical move", story_prompt)
        self.assertIn("held moment", story_prompt)
        self.assertIn("sleeping, resting, breathing, glowing, drifting or posing is never the action", story_prompt)
        self.assertIn("a serial episode is never solemn", story_prompt)
        self.assertNotIn("fast chain of two or three", story_prompt)
        self.assertNotIn("while the characters are still moving", story_prompt)

    def test_user_given_long_video_segment_when_llm_returns_shots_then_shot_count_is_not_forced(self) -> None:
        """User: Given an LLM returns extra shot details, When segments are prepared, Then the renderer uses the segment without a fixed internal shot contract."""
        shots = [
            {
                "time": f"{index * 4}-{(index + 1) * 4}s",
                "title": f"beat {index + 1}",
                "action": f"the protagonist advances through beat {index + 1}",
                "camera": f"camera changes framing for beat {index + 1}",
                "state_change": f"state {index + 1}",
                "cause": f"cause {index + 1}",
                "effect": f"effect {index + 1}",
            }
            for index in range(4)
        ]
        response = json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "segment-1",
                        "visual": "a coherent kitchen action arc",
                        "narration": "the action escalates",
                        "action": "the protagonist pursues the objective",
                        "camera": "the camera follows the action",
                        "start_state": "the protagonist is ready",
                        "end_state": "the protagonist succeeds",
                        "cause": "the objective creates pressure",
                        "effect": "the next segment can begin",
                        "shots": shots,
                    }
                ]
            }
        )
        manager = _FakeManager([response])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="Kirby rescues a pastry", media_type="long_video", duration_seconds=60)

        segments = engine.segment_story(
            goal,
            "brief",
            1,
            "cinematic escalation",
        )

        self.assertNotIn("shots", segments[0])
        self.assertNotIn("internal shots", manager.text_model.calls[0]["messages"][1]["content"])

    def test_user_given_five_second_video_segment_when_story_is_built_then_no_four_beat_template_is_forced(self) -> None:
        """User: Given a five-second segment, When story data is built, Then no four-shot template is forced."""
        response = json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "segment-1",
                        "visual": "a readable meadow action",
                        "narration": "the hero acts",
                        "action": "the hero advances the seed",
                        "camera": "the camera tracks the movement",
                        "start_state": "the seed is ahead",
                        "end_state": "the seed is secured",
                        "cause": "the wind pushes the seed away",
                        "effect": "the hero can carry it onward",
                        "shots": [
                            {
                                "time": f"{index * 1.25:g}-{(index + 1) * 1.25:g}s",
                                "title": f"beat {index + 1}",
                                "action": f"the hero performs action {index + 1}",
                                "camera": f"camera follows action {index + 1}",
                                "state_change": f"state {index + 1}",
                                "cause": f"cause {index + 1}",
                                "effect": f"effect {index + 1}",
                            }
                            for index in range(4)
                        ],
                    }
                ]
            }
        )
        manager = _FakeManager([response])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="Kirby carries a seed", media_type="long_video", duration_seconds=5, style="anime")

        segments = engine.segment_story(
            goal,
            "brief",
            1,
            "cinematic escalation",
        )

        self.assertNotIn("shots", segments[0])
        self.assertNotIn("publishable story-assembly profile", manager.text_model.calls[0]["messages"][1]["content"])

    def test_production_segment_story_uses_user_brief_without_fixed_storyboard(self) -> None:
        manager = _FakeManager(['{"segments":[]}'])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="A selected protagonist follows a changing signal",
            media_type="long_video",
            duration_seconds=30,
            style="cinematic animation",
            constraints={"serial_mode": True},
        )

        with self.assertRaises(Exception):
            engine.segment_story(
                goal,
                "current brief",
                6,
                "playful cinematic escalation",
            )

        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("current brief", user_prompt)
        self.assertNotIn("storyboard_path", user_prompt)

    def test_compose_prompt_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"prompt":"llm composed prompt","negative_prompt":"llm negative"}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby runs", media_type="image", style="anime")

        result = engine.compose_prompt(goal, "kirby runs", "anime", prefix="hero shot")

        self.assertTrue(result["prompt"].startswith("llm composed prompt"))
        self.assertEqual(result["negative_prompt"], "")
        self.assertEqual(result["prompt_mode"], "llm")

    def test_route_generation_strategy_uses_llm_json_when_available(self) -> None:
        """User Given valid strategy candidates and a model-selected route When routing is normalized Then only eligible workflows and in-range counts are returned with the decision reason."""
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"generation_type":"sticker_pack","workflow_plan":{"image_workflow_name":"nova-anime-xl","video_workflow_name":"minimax_h3_i2va","refine_workflow_name":"","upscale_workflow_name":""},"count_plan":{"image_count":1,"video_count":1,"segment_count":1,"review_selection_limit":3,"sticker_expression_count":8,"images_per_prompt":2},"reason":"Sticker prompt with clean outline fits sticker_pack best."}',
                ]
            ),
        )

        result = engine.route_generation_strategy(GenerationRoutingRequest(
            prompt="Kirby sticker emotions: happy, angry, crying, sleepy",
            character="Kirby",
            style="LINE sticker",
            generation_type_candidates=["text2img", "sticker_pack"],
            workflow_stage_candidates={
                "text2img": {"image_workflow_name": ["nova_model_plus_z_image_anime"]},
                "sticker_pack": {
                    "image_workflow_name": ["nova-anime-xl", "nova_model_plus_z_image_anime"],
                    "video_workflow_name": ["minimax_h3_i2va"],
                },
            },
            count_policies={
                "text2img": {"image_count": {"min": 1, "max": 4}},
                "sticker_pack": {
                    "image_count": {"min": 1, "max": 1},
                    "video_count": {"min": 1, "max": 2},
                    "segment_count": {"min": 1, "max": 1},
                    "review_selection_limit": {"min": 1, "max": 6},
                    "sticker_expression_count": {"min": 4, "max": 12},
                    "images_per_prompt": {"min": 1, "max": 4},
                },
            },
            routing_hints={"strategy_preferences": {"sticker_pack": ["sticker", "reaction"]}},
        ))

        self.assertEqual(result["generation_type"], "sticker_pack")
        self.assertEqual(result["workflow_plan"]["image_workflow_name"], "nova-anime-xl")
        self.assertEqual(result["count_plan"]["images_per_prompt"], 2)
        self.assertEqual(result["count_plan"]["review_selection_limit"], 3)
        self.assertEqual(result["prompt_mode"], "llm")

    def test_route_generation_strategy_schema_locks_unavailable_sticker_stages(self) -> None:
        manager = _FakeManager(
            [
                '{"generation_type":"sticker_pack","workflow_plan":{"image_workflow_name":"nova-anime-xl","video_workflow_name":"minimax_h3_i2va","refine_workflow_name":"","upscale_workflow_name":""},"count_plan":{"image_count":1,"video_count":1,"segment_count":1,"review_selection_limit":3,"sticker_expression_count":8,"images_per_prompt":2},"reason":"Sticker prompt with clean outline fits sticker_pack best."}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)

        engine.route_generation_strategy(GenerationRoutingRequest(
            prompt="Kirby sticker emotions: happy, angry, crying, sleepy",
            character="Kirby",
            style="LINE sticker",
            generation_type_candidates=["text2img", "sticker_pack"],
            workflow_stage_candidates={
                "text2img": {"image_workflow_name": ["nova_model_plus_z_image_anime"]},
                "sticker_pack": {
                    "image_workflow_name": ["nova-anime-xl", "nova_model_plus_z_image_anime"],
                    "video_workflow_name": ["minimax_h3_i2va"],
                },
            },
            count_policies={
                "text2img": {"image_count": {"min": 1, "max": 4}},
                "sticker_pack": {
                    "image_count": {"min": 1, "max": 1},
                    "video_count": {"min": 1, "max": 2},
                    "segment_count": {"min": 1, "max": 1},
                    "review_selection_limit": {"min": 1, "max": 6},
                    "sticker_expression_count": {"min": 4, "max": 12},
                    "images_per_prompt": {"min": 1, "max": 4},
                },
            },
        ))

        schema = manager.text_model.calls[0]["kwargs"]["response_format"]["json_schema"]["schema"]
        sticker_branch = next(
            branch for branch in schema["oneOf"] if branch["properties"]["generation_type"]["const"] == "sticker_pack"
        )

        self.assertEqual(
            sticker_branch["properties"]["workflow_plan"]["properties"]["refine_workflow_name"],
            {"const": ""},
        )
        self.assertEqual(
            sticker_branch["properties"]["workflow_plan"]["properties"]["upscale_workflow_name"],
            {"const": ""},
        )

    def test_route_generation_strategy_defaults_an_omitted_policy_count(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"generation_type":"text2image2video","workflow_plan":{"image_workflow_name":"anima_anime","video_workflow_name":"minimax_h3_i2va","refine_workflow_name":"","upscale_workflow_name":""},"count_plan":{"image_count":2},"reason":"Short character clip."}',
                ]
            ),
        )

        result = engine.route_generation_strategy(GenerationRoutingRequest(
            prompt="Kirby makes a short animated clip",
            character="Kirby",
            style="anime",
            generation_type_candidates=["text2image2video"],
            workflow_stage_candidates={
                "text2image2video": {
                    "image_workflow_name": ["anima_anime"],
                    "video_workflow_name": ["minimax_h3_i2va"],
                }
            },
            count_policies={
                "text2image2video": {
                    "image_count": {"min": 1, "max": 4},
                    "video_count": {"min": 1, "max": 4},
                }
            },
        ))

        self.assertEqual(result["count_plan"], {"image_count": 2, "video_count": 1})

    def test_route_generation_strategy_ignores_irrelevant_counts(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"generation_type":"text2img","workflow_plan":{"image_workflow_name":"nova-anime-xl","video_workflow_name":"","refine_workflow_name":"","upscale_workflow_name":""},"count_plan":{"image_count":1,"video_count":0,"segment_count":0,"review_selection_limit":1,"sticker_expression_count":0,"images_per_prompt":0},"reason":"Image-only request."}',
                ]
            ),
        )

        result = engine.route_generation_strategy(GenerationRoutingRequest(
            prompt="Kirby portrait",
            character="Kirby",
            style="anime",
            generation_type_candidates=["text2img"],
            workflow_stage_candidates={
                "text2img": {"image_workflow_name": ["nova-anime-xl"]}
            },
            count_policies={
                "text2img": {
                    "image_count": {"min": 1, "max": 4},
                    "video_count": {"min": 1, "max": 1},
                    "segment_count": {"min": 1, "max": 1},
                    "review_selection_limit": {"min": 1, "max": 4},
                    "sticker_expression_count": {"min": 1, "max": 1},
                    "images_per_prompt": {"min": 1, "max": 1},
                }
            },
        ))

        self.assertEqual(result["count_plan"], {"image_count": 1, "review_selection_limit": 1})

    def test_route_generation_strategy_raises_when_manager_unavailable(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)

        with self.assertRaises(PromptGenerationError):
            engine.route_generation_strategy(GenerationRoutingRequest(
                prompt="Kirby sticker emotions",
                character="Kirby",
                style="LINE sticker",
                generation_type_candidates=["sticker_pack", "text2img"],
                workflow_stage_candidates={"sticker_pack": {"image_workflow_name": ["nova-anime-xl"]}},
                count_policies={
                    "sticker_pack": {
                        "image_count": {"min": 1, "max": 1},
                        "video_count": {"min": 1, "max": 1},
                        "segment_count": {"min": 1, "max": 1},
                        "review_selection_limit": {"min": 1, "max": 2},
                        "sticker_expression_count": {"min": 4, "max": 12},
                        "images_per_prompt": {"min": 1, "max": 4},
                    }
                },
            ))

    def test_generate_autonomous_scene_prompt_uses_llm_when_available(self) -> None:
        """User Given a news-driven article is selected for an autonomous scene When the first-stage idea is generated Then it must map an exact source fact to visible scene content and retain that mapping in its metadata."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = _FakeManager(
                [
                    '{"prompt":"Kirby shields student records from a spreading leak","creative_seed":"source anchor","source":"autonomous_llm","source_anchors":[{"source_excerpt":"student data breach","visual_mapping":"Kirby shields student records from a spreading leak"}]}',
                ]
            )
            recorder = RunRecorder(Path(temp_dir), "autonomous-scene")
            engine = LLMPromptEngine(mode="llm", manager=manager, recorder=recorder)

            result = engine.generate_autonomous_scene_prompt(
                character="Kirby",
                style="anime",
                media_type="text2video",
                news_context={
                    "title": "Mathspace reports a student data breach",
                    "keyword": "student data breach",
                },
                news_grounding_required=True,
            )

            self.assertEqual(result["prompt"], "Kirby shields student records from a spreading leak")
            self.assertEqual(result["creative_seed"], "source anchor")
            self.assertEqual(result["source"], "autonomous_llm")
            self.assertEqual(result["prompt_mode"], "llm")
            self.assertEqual(
                result["source_anchors"],
                [{
                    "source_excerpt": "student data breach",
                    "visual_mapping": "Kirby shields student records from a spreading leak",
                }],
            )
            user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
            self.assertIn("happening that it actually reports", user_prompt)
            self.assertIn("source_anchors", user_prompt)
            call_files = list((Path(temp_dir) / "autonomous-scene" / "llm").glob("*.json"))
            self.assertEqual(len(call_files), 1)
            call = json.loads(call_files[0].read_text(encoding="utf-8"))
            self.assertEqual(call["schema_name"], "autonomous_scene_prompt")
            self.assertEqual(call["status"], "success")
            self.assertEqual(call["parsed_payload"]["prompt"], result["prompt"])

    def test_user_given_optional_news_context_when_scene_prompt_is_generated_then_anchors_are_not_required(self) -> None:
        """User Given a usable article with news-driven mode off When an autonomous scene prompt is generated Then the article remains optional inspiration without a required anchor schema."""
        manager = _FakeManager(
            [
                '{"prompt":"Kirby watches a robot fleet cross a field","creative_seed":"robot fleet field test","source":"autonomous_llm"}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)
        news = {
            "title": "NASA field-tests an AI robot fleet",
            "keyword": "NASA ASTRA robot fleet",
        }

        result = engine.generate_autonomous_scene_prompt(
            character="Kirby",
            style="anime",
            media_type="text2video",
            news_context=news,
            news_grounding_required=False,
        )

        self.assertFalse(result["news_grounding_required"])
        self.assertNotIn("source_anchors", result)
        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn("The supplied article is optional creative inspiration", user_prompt)
        self.assertIn("make their visual relationship to the scene recognizable", user_prompt)
        self.assertIn("Return JSON with keys: prompt, creative_seed, source.", user_prompt)
        self.assertNotIn("This is a news-grounded story", user_prompt)

    def test_news_grounded_autonomous_scene_rejects_unquoted_source_excerpt(self) -> None:
        """User Given the LLM returns a source excerpt that is absent from the article When the grounded response is validated Then generation fails closed instead of rendering an unrelated scene."""
        invalid_response = json.dumps(
            {
                "prompt": "Kirby stands in a calm ink landscape.",
                "creative_seed": "quiet mood",
                "source": "autonomous_llm",
                "source_anchors": [
                    {
                        "source_excerpt": "a student escapes a maze",
                        "visual_mapping": "Kirby stands in a calm ink landscape",
                    }
                ],
            }
        )
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager([invalid_response, invalid_response, invalid_response]),
        )

        with self.assertRaises(PromptGenerationError):
            engine.generate_autonomous_scene_prompt(
                character="Kirby",
                style="anime",
                media_type="text2video",
                news_context={
                    "title": "Mathspace reports a student data breach",
                    "keyword": "student data breach",
                    "content": "Mathspace reports a student data breach affecting 1.08 million students.",
                },
                news_grounding_required=True,
            )

    def test_news_grounded_autonomous_scene_rejects_mapping_absent_from_prompt(self) -> None:
        """User Given a source quote is real but its declared visual mapping is missing When the first-stage response is validated Then generation does not accept a disconnected anchor."""
        invalid_response = json.dumps(
            {
                "prompt": "Kirby stands in a calm ink landscape.",
                "creative_seed": "quiet mood",
                "source": "autonomous_llm",
                "source_anchors": [
                    {
                        "source_excerpt": "student data breach",
                        "visual_mapping": "Kirby shields student records from a spreading leak",
                    }
                ],
            }
        )
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager([invalid_response, invalid_response, invalid_response]),
        )

        with self.assertRaises(PromptGenerationError):
            engine.generate_autonomous_scene_prompt(
                character="Kirby",
                style="anime",
                media_type="text2video",
                news_context={
                    "title": "Mathspace reports a student data breach",
                    "keyword": "student data breach",
                },
                news_grounding_required=True,
            )

    def test_news_grounded_autonomous_scene_fails_closed_without_an_llm(self) -> None:
        """User Given a news-grounded first-stage idea cannot reach its LLM When prompt generation falls back Then the workflow stops instead of sending an unverified template to rendering."""
        title = "Mathspace reports a student data breach affecting 1.08 million people"
        engine = LLMPromptEngine(mode="template")

        with self.assertRaises(PromptGenerationError):
            engine.generate_autonomous_scene_prompt(
                character="Kirby",
                style="anime",
                media_type="text2image2video",
                news_context={"title": title, "keyword": "student data breach"},
                news_grounding_required=True,
            )

    def test_news_grounded_goal_fallback_keeps_the_source_event(self) -> None:
        """User Given a news-driven goal cannot reach its language model, When the template brief is returned, Then the headline remains in its render prompts."""
        title = "A food-safety event prompts a national product-identification plan"
        engine = LLMPromptEngine(mode="template")
        goal = GoalRequest(
            prompt="Kirby inspects a product-safety report",
            media_type="text2image2video",
            style="paper-cut animation",
            constraints={
                "news_driven": True,
                "news_context": {"title": title, "keyword": "food safety product identification"},
            },
        )

        result = engine.expand_goal(goal, "paper-cut animation", [])

        self.assertIn(title, result["prompt"])
        self.assertIn(title, result["opening_keyframe_prompt"])
        self.assertNotIn("news-inspired visual motifs only", result["prompt"])

    def test_news_grounded_template_requires_an_identifying_source_headline(self) -> None:
        """User Given a news-grounded fallback has no identifying headline or keyword, When it builds the scene prompt, Then it fails closed instead of inventing an event."""
        engine = LLMPromptEngine(mode="template")

        with self.assertRaisesRegex(ValueError, "headline or keyword"):
            engine.generate_autonomous_scene_prompt(
                character="Kirby",
                style="anime",
                media_type="text2video",
                news_context={"content": "No headline or keyword is available."},
                news_grounding_required=True,
            )

    def test_user_given_a_theme_when_sticker_reactions_are_written_then_each_becomes_one_drawable_sentence_that_leads_with_its_body(self) -> None:
        """User Given a theme When the writer returns reactions with a feeling, body, eyes and mark Then each reaction becomes one sentence that leads with what the body does and says how the eyes and the mark are drawn."""
        reactions = [
            {"feeling": "dread", "body": "Body squashed flat like a pancake with both arms limp", "eyes": "two spirals", "mark": "a small rain cloud"},
            {"feeling": "joy", "body": "Body stretched tall on tiptoe with both arms thrown up", "eyes": "two upward arcs", "mark": "a small star"},
        ]
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([json.dumps({"reactions": reactions})]))
        goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")

        expressions = engine.sticker_expressions(goal, "ramen shop", "Kirby", 2)

        self.assertEqual(len(expressions), 2)
        self.assertTrue(expressions[0].startswith("Body squashed flat"))
        self.assertIn("eyes are drawn as two spirals", expressions[0])
        self.assertTrue(expressions[1].startswith("Body stretched tall"))
        self.assertIn("A small star floats beside the head", expressions[1])

    def test_user_given_a_sticker_brief_when_the_writer_is_asked_then_it_never_invites_close_ups_that_fill_the_frame(self) -> None:
        """User Given a theme When the writer is briefed for sticker reactions Then the brief keeps the whole character visible and never asks for a close-up or a character filling the picture, so no sticker is cropped or overstretched."""
        manager = _FakeManager([json.dumps({"reactions": [
            {"feeling": "joy", "body": "Body bouncing with both arms up", "eyes": "two arcs", "mark": "a star"},
        ]})])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")

        engine.sticker_expressions(goal, "ramen shop", "Kirby", 1)

        brief = json.dumps(manager.text_model.calls[0]["messages"]).casefold()
        self.assertNotIn("close-up", brief)
        self.assertNotIn("filling most of the picture", brief)

    def test_user_given_reactions_that_repeat_a_feeling_or_use_symbols_when_checked_then_the_writer_is_asked_again(self) -> None:
        """User Given the writer repeats one feeling or draws a mark as an emoji When the reactions are checked Then they are refused, so the pack is never built from them."""
        same = {"feeling": "joy", "body": "Body bouncing with both arms up", "eyes": "two arcs", "mark": "a star"}
        emoji = {"feeling": "calm", "body": "Body sitting with arms on knees", "eyes": "two dots", "mark": "\u2728"}
        for reactions in ([same, same], [same, emoji]):
            engine = LLMPromptEngine(mode="llm", manager=_FakeManager([json.dumps({"reactions": reactions})] * 12))
            goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")

            with self.assertRaises(PromptGenerationError):
                engine.sticker_expressions(goal, "ramen shop", "Kirby", 2)

    def test_user_given_sticker_expressions_when_the_prompt_set_is_built_then_each_prompt_leads_with_its_pose_and_is_one_isolated_subject(self) -> None:
        """User Given a pack with two cast members and a list of expressions When the sticker prompts are built Then each prompt starts with its own pose, names only the lead character, is one isolated subject on a plain backdrop, and is sent to the renderer as written."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        goal = GoalRequest(
            prompt="a long scene about a parking lot",
            media_type="sticker_pack",
            style="sticker",
            constraints={"subject_context": {"subjects": [
                {"name": "Magolor", "profile": {"role_description": "Magolor is a hooded alien with yellow eyes"}},
                {"name": "Silver arowana", "profile": {"role_description": "a freshwater fish"}},
            ]}},
        )

        result = engine.build_sticker_prompt_set(goal, ["flopped flat, eyes as closed arcs", "leaping tall, eyes as saucers"])

        self.assertEqual(result["prompt_count"], 2)
        for item, pose in zip(result["prompt_sets"], ("flopped flat", "leaping tall")):
            prompt = item["prompt"]
            self.assertTrue(prompt.startswith(pose))
            self.assertIn("hooded alien", prompt)
            self.assertNotIn("arowana", prompt)
            self.assertNotIn("parking lot", prompt)
            self.assertIn("one isolated subject", prompt)
            self.assertIn("white die-cut outline", prompt)
            self.assertIn("whole character from head to feet", prompt)
            self.assertIn("empty space on every side", prompt)
            self.assertNotIn("close-up", prompt.casefold())
            self.assertTrue(item["self_contained"])
            self.assertLess(len(prompt.split()), 90)

    def test_user_given_a_selected_style_when_the_sticker_prompts_are_built_then_each_sticker_wears_the_style_and_stays_a_die_cut_subject(self) -> None:
        """User Given a drawn visual style and a list of expressions When the sticker prompts are built Then every prompt still leads with its own pose and stays one die-cut subject on a plain backdrop, and also carries the selected style's medium but none of its scenery rules."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        goal = GoalRequest(
            prompt="a long scene about a parking lot",
            media_type="sticker_pack",
            style="gouache picture-book",
            constraints={"visual_style_profile": {
                "label": "gouache picture-book",
                "prompt": "soft gouache picture-book painting with chalky matte pigment",
                "composition": "a wide meadow scene with the character tiny at the horizon",
                "avoid": "plain backgrounds",
            }},
        )

        result = engine.build_sticker_prompt_set(goal, ["flopped flat, eyes as closed arcs", "leaping tall, eyes as saucers"])

        for item, pose in zip(result["prompt_sets"], ("flopped flat", "leaping tall")):
            prompt = item["prompt"]
            self.assertTrue(prompt.startswith(pose))
            self.assertIn("chalky matte pigment", prompt)
            self.assertNotIn("meadow", prompt)
            self.assertNotIn("plain backgrounds", prompt)
            self.assertIn("one isolated subject", prompt)
            self.assertIn("white die-cut outline", prompt)
            self.assertTrue(item["self_contained"])

    def test_prepare_segment_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"prompt":"segment llm prompt","narration":"segment llm narration","overall_soundscape":"Quiet wind and one footstep.","non_diegetic_music":"N/A"}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        result = engine.prepare_segment(
            goal,
            segment={"segment_id": "segment-1", "visual": "base visual", "narration": "base narration"},
            negative_prompt="bad anatomy",
        )

        self.assertIn("segment llm prompt", result["prompt"])
        self.assertEqual(result["prompt"], "segment llm prompt")
        self.assertEqual(result["narration"], "segment llm narration")
        self.assertEqual(result["prompt_mode"], "llm")

    def test_user_given_video_segment_has_directing_fields_when_prepared_then_camera_and_result_reach_render_prompt(self) -> None:
        """User: Given a video segment has a camera move and visible result, When its render prompt is prepared, Then the prompt retains those shot-specific directions."""
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                ['{"prompt":"The hero leans, hops, and lands beyond the puddle, then blinks with delight. The camera tracks alongside the hop.","narration":"over the puddle","overall_soundscape":"Rain taps the umbrella and puddle.","non_diegetic_music":"N/A"}']
            ),
        )
        goal = GoalRequest(prompt="a character hops over a puddle", media_type="long_video", style="storybook")
        segment = {
            "segment_id": "segment-1",
            "visual": "the hero hops over a puddle",
            "action": "leans, hops, and lands beyond the puddle",
            "cause": "the umbrella catches a gust",
            "effect": "the hero lands safely and blinks with delight",
            "camera": "start wide, track alongside the hop, end with the puddle behind",
        }

        result = engine.prepare_segment(goal, segment, negative_prompt="")

        self.assertIn("leans, hops, and lands beyond the puddle", result["prompt"])
        self.assertIn("tracks alongside the hop", result["prompt"])
        self.assertIn("blinks with delight", result["prompt"])

    def test_refine_prompt_from_review_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"prompt":"revised prompt","negative_prompt":"revised negative"}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby runs", media_type="image", style="anime")

        result = engine.refine_prompt_from_review(goal, "old prompt", "need stronger action")

        self.assertEqual(result["prompt"], "revised prompt")
        self.assertEqual(result["negative_prompt"], "")
        self.assertEqual(result["prompt_mode"], "llm")

    def test_build_sticker_motion_prompt_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"prompt":"looping bounce with readable silhouette"}',
                ]
            ),
        )
        goal = GoalRequest(prompt="kirby cheers", media_type="animated_sticker", style="LINE sticker")

        result = engine.build_sticker_motion_prompt(goal, "base sticker prompt", "Kirby", "cheering")

        self.assertEqual(result["prompt"], "looping bounce with readable silhouette")
        self.assertEqual(result["prompt_mode"], "llm")

    def test_prepare_publish_caption_uses_llm_json_when_available(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"caption body","hashtags":"#one #two","platform_captions":{"instagram":"ig caption"}}',
                ]
            ),
        )
        goal = GoalRequest(
            prompt="publish kirby clip",
            media_type="publish_review",
            style="social promo",
            constraints={
                "visual_grounding": {
                    "status": "fail",
                    "observed_story": "Kirby crosses a storm-lit meadow.",
                    "caption_guidance": "Mention only Kirby and the meadow.",
                    "issues": ["The news anchor is not visible."],
                }
            },
        )

        result = engine.prepare_publish_caption(
            goal,
            prefix="launch",
            hashtags=["one", "two"],
            platforms=["instagram"],
            media_paths=["C:\\asset.png"],
            review_notes="stronger hook",
        )

        self.assertEqual(result["caption"], "caption body")
        self.assertEqual(result["hashtags"], "#one #two")
        self.assertEqual(result["platform_captions"]["instagram"], "ig caption")
        self.assertEqual(result["prompt_mode"], "llm")
        self.assertNotIn("Mention only Kirby and the meadow.", engine.client._manager.text_model.calls[0]["messages"][1]["content"])
        self.assertEqual(engine.client._manager.text_model.calls[0]["kwargs"]["max_retries"], 2)
        self.assertIsNone(engine.client._manager.text_model.calls[0]["kwargs"].get("max_models_per_call"))
        self.assertEqual(engine.client._manager.text_model.calls[0]["kwargs"]["request_timeout"], 60.0)

    def test_prepare_publish_caption_removes_internal_labels_and_keeps_long_form_post(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"Caption: The purple orb flickers above the grass.\\n\\n1️⃣ Kirby faces the energy.\\n2️⃣ A golden shard changes the outcome.\\n\\nWhich moment stayed with you?\\n\\n#kirby #mediaoverload","hashtags":"#kirby #mediaoverload","platform_captions":{"facebook":"Caption: The purple orb flickers above the grass.\\n\\nWhich moment stayed with you?"}}',
                ]
            ),
        )

        result = engine.prepare_publish_caption(
            GoalRequest(prompt="publish Kirby story", media_type="publish_review", style="social promo"),
            prefix="",
            hashtags=["kirby", "mediaoverload"],
            platforms=["facebook"],
            media_paths=["C:\\kirby.mp4"],
        )

        self.assertTrue(result["caption"].startswith("The purple orb flickers"))
        self.assertIn("Kirby faces the energy.", result["caption"])
        self.assertNotIn("Caption:", result["caption"])
        self.assertNotIn("Hashtags:", result["caption"])
        self.assertNotIn("Caption:", result["platform_captions"]["facebook"])

    def test_prepare_publish_caption_does_not_run_content_format_repair(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"A short sentence.","hashtags":"#kirby","platform_captions":{"facebook":"A short sentence."}}',
                ]
            ),
        )

        result = engine.prepare_publish_caption(
            GoalRequest(prompt="publish Kirby story", media_type="publish_review", style="social promo"),
            prefix="",
            hashtags=["kirby"],
            platforms=["facebook"],
            media_paths=["C:\\kirby.mp4"],
        )

        self.assertEqual(result["caption"], "A short sentence.")
        self.assertEqual(result["platform_captions"]["facebook"], "A short sentence.")
        self.assertEqual(len(engine.client._manager.text_model.calls), 1)
        self.assertNotIn("Caption:", result["caption"])
        self.assertNotIn("Hashtags:", result["caption"])

    def test_prepare_publish_caption_rejects_array_hashtags(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"caption body","hashtags":["#one","#two"],"platform_captions":{"facebook":"caption body"}}',
                ]
            ),
        )

        with self.assertRaises(PromptGenerationError) as raised:
            engine.prepare_publish_caption(
                GoalRequest(prompt="publish Kirby", media_type="publish_review", style="anime"),
                prefix="",
                hashtags=[],
                platforms=["facebook"],
                media_paths=["C:\\kirby.mp4"],
            )

        self.assertIn("invalid type", str(raised.exception))

    def test_prepare_publish_caption_fails_when_caption_provider_fails(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(["not json"]),
        )
        goal = GoalRequest(
            prompt="publish Kirby image",
            media_type="publish_review",
            style="anime",
        )

        with self.assertRaises(PromptGenerationError):
            engine.prepare_publish_caption(
                goal,
                prefix="",
                hashtags=["kirby"],
                platforms=["instagram", "facebook"],
                media_paths=["C:\\kirby.png"],
            )

    def test_prepare_publish_caption_rejects_placeholder_caption(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"None","hashtags":"#kirby #mediaoverload","platform_captions":{"facebook":"None"}}',
                ]
            ),
        )

        with self.assertRaises(PromptGenerationError):
            engine.prepare_publish_caption(
                GoalRequest(prompt="publish Kirby baseball clip", media_type="publish_review", style="anime"),
                prefix="",
                hashtags=["kirby", "mediaoverload"],
                platforms=["facebook"],
                media_paths=["C:\\kirby.mp4"],
            )

    def test_prepare_publish_caption_uses_attached_visual_evidence(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [],
                vision_responses=[
                    '{"caption":"Kirby stands beside a glowing blue crystal.","hashtags":"#kirby #mediaoverload","platform_captions":{"instagram_graph":"Kirby stands beside a glowing blue crystal."}}',
                ],
            ),
        )
        result = engine.prepare_publish_caption(
            GoalRequest(prompt="The prompt claims a city battle.", media_type="publish_review", style="anime"),
            prefix="",
            hashtags=["kirby", "mediaoverload"],
            platforms=["instagram_graph"],
            media_paths=["D:\\kirby.png"],
            visual_paths=["D:\\kirby.png"],
        )

        self.assertEqual(result["caption"], "Kirby stands beside a glowing blue crystal.")
        self.assertEqual(engine.client._manager.vision_model.calls[0]["kwargs"]["images"], ["D:\\kirby.png"])
        self.assertEqual(engine.client._manager.text_model.calls, [])

    def test_prepare_publish_caption_does_not_inject_unrelated_news_example(self) -> None:
        manager = _FakeManager([
            '{"caption":"MetaKnight gets splashed by a heart-shaped wave.","hashtags":"","platform_captions":{}}'
        ])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        headline = "9月5日星座運勢／別宅在家！桃花就在外面"
        engine.prepare_publish_caption(
            GoalRequest(
                prompt="MetaKnight gets splashed by a heart-shaped wave.",
                media_type="publish_review",
                style="anime",
                constraints={
                    "news_grounding_required": True,
                    "news_context": {"title": headline},
                },
            ),
            prefix="", hashtags=[], platforms=["facebook"],
        )
        user_prompt = manager.text_model.calls[0]["messages"][1]["content"]
        self.assertIn(headline, user_prompt)
        self.assertNotIn("remote", user_prompt)
        self.assertNotIn("security openings", user_prompt)
        self.assertNotIn("no-verification", user_prompt)

    def test_prepare_publish_caption_uses_only_the_common_caption_contract(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"caption body","hashtags":"#one","platform_captions":{"instagram":"ig caption","youtube":"yt caption","youtube_title":"leaked metadata","youtube_tags":["leaked", "metadata"]}}',
                ]
            ),
        )
        goal = GoalRequest(prompt="publish kirby clip", media_type="publish_review", style="social promo")

        result = engine.prepare_publish_caption(
            goal,
            prefix="",
            hashtags=[],
            platforms=["instagram", "youtube"],
            media_paths=["C:\\clip.mp4"],
            review_notes="",
        )

        self.assertEqual(set(result["platform_captions"]), {"instagram", "youtube"})
        self.assertNotIn("youtube_title", result)
        self.assertNotIn("youtube_tags", result)
        user_prompt = engine.client._manager.text_model.calls[0]["messages"][1]["content"]
        self.assertNotIn("youtube_title", user_prompt)
        self.assertNotIn("youtube_tags", user_prompt)

    def test_normalize_hashtags_blocks_internal_project_tag(self) -> None:
        result = normalize_hashtag_text(
            "#mediaoverload #RainyNeon #kirby",
            required_hashtags=["mediaoverload", "kirby"],
        )

        self.assertEqual(result, "#kirby #RainyNeon")
        self.assertNotIn("mediaoverload", result.casefold())

    def test_normalize_hashtags_rejects_python_list_notation(self) -> None:
        with self.assertRaises(ValueError):
            normalize_hashtag_text(
                "['#one' '#two']",
                required_hashtags=[],
            )

    def test_prepare_publish_caption_reuses_main_article_when_platform_caption_is_missing(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"caption":"caption body","hashtags":"#kirby","platform_captions":{"instagram":"ig caption"}}',
                ]
            ),
        )

        result = engine.prepare_publish_caption(
            GoalRequest(prompt="publish Kirby", media_type="publish_review", style="anime"),
            prefix="",
            hashtags=["kirby"],
            platforms=["instagram", "facebook"],
        )

        self.assertEqual(result["platform_captions"]["instagram"], "ig caption")
        self.assertEqual(result["platform_captions"]["facebook"], "caption body")

    def test_caption_result_and_recorder_include_concrete_model_id(self) -> None:
        manager = _FakeManager(
            [
                '{"caption":"short caption","hashtags":"#kirby","platform_captions":{"instagram_graph":"short caption"}}',
            ]
        )
        manager.text_model.last_success_model = "test/caption-model"
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = RunRecorder(Path(temp_dir), "model-id")
            engine = LLMPromptEngine(mode="llm", manager=manager, recorder=recorder)
            result = engine.prepare_publish_caption(
                GoalRequest(prompt="publish Kirby", media_type="publish_review", style="anime"),
                prefix="",
                hashtags=["kirby"],
                platforms=["instagram_graph"],
                media_paths=["D:\\kirby.png"],
            )
            record = json.loads(next((Path(temp_dir) / "model-id" / "llm").glob("*.json")).read_text(encoding="utf-8"))

        self.assertEqual(result["llm_model"], "test/caption-model")
        self.assertEqual(record["model_id"], "test/caption-model")









    def test_expand_goal_falls_back_when_manager_unavailable(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        result = engine.expand_goal(goal, "anime", [])

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "manager_unavailable")
        self.assertIn("OpenRouter API key missing", result["manager_error"])
        self.assertEqual(result["llm_backend"]["mode"], "llm")

    def test_expand_goal_surfaces_manager_initialization_error(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        result = engine.expand_goal(goal, "anime", [])

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "manager_unavailable")
        self.assertIn("KeyError: gemini_api_token", result["manager_error"])

    def test_refine_prompt_falls_back_on_json_parse_failure(self) -> None:
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager(["not json"]))
        goal = GoalRequest(prompt="kirby runs", media_type="image", style="anime")

        result = engine.refine_prompt_from_review(goal, "old prompt", "need stronger action")

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "json_parse_failed")
        self.assertIn("JSONDecodeError", result["manager_error"])
        self.assertIn("old prompt", result["prompt"])

    def test_parse_json_extracts_array_from_surrounding_text(self) -> None:
        payload = parse_json(
            'Here is the result:\n["happy","angry","sleepy"]\nUse it well.'
        )

        self.assertEqual(payload, ["happy", "angry", "sleepy"])

    def test_chat_json_repairs_invalid_json_with_stricter_prompt(self) -> None:
        fake_manager = _FakeManager(["not json", '```json\n{"ok":true}\n```'])

        result = chat_json(JsonChatRequest(
            fake_manager,
            "You are a story planner.",
            "Return the plan.",
            "plan",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        ))

        self.assertEqual(result, {"ok": True})
        self.assertEqual(len(fake_manager.text_model.calls), 2)
        self.assertIn("JSON REPAIR MODE", fake_manager.text_model.calls[1]["messages"][0]["content"])
        self.assertNotIn("response_format", fake_manager.text_model.calls[1]["kwargs"])

    def test_chat_json_requires_english_for_generation_requests(self) -> None:
        fake_manager = _FakeManager(['{"ok":true}'])

        result = chat_json(JsonChatRequest(
            fake_manager,
            "You are a storyboard planner.",
            "Return the storyboard.",
            "storyboard",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            language_contract=ENGLISH_GENERATION_RESPONSE_CONTRACT,
        ))

        self.assertEqual(result, {"ok": True})
        messages = fake_manager.text_model.calls[0]["messages"]
        self.assertIn("Response in English only.", messages[0]["content"])
        self.assertIn("Response in English only.", messages[1]["content"])
        self.assertIn("Translate the meaning into fluent English rather than translating word for word.", messages[1]["content"])

    def test_chat_json_can_skip_provider_response_schema_for_free_models(self) -> None:
        fake_manager = _FakeManager(['{"native_shots":[{"time":"0-4s","action":"Kirby runs."}]}'])

        result = chat_json(JsonChatRequest(
            fake_manager,
            "You are a storyboard planner.",
            "Return the storyboard.",
            "native_h3_storyboard",
            {"type": "object", "description": "Native H3 story fields."},
            use_response_format=False,
        ))

        self.assertEqual(result["native_shots"][0]["action"], "Kirby runs.")
        kwargs = fake_manager.text_model.calls[0]["kwargs"]
        self.assertNotIn("response_format", kwargs)
        self.assertIn("optional fields may be omitted", fake_manager.text_model.calls[0]["messages"][0]["content"])

    def test_chat_json_keeps_final_media_posts_language_flexible(self) -> None:
        for schema_name in ("publish_caption",):
            fake_manager = _FakeManager(['{"ok":true}'])

            result = chat_json(JsonChatRequest(
                fake_manager,
                "You are a social post writer.",
                "Return the final post.",
                schema_name,
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            ))

            self.assertEqual(result, {"ok": True})
            messages = fake_manager.text_model.calls[0]["messages"]
            self.assertNotIn("Response in English only.", messages[0]["content"])
            self.assertNotIn("Response in English only.", messages[1]["content"])

    def test_chat_json_uses_configurable_request_timeout(self) -> None:
        fake_manager = _FakeManager(['{"ok":true}'])

        with patch.dict(os.environ, {"AGENTIC_LLM_REQUEST_TIMEOUT_SECONDS": "7.5"}):
            result = chat_json(JsonChatRequest(
                fake_manager,
                "You are a story planner.",
                "Return the plan.",
                "plan",
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            ))

        self.assertEqual(result, {"ok": True})
        self.assertEqual(fake_manager.text_model.calls[0]["kwargs"]["request_timeout"], 7.5)

    def test_chat_json_records_each_request_and_response_for_debugging(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = RunRecorder(Path(temp_dir), "run-debug")
            manager = _FakeManager(["not json", '{"ok":true}'])
            engine = LLMPromptEngine(mode="llm", manager=manager, recorder=recorder)
            engine.client.require_manager()

            result = chat_json(JsonChatRequest(
                manager,
                "You are a story planner.",
                "Return the plan.",
                "plan",
                {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            ))

            self.assertEqual(result, {"ok": True})
            call_files = sorted((Path(temp_dir) / "run-debug" / "llm").glob("*.json"))
            self.assertEqual(len(call_files), 2)
            first = json.loads(call_files[0].read_text(encoding="utf-8"))
            second = json.loads(call_files[1].read_text(encoding="utf-8"))
            self.assertEqual(first["status"], "failed")
            self.assertEqual(second["status"], "success")
            self.assertIn("You are a story planner.", second["messages"][0]["content"])
            self.assertEqual(second["parsed_payload"], {"ok": True})

    def test_engine_chat_wrapper_records_calls_for_secondary_llm_flows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = RunRecorder(Path(temp_dir), "run-secondary")
            manager = _FakeManager(['{"ok":true}'])
            engine = LLMPromptEngine(mode="llm", manager=manager, recorder=recorder)

            result = engine.client.generate_json(
                manager,
                "You are a caption planner.",
                "Return the plan.",
                schema_name="publish_caption",
                schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )

            self.assertEqual(result, {"ok": True})
            call_files = sorted((Path(temp_dir) / "run-secondary" / "llm").glob("*.json"))
            self.assertEqual(len(call_files), 1)
            self.assertEqual(json.loads(call_files[0].read_text(encoding="utf-8"))["status"], "success")

    def test_chat_json_uses_array_contract_for_array_schema(self) -> None:
        fake_manager = _FakeManager(['[{"ok":true}]'])

        result = chat_json(JsonChatRequest(
            fake_manager,
            "You are a story planner.",
            "Return the list.",
            "items",
            {"type": "array", "items": {"type": "object"}},
        ))

        self.assertEqual(result, [{"ok": True}])
        self.assertIn("JSON array", fake_manager.text_model.calls[0]["messages"][0]["content"])

    def test_user_given_the_sticker_writer_returns_nothing_when_expressions_are_planned_then_the_run_stops(self) -> None:
        """User Given the sticker writer returns no usable expressions When a pack is planned Then the run stops instead of drawing a canned set of moods."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager(['{"reactions": []}'] * 12))
        goal = GoalRequest(prompt="kirby reactions", media_type="sticker_pack", style="anime")

        with self.assertRaises(PromptGenerationError):
            engine.sticker_expressions(goal, "kirby reactions", "Kirby", 2)

    def test_backend_info_defaults_to_openrouter(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AGENTIC_TEXT_MODEL_PROVIDER": "",
                "AGENTIC_TEXT_MODEL": "",
                "AGENTIC_VISION_MODEL_PROVIDER": "",
                "AGENTIC_VISION_MODEL": "",
                "AGENTIC_RANDOM_MODELS": "false",
                "AGENTIC_OPENROUTER_TEXT_MODEL_STRATEGY": "",
                "AGENTIC_OPENROUTER_VISION_MODEL_STRATEGY": "",
            },
            clear=False,
        ):
            engine = LLMPromptEngine(mode="llm")
            backend = engine.backend_info()

        self.assertEqual(backend["text_provider"], "openrouter")
        self.assertEqual(backend["text_model"], "free_pool")
        self.assertEqual(backend["text_model_raw"], "")
        self.assertTrue(backend["openrouter_text_pool_mode"])
        self.assertEqual(backend["vision_provider"], "openrouter")
        self.assertEqual(backend["vision_model"], "free_pool")
        self.assertEqual(backend["vision_model_raw"], "")
        self.assertTrue(backend["openrouter_vision_pool_mode"])
        self.assertFalse(backend["random_models"])
        self.assertNotIn("text_fallback_provider", backend)

    def test_backend_info_openrouter_free_pool_when_text_model_empty(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AGENTIC_TEXT_MODEL_PROVIDER": "openrouter",
                "AGENTIC_TEXT_MODEL": "",
                "AGENTIC_VISION_MODEL_PROVIDER": "openrouter",
                "AGENTIC_VISION_MODEL": "google/gemma-4-31b-it:free",
                "AGENTIC_OPENROUTER_TEXT_MODEL_STRATEGY": "free_pool",
            },
            clear=False,
        ):
            engine = LLMPromptEngine(mode="llm")
            backend = engine.backend_info()
        self.assertTrue(backend["openrouter_text_pool_mode"])
        self.assertEqual(backend["text_model"], "free_pool")

    def test_backend_info_supports_explicit_ollama_models(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AGENTIC_TEXT_MODEL_PROVIDER": "ollama",
                "AGENTIC_TEXT_MODEL": "qwen3.8-27b-ud-q2xl-local",
                "AGENTIC_VISION_MODEL_PROVIDER": "ollama",
                "AGENTIC_VISION_MODEL": "qwen3.8-27b-ud-q2xl-local",
                "AGENTIC_PROVIDER_FALLBACK_ENABLED": "false",
            },
            clear=False,
        ):
            backend = LLMPromptEngine(mode="llm").backend_info()

        self.assertEqual(backend["text_provider"], "ollama")
        self.assertEqual(backend["text_model"], "qwen3.8-27b-ud-q2xl-local")
        self.assertEqual(backend["vision_provider"], "ollama")
        self.assertEqual(backend["vision_model"], "qwen3.8-27b-ud-q2xl-local")














if __name__ == "__main__":
    unittest.main()
