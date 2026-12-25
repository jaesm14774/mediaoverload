from __future__ import annotations

from agentic.runtime.prompt_tasks.publishing import normalize_hashtag_text

import json
import tempfile
import unittest
from pathlib import Path

from agentic.runtime.contracts import GoalRequest
from provider_fakes import ScriptedLLMManager
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.prompt_requests import GenerationRoutingRequest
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


def _sticker_goal(media_type: str) -> GoalRequest:
    return GoalRequest(
        prompt="a long scene about a parking lot",
        media_type=media_type,
        style="gouache picture-book",
        constraints={
            "subject_context": {"subjects": [
                {"name": "Magolor", "profile": {"role_description": "Magolor is a hooded alien with yellow eyes"}},
                {"name": "Silver arowana", "profile": {"role_description": "a freshwater fish"}},
            ]},
            "visual_style_profile": {
                "label": "gouache picture-book",
                "prompt": "soft gouache picture-book painting with chalky matte pigment",
                "composition": "a wide meadow scene with the character tiny at the horizon",
            },
        },
    )


class LLMEngineTests(unittest.TestCase):

    def test_run_recorder_sanitizes_run_id_before_creating_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = RunRecorder(Path(temp_dir), "../escape/run")

            self.assertEqual(recorder.run_id, "escape_run")
            self.assertEqual(recorder.run_dir.parent, Path(temp_dir))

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

    def test_route_generation_strategy_defaults_an_omitted_policy_count(self) -> None:
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"generation_type":"text2image2video","workflow_plan":{"image_workflow_name":"image-model-a","video_workflow_name":"minimax_h3_i2va","refine_workflow_name":""},"count_plan":{"image_count":2},"reason":"Short character clip."}',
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
                    "image_workflow_name": ["image-model-a"],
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

    def test_route_generation_strategy_raises_when_manager_unavailable(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)

        with self.assertRaises(PromptGenerationError):
            engine.route_generation_strategy(GenerationRoutingRequest(
                prompt="Kirby sticker emotions",
                character="Kirby",
                style="LINE sticker",
                generation_type_candidates=["sticker_pack", "text2img"],
                workflow_stage_candidates={"sticker_pack": {"image_workflow_name": ["image-model-a"]}},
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
        manager = _FakeManager(
            [
                '{"prompt":"Kirby shields student records from a spreading leak","creative_seed":"source anchor","source":"autonomous_llm","source_anchors":[{"source_excerpt":"student data breach","visual_mapping":"Kirby shields student records from a spreading leak"}]}',
            ]
        )
        engine = LLMPromptEngine(mode="llm", manager=manager)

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
        self.assertEqual(
            result["source_anchors"],
            [{
                "source_excerpt": "student data breach",
                "visual_mapping": "Kirby shields student records from a spreading leak",
            }],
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

    def test_user_given_a_subject_spelled_differently_when_checked_then_the_sticker_is_kept(self) -> None:
        """User Given the writer names the subject "the e-bike" When a reaction writes it as "e bike" Then the sticker is kept and the subject drops its article."""
        def reaction(feeling: str, body: str) -> dict[str, str]:
            return {"feeling": feeling, "body": body, "eyes": "two arcs", "mark": "a star"}

        kept = _FakeManager([json.dumps({"subject": "the e-bike", "reactions": [
            reaction("joy", "Body riding an e bike with both arms up"),
            reaction("fear", "Body clinging to the e-bike handlebar"),
        ]})])
        goal = GoalRequest(prompt="bike lane", media_type="sticker_pack", style="sticker")
        result = LLMPromptEngine(mode="llm", manager=kept).sticker_expressions(goal, "bike lane", "Pip", 2)
        self.assertEqual(result["subject"], "e-bike")

    def test_user_given_unusable_sticker_reactions_when_checked_then_no_pack_is_planned(self) -> None:
        """User Given the writer returns no reactions, a sticker without the shared subject, the subject only inside a lookalike word, a repeated feeling, or an emoji mark When the reactions are checked Then every retry is refused and the run stops instead of drawing them."""
        def reaction(feeling: str, body: str, mark: str = "a star") -> dict[str, str]:
            return {"feeling": feeling, "body": body, "eyes": "two arcs", "mark": mark}

        joy = reaction("joy", "Body bouncing in a ramen bowl with both arms up")
        unusable = [
            {"reactions": []},
            {"subject": "ramen bowl", "reactions": [joy, reaction("sad", "Body slumped on the floor with arms limp")]},
            {"subject": "cat", "reactions": [reaction("joy", "Body hugging a cat"), reaction("calm", "Body reading a catalog on the floor")]},
            {"subject": "ramen bowl", "reactions": [joy, joy]},
            {"subject": "ramen bowl", "reactions": [joy, reaction("calm", "Body sitting on a ramen bowl", mark="\u2728")]},
        ]
        goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")
        for payload in unusable:
            with self.subTest(payload=payload):
                engine = LLMPromptEngine(mode="llm", manager=_FakeManager([json.dumps(payload)] * 12))
                with self.assertRaises(PromptGenerationError):
                    engine.sticker_expressions(goal, "ramen shop", "Kirby", 2)

    def test_user_given_a_sticker_pack_when_prompts_are_built_then_a_grid_count_shares_one_sheet_and_any_other_count_is_drawn_one_by_one(self) -> None:
        """User Given a pack of four reactions (fills a grid), five (fills none), or four animated reactions When the sticker prompts are built Then four share one sheet whose cells hold every reaction, while five, and every animated sticker, each get their own prompt."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        poses = ["flopped flat", "leaping tall", "curled tight", "tipped sideways", "puffed up"]

        sheet = engine.build_sticker_prompt_set(_sticker_goal("sticker_pack"), poses[:4], "traffic cone")
        self.assertEqual(len(sheet["prompt_sets"]), 1)
        self.assertEqual(sheet["sheet_grid"]["rows"] * sheet["sheet_grid"]["cols"], 4)
        for pose in poses[:4]:
            self.assertIn(pose, sheet["prompt_sets"][0]["prompt"])

        separate = engine.build_sticker_prompt_set(_sticker_goal("sticker_pack"), poses, "traffic cone")
        self.assertEqual(len(separate["prompt_sets"]), 5)
        for item, pose in zip(separate["prompt_sets"], poses):
            self.assertIn(pose, item["prompt"])

        animated = engine.build_sticker_prompt_set(_sticker_goal("animated_sticker"), poses[:4], "traffic cone")
        self.assertEqual(len(animated["prompt_sets"]), 4)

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

    def test_user_given_a_story_card_run_when_its_caption_is_requested_then_the_caption_writer_is_told_the_story_is_invented(self) -> None:
        """User Given a story-card run whose news only seeded an invented story When the post caption is requested Then the caption writer is told to call it a story and never a real account, while a video run is told nothing of the kind."""
        reply = '{"caption":"一則小故事","hashtags":"#story","platform_captions":{"facebook":"一則小故事"}}'

        def sent_prompt(strategy: str) -> str:
            manager = ScriptedLLMManager([reply])
            # Publishing is its own goal; only the strategy's name says which run the media came from.
            LLMPromptEngine(mode="llm", manager=manager).prepare_publish_caption(
                GoalRequest(
                    prompt="publish",
                    media_type="publish_review",
                    style="anime",
                    constraints={"source_generation_type": strategy, "news_grounding_required": True},
                ),
                prefix="", hashtags=["story"], platforms=["facebook"], media_paths=["C:\\card.png"],
            )
            return json.dumps(manager.text_model.requests[0]["messages"], ensure_ascii=False)

        self.assertIn("虛構故事", sent_prompt("story_card"))
        self.assertIn("News grounding required: False", sent_prompt("story_card"))
        self.assertNotIn("虛構故事", sent_prompt("native_h3_story"))
        self.assertIn("News grounding required: True", sent_prompt("native_h3_story"))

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

    def test_expand_goal_falls_back_when_manager_unavailable(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)
        goal = GoalRequest(prompt="kirby runs", media_type="long_video", style="anime")

        result = engine.expand_goal(goal, "anime", [])

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "manager_unavailable")
        self.assertIn("OpenRouter API key missing", result["manager_error"])
        self.assertEqual(result["llm_backend"]["mode"], "llm")

    def test_refine_prompt_falls_back_on_json_parse_failure(self) -> None:
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager(["not json"]))
        goal = GoalRequest(prompt="kirby runs", media_type="image", style="anime")

        result = engine.refine_prompt_from_review(goal, "old prompt", "need stronger action")

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "json_parse_failed")
        self.assertIn("JSONDecodeError", result["manager_error"])
        self.assertIn("old prompt", result["prompt"])

if __name__ == "__main__":
    unittest.main()
