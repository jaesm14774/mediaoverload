from __future__ import annotations

from agentic.runtime.prompt_tasks.publishing import normalize_hashtag_text

import json
import tempfile
import unittest
from pathlib import Path

from agentic.runtime.contracts import GoalRequest
from agentic.video_directing import VIDEO_MOTION_DIRECTION
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.prompt_requests import GenerationRoutingRequest, JsonChatRequest
from agentic.runtime.structured_chat import chat_json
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

    def test_route_generation_strategy_uses_llm_json_when_available(self) -> None:
        """User Given valid strategy candidates and a model-selected route When routing is normalized Then only eligible workflows and in-range counts are returned with the decision reason."""
        engine = LLMPromptEngine(
            mode="llm",
            manager=_FakeManager(
                [
                    '{"generation_type":"sticker_pack","workflow_plan":{"image_workflow_name":"image-model-a","video_workflow_name":"minimax_h3_i2va","refine_workflow_name":""},"count_plan":{"image_count":1,"video_count":1,"segment_count":1,"review_selection_limit":3,"sticker_expression_count":8,"images_per_prompt":2},"reason":"Sticker prompt with clean outline fits sticker_pack best."}',
                ]
            ),
        )

        result = engine.route_generation_strategy(GenerationRoutingRequest(
            prompt="Kirby sticker emotions: happy, angry, crying, sleepy",
            character="Kirby",
            style="LINE sticker",
            generation_type_candidates=["text2img", "sticker_pack"],
            workflow_stage_candidates={
                "text2img": {"image_workflow_name": ["image-model-b"]},
                "sticker_pack": {
                    "image_workflow_name": ["image-model-a", "image-model-b"],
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
        self.assertEqual(result["workflow_plan"]["image_workflow_name"], "image-model-a")
        self.assertEqual(result["count_plan"]["images_per_prompt"], 2)
        self.assertEqual(result["count_plan"]["review_selection_limit"], 3)
        self.assertEqual(result["prompt_mode"], "llm")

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

    def test_user_given_a_news_sticker_pack_when_the_writer_is_asked_then_every_sticker_plays_with_the_reported_thing(self) -> None:
        """User Given a sticker pack grounded on a news item about a Santa-suit photo corner, with a stage-one scene prompt full of single-picture style rules When the sticker writer is asked Then it reads the reported happening instead of those style rules, and every sticker it returns plays with the one thing the news is about."""
        manager = _FakeManager([json.dumps({
            "subject": "Santa suit",
            "reactions": [
                {"feeling": "stuck", "body": "Body wedged halfway into a Santa suit far too big, legs kicking", "eyes": "two squeezed x marks", "mark": "a puff of steam"},
                {"feeling": "proud", "body": "Body striking a pose in a Santa suit with the hat over one eye", "eyes": "two upward arcs", "mark": "a sparkle"},
            ],
        })])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(
            prompt="Draw it as a coloured-pencil sketchbook illustration with wide white margins.",
            media_type="sticker_pack",
            style="sticker",
            constraints={
                "news_context": {"title": "Fans dress up for a Christmas home game"},
                "news_source_anchors": [{
                    "source_excerpt": "put on a Santa suit and take a photo",
                    "visual_mapping": "the character wears a Santa suit and poses at the fan photo corner",
                }],
            },
        )

        result = engine.sticker_expressions(goal, goal.prompt, "Pip", 2)

        brief = json.dumps(manager.text_model.calls[0]["messages"]).casefold()
        self.assertIn("santa suit and poses at the fan photo corner", brief)
        self.assertNotIn("coloured-pencil", brief)
        self.assertEqual(result["subject"], "Santa suit")
        self.assertEqual(len(result["expressions"]), 2)
        for expression in result["expressions"]:
            self.assertIn("santa suit", expression.casefold())

    def test_user_given_a_sticker_that_leaves_the_news_thing_out_when_checked_then_the_writer_is_asked_again(self) -> None:
        """User Given the writer returns a sticker in which the character only emotes and never touches the shared subject When the reactions are checked Then they are refused, so no pack is drawn without the news in every sticker."""
        reactions = [
            {"feeling": "joy", "body": "Body hugging a giant gingerbread cookie", "eyes": "two arcs", "mark": "a heart"},
            {"feeling": "sad", "body": "Body slumped on the floor with arms limp", "eyes": "two drooping lines", "mark": "a raincloud"},
        ]
        manager = _FakeManager([json.dumps({"subject": "gingerbread cookie", "reactions": reactions})] * 12)
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="gingerbread fair", media_type="sticker_pack", style="sticker")

        with self.assertRaises(PromptGenerationError):
            engine.sticker_expressions(goal, "gingerbread fair", "Pip", 2)

    def test_user_given_a_subject_named_as_whole_words_when_checked_then_spelling_variants_pass_and_lookalike_words_do_not(self) -> None:
        """User Given the writer names the subject "the e-bike" When a reaction writes it as "e bike" Then the sticker is kept and the subject drops its article; When another names "cat" only inside "catalog" Then the pack is refused."""
        def reaction(feeling: str, body: str) -> dict[str, str]:
            return {"feeling": feeling, "body": body, "eyes": "two arcs", "mark": "a star"}

        kept = _FakeManager([json.dumps({"subject": "the e-bike", "reactions": [
            reaction("joy", "Body riding an e bike with both arms up"),
            reaction("fear", "Body clinging to the e-bike handlebar"),
        ]})])
        goal = GoalRequest(prompt="bike lane", media_type="sticker_pack", style="sticker")
        result = LLMPromptEngine(mode="llm", manager=kept).sticker_expressions(goal, "bike lane", "Pip", 2)
        self.assertEqual(result["subject"], "e-bike")

        lookalike = json.dumps({"subject": "cat", "reactions": [
            reaction("joy", "Body hugging a cat"),
            reaction("calm", "Body reading a catalog on the floor"),
        ]})
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([lookalike] * 12))
        with self.assertRaises(PromptGenerationError):
            engine.sticker_expressions(goal, "bike lane", "Pip", 2)

    def test_user_given_a_sticker_brief_when_the_writer_is_asked_then_it_never_invites_close_ups_that_fill_the_frame(self) -> None:
        """User Given a theme When the writer is briefed for sticker reactions Then the brief keeps the whole character visible and never asks for a close-up or a character filling the picture, so no sticker is cropped or overstretched."""
        manager = _FakeManager([json.dumps({"subject": "ramen bowl", "reactions": [
            {"feeling": "joy", "body": "Body bouncing on the rim of a ramen bowl with both arms up", "eyes": "two arcs", "mark": "a star"},
        ]})])
        engine = LLMPromptEngine(mode="llm", manager=manager)
        goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")

        engine.sticker_expressions(goal, "ramen shop", "Kirby", 1)

        brief = json.dumps(manager.text_model.calls[0]["messages"]).casefold()
        self.assertNotIn("close-up", brief)
        self.assertNotIn("filling most of the picture", brief)

    def test_user_given_reactions_that_repeat_a_feeling_or_use_symbols_when_checked_then_the_writer_is_asked_again(self) -> None:
        """User Given the writer repeats one feeling or draws a mark as an emoji When the reactions are checked Then they are refused, so the pack is never built from them."""
        same = {"feeling": "joy", "body": "Body bouncing in a ramen bowl with both arms up", "eyes": "two arcs", "mark": "a star"}
        emoji = {"feeling": "calm", "body": "Body sitting on a ramen bowl with arms on knees", "eyes": "two dots", "mark": "\u2728"}
        for reactions in ([same, same], [same, emoji]):
            payload = {"subject": "ramen bowl", "reactions": reactions}
            engine = LLMPromptEngine(mode="llm", manager=_FakeManager([json.dumps(payload)] * 12))
            goal = GoalRequest(prompt="ramen shop", media_type="sticker_pack", style="sticker")

            with self.assertRaises(PromptGenerationError):
                engine.sticker_expressions(goal, "ramen shop", "Kirby", 2)

    def test_user_given_a_sticker_pack_when_its_count_fits_a_grid_then_one_sheet_holds_every_reaction(self) -> None:
        """User Given a pack of four reactions with a shared news subject, for a lead with a second cast member When the sticker prompts are built Then one sheet prompt with a four-cell grid holds every reaction, the shared subject and the lead's identity, without the other cast member or the stage-one scene text."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        poses = ["flopped flat", "leaping tall", "curled tight", "tipped sideways"]

        result = engine.build_sticker_prompt_set(_sticker_goal("sticker_pack"), poses, "traffic cone")

        [sheet] = result["prompt_sets"]
        self.assertEqual(result["sheet_grid"]["rows"] * result["sheet_grid"]["cols"], len(poses))
        for text in (*poses, "hooded alien", "traffic cone"):
            self.assertIn(text, sheet["prompt"])
        self.assertNotIn("arowana", sheet["prompt"])
        self.assertNotIn("parking lot", sheet["prompt"])
        self.assertTrue(sheet["self_contained"])

    def test_user_given_a_sticker_pack_when_its_count_has_no_grid_then_each_reaction_is_drawn_on_its_own(self) -> None:
        """User Given a pack of five reactions, which fills no grid When the sticker prompts are built Then each reaction gets its own prompt with the lead's identity and nothing about sheet cells."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        poses = ["flopped flat", "leaping tall", "curled tight", "tipped sideways", "puffed up"]

        result = engine.build_sticker_prompt_set(_sticker_goal("sticker_pack"), poses, "traffic cone")

        self.assertEqual(len(result["prompt_sets"]), len(poses))
        for item, pose in zip(result["prompt_sets"], poses):
            self.assertIn(pose, item["prompt"])
            self.assertIn("hooded alien", item["prompt"])
            self.assertNotIn("cell", item["prompt"])

    def test_user_given_an_animated_sticker_when_the_prompts_are_built_then_each_picture_is_one_subject_that_can_move(self) -> None:
        """User Given an animated sticker with a drawn visual style and a grid-sized list of reactions When the sticker prompts are built Then every reaction stays its own single-subject picture, led by its pose, wearing the style's medium but none of its scenery rules."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager([]))
        poses = ["flopped flat", "leaping tall", "curled tight", "tipped sideways"]

        result = engine.build_sticker_prompt_set(_sticker_goal("animated_sticker"), poses, "traffic cone")

        self.assertEqual(len(result["prompt_sets"]), len(poses))
        for item, pose in zip(result["prompt_sets"], poses):
            prompt = item["prompt"]
            self.assertTrue(prompt.startswith(pose))
            self.assertIn("one isolated subject", prompt)
            self.assertIn("chalky matte pigment", prompt)
            self.assertNotIn("meadow", prompt)
            self.assertTrue(item["self_contained"])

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

    def test_refine_prompt_falls_back_on_json_parse_failure(self) -> None:
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager(["not json"]))
        goal = GoalRequest(prompt="kirby runs", media_type="image", style="anime")

        result = engine.refine_prompt_from_review(goal, "old prompt", "need stronger action")

        self.assertEqual(result["prompt_mode"], "template")
        self.assertEqual(result["fallback_reason"], "json_parse_failed")
        self.assertIn("JSONDecodeError", result["manager_error"])
        self.assertIn("old prompt", result["prompt"])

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

    def test_user_given_the_sticker_writer_returns_nothing_when_expressions_are_planned_then_the_run_stops(self) -> None:
        """User Given the sticker writer returns no usable expressions When a pack is planned Then the run stops instead of drawing a canned set of moods."""
        engine = LLMPromptEngine(mode="llm", manager=_FakeManager(['{"reactions": []}'] * 12))
        goal = GoalRequest(prompt="kirby reactions", media_type="sticker_pack", style="anime")

        with self.assertRaises(PromptGenerationError):
            engine.sticker_expressions(goal, "kirby reactions", "Kirby", 2)














if __name__ == "__main__":
    unittest.main()
