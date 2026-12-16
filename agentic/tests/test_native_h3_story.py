from __future__ import annotations

from agentic.runtime.prompt_tasks.native_h3 import NATIVE_H3_PEAK_RULE

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic.app.character_payload import build_goal_payload_from_character_config
from character_workflow_helpers import make_character_workflow_request
from agentic.app.main import build_runtime
from agentic.runtime.llm_engine import LLMPromptEngine
from provider_fakes import ScriptedLLMManager
from agentic.runtime.llm_client import PromptGenerationError
from agentic.runtime.contracts import RunState
from agentic.skills.agent_primitives import AgentMediaSkills
from agentic.skills.longvideo import LongVideoSkills
from agentic.storyboard import (
    format_native_h3_keyframe_prompt,
    format_native_h3_prompt,
    load_storyboard,
    merge_native_h3_storyboard,
)


def _unavailable_manager(backend):
    raise ValueError("OpenRouter API key missing; KeyError: gemini_api_token")


class NativeH3StoryPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.config_path = cls.repo_root / "configs" / "characters" / "kirby.yaml"

    def test_character_route_builds_native_h3_graph_without_power_shell_entrypoint(self) -> None:
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.config_path,
            prompt="Kirby follows a storm-lit star through the meadow",
            preferred_generation_type="native_h3_story",
            publish_after_generate=False,
        ))
        planner, _runner, _memory = build_runtime(
            self.repo_root,
            output_root=self.repo_root / ".tmp-tests" / "native-h3-plan",
            comfy_host="127.0.0.1",
            comfy_port=8188,
        )
        goal = planner.create_goal(
            prompt=payload["prompt"],
            media_type=payload["media_type"],
            duration_seconds=payload["duration_seconds"],
            style=payload["style"],
            constraints=payload["constraints"],
        )
        plan = planner.build_plan(goal)

        self.assertEqual(goal.media_type, "native_h3_story")
        self.assertGreaterEqual(goal.duration_seconds, 10)
        self.assertEqual(plan.workflow_name, "minimax_h3_i2va")
        node_ids = [node.node_id for node in plan.nodes]
        expected_node_ids = [
            "native-story-prompt",
            "native-image-asset-check",
            "native-video-asset-check",
            "native-opening-frame-prompt-variants",
            "native-opening-keyframe",
            "native-opening-review",
            "native-keyframe-source-check",
            "native-h3-render",
            "native-h3-editorial-pacing",
            "native-h3-nvidia-vfx",
            "native-h3-qa",
            "native-h3-preview",
            "native-h3-package",
        ]
        if "native-h3-canvas" in node_ids:
            expected_node_ids.insert(8, "native-h3-canvas")
        self.assertEqual(
            node_ids,
            expected_node_ids,
        )
        opening = next(node for node in plan.nodes if node.node_id == "native-opening-keyframe")
        opening_review = next(node for node in plan.nodes if node.node_id == "native-opening-review")
        keyframe_source_check = next(node for node in plan.nodes if node.node_id == "native-keyframe-source-check")
        render = next(node for node in plan.nodes if node.node_id == "native-h3-render")
        qa = next(node for node in plan.nodes if node.node_id == "native-h3-qa")
        story_prompt = next(node for node in plan.nodes if node.node_id == "native-story-prompt")
        self.assertEqual(opening.inputs["image_count"], 6)
        self.assertEqual(opening_review.inputs["review_all_candidates"], True)
        self.assertEqual(opening_review.inputs["review_scope"], "first_frame")
        self.assertEqual(opening_review.inputs["review_notes"], "stage: preview")
        self.assertEqual(opening_review.depends_on, ["native-opening-keyframe"])
        self.assertEqual(keyframe_source_check.inputs["opening_node"], "native-opening-review")
        self.assertTrue(keyframe_source_check.inputs["preserve_opening_frame"])
        self.assertFalse(keyframe_source_check.inputs["use_last_frame"])
        self.assertEqual(keyframe_source_check.depends_on, ["native-opening-review"])
        self.assertEqual(keyframe_source_check.inputs["max_regenerations"], 0)
        self.assertEqual(keyframe_source_check.skill_name, "media.image.confirm_keyframe_sources")
        self.assertEqual(keyframe_source_check.stage, "assets")
        self.assertNotIn("identity", keyframe_source_check.tags)
        self.assertIn("native-opening-review", keyframe_source_check.depends_on)
        self.assertIn("native-keyframe-source-check", render.depends_on)
        self.assertFalse(render.inputs["use_last_frame"])
        self.assertEqual(story_prompt.inputs["render_mode"], "image_to_video")
        self.assertEqual(qa.inputs["mode"], "discord_review_evidence_only")
        self.assertEqual(qa.inputs["video_node"], "native-h3-nvidia-vfx")
        self.assertNotIn("target_duration", qa.inputs)
        self.assertEqual(qa.inputs["minimum_duration"], 10.0)
        self.assertEqual(qa.inputs["expected_fps"], 48.0)
        self.assertIsNone(qa.tool_name)
        self.assertEqual(plan.metadata["native_h3"]["keyframe_candidate_count"], 6)
        self.assertFalse(plan.metadata["native_h3"]["use_last_frame"])
        self.assertIn("native_h3", plan.metadata)

    def test_user_given_a_loop_story_when_it_is_planned_then_one_approved_frame_opens_and_closes_an_eight_second_clip(self) -> None:
        """User Given a character whose only enabled strategy is the loop story, When the plan is built, Then one reviewed keyframe is both the first and last frame of an eight second FL2VA clip and no second ending frame is made."""
        import random

        import yaml

        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        config["generation"]["generation_type_weights"] = {"native_h3_loop_story": 1}
        config["generation"]["subject_mode"] = "single"
        config["character"] = {"name": "Kirby"}
        tmp_dir = self.repo_root / ".tmp-tests" / "native-h3-loop-plan"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        config_path = tmp_dir / "character.yaml"
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

        payload = build_goal_payload_from_character_config(
            make_character_workflow_request(
                self.repo_root,
                config_path,
                prompt="Kirby chases a runaway rolling berry",
                rng=random.Random(5),
                publish_after_generate=False,
            )
        )
        planner, _runner, _memory = build_runtime(
            self.repo_root,
            output_root=tmp_dir / "runtime",
            comfy_host="127.0.0.1",
            comfy_port=8188,
        )
        goal = planner.create_goal(
            prompt=payload["prompt"],
            media_type=payload["media_type"],
            duration_seconds=payload["duration_seconds"],
            style=payload["style"],
            constraints=payload["constraints"],
        )
        plan = planner.build_plan(goal)
        nodes = {node.node_id: node for node in plan.nodes}

        self.assertEqual(payload["source_generation_type"], "native_h3_loop_story")
        self.assertEqual(goal.duration_seconds, 8)
        self.assertEqual(plan.workflow_name, "minimax_h3_fl2va")
        self.assertNotIn("native-ending-keyframe", nodes)
        self.assertNotIn("native-ending-review", nodes)
        self.assertNotIn("native-refine-asset-check", nodes)
        source_check = nodes["native-keyframe-source-check"]
        self.assertEqual(source_check.inputs["opening_node"], source_check.inputs["ending_node"])
        self.assertTrue(source_check.inputs["use_last_frame"])
        render = nodes["native-h3-render"]
        self.assertEqual(render.inputs["h3_mode"], "fl2va")
        self.assertTrue(render.inputs["use_last_frame"])
        self.assertGreaterEqual(render.inputs["length"], 8 * 24)
        self.assertLess(render.inputs["length"], 10 * 24)
        self.assertEqual(nodes["native-h3-qa"].inputs["minimum_duration"], 8.0)
        self.assertEqual(nodes["native-story-prompt"].inputs["render_mode"], "image_to_video")

    def test_user_given_a_news_article_and_the_loop_story_when_the_goal_is_built_then_the_article_is_inspiration_not_a_fidelity_requirement(self) -> None:
        """User Given a news article pinned to a run whose only strategy is the loop story, When the goal is built, Then the article travels with the goal as creative inspiration and the run is not marked as requiring news grounding."""
        import random

        import yaml

        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        config["generation"]["generation_type_weights"] = {"native_h3_loop_story": 1}
        config["generation"]["subject_mode"] = "single"
        config["character"] = {"name": "Kirby"}
        tmp_dir = self.repo_root / ".tmp-tests" / "native-h3-loop-scheduled"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        config_path = tmp_dir / "character.yaml"
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        article = {
            "title": "Harbor lighthouse reopens after a long repair",
            "keyword": "lighthouse",
            "content": "The lamp turns again and boats line up to watch.",
        }

        payload = build_goal_payload_from_character_config(
            make_character_workflow_request(
                self.repo_root,
                config_path,
                prompt="",
                rng=random.Random(5),
                publish_after_generate=False,
                news_driven=True,
                news_context=article,
            )
        )

        self.assertEqual(payload["source_generation_type"], "native_h3_loop_story")
        self.assertEqual(payload["constraints"]["news_context"]["title"], article["title"])
        self.assertFalse(payload["constraints"].get("news_driven"))
        self.assertFalse(payload["constraints"].get("news_grounding_required"))

    def test_user_given_an_approved_loop_keyframe_when_h3_renders_then_the_same_image_is_the_first_and_last_frame(self) -> None:
        """User Given one approved loop keyframe, When H3 renders the ten second clip, Then the video model receives that one image as both first and last frame in FL2VA mode."""
        calls: list[dict[str, object]] = []

        class FakeTools:
            def call(self, tool_name: str, payload: dict[str, object]) -> dict[str, object]:
                calls.append(payload)
                return {"saved_files": ["video.mp4"]}

        context = SimpleNamespace(
            plan=SimpleNamespace(
                goal=SimpleNamespace(
                    prompt="Kirby chases a runaway rolling berry",
                    media_type="native_h3_loop_story",
                    duration_seconds=10,
                    style="hand-drawn paper storybook animation",
                    constraints={"character": "Kirby"},
                )
            ),
            node=SimpleNamespace(
                inputs={
                    "workflow_name": "minimax_h3_fl2va",
                    "use_last_frame": True,
                    "h3_mode": "fl2va",
                    "length": 243,
                    "width": 512,
                    "height": 640,
                }
            ),
            state=RunState(
                goal={},
                metadata={},
                node_outputs={
                    "native-story-prompt": {
                        "prompt": "Kirby reaches for a berry, it rolls away, and he tumbles back to where he began."
                    },
                    "native-keyframe-source-check": {
                        "first_frame_path": "approved.png",
                        "last_frame_path": "approved.png",
                    },
                },
            ),
        )

        result = LongVideoSkills(
            FakeTools(), self.repo_root / ".tmp-tests" / "loop-h3-render"
        ).render_native_h3(context)

        self.assertEqual(result.status, "success")
        self.assertEqual(calls[0]["h3_mode"], "fl2va")
        self.assertEqual(calls[0]["image_path"], calls[0]["last_image_path"])
        self.assertGreaterEqual(calls[0]["length"], 10 * 24)

    def test_no_review_native_h3_uses_one_opening_candidate_and_skips_review_node(self) -> None:
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.config_path,
            prompt="Kirby protects one glowing seed as a sudden storm reshapes the meadow",
            preferred_generation_type="native_h3_story",
            publish_after_generate=False,
            no_review=True,
        ))
        planner, _runner, _memory = build_runtime(
            self.repo_root,
            output_root=self.repo_root / ".tmp-tests" / "native-h3-no-review-plan",
            comfy_host="127.0.0.1",
            comfy_port=8188,
        )
        goal = planner.create_goal(
            prompt=payload["prompt"],
            media_type=payload["media_type"],
            duration_seconds=payload["duration_seconds"],
            style=payload["style"],
            constraints=payload["constraints"],
        )
        plan = planner.build_plan(goal)
        opening = next(node for node in plan.nodes if node.node_id == "native-opening-keyframe")

        self.assertEqual(opening.inputs["image_count"], 1)
        self.assertNotIn("native-opening-review", [node.node_id for node in plan.nodes])
        self.assertFalse(plan.metadata["native_h3"]["require_human_review"])

    def test_human_selected_opening_frame_is_immutable(self) -> None:
        class FakeTools:
            def call(self, tool_name: str, payload: dict[str, object]) -> dict[str, object]:
                raise AssertionError(f"unexpected automatic regeneration: {tool_name}")

        temp_root = self.repo_root / ".tmp-tests" / "immutable-opening"
        temp_root.mkdir(parents=True, exist_ok=True)
        opening_path = temp_root / "selected-asset-2.png"
        ending_path = temp_root / "ending.png"
        opening_path.write_bytes(b"human-selected-opening")
        ending_path.write_bytes(b"generated-ending")
        context = SimpleNamespace(
            state=SimpleNamespace(
                node_outputs={
                    "native-opening-review": {"selected_assets": [str(opening_path)]},
                    "native-ending-keyframe": {"saved_files": [str(ending_path)]},
                    "native-story-prompt": {},
                }
            ),
            node=SimpleNamespace(
                inputs={
                    "opening_node": "native-opening-review",
                    "ending_node": "native-ending-keyframe",
                    "character": "",
                    "preserve_opening_frame": True,
                    "use_last_frame": True,
                    "preserve_ending_frame": True,
                    "max_regenerations": 0,
                },
                depends_on=["native-opening-review", "native-ending-keyframe"],
            ),
            plan=SimpleNamespace(goal=SimpleNamespace(prompt="immutable opening", constraints={})),
        )

        result = AgentMediaSkills(FakeTools(), temp_root).confirm_keyframe_source_files(context)

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["first_frame_path"], str(opening_path))
        self.assertEqual(result.outputs["regenerated_count"], 0)
        self.assertEqual(result.outputs["source_checks"][0]["check"], "file_exists")
        self.assertEqual(result.outputs["identity_check"], "not_applied")

    def test_native_h3_story_is_generated_from_news_and_replaces_fixed_plot(self) -> None:
        base_storyboard = load_storyboard(self.repo_root / 'configs/storyboards/native_h3_15s.yaml')
        generated_story = {'name': 'Kirby and the Lantern Current', 'base_prompt': 'Kirby is the only protagonist in a moonlit canal city where floating lanterns drift against the tide.', 'opening_keyframe_prompt': 'Opening frame: Kirby stands on a canal bridge as one runaway lantern pulls a ribbon of light into a whirlpool below.', 'ending_keyframe_prompt': 'Ending frame: Kirby rests beside the calm canal while the rescued lanterns form a warm constellation above the water.', 'negative_prompt': 'humans, extra characters, duplicate Kirby, text, watermark, hard cut, identity drift', 'news_trace': {'contract_version': 2, 'source_title': 'city lantern outage paraphrased by provider', 'source_concepts': ['lantern'], 'visual_translation': 'The outage becomes a runaway city lantern pulled toward a canal whirlpool.', 'news_mechanism': 'the runaway lantern is pulled toward the canal whirlpool', 'news_consequence': 'the lantern rises above the canals after the current reverses', 'visual_anchors': ['lantern', 'whirlpool', 'canals'], 'anchor_roles': ['context', 'mechanism', 'consequence'], 'integration': 'Kirby protects the lantern while the outage makes the lantern the urgent mission.'}, 'story_spine': {'premise': "A sudden current is dragging the city's guiding lanterns into a dark canal whirlpool.", 'objective': 'Kirby must redirect the runaway lantern before the city loses its safe path home.', 'obstacle': 'The current is accelerating and the lantern cable is about to snap.', 'stakes': 'Without the lantern, the canal city will be swallowed by darkness.', 'emotional_arc': 'curiosity becomes urgency, courage, and relief', 'climax': 'Kirby anchors the lantern against the current and sends its light back across the canals.', 'resolution': 'The lanterns settle into a warm constellation and the canal becomes safe again.'}, 'world': {'setting': 'a moonlit canal city with narrow bridges and reflective water', 'visual_language': 'indigo night, amber lantern light, soft watercolor anime edges', 'continuity_rules': ['The same canal bridge and lantern cable remain visible across the story.', 'The current always pulls from screen left toward the whirlpool on screen right.']}, 'native_audio': 'water rush, cable tension, quick footsteps, one bright lantern chime, then calm night ambience', 'native_shots': [{'time': '0-4s', 'title': 'Hook - the lantern is pulled away', 'action': 'A lantern tears loose and drags light toward the whirlpool while Kirby reaches for its cable.', 'camera': 'Wide bridge reveal pushing into Kirby and the moving lantern.', 'state_change': "Kirby understands the lantern is the city's only safe guide and commits to stopping it."}, {'time': '4-10s', 'title': 'Escalation - anchor the current', 'action': 'Kirby slides along the wet bridge and wraps the cable around a post as the current pulls harder.', 'camera': 'Smooth side track with the cable and whirlpool kept in the same geography.', 'state_change': 'The cable holds for a moment, but the bridge begins to crack under the force.'}, {'time': '10-15s', 'title': 'Payoff - light returns', 'action': 'Kirby releases a burst of warm light through the cable, the current reverses, and the lantern rises above the canals.', 'camera': 'Follow the light upward, then settle into a calm wide ending frame.', 'state_change': 'The lanterns form a safe constellation and the original danger is visibly resolved.'}]}
        engine = LLMPromptEngine(mode='llm', manager=ScriptedLLMManager([{'story': generated_story, 'creative_seed': 'lantern-current', 'source': 'native_h3_llm'}], repeat_last=True))
        result = engine.generate_native_h3_storyboard(character='Kirby', style='polished 2D anime', duration_seconds=15, base_storyboard=base_storyboard, news_context={'title': 'city lantern outage', 'keyword': 'canal safety'})
        merged = merge_native_h3_storyboard(base_storyboard, result['story'])
        prompt = format_native_h3_prompt(merged, style='polished 2D anime', duration_seconds=15)
        self.assertEqual(result['prompt_mode'], 'llm')
        self.assertEqual(result['story']['news_trace']['source_title'], 'city lantern outage')
        self.assertEqual(merged['name'], 'Kirby and the Lantern Current')
        self.assertEqual(len(merged['native_shots']), 3)
        self.assertNotIn('segments', merged)
        self.assertIn('lantern', prompt.lower())
        self.assertNotIn('golden star seed', prompt.lower())
        self.assertNotIn('dark sky rift', prompt.lower())

    def test_user_given_readable_text_visual_when_native_h3_story_is_generated_then_story_is_not_rejected(self) -> None:
        """User: Given a story mentions a readable document, When Native H3 prepares its render data, Then that creative detail does not block generation."""
        storyboard = load_storyboard(self.repo_root / 'configs/storyboards/native_h3_15s.yaml')
        invalid_story = {'base_prompt': 'Kirby reaches for a glowing document covered in financial symbols.', 'native_shots': [{'time': '0-4s', 'action': 'Kirby runs toward the loose lantern.'}, {'time': '4-10s', 'action': 'Kirby catches the lantern cable.'}, {'time': '10-15s', 'action': 'Kirby anchors the lantern safely.'}]}
        engine = LLMPromptEngine(mode='llm', manager=ScriptedLLMManager([{'story': invalid_story, 'creative_seed': 'lantern-current', 'source': 'native_h3_llm'}], repeat_last=True))
        result = engine.generate_native_h3_storyboard(character='Kirby', style='polished 2D anime', duration_seconds=15, base_storyboard=storyboard, news_context={'title': 'city lantern outage', 'keyword': 'canal safety'})
        self.assertIn('document', result['story']['base_prompt'])

    LOOP_ARTICLE = {
        "title": "Harbor lighthouse reopens after a long repair",
        "keyword": "lighthouse",
        "content": "The lamp turns again and boats line up to watch.",
    }
    GOOD_LOOP = {
        "story": {
            "title": "The Turning Lamp",
            "native_shots": [
                {
                    "action": "Kirby squeezes through the lighthouse lamp shutter to the bright side, and the shutter swings shut behind it.",
                    "motive": "Kirby wants to stand in the light.",
                },
                {
                    "action": "The lamp turns its beam to the other side, so Kirby squeezes back through the lighthouse lamp shutter after it.",
                    "motive": "The light moved, so Kirby follows it.",
                },
                {
                    "action": "The beam swings round again and Kirby squeezes through once more, back in the opening pose.",
                    "motive": "Kirby still wants the light.",
                },
            ],
            "loop_reason": "The lamp keeps turning, so the light is always on the other side of the shutter.",
        },
        "source_anchors": [
            {"source_excerpt": "The lamp turns again", "visual_mapping": "lighthouse lamp shutter"}
        ],
        "inspiration": "The turning lamp became a shutter that swings Kirby back and forth.",
    }

    def _prepare_loop(self, answers: list[dict], *, character: str = "Kirby", role: str = "") -> tuple[object, list[str]]:
        """Prepare a loop story whose writer answers in turn; returns the result and the prompts it was given."""
        article = self.LOOP_ARTICLE
        prompts: list[str] = []
        queue = list(answers)

        class OneArticle:
            def select_news(self) -> SimpleNamespace:
                return SimpleNamespace(to_dict=lambda: dict(article))

        class ScriptedChatModel:
            """Like the real provider: an answer its validator rejects is answered again, up to three times."""

            last_success_model = "local-contract-model"

            def chat_completion(self, *, messages: list[dict[str, object]], **options: object) -> str:
                prompts.append(str(messages[-1]["content"]))
                validate = options.get("_response_validator")
                for _attempt in range(3):
                    text = json.dumps(queue.pop(0) if len(queue) > 1 else queue[0])
                    try:
                        if callable(validate):
                            validate(text)
                        return text
                    except ValueError as error:
                        last_error = error
                raise last_error

        model = ScriptedChatModel()
        engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=model, vision_model=model))
        from agentic.runtime.story_service import NativeH3StoryService

        skills = LongVideoSkills(
            SimpleNamespace(),
            self.repo_root / ".tmp-tests" / "loop-story-prepare",
            story_service=NativeH3StoryService(llm_engine=engine, news_service=OneArticle()),
        )
        constraints: dict = {"character": character, "news_context": {}}
        if role:
            constraints["subject_context"] = {
                "mode": "single",
                "subjects": [{"role": "primary", "name": character, "profile": {"role_description": role}}],
            }
        context = SimpleNamespace(
            plan=SimpleNamespace(
                goal=SimpleNamespace(
                    prompt="",
                    media_type="native_h3_loop_story",
                    duration_seconds=8,
                    style="hand-drawn paper storybook animation",
                    constraints=constraints,
                )
            ),
            node=SimpleNamespace(
                inputs={
                    "storyboard_path": str(self.repo_root / "configs/storyboards/native_h3_15s.yaml"),
                    "duration_seconds": 8,
                    "style": "hand-drawn paper storybook animation",
                    "render_mode": "image_to_video",
                }
            ),
            state=RunState(goal={}, metadata={}, node_outputs={}),
        )
        return skills.prepare_native_h3_story(context), prompts

    def test_user_given_a_loop_story_when_it_is_prepared_then_a_thing_from_the_article_drives_an_eight_second_loop(self) -> None:
        """User Given a loop story run and a news service with one article, When the story is prepared, Then the article is selected, the loop is eight seconds with three beats, and its prop is quoted from the article."""
        import re

        result, _prompts = self._prepare_loop([self.GOOD_LOOP])

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["duration_seconds"], 8)
        self.assertEqual(result.outputs["news_context"]["title"], self.LOOP_ARTICLE["title"])
        story = result.outputs["generated_storyboard"]
        self.assertEqual(story["source_anchors"][0]["source_excerpt"], "The lamp turns again")
        windows = [tuple(float(v) for v in re.findall(r"[\d.]+", shot["time"])) for shot in story["native_shots"]]
        self.assertEqual(len(windows), 3)
        self.assertLessEqual(windows[-1][0], 8.0 - 1.0)
        self.assertEqual(windows[-1][1], 8.0)

    def test_user_given_a_loop_when_the_prop_carries_the_character_back_then_that_story_is_rewritten(self) -> None:
        """User Given a loop story run, When the writer first lets the prop carry the character back with no reason of its own, Then that answer is refused and the story used has the character walk back for a reason."""
        bad = json.loads(json.dumps(self.GOOD_LOOP))
        bad["story"]["native_shots"][1]["action"] = "The lighthouse lamp shutter swings and carries Kirby back to the start."

        result, prompts = self._prepare_loop([bad, self.GOOD_LOOP])

        self.assertEqual(result.status, "success")
        story = result.outputs["generated_storyboard"]
        actions = " ".join(shot["action"] for shot in story["native_shots"])
        self.assertNotIn("carries Kirby back", actions)
        self.assertTrue(story["loop_reason"])
        self.assertIn("does its own moving", prompts[-1])

    def test_user_given_a_mouthless_character_when_the_loop_writer_gives_it_a_delighted_face_then_that_story_is_rewritten(self) -> None:
        """User Given a character whose profile says it has no mouth, When the loop writer first answers with a delighted, smiling face, Then that answer is refused and the clean retry is the story used, so no facial change reaches the video."""
        bad = json.loads(json.dumps(self.GOOD_LOOP))
        bad["story"]["native_shots"][1]["action"] = (
            "The lighthouse lamp shutter swings back; Waddle Dee's eyes widen and it smiles, delighted."
        )
        good = json.loads(json.dumps(self.GOOD_LOOP).replace("Kirby", "Waddle Dee"))

        result, prompts = self._prepare_loop(
            [bad, good],
            character="Waddle Dee",
            role="Waddle Dee is an orange creature with tall dark oval eyes, no mouth, and orange-yellow feet.",
        )

        self.assertEqual(result.status, "success")
        actions = " ".join(shot["action"] for shot in result.outputs["generated_storyboard"]["native_shots"])
        self.assertNotRegex(actions.casefold(), r"smil|delight|widen|mouth")
        self.assertIn("no mouth", prompts[0])

    def test_user_given_a_loop_story_when_its_prop_is_not_taken_from_the_article_then_the_run_stops(self) -> None:
        """User Given a loop writer that keeps inventing a generic prop with no quote from the article, When the story is prepared, Then the run stops before any keyframe instead of rendering a loop the news played no part in."""
        no_anchor = json.loads(json.dumps(self.GOOD_LOOP))
        no_anchor["source_anchors"] = [
            {"source_excerpt": "A bouncy spring platform", "visual_mapping": "lighthouse lamp shutter"}
        ]

        with self.assertRaisesRegex(ValueError, "must quote the supplied article"):
            self._prepare_loop([no_anchor])

    def test_user_given_news_when_editorial_rewrite_fails_then_renderable_draft_is_preserved(self) -> None:
        """User Given source planning and a draft missing drawable world details When the optional editorial rewrite fails Then the draft keeps its source, setting, and selected style for the keyframe."""
        draft_story = {
            "story": {
                "title": "Kirby's Reusable Star",
                "native_shots": [
                    {"time": "0-4s", "action": "Kirby cups one reusable star."},
                    {"time": "4-10s", "action": "The star helps Kirby twice and passes its effect to a second star."},
                    {"time": "10-15s", "action": "Kirby blinks at the two stars and gives a delighted little bounce."},
                ],
                "gag_card": {
                    "expectation": "The stars solve a tiny task.",
                    "physical_escalation": "The star is used twice.",
                    "surprising_harmless_reversal": "The stars line up neatly.",
                    "held_expressive_reaction": "Kirby smiles.",
                },
            }
        }

        class RewriteUnavailableModel:
            last_success_model = "local-contract-model"

            def __init__(self) -> None:
                self.responses = [
                    json.dumps({
                        "news_trace": {"source_fact": "Existing Gems remain usable until the automatic conversion date; Skills provide similar reusable task instructions."},
                        "recommended_scene": {
                            "payoff_kind": "curiosity",
                            "character_desire": "Kirby wants to keep one tiny task handy.",
                            "source_prop": "one reusable star",
                            "prop_rule": "The same star repeats one helpful action.",
                            "hook": "Kirby finds one star.",
                            "escalation": "Kirby calls it again.",
                            "payoff": "The star remains ready for another use.",
                            "emotional_shift": "curiosity becomes calm delight",
                            "held_reaction": "Kirby smiles with relief.",
                            "emotion": "curiosity",
                            "why_this_fits": "The article describes reusable instructions.",
                        },
                    }),
                    json.dumps(draft_story),
                ]

            def chat_completion(self, *, messages: list[dict[str, object]], **_options: object) -> str:
                if self.responses:
                    return self.responses.pop(0)
                raise RuntimeError("revision provider unavailable")

        model = RewriteUnavailableModel()
        engine = LLMPromptEngine(
            mode="llm",
            manager=SimpleNamespace(text_model=model, vision_model=model),
        )
        result = engine.generate_native_h3_storyboard(
            character="Kirby",
            subject_context={"character_profile": {"role_description": "A round pink hero who inhales and copies abilities."}},
            style="warm storybook",
            duration_seconds=15,
            base_storyboard=load_storyboard(self.repo_root / "configs/storyboards/native_h3_15s.yaml"),
            news_context={"title": "Existing Gems convert into Skills", "keyword": "reusable instructions"},
        )

        self.assertEqual(result["news_story_revision"], "draft_preserved")
        self.assertEqual(
            result["story"]["native_shots"][-1]["action"],
            draft_story["story"]["native_shots"][-1]["action"],
        )
        self.assertTrue(result["story"]["world"]["setting"].strip())
        self.assertTrue(result["story"]["world"]["visual_language"].strip())
        self.assertNotIn("pedestal", result["story"]["world"]["setting"].casefold())
        ending_prompt = format_native_h3_keyframe_prompt(result["story"], style="warm storybook", frame="ending")
        self.assertIn(f"Setting: {result['story']['world']['setting']}", ending_prompt)
        self.assertIn("Visual style: warm storybook", ending_prompt)
        self.assertNotIn("gag_card", result["story"])

    def test_user_given_resolved_kirby_role_when_news_story_is_generated_then_final_video_prompt_keeps_identity_and_profile(self) -> None:
        """User Given Kirby's resolved subject profile and selected news When its story is generated Then the final render prompt names Kirby and preserves his visual and role reference."""

        class RoleContractModel:
            last_success_model = "local-contract-model"

            def chat_completion(self, *, messages: list[dict[str, object]], **_options: object) -> str:
                return json.dumps(
                    {
                        "story": {
                            "title": "Kirby and the Saved Instructions",
                            "story_spine": {
                                "premise": "Kirby wants to keep one familiar task ready.",
                                "stakes": "Kirby wants his saved ability to remain useful.",
                                "resolution": "The same blank instruction card represents the saved instructions carried into the Skills format.",
                            },
                            "news_trace": {
                                "source_fact": "Existing saved Gemini instructions automatically convert to Skills, which offer similar reusable task instructions.",
                                "news_mechanism": "Saved custom instructions migrate into a similar reusable format.",
                                "news_consequence": "A user's saved instructions move into Skills, which provide similar reusable task instructions.",
                                "visual_translation": "One plain blank instruction card remains the same object during automatic migration.",
                                "visual_anchors": ["plain blank instruction card representing saved instructions"],
                            },
                            "native_shots": [
                                {
                                    "time": "0-15s",
                                    "action": "The saved instructions migrate automatically while the same plain blank card stays in place; Kirby watches with wide curious eyes.",
                                    "physical_cause": "Google changes the saved instructions automatically; neither character triggers the migration.",
                                    "state_change": "Kirby smiles with curious relief beside the same blank instruction card, now representing the migrated instructions.",
                                }
                            ],
                        }
                    }
                )

        role = "a round pink hero with blue oval eyes and red feet"
        model = RoleContractModel()
        engine = LLMPromptEngine(
            mode="llm",
            manager=SimpleNamespace(text_model=model, vision_model=model),
        )
        story = engine.generate_native_h3_storyboard(
            character="Kirby",
            subject_context={"character_profile": {"role_description": role}},
            style="soft hand-drawn animation",
            duration_seconds=15,
            base_storyboard=load_storyboard(self.repo_root / "configs/storyboards/native_h3_15s.yaml"),
            news_context={"title": "Google Gems migrate to Skills", "content": "Saved instructions stay usable after migration."},
        )["story"]

        render_prompt = format_native_h3_prompt(story, style="soft hand-drawn animation", duration_seconds=15)

        self.assertEqual(story["character"], "Kirby")
        self.assertIn("Character reference: Kirby", render_prompt)
        self.assertIn(role, render_prompt)

    def test_user_given_model_visible_action_fields_when_story_is_merged_then_actions_and_effects_reach_render_prompt(self) -> None:
        """User Given the story model returns visible-action field names When its shots are merged Then the same actions and effects remain available to the render prompt."""
        base_storyboard = load_storyboard(self.repo_root / "configs/storyboards/native_h3_15s.yaml")
        visible_action = "The saved Gemini instructions migrate automatically while the same plain blank instruction card remains on the desk; Kirby watches with wide curious eyes."
        visible_effect = "Kirby smiles with relieved surprise beside the unchanged instruction card, now representing migrated instructions."
        generated_story = {
            "story_spine": {
                "premise": "Saved Gemini instructions migrate automatically while the same blank instruction card remains.",
                "character_scale_stakes": "Kirby wonders how the saved instruction can be reused.",
                "visible_resolution": "Kirby reacts with relieved surprise when the same saved instructions appear in the Skills format.",
            },
            "news_trace": {
                "source_fact": "Existing saved Gemini instructions move into Skills automatically; Skills offer similar reusable task instructions.",
                "source_consequence": "Users can keep calling the converted task instructions.",
                "visual_translation": "The same plain blank instruction card represents saved instructions before and after migration.",
                "visual_anchors": ["plain blank instruction card representing saved instructions"],
                "anchor_roles": {
                    "context": "the existing saved instructions",
                    "mechanism": "the same instruction card remains as the instructions migrate",
                    "consequence": "a user can invoke and reuse a saved instruction",
                },
            },
            "native_shots": [
                {
                    "time": "0-15s",
                    "title": "The instructions migrate, the card stays",
                    "visible_action": visible_action,
                    "physical_cause": "The scheduled system migration updates the instructions without being triggered by Kirby.",
                    "visible_effect_or_state_change": visible_effect,
                    "camera_direction": "Hold a medium-wide view of the desk and Kirby's reaction.",
                }
            ]
        }

        merged = merge_native_h3_storyboard(base_storyboard, generated_story)

        self.assertEqual(merged["native_shots"][0]["action"], visible_action)
        self.assertEqual(merged["native_shots"][0]["state_change"], visible_effect)
        self.assertEqual(
            merged["native_shots"][0]["camera"],
            "Hold a medium-wide view of the desk and Kirby's reaction.",
        )
        self.assertEqual(
            merged["native_shots"][0]["physical_cause"],
            "The scheduled system migration updates the instructions without being triggered by Kirby.",
        )
        self.assertEqual(
            merged["news_trace"]["news_consequence"],
            "Users can keep calling the converted task instructions.",
        )
        self.assertEqual(
            merged["story_spine"]["resolution"],
            "Kirby reacts with relieved surprise when the same saved instructions appear in the Skills format.",
        )
        render_prompt = format_native_h3_prompt(merged, duration_seconds=15)
        self.assertIn(merged["native_shots"][0]["action"], render_prompt)
        self.assertNotIn("\nNews grounding context:", render_prompt)
        self.assertNotIn("\nAdditional source context:", render_prompt)
        self.assertIn("Because The scheduled system migration updates the instructions without being triggered by Kirby", render_prompt)

    def test_native_h3_story_does_not_fallback_when_llm_is_unavailable(self) -> None:
        """User Given an unavailable LLM provider When generating content Then its declared failure policy and diagnostic are preserved."""
        engine = LLMPromptEngine(mode="llm", manager_factory=_unavailable_manager)
        storyboard = load_storyboard(self.repo_root / "configs/storyboards/native_h3_15s.yaml")
        with self.assertRaises(PromptGenerationError):
            engine.generate_native_h3_storyboard(
                character="Kirby",
                style="polished 2D anime",
                duration_seconds=15,
                base_storyboard=storyboard,
                news_context={"title": "test", "keyword": "test"},
            )

    def test_native_h3_inspection_is_non_blocking_for_discord_review(self) -> None:
        class FakeTools:
            def call(self, tool_name: str, payload: dict[str, object]) -> dict[str, object]:
                self.tool_name = tool_name
                self.payload = payload
                return {
                    "passed": True,
                    "video_path": str(payload["video_path"]),
                    "file_exists": True,
                    "probe": {
                        "duration": 15.0,
                        "has_video": True,
                        "width": 608,
                        "height": 352,
                        "video_codec": "h264",
                    },
                    "checks": {"file_exists": True, "has_video": True, "dimensions": True, "duration": True},
                    "duration": 15.0,
                    "target_duration": 15.0,
                    "errors": [],
                    "warnings": [],
                    "contact_sheet_path": "",
                }

        state = RunState(
            goal={},
            metadata={},
            node_outputs={
                "native-h3-render": {"saved_files": [str(self.repo_root / ".tmp-tests" / "clip.mp4")], "run_dir": "run"},
            },
        )
        context = SimpleNamespace(
            state=state,
            node=SimpleNamespace(inputs={"target_duration": 15, "duration_tolerance": 0.5}),
            plan=SimpleNamespace(goal=SimpleNamespace(prompt="Kirby story", duration_seconds=15)),
        )

        fake_video = self.repo_root / ".tmp-tests" / "clip.mp4"
        fake_video.parent.mkdir(parents=True, exist_ok=True)
        fake_video.write_bytes(b"test")
        self.addCleanup(lambda: fake_video.unlink(missing_ok=True))
        result = LongVideoSkills(FakeTools(), self.repo_root / ".tmp-tests" / "native-h3-qa").qa_native_h3(context)

        self.assertEqual(result.status, "success")
        self.assertTrue(result.outputs["passed"])
        self.assertNotIn("story_quality", result.outputs)
        self.assertFalse(result.outputs["technical_qa"]["automatic_gate_applied"])
        self.assertTrue(result.outputs["technical_qa"]["checks"]["duration"])


class NativeH3KeyframePromptTests(unittest.TestCase):
    def test_user_given_news_story_with_multiple_beats_when_opening_keyframe_is_formatted_then_only_the_first_visual_moment_is_shown(self) -> None:
        """User Given a news story with several shots and two named Kirby characters When its opening keyframe prompt is formatted Then it shows one source-grounded first moment, not a montage of later beats."""
        storyboard = {
            "character": "Kirby, Bandana Waddle Dee",
            "subject_context": {
                "subjects": [
                    {
                        "name": "Kirby",
                        "role": "primary",
                        "profile": {
                            "role_description": "curious pink hero who can inhale and copy abilities",
                            "keywords": "round pink body, blue oval eyes, red feet",
                        },
                    },
                    {
                        "name": "Bandana Waddle Dee",
                        "role": "secondary",
                        "profile": {
                            "role_description": "loyal friend, eager to help",
                            "keywords": "small orange body, blue bandana",
                        },
                    },
                ]
            },
            "world": {
                "setting": "a warm, softly lit star meadow",
                "visual_language": "tactile storybook watercolor with expressive faces",
            },
            "news_trace": {
                "source_category": "product_or_service",
                "source_title": "Google automatically migrates Gems to Skills",
                "source_fact": "Existing saved Gemini instructions automatically become Skills on November 17; Skills offer similar reusable task instructions.",
                "news_mechanism": "Automatic migration of saved instructions into a similar reusable format.",
                "visual_translation": "One plain instruction card remains the same object as its saved instructions migrate.",
                "visual_anchors": ["one plain blank instruction card representing saved Gemini instructions"],
                "source_limit": "The instruction card is a fictional analogy, not a reported physical object.",
            },
            "native_shots": [
                {
                    "time": "0-5s",
                    "action": "Kirby holds one plain blank instruction card at waist height while Bandana Waddle Dee leans toward it with curious eyes.",
                    "physical_cause": "The characters inspect the same saved-instruction card.",
                    "state_change": "Both characters notice the same plain card between them, below their faces.",
                    "camera": "A medium two-shot at their eye level.",
                },
                {
                    "time": "5-10s",
                    "action": "The saved instructions migrate automatically while the blank card stays the same shape.",
                    "physical_cause": "The software migration changes the saved instructions' name, not their continued function.",
                    "state_change": "The same card remains between Kirby and Bandana Waddle Dee after the migration.",
                },
                {
                    "time": "10-15s",
                    "action": "Kirby and Bandana Waddle Dee exchange a curious look beside the same card.",
                    "physical_cause": "They notice that the saved instructions remain available after the change.",
                    "state_change": "Both characters keep their faces visible as they examine the unchanged card.",
                },
            ],
        }

        prompt = format_native_h3_keyframe_prompt(storyboard, style="soft storybook watercolor", frame="opening")

        self.assertIn("Kirby", prompt)
        self.assertIn("Bandana Waddle Dee", prompt)
        self.assertIn("Kirby holds one plain blank instruction card at waist height", prompt)
        self.assertLess(prompt.index("Visual identity"), prompt.index("Main action"))
        self.assertIn("round pink body, blue oval eyes, red feet", prompt)
        self.assertNotIn("can inhale and copy abilities", prompt)
        self.assertIn("one still", prompt.lower())
        self.assertIn("main action", prompt.lower())
        self.assertIn("plain blank instruction card", prompt.lower())
        self.assertNotIn("gemstone", prompt.lower())
        self.assertNotIn("target surface", prompt.lower())
        self.assertNotIn("appliance or container", prompt.lower())
        self.assertIn("Keep characters recognizable", prompt)
        self.assertIn("no promotional packaging", prompt.lower())
        self.assertNotIn("no product display", prompt.lower())
        self.assertNotIn("synchronized loop", prompt)
        self.assertIn("one scene", prompt.lower())

    def test_user_given_ending_beat_with_before_and_after_when_single_frame_is_formatted_then_only_the_held_pose_is_sent(self) -> None:
        """User Given an ending beat whose state change describes earlier and later emotions When its keyframe is formatted Then the prompt contains only the held visual pose."""
        storyboard = {
            "character": "Kirby, Bandana Waddle Dee",
            "native_shots": [
                {
                    "action": "Kirby sits up with wide, delighted eyes as Bandana Waddle Dee leans down to help.",
                    "state_change": "Kirby and Bandana Waddle Dee hold a close, relieved embrace; Kirby sits up with wide eyes while Waddle Dee wraps both arms around him.",
                }
            ],
        }

        prompt = format_native_h3_keyframe_prompt(storyboard, frame="ending")

        self.assertIn("Held final pose: Kirby and Bandana Waddle Dee hold a close, relieved embrace", prompt)
        self.assertIn("Kirby sits up with wide eyes", prompt)
        self.assertNotIn("transitions from a surprised tumble", prompt)
        self.assertNotIn("Main action:", prompt)

    def _news_story_requests(self, emotion: str) -> list[str]:
        """What each writer of one news story is asked, planning first and revision last."""
        plan = {
            "news_trace": {"source_category": "other", "fit_assessment": {"fit": "conditional", "best_fitting_emotion": emotion}},
            "recommended_scene": {"payoff_kind": emotion, "source_prop": None},
        }
        story = {"story_name": "The Invitation", "style_description": "Soft pastel animation.", "native_shots": [{"time_range": "0-5s", "primary_action": "Kirby waves."}, {"time_range": "5-10s", "primary_action": "Kirby spins."}, {"time_range": "10-15s", "primary_action": "Kirby lands."}]}
        manager = ScriptedLLMManager([plan, {"story": story}, {"story": story}], repeat_last=True)
        LLMPromptEngine(mode="llm", manager=manager).generate_native_h3_storyboard(
            character="Kirby",
            style="pastel animation",
            duration_seconds=15,
            base_storyboard=load_storyboard(Path(__file__).resolve().parents[2] / "configs/storyboards/native_h3_15s.yaml"),
            news_context={"title": "county invites neighbours to a spring festival", "keyword": "festival"},
        )
        return [str(request["messages"][1]["content"]) for request in manager.text_model.requests]

    def test_user_given_gentle_news_when_the_story_is_written_then_every_writer_is_asked_for_one_standout_moment(self) -> None:
        """User Given news with a gentle feeling, When the story is planned, drafted and revised, Then each writer is asked for one standout moment that changes the picture and none is asked to hold the ending still."""
        requests = self._news_story_requests("tenderness")

        self.assertEqual(len(requests), 3)
        for asked in requests:
            self.assertIn(NATIVE_H3_PEAK_RULE, asked)
            for stillness in ("must freeze on", "Make the last shot one held pose", "describe the same held pose"):
                self.assertNotIn(stillness, asked)
        self.assertIn("vigorous full-body action", requests[-1])

    def test_user_given_serious_news_when_the_story_is_written_then_the_writers_of_the_shots_are_not_asked_for_a_spectacle(self) -> None:
        """User Given news whose honest feeling is solemn, When the story is drafted and revised, Then the shot writers are not asked for a standout spectacle."""
        requests = self._news_story_requests("solemnity")

        for asked in requests[1:]:
            self.assertNotIn(NATIVE_H3_PEAK_RULE, asked)



if __name__ == "__main__":
    unittest.main()
