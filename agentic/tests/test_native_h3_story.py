from __future__ import annotations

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

        self.assertNotIn("native-ending-keyframe", nodes)
        source_check = nodes["native-keyframe-source-check"]
        self.assertEqual(source_check.inputs["opening_node"], source_check.inputs["ending_node"])
        self.assertTrue(source_check.inputs["use_last_frame"])
        render = nodes["native-h3-render"]
        self.assertEqual(render.inputs["h3_mode"], "fl2va")
        self.assertTrue(render.inputs["use_last_frame"])
        self.assertGreaterEqual(render.inputs["length"], 8 * 24)
        self.assertLess(render.inputs["length"], 10 * 24)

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

    def test_native_h3_story_is_generated_from_news_and_replaces_fixed_plot(self) -> None:
        base_storyboard = load_storyboard(self.repo_root / 'configs/storyboards/native_h3_15s.yaml')
        generated_story = {'name': 'Kirby and the Lantern Current', 'base_prompt': 'Kirby is the only protagonist in a moonlit canal city where floating lanterns drift against the tide.', 'opening_keyframe_prompt': 'Opening frame: Kirby stands on a canal bridge as one runaway lantern pulls a ribbon of light into a whirlpool below.', 'ending_keyframe_prompt': 'Ending frame: Kirby rests beside the calm canal while the rescued lanterns form a warm constellation above the water.', 'negative_prompt': 'humans, extra characters, duplicate Kirby, text, watermark, hard cut, identity drift', 'news_trace': {'contract_version': 2, 'source_title': 'city lantern outage paraphrased by provider', 'source_concepts': ['lantern'], 'visual_translation': 'The outage becomes a runaway city lantern pulled toward a canal whirlpool.', 'news_mechanism': 'the runaway lantern is pulled toward the canal whirlpool', 'news_consequence': 'the lantern rises above the canals after the current reverses', 'visual_anchors': ['lantern', 'whirlpool', 'canals'], 'anchor_roles': ['context', 'mechanism', 'consequence'], 'integration': 'Kirby protects the lantern while the outage makes the lantern the urgent mission.'}, 'story_spine': {'premise': "A sudden current is dragging the city's guiding lanterns into a dark canal whirlpool.", 'objective': 'Kirby must redirect the runaway lantern before the city loses its safe path home.', 'obstacle': 'The current is accelerating and the lantern cable is about to snap.', 'stakes': 'Without the lantern, the canal city will be swallowed by darkness.', 'emotional_arc': 'curiosity becomes urgency, courage, and relief', 'climax': 'Kirby anchors the lantern against the current and sends its light back across the canals.', 'resolution': 'The lanterns settle into a warm constellation and the canal becomes safe again.'}, 'world': {'setting': 'a moonlit canal city with narrow bridges and reflective water', 'visual_language': 'indigo night, amber lantern light, soft watercolor anime edges', 'continuity_rules': ['The same canal bridge and lantern cable remain visible across the story.', 'The current always pulls from screen left toward the whirlpool on screen right.']}, 'native_audio': 'water rush, cable tension, quick footsteps, one bright lantern chime, then calm night ambience', 'native_shots': [{'time': '0-4s', 'title': 'Hook - the lantern is pulled away', 'action': 'A lantern tears loose and drags light toward the whirlpool while Kirby reaches for its cable.', 'camera': 'Wide bridge reveal pushing into Kirby and the moving lantern.', 'state_change': "Kirby understands the lantern is the city's only safe guide and commits to stopping it."}, {'time': '4-10s', 'title': 'Escalation - anchor the current', 'action': 'Kirby slides along the wet bridge and wraps the cable around a post as the current pulls harder.', 'camera': 'Smooth side track with the cable and whirlpool kept in the same geography.', 'state_change': 'The cable holds for a moment, but the bridge begins to crack under the force.'}, {'time': '10-15s', 'title': 'Payoff - light returns', 'action': 'Kirby releases a burst of warm light through the cable, the current reverses, and the lantern rises above the canals.', 'camera': 'Follow the light upward, then settle into a calm wide ending frame.', 'state_change': 'The lanterns form a safe constellation and the original danger is visibly resolved.'}]}
        engine = LLMPromptEngine(mode='llm', manager=ScriptedLLMManager([{'story': generated_story, 'creative_seed': 'lantern-current', 'source': 'native_h3_llm'}], repeat_last=True))
        result = engine.generate_native_h3_storyboard(character='Kirby', style='polished 2D anime', duration_seconds=15, base_storyboard=base_storyboard, news_context={'title': 'city lantern outage', 'keyword': 'canal safety'})
        merged = merge_native_h3_storyboard(base_storyboard, result['story'])
        prompt = format_native_h3_prompt(merged, style='polished 2D anime', duration_seconds=15)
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

    def _prepare_loop(self, answers: list[dict], *, character: str = "Kirby", role: str = "") -> object:
        """Prepare a loop story whose writer answers in turn."""
        article = self.LOOP_ARTICLE
        queue = list(answers)

        class OneArticle:
            def select_news(self) -> SimpleNamespace:
                return SimpleNamespace(to_dict=lambda: dict(article))

        class ScriptedChatModel:
            """Like the real provider: an answer its validator rejects is answered again, up to three times."""

            last_success_model = "local-contract-model"

            def chat_completion(self, *, messages: list[dict[str, object]], **options: object) -> str:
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
        return skills.prepare_native_h3_story(context)

    def test_user_given_a_loop_story_when_it_is_prepared_then_a_thing_from_the_article_drives_an_eight_second_loop(self) -> None:
        """User Given a loop story run and a news service with one article, When the story is prepared, Then the article is selected, the loop is eight seconds with three beats, and its prop is quoted from the article."""
        import re

        result = self._prepare_loop([self.GOOD_LOOP])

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

        result = self._prepare_loop([bad, self.GOOD_LOOP])

        self.assertEqual(result.status, "success")
        story = result.outputs["generated_storyboard"]
        actions = " ".join(shot["action"] for shot in story["native_shots"])
        self.assertNotIn("carries Kirby back", actions)
        self.assertTrue(story["loop_reason"])

    def test_user_given_a_mouthless_character_when_the_loop_writer_gives_it_a_delighted_face_then_that_story_is_rewritten(self) -> None:
        """User Given a character whose profile says it has no mouth, When the loop writer first answers with a delighted, smiling face, Then that answer is refused and the clean retry is the story used, so no facial change reaches the video."""
        bad = json.loads(json.dumps(self.GOOD_LOOP))
        bad["story"]["native_shots"][1]["action"] = (
            "The lighthouse lamp shutter swings back; Waddle Dee's eyes widen and it smiles, delighted."
        )
        good = json.loads(json.dumps(self.GOOD_LOOP).replace("Kirby", "Waddle Dee"))

        result = self._prepare_loop(
            [bad, good],
            character="Waddle Dee",
            role="Waddle Dee is an orange creature with tall dark oval eyes, no mouth, and orange-yellow feet.",
        )

        self.assertEqual(result.status, "success")
        actions = " ".join(shot["action"] for shot in result.outputs["generated_storyboard"]["native_shots"])
        self.assertNotRegex(actions.casefold(), r"smil|delight|widen|mouth")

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
        format_native_h3_keyframe_prompt(result["story"], style="warm storybook", frame="ending")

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

        render_prompt = format_native_h3_prompt(merged, duration_seconds=15)
        self.assertIn(visible_action, render_prompt)
        self.assertIn(visible_effect, render_prompt)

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

if __name__ == "__main__":
    unittest.main()
