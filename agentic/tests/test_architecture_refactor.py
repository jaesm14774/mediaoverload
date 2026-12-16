from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.story_service import NativeH3StoryService
from agentic.skills.shared import (
    asset_check_result,
    build_run_dir,
    safe_path_component,
)


class SharedSkillHelperTests(unittest.TestCase):
    def _context(self, outputs: dict[str, object], *, inputs: dict[str, object] | None = None) -> SkillContext:
        plan = ExecutionPlan(goal=GoalRequest(prompt="shared helper test"), workflow_name="test", nodes=[])
        node = ExecutionNode(
            node_id="consumer",
            skill_name="test.consumer",
            inputs=inputs or {},
            depends_on=list(outputs),
        )
        state = RunState(goal={}, metadata={}, node_outputs=outputs)
        return SkillContext(plan=plan, node=node, state=state)

    def test_user_given_two_runs_start_in_the_same_second_with_the_same_prompt_when_run_directories_are_built_then_they_never_share_a_directory(self) -> None:
        """User Given two concurrent runs share a prompt, suffix and start second When each builds its run directory Then the artifacts of one run can never overwrite the other's."""
        directories = {
            build_run_dir(Path("output"), "A rainy Kirby scene", "img2img", default_slug="workflow")
            for _ in range(50)
        }

        self.assertEqual(len(directories), 50)

    def test_asset_check_helper_reports_missing_assets(self) -> None:
        result = asset_check_result(
            {"workflow_name": "native_h3", "asset_status": [{"asset": "model.safetensors", "status": "missing"}]},
            "checked",
        )

        self.assertEqual(result.status, "failed")
        self.assertIn("model.safetensors", result.logs[0])

    def test_path_component_helper_rejects_traversal_without_changing_valid_names(self) -> None:
        self.assertEqual(safe_path_component("segment-01_image"), "segment-01_image")
        with self.assertRaises(ValueError):
            safe_path_component("..\\escape", field_name="run suffix")
        with self.assertRaises(ValueError):
            build_run_dir(Path("output"), "prompt", "../escape")

class NativeH3StoryServiceTests(unittest.TestCase):
    def test_user_given_selected_group_characters_when_news_story_is_prepared_then_the_storyboard_and_model_use_the_real_cast(self) -> None:
        """User Given selected Kirby group characters and a generic storyboard placeholder When a news story is prepared Then the LLM and merged storyboard use the exact selected names and role context."""
        calls: list[dict[str, object]] = []

        class FakeLLM:
            def generate_native_h3_storyboard(self, **kwargs: object) -> dict[str, object]:
                calls.append(kwargs)
                return {"story": {"name": "a reusable greeting"}}

        base_storyboard: dict[str, object] = {"character": "selected protagonist", "name": "base"}
        subject_context: dict[str, object] = {
            "subjects": [
                {"name": "Kirby", "role": "primary"},
                {"name": "Bandana Waddle Dee", "role": "secondary"},
            ]
        }
        service = NativeH3StoryService(
            llm_engine=FakeLLM(),
            news_service=SimpleNamespace(select_news=lambda: None),
            storyboard_merger=lambda base, story: {"base": base, "story": story},
        )  # type: ignore[arg-type]

        merged, _payload = service.resolve(
            base_storyboard,
            character="Kirby, Bandana Waddle Dee",
            subject_context=subject_context,
            style="storybook watercolor",
            duration_seconds=15,
            news_context={"title": "Google converts Gems to Skills", "keyword": "Gems; Skills; reusable instructions"},
        )

        self.assertEqual(calls[0]["base_storyboard"]["character"], "Kirby, Bandana Waddle Dee")
        self.assertEqual(calls[0]["subject_context"], subject_context)
        self.assertEqual(merged["base"]["character"], "Kirby, Bandana Waddle Dee")

    def test_user_given_news_and_arc_guidance_when_story_service_runs_then_model_receives_both(self) -> None:
        """User Given selected news and optional arc guidance When Native H3 resolves a story Then both reach the story model."""
        calls: list[dict[str, object]] = []
        arc_guidance = "Use hook_payoff: pose one question, build a clue, then answer it visibly."

        class FakeNewsService:
            def select_news(self) -> SimpleNamespace:
                return SimpleNamespace(to_dict=lambda: {"title": "rain warning", "keyword": "weather"})

        class FakeLLM:
            def generate_native_h3_storyboard(self, **kwargs: object) -> dict[str, object]:
                calls.append(kwargs)
                return {"story": {"name": "generated"}}

        def merge_story(base: dict[str, object], story: dict[str, object]) -> dict[str, object]:
            return {"base": base, "story": story}

        service = NativeH3StoryService(
            llm_engine=FakeLLM(),
            news_service=FakeNewsService(),
            storyboard_merger=merge_story,
        )  # type: ignore[arg-type]
        merged, payload = service.resolve(
            {"name": "base"},
            character="Kirby",
            style="anime",
            duration_seconds=15,
            news_context={},
            arc_guidance=arc_guidance,
        )

        self.assertEqual(merged["story"], {"name": "generated"})
        self.assertEqual(payload["story"], {"name": "generated"})
        self.assertEqual(calls[0]["news_context"], {"title": "rain warning", "keyword": "weather"})
        self.assertEqual(calls[0]["arc_guidance"], arc_guidance)
        self.assertEqual(merged["base"]["name"], "base")
        self.assertEqual(merged["base"]["character"], "Kirby")


if __name__ == "__main__":
    unittest.main()
