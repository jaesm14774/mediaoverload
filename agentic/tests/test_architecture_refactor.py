from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic.runtime.story_service import NativeH3StoryService
from agentic.skills.shared import (
    build_run_dir,
    safe_path_component,
)


class SharedSkillHelperTests(unittest.TestCase):
    def test_user_given_two_runs_start_in_the_same_second_with_the_same_prompt_when_run_directories_are_built_then_they_never_share_a_directory(self) -> None:
        """User Given two concurrent runs share a prompt, suffix and start second When each builds its run directory Then the artifacts of one run can never overwrite the other's."""
        directories = {
            build_run_dir(Path("output"), "A rainy Kirby scene", "img2img", default_slug="workflow")
            for _ in range(50)
        }

        self.assertEqual(len(directories), 50)

    def test_path_component_helper_rejects_traversal_without_changing_valid_names(self) -> None:
        self.assertEqual(safe_path_component("segment-01_image"), "segment-01_image")
        with self.assertRaises(ValueError):
            safe_path_component("..\\escape", field_name="run suffix")
        with self.assertRaises(ValueError):
            build_run_dir(Path("output"), "prompt", "../escape")

class NativeH3StoryServiceTests(unittest.TestCase):
    def test_user_given_selected_group_characters_when_news_story_is_prepared_then_the_storyboard_and_model_use_the_real_cast(self) -> None:
        """User Given selected Kirby group characters and a generic storyboard placeholder When a news story is prepared Then the merged storyboard names the exact selected cast instead of the placeholder."""
        class FakeLLM:
            def generate_native_h3_storyboard(self, **kwargs: object) -> dict[str, object]:
                del kwargs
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

        self.assertEqual(merged["base"]["character"], "Kirby, Bandana Waddle Dee")


if __name__ == "__main__":
    unittest.main()
