from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from agentic.app.generation_routing import (
    _build_h3_reference_runtime_context,
    _load_global_routing_config,
    _route_generation_from_character_config,
)
from agentic.app.character_payload import build_goal_payload_from_character_config
from character_workflow_helpers import make_character_workflow_request


class RoutingContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.routing_path = cls.repo_root / "configs" / "routing.yaml"
        cls.character_path = cls.repo_root / "configs" / "characters" / "kirby.yaml"
        cls.routing = yaml.safe_load(cls.routing_path.read_text(encoding="utf-8"))["routing"]
        cls.hints = cls.routing["routing_hints"]

    def test_user_given_workflow_names_and_paths_when_routing_resolves_stages_then_both_workflows_are_retained(self) -> None:
        """User Given workflow stages are configured by a workflow name and a file path When routing resolves the stage candidates Then both references identify their existing workflow files."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow_dir = root / "configs" / "workflow"
            workflow_dir.mkdir(parents=True)
            (workflow_dir / "image-stage.json").write_text("{}", encoding="utf-8")
            (workflow_dir / "video-stage.json").write_text("{}", encoding="utf-8")
            routing_dir = root / "configs"
            (routing_dir / "routing.yaml").write_text(
                "routing:\n"
                "  enabled: true\n"
                "  workflow_stage_candidates:\n"
                "    text2image2video:\n"
                "      image_workflow_name: [image-stage]\n"
                "      video_workflow_name: [configs/workflow/video-stage.json]\n",
                encoding="utf-8",
            )

            result = _route_generation_from_character_config(
                root,
                {"generation": {}, "additional_params": {}},
                character_name="Kirby",
                style="storybook",
                prompt="A short image-to-video scene",
                preferred_generation_type="text2image2video",
                requested_duration_seconds=None,
                rng=None,
            )

        self.assertEqual(
            result["workflow_plan"]["image_workflow_name"], "image-stage"
        )
        self.assertEqual(
            result["workflow_plan"]["video_workflow_name"], "video-stage"
        )

    def test_user_given_an_unrelated_path_shares_a_workflow_filename_when_routing_resolves_stages_then_it_is_not_selected(self) -> None:
        """User Given an unrelated file shares a workflow filename When routing resolves a configured path Then the unrelated file is not treated as a workflow candidate."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow_dir = root / "configs" / "workflow"
            workflow_dir.mkdir(parents=True)
            (workflow_dir / "video-stage.json").write_text("{}", encoding="utf-8")
            unrelated_dir = root / "other"
            unrelated_dir.mkdir()
            (unrelated_dir / "video-stage.json").write_text("{}", encoding="utf-8")
            (root / "configs" / "routing.yaml").write_text(
                "routing:\n"
                "  enabled: true\n"
                "  workflow_stage_candidates:\n"
                "    text2image2video:\n"
                "      video_workflow_name: [other/video-stage.json]\n",
                encoding="utf-8",
            )

            result = _route_generation_from_character_config(
                root,
                {"generation": {}, "additional_params": {}},
                character_name="Kirby",
                style="storybook",
                prompt="A short image-to-video scene",
                preferred_generation_type="text2image2video",
                requested_duration_seconds=None,
                rng=None,
            )

        self.assertEqual(result["workflow_plan"]["video_workflow_name"], "")

    def test_user_given_routing_config_changes_when_workflow_resolves_it_again_then_latest_values_apply(self) -> None:
        """User Given a routing config changes while the process is alive When the workflow resolves it again Then new values apply without sharing mutated prior results."""
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "configs" / "routing.yaml"
            config_path.parent.mkdir(parents=True)
            config_path.write_text(
                "routing:\n  enabled: true\n  marker: first\n",
                encoding="utf-8",
            )

            first = _load_global_routing_config(Path(directory))
            first["marker"] = "caller mutation"
            unchanged = _load_global_routing_config(Path(directory))
            config_path.write_text(
                "routing:\n  enabled: true\n  marker: updated\n",
                encoding="utf-8",
            )
            second = _load_global_routing_config(Path(directory))

        self.assertEqual(unchanged["marker"], "first")
        self.assertEqual(second["marker"], "updated")

    def test_valid_configured_reference_manifest_enables_automatic_ref2va(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "routing-reference.png"
            reference.write_bytes(b"test")
            with self.subTest("validated image reference"):
                context = _build_h3_reference_runtime_context(
                    self.repo_root,
                    {"native_h3_ref2va": {"reference_manifest": [str(reference)]}},
                )

        self.assertTrue(context["reference_manifest_available"])
        self.assertTrue(context["automatic_ref2va_eligible"])
        self.assertEqual(context["reference_image_count"], 1)
        self.assertEqual(context["reference_video_count"], 0)
        self.assertEqual(context["reference_manifest_error_code"], "")

    def test_manual_ref2va_override_remains_available_for_later_review_binding(self) -> None:
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.character_path,
            prompt="Use the reviewed character and motion references",
            preferred_generation_type="native_h3_ref2va",
            publish_after_generate=False,
        ))
        self.assertEqual(payload["source_generation_type"], "native_h3_ref2va")
        self.assertTrue(payload["constraints"]["routing_runtime_context"]["automatic_ref2va_eligible"])
        self.assertTrue(payload["constraints"]["auto_reference_generation"])
        self.assertEqual(payload["constraints"]["generation_type_candidates"], ["native_h3_ref2va"])



if __name__ == "__main__":
    unittest.main()
