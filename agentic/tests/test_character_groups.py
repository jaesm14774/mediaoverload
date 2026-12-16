from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agentic.app.character_payload import build_goal_payload_from_character_config
from character_workflow_helpers import make_character_workflow_request


class CharacterGroupSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.kirby_config = cls.repo_root / "configs" / "characters" / "kirby.yaml"

    def test_selected_group_character_replaces_config_identity_in_payload(self) -> None:
        """User selects a group member with a role profile Given Kirby config and a MetaKnight selection When a Native H3 payload is built Then its creative brief uses the selected identity and role."""
        selection = {
            "mode": "group",
            "group_name": "Kirby",
            "selected_character": "MetaKnight",
            "candidate_count": 2,
            "candidates": [
                {"name": "Kirby", "status": 1, "weight": 1.0},
                {"name": "MetaKnight", "status": 1, "weight": 0.8},
            ],
            "selected_profile": {
                "role_description": "a masked knight who protects the group",
                "keywords": "mask, sword, cape",
            },
            "selection_source": "group_weighted_random",
        }
        payload = build_goal_payload_from_character_config(
            make_character_workflow_request(
                self.repo_root,
                self.kirby_config,
                prompt="Kirby protects one glowing mechanism",
                preferred_generation_type="native_h3_story",
                selected_character_name="MetaKnight",
                character_selection=selection,
                publish_after_generate=False,
            )
        )

        self.assertEqual(payload["character_name"], "MetaKnight")
        self.assertEqual(payload["character_selection"]["selected_character"], "MetaKnight")
        self.assertEqual(payload["constraints"]["character"], "MetaKnight")
        self.assertIn("MetaKnight", payload["constraints"]["native_h3_creative_brief"])
        self.assertIn(
            "a masked knight who protects the group",
            payload["constraints"]["native_h3_creative_brief"],
        )
        self.assertNotIn("Kirby", payload["constraints"]["native_h3_creative_brief"])
        self.assertEqual(payload["character_config_summary"]["character_name"], "MetaKnight")

    def test_user_given_drawn_role_name_with_path_characters_then_outputs_stay_in_one_folder(self) -> None:
        """User Given a drawn role whose name ends in a period or holds path characters When the payload is built Then the run keeps the role's name and writes into one folder under the output root."""
        output_root = (self.repo_root / "output").resolve()
        for role_name in ("Bowser Jr.", "../outside", "C:outside", "NUL"):
            with self.subTest(role=role_name):
                selection = {
                    "mode": "group",
                    "group_name": "Kirby",
                    "selected_character": role_name,
                    "candidate_count": 1,
                    "candidates": [{"name": role_name, "status": 1, "weight": 1.0}],
                    "selected_profile": {},
                    "selection_source": "group_weighted_random",
                }
                payload = build_goal_payload_from_character_config(
                    make_character_workflow_request(
                        self.repo_root,
                        self.kirby_config,
                        prompt="one quiet moment",
                        preferred_generation_type="native_h3_story",
                        selected_character_name=role_name,
                        character_selection=selection,
                        publish_after_generate=False,
                    )
                )

                run_folder = Path(payload["resolved_output_dir"]).resolve()
                self.assertEqual(payload["character_name"], role_name)
                self.assertEqual(run_folder.parent, output_root)
                self.assertFalse(run_folder.name.endswith((".", " ")))

    def test_group_name_cannot_be_used_as_prompt_identity_without_selection(self) -> None:
        """User Given a group config has no selected character When a goal payload is built Then construction rejects the ambiguous group identity."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "group-only.yaml"
            config.write_text(
                "character:\n  group_name: Kirby\ngeneration:\n"
                "  generation_type_weights:\n    text2img: 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "group_name requires a resolved character selection"):
                build_goal_payload_from_character_config(
                    make_character_workflow_request(self.repo_root, config, publish_after_generate=False)
                )

    def test_random_subject_mode_payload_requires_resolved_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "random-unresolved.yaml"
            config.write_text(
                "character:\n  name: Kirby\ngeneration:\n"
                "  subject_mode: random\n"
                "  subject_mode_weights:\n"
                "    single: 1\n"
                "    two_character_interaction: 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "requires a resolved selection"):
                build_goal_payload_from_character_config(
                    make_character_workflow_request(self.repo_root, config)
                )

    def test_two_character_payload_preserves_two_subject_slots_and_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "pair.yaml"
            config.write_text(
                "character:\n"
                "  name: Kirby\n"
                "  group_name: Kirby\n"
                "generation:\n"
                "  subject_mode: two_character_interaction\n"
                "  two_character_interaction:\n"
                "    is_same_group: true\n"
                "  generation_type_weights:\n"
                "    text2img: 1\n",
                encoding="utf-8",
            )
            selection = {
                "mode": "two_character_interaction",
                "subject_mode": "two_character_interaction",
                "group_name": "Kirby",
                "is_same_group": True,
                "candidate_count": 1,
                "subjects": [
                    {
                        "role": "primary",
                        "name": "Kirby",
                        "profile": {"role_description": "round pink hero", "keywords": "pink"},
                    },
                    {
                        "role": "secondary",
                        "name": "Kirby",
                        "profile": {"role_description": "round pink hero", "keywords": "pink"},
                    },
                ],
                "selection_source": "pair_weighted_random_with_replacement",
            }
            payload = build_goal_payload_from_character_config(
                make_character_workflow_request(
                    self.repo_root,
                    config,
                    prompt="The pair protects one glowing mechanism",
                    preferred_generation_type="text2img",
                    character_selection=selection,
                    publish_after_generate=False,
                )
            )

        context = payload["constraints"]["subject_context"]
        self.assertEqual(payload["constraints"]["subject_mode"], "two_character_interaction")
        self.assertEqual([item["name"] for item in context["subjects"]], ["Kirby", "Kirby"])
        self.assertTrue(context["interaction_contract"]["required"])
        self.assertEqual(payload["character_config_summary"]["subject_context"], context)
        self.assertIn("two required subjects", payload["constraints"]["native_h3_creative_brief"].lower())


if __name__ == "__main__":
    unittest.main()
