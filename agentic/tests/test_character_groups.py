from __future__ import annotations

import json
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

        self.assertEqual(payload["constraints"]["character"], "MetaKnight")
        self.assertIn("MetaKnight", payload["constraints"]["native_h3_creative_brief"])
        self.assertNotIn("Kirby", payload["constraints"]["native_h3_creative_brief"])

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

    def test_user_given_a_two_character_selection_when_the_payload_is_built_then_both_subjects_and_the_interaction_contract_survive(self) -> None:
        """User Given a resolved two-character selection When the payload is built Then both subject slots and the required interaction contract reach the constraints."""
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
            subject = {"role_description": "round pink hero", "keywords": "pink"}
            selection = {
                "mode": "two_character_interaction",
                "subject_mode": "two_character_interaction",
                "group_name": "Kirby",
                "is_same_group": True,
                "candidate_count": 1,
                "subjects": [
                    {"role": "primary", "name": "Kirby", "profile": subject},
                    {"role": "secondary", "name": "Kirby", "profile": subject},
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
        self.assertEqual([item["name"] for item in context["subjects"]], ["Kirby", "Kirby"])
        self.assertTrue(context["interaction_contract"]["required"])

    def test_user_given_a_drawn_pair_when_a_single_protagonist_strategy_is_routed_then_only_the_primary_is_cast(self) -> None:
        """User Given a random cast that drew Waddle Dee and Tropius, When the run goes to a strategy that tells one protagonist's story, Then the run casts only Waddle Dee with Waddle Dee's own profile, and Tropius appears nowhere in what the strategy is given."""
        selection = {
            "mode": "two_character_interaction",
            "subject_mode": "two_character_interaction",
            "group_name": "Kirby",
            "is_same_group": False,
            "candidate_count": 5,
            "candidates": [
                {"name": name, "status": 1, "weight": 1.0}
                for name in ("Waddle Dee", "Kirby", "MetaKnight", "KingDedede", "Magolor")
            ],
            "secondary_candidate_count": 1,
            "secondary_candidates": [{"name": "Tropius", "status": 1, "weight": 1.0}],
            "subjects": [
                {
                    "role": "primary",
                    "name": "Waddle Dee",
                    "group_name": "Kirby",
                    "profile": {"role_description": "an orange creature with no mouth", "keywords": "orange, bandana"},
                },
                {
                    "role": "secondary",
                    "name": "Tropius",
                    "group_name": "Pokemon",
                    "profile": {"role_description": "a green quadruped Pokemon with leaf wings", "keywords": "leaves"},
                },
            ],
            "selection_source": "pair_weighted_random_with_replacement",
        }
        for generation_type in ("real_world_intruder", "game_sprite", "story_card", "series_carousel"):
            with self.subTest(generation_type=generation_type), tempfile.TemporaryDirectory() as temp_dir:
                config = Path(temp_dir) / "pair.yaml"
                config.write_text(
                    "character:\n"
                    "  name: Kirby\n"
                    "  group_name: Kirby\n"
                    "generation:\n"
                    "  subject_mode: two_character_interaction\n"
                    "  generation_type_weights:\n"
                    f"    {generation_type}: 1\n",
                    encoding="utf-8",
                )
                payload = build_goal_payload_from_character_config(
                    make_character_workflow_request(
                        self.repo_root,
                        config,
                        prompt="Waddle Dee wanders into the day's news",
                        preferred_generation_type=generation_type,
                        character_selection=selection,
                        publish_after_generate=False,
                    )
                )

                constraints = payload["constraints"]
                self.assertEqual(constraints["subject_mode"], "single")
                self.assertEqual([subject["name"] for subject in constraints["subjects"]], ["Waddle Dee"])
                self.assertEqual(constraints["character_profile"]["role_description"], "an orange creature with no mouth")
                self.assertNotIn("Tropius", json.dumps(constraints, ensure_ascii=False, default=str))


if __name__ == "__main__":
    unittest.main()
