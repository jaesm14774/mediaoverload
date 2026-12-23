from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic.app.character_payload import build_goal_payload_from_character_config
from character_workflow_helpers import make_character_workflow_request
from agentic.app.main import build_runtime
from agentic.runtime.contracts import RunState
from agentic.skills.agent_primitives import AgentMediaSkills
from agentic.skills.longvideo import LongVideoSkills


class H3ModePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.config_path = cls.repo_root / "configs" / "characters" / "kirby.yaml"

    def _plan(self, generation_type: str, *, no_review: bool = False):
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.config_path,
            prompt="Kirby protects a glowing seed while a storm crosses the meadow",
            preferred_generation_type=generation_type,
            publish_after_generate=False,
            no_review=no_review,
        ))
        planner, _runner, _memory = build_runtime(
            self.repo_root,
            output_root=self.repo_root / ".tmp-tests" / generation_type,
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
        return planner.build_plan(goal)

    def test_auto_ref2va_enforces_routing_candidate_and_selection_bounds(self) -> None:
        """User Given one reference candidate and a selection limit of twelve When the plan is built Then several candidates are generated and the review can never select more than exist."""
        payload = build_goal_payload_from_character_config(make_character_workflow_request(
            self.repo_root,
            self.config_path,
            prompt="Kirby protects a glowing seed",
            preferred_generation_type="native_h3_ref2va",
            publish_after_generate=False,
        ))
        payload["constraints"]["image_count"] = 6
        payload["constraints"]["native_h3_reference_candidate_count"] = 1
        payload["constraints"]["native_h3_reference_selection_limit"] = 12
        planner, _runner, _memory = build_runtime(
            self.repo_root,
            output_root=self.repo_root / ".tmp-tests" / "auto-ref2va-bounds",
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
        candidates = next(node for node in plan.nodes if node.node_id == "native-ref2va-reference-candidates")
        review = next(node for node in plan.nodes if node.node_id == "native-ref2va-reference-review")
        self.assertGreater(candidates.inputs["image_count"], 1)
        self.assertLessEqual(review.inputs["limit"], candidates.inputs["image_count"])

    def test_auto_ref2va_no_review_binds_one_picture_of_each_drawn_thing(self) -> None:
        """User Given no review When a generated-reference clip is planned Then it draws exactly as many pictures as it binds, so nothing is picked or dropped unseen."""
        plan = self._plan("native_h3_ref2va", no_review=True)
        nodes = {node.node_id: node for node in plan.nodes}
        self.assertNotIn("native-ref2va-reference-review", nodes)
        self.assertEqual(
            nodes["native-ref2va-reference-check"].inputs["selection_limit"],
            nodes["native-ref2va-reference-candidates"].inputs["image_count"],
        )

    def test_non_kirby_keyframe_payload_carries_role_description_identity_lock(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []

        class FakeTools:
            def call(self, name, payload):
                calls.append((name, payload))
                return {"saved_files": ["magolor.png"]}

        context = SimpleNamespace(
            node=SimpleNamespace(
                inputs={"workflow_name": "krea2_turbo", "prompt": "Magolor polishes a lantern"},
                depends_on=[],
            ),
            plan=SimpleNamespace(
                goal=SimpleNamespace(
                    media_type="long_video",
                    prompt="Magolor polishes a lantern",
                    style="anime",
                    constraints={
                        "character": "Magolor",
                        "character_profile": {
                            "role_description": "Magolor is a short brown alien with no feet and detached hands with cream mittens.",
                            "keywords": "Magolor, no feet, detached hands, cream mittens",
                        },
                    },
                )
            ),
            state=SimpleNamespace(node_outputs={}),
        )

        result = AgentMediaSkills(FakeTools(), self.repo_root / ".tmp-tests" / "role-profile-lock").generate_keyframe(context)

        self.assertEqual(result.status, "success")
        self.assertIn("detached hands with cream mittens", calls[0][1]["prompt"])

    def test_user_given_a_short_native_h3_opening_prompt_when_krea_builds_the_keyframe_then_the_selected_style_medium_and_palette_reach_the_renderer(self) -> None:
        """User Given a short Native H3 opening prompt and a selected style profile When Krea builds the opening keyframe Then the style medium and palette reach its text-only renderer payload without its composition or exclusion list."""
        calls: list[tuple[str, dict[str, object]]] = []

        class FakeTools:
            def call(self, name, payload):
                calls.append((name, payload))
                return {"saved_files": ["opening.png"]}

        profile = {
            "label": "bold hand-inked comic",
            "prompt": "fully illustrated 2D comic scene across every visible layer",
            "composition": "full garden background with one clear action",
            "palette": "saturated coral, cyan, and yellow",
            "motion": "stable ink contours and color across the shot",
            "avoid": "photographic backgrounds and 3D rendering",
        }
        context = SimpleNamespace(
            node=SimpleNamespace(
                inputs={
                    "workflow_name": "krea2_turbo",
                    "prompt": "Kirby kneels beside the growing star seedling.",
                    "use_prior_frame": False,
                },
                depends_on=[],
            ),
            plan=SimpleNamespace(
                goal=SimpleNamespace(
                    media_type="native_h3_l2va_story",
                    prompt="Kirby plants a star seed",
                    style=profile["label"],
                    constraints={
                        "character": "Kirby",
                        "visual_style_profile": profile,
                    },
                )
            ),
            state=SimpleNamespace(node_outputs={}),
        )

        result = AgentMediaSkills(
            FakeTools(), self.repo_root / ".tmp-tests" / "native-h3-style-profile"
        ).generate_keyframe(context)

        self.assertEqual(result.status, "success")
        for key in ("prompt", "palette"):
            self.assertIn(profile[key], calls[0][1]["prompt"])
        # The opening prompt already fixes its own framing, and a text-only renderer
        # draws exclusion words instead of obeying them.
        for key in ("composition", "avoid", "motion"):
            self.assertNotIn(profile[key], calls[0][1]["prompt"])

    def test_kirby_batch_keeps_every_candidate_when_identity_dq_would_reject_one(self) -> None:
        class FakeTools:
            def call(self, _name, _payload):
                return {"saved_files": ["bad.png", "good.png", "also-good.png"]}

        context = SimpleNamespace(
            node=SimpleNamespace(
                inputs={
                    "workflow_name": "krea2_turbo",
                    "image_count": 3,
                    "max_regenerations": 0,
                },
                depends_on=[],
            ),
            plan=SimpleNamespace(
                goal=SimpleNamespace(
                    media_type="long_video",
                    prompt="Kirby protects a glowing seed",
                    style="anime",
                    constraints={"character": "kirby"},
                )
            ),
            state=SimpleNamespace(node_outputs={}),
        )
        result = AgentMediaSkills(FakeTools(), self.repo_root / ".tmp-tests" / "partial-batch").generate_keyframe(context)

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["saved_files"], ["bad.png", "good.png", "also-good.png"])
        self.assertEqual(result.outputs["rejected_files"], [])

    def test_ref2va_deduplicates_selected_asset_against_string_manifest_entry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "identity.png"
            image.write_bytes(b"image")
            context = SimpleNamespace(
                node=SimpleNamespace(
                    inputs={"reference_manifest": [str(image)]},
                    depends_on=["reference-review"],
                ),
                state=RunState(
                    goal={},
                    metadata={},
                    node_outputs={"reference-review": {"selected_assets": [str(image)]}},
                ),
                plan=SimpleNamespace(goal=SimpleNamespace(constraints={})),
            )
            result = LongVideoSkills.__new__(LongVideoSkills).validate_native_h3_references(context)
        self.assertEqual(len(result.outputs["reference_manifest"]), 1)
        self.assertEqual(result.outputs["reference_manifest"][0]["path"], str(image))



if __name__ == "__main__":
    unittest.main()
