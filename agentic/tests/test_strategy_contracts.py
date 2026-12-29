"""Acceptance boundaries: planning uses real manifests and registered runtime skills.

External GPU, LLM and social calls are deliberately outside these graph checks.
"""

import random
from pathlib import Path

import pytest
import yaml
from PIL import Image

from agentic.app.main import build_runtime
from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.generation_routing import _route_generation_from_character_config
from character_workflow_helpers import make_character_workflow_request
from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.strategies import GENERATION_STRATEGIES, media_type_for_generation


REPO = Path(__file__).resolve().parents[2]
ROUTING = yaml.safe_load((REPO / "configs/routing.yaml").read_text(encoding="utf-8"))[
    "routing"
]


def test_user_given_an_unknown_generation_strategy_when_resolving_its_media_type_then_it_is_rejected():
    """User Given an unknown generation strategy When its planner media type is resolved Then it fails instead of silently routing to long video."""
    with pytest.raises(ValueError, match="Unsupported generation strategy: custom_strategy"):
        media_type_for_generation("custom_strategy")


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    planner, runner, _ = build_runtime(REPO, output_root=tmp_path_factory.mktemp("runtime"))
    return planner, runner


# serial_video hands over to its own application flow and has its own planning tests.
@pytest.mark.parametrize("generation_type", [name for name in GENERATION_STRATEGIES if name != "serial_video"])
def test_user_given_a_configured_strategy_when_planned_then_every_step_can_be_executed(
    generation_type, runtime, tmp_path
):
    """User Given a configured character strategy When its real payload is planned Then all skills/tools exist and dependencies form a complete acyclic graph."""
    planner, runner = runtime
    reference = tmp_path / "reference.png"
    Image.new("RGB", (608, 352), "green").save(reference)
    payload = build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO,
            REPO / "configs/characters/kirby.yaml",
            prompt="A hero catches a falling seed",
            preferred_generation_type=generation_type,
            # These clips have one fixed length each; an explicit 15 s request is
            # routed to native_h3_story by the duration policy before any pick.
            duration_seconds={
                "native_h3_loop_story": 10,
                "native_h3_fl2va_story": 10,
                "native_h3_l2va_story": 9,
                "native_h3_ref2va": 10,
            }.get(generation_type, 15),
        )
    )
    goal = GoalRequest(
        **{
            key: payload[key]
            for key in (
                "prompt",
                "media_type",
                "duration_seconds",
                "style",
                "constraints",
            )
        }
    )
    goal.constraints["native_h3_reference_image_paths"] = [str(reference)]
    plan = planner.build_plan(goal)
    ordered = plan.as_graph().topological_order()
    assert ordered
    assert len({node.node_id for node in ordered}) == len(plan.nodes)
    for node in ordered:
        assert node.skill_name in runner.skill_registry.list_names()
        if node.tool_name:
            assert node.tool_name in runner.tool_registry.list_names()


def test_user_given_a_character_card_when_strategies_are_weighted_then_every_weighted_strategy_can_be_drawn():
    """User Given a character card with strategy weights When a scheduled run draws a strategy Then every weighted name is one that routing offers, so no weight is silently ignored."""
    card = yaml.safe_load((REPO / "configs/characters/kirby.yaml").read_text(encoding="utf-8"))
    weighted = set(card["generation"]["generation_type_weights"])
    assert weighted <= set(ROUTING["strategy_candidates"]) <= set(GENERATION_STRATEGIES)


def test_user_given_a_strategy_missing_from_routing_when_it_is_requested_then_the_error_names_the_missing_entry(tmp_path):
    """User Given a new strategy without workflows in routing.yaml When it is requested Then the run stops and says which entry to add."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/routing.yaml").write_text("routing:\n  workflow_stage_candidates: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no entry for 'media_prompt'"):
        _route_generation_from_character_config(
            tmp_path, {"generation": {}}, preferred_generation_type="media_prompt", requested_duration_seconds=None, rng=None,
        )


def test_user_given_no_strategy_request_when_a_run_is_routed_then_the_card_weights_decide():
    """User Given a character card with strategy weights When a run asks for no strategy, with or without a seed Then only a weighted strategy is ever drawn."""
    weights = {"text2img": 1, "masterwork": 3, "story_card": 0}
    for rng in (None, *(random.Random(seed) for seed in range(20))):
        route = _route_generation_from_character_config(
            REPO, {"generation": {"generation_type_weights": weights}},
            preferred_generation_type=None, requested_duration_seconds=None, rng=rng,
        )
        assert route["generation_type"] in {"text2img", "masterwork"}


@pytest.mark.parametrize("generation_type, never_posted_to", [
    ("text2image2image", {"youtube"}),
    ("media_prompt", {"youtube", "facebook", "facebook_profile"}),
    ("media_prompt_video", {"facebook", "facebook_profile"}),
])
def test_user_given_a_strategy_with_platform_limits_when_planned_then_those_platforms_are_left_out(generation_type, never_posted_to):
    """User Given a strategy whose media a platform cannot or should not take When a run is prepared Then that platform is not posted to."""
    payload = build_goal_payload_from_character_config(
        make_character_workflow_request(
            REPO, REPO / "configs/characters/kirby.yaml", prompt="A hero catches a falling seed", preferred_generation_type=generation_type, seed=1,
        )
    )
    platforms = set(payload["constraints"]["platforms"])
    assert platforms and not platforms & never_posted_to


def test_user_given_an_unknown_media_type_when_planning_then_the_request_is_rejected():
    """User Given an unsupported media type When planning Then it fails clearly before selecting an unrelated generation workflow."""
    planner = TaskPlanner(AssetRegistry(REPO))
    with pytest.raises(ValueError, match="Unsupported media type"):
        planner.build_plan(GoalRequest(prompt="a hero", media_type="long_vdieo"))


@pytest.mark.parametrize("selected", ["missing-model", "minimax_h3_i2va"])
def test_user_given_an_explicit_incompatible_model_when_planning_then_it_is_not_substituted(
    selected,
):
    """User Given an absent or incompatible explicit image workflow When planning Then a configuration error names it instead of choosing another model."""
    planner = TaskPlanner(AssetRegistry(REPO))
    with pytest.raises(ValueError, match=selected):
        planner.build_plan(
            GoalRequest(
                prompt="a hero",
                media_type="image",
                constraints={"workflow_name": selected},
            )
        )


@pytest.mark.parametrize(
    "kind,expected",
    [("video", "final_video"), ("mixed", "final_media")],
)
def test_user_given_a_publish_folder_when_planning_review_then_the_review_scope_matches_its_media(
    kind, expected, tmp_path
):
    """User Given a folder of videos or mixed media When review is planned Then the scope matches the actual artifact types."""
    (tmp_path / "clip.mp4").write_bytes(
        b"scope-only media listing; this test does not decode"
    )
    if kind == "mixed":
        Image.new("RGB", (32, 32), "green").save(tmp_path / "still.png")
    (tmp_path / "subfolder").mkdir()
    plan = TaskPlanner(AssetRegistry(REPO)).build_plan(
        GoalRequest(
            prompt="Review existing media",
            media_type="publish_review",
            constraints={"input_dir": str(tmp_path), "dry_run": True},
        )
    )
    review = next(
        node for node in plan.nodes if node.skill_name == "review.assets.select"
    )
    assert review.inputs["review_scope"] == expected
