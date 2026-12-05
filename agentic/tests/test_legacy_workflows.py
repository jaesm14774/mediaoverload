from __future__ import annotations

import random
from pathlib import Path

import pytest
import yaml

from agentic.app.generation_routing import _route_generation_from_character_config
from agentic.assets.registry import AssetRegistry
from agentic.runtime.planner import PLAN_BUILDERS
from agentic.tools.comfyui.workflow_tool import ComfyWorkflowToolset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = PROJECT_ROOT / "configs" / "workflow"


def _names(directory: Path) -> set[str]:
    return {path.stem for path in directory.glob("*.json")}


@pytest.mark.parametrize("generation_type", ["text2img", "sticker_pack"])
def test_user_given_no_model_folder_is_declared_when_image_routes_are_drawn_then_no_legacy_workflow_is_picked(
    generation_type: str,
) -> None:
    """User Given the host declares no model folder When many image runs draw a workflow Then every draw is a workflow in use, never a legacy one."""
    character = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "characters" / "kirby.yaml").read_text(encoding="utf-8")
    )

    drawn = {
        _route_generation_from_character_config(
            PROJECT_ROOT,
            character,
            character_name="Kirby",
            style="storybook",
            prompt="A paper lantern over a quiet canal.",
            preferred_generation_type=generation_type,
            requested_duration_seconds=None,
            rng=random.Random(seed),
            models_root=None,
        )["workflow_plan"]["image_workflow_name"]
        for seed in range(200)
    }

    assert drawn
    assert drawn <= _names(WORKFLOW_DIR)


def test_user_given_legacy_workflows_are_kept_when_any_media_type_is_asked_for_then_none_of_them_is_offered() -> None:
    """User Given retired workflows are kept in the legacy folder When the planner looks for one that serves any kind of media Then it is never offered one of them."""
    registry = AssetRegistry(PROJECT_ROOT)
    legacy = _names(WORKFLOW_DIR / "legacy")

    offered = {
        item["workflow_name"]
        for media_type in PLAN_BUILDERS
        for item in registry.recommend_workflows(media_type, limit=100)
    }

    assert legacy
    assert offered
    assert not offered & legacy


def test_user_given_a_project_without_the_legacy_folder_when_the_render_tools_start_then_they_come_up(
    tmp_path: Path,
) -> None:
    """User Given a project that holds no legacy workflow When the render tools start Then they come up."""
    workflow_dir = tmp_path / "configs" / "workflow"
    workflow_dir.mkdir(parents=True)
    for source in [*WORKFLOW_DIR.glob("*.json"), WORKFLOW_DIR / "workflow_config.yaml"]:
        (workflow_dir / source.name).write_bytes(source.read_bytes())

    toolset = ComfyWorkflowToolset(asset_registry=AssetRegistry(tmp_path), output_root=tmp_path / "output")

    assert toolset.specs
