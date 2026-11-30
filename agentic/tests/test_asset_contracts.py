"""Asset readiness acceptance at CLI and real runtime boundaries."""

import json
from pathlib import Path
import subprocess
import sys
import shutil

import pytest
import yaml
from PIL import Image

from agentic.app.main import build_runtime
from agentic.assets.registry import AssetRegistry, comfy_model_name
from agentic.runtime.contracts import GoalRequest


REPO = Path(__file__).resolve().parents[2]


def test_user_given_a_workflow_outside_the_package_root_when_it_is_materialized_then_it_resolves_to_its_source(
    tmp_path,
):
    """User Given a workflow stored beside the agentic package When its manifest is materialized Then it resolves to the source workflow file."""
    workflow_dir = tmp_path / "configs" / "workflow"
    workflow_dir.mkdir(parents=True)
    workflow_path = workflow_dir / "external-to-package.json"
    workflow_path.write_text("{}", encoding="utf-8")

    registry = AssetRegistry(tmp_path / "agentic", models_root=tmp_path)

    manifest = registry.get_manifest("external-to-package")

    assert registry.materialize_workflow(manifest) == workflow_path.resolve()


def test_user_given_workflow_metadata_is_updated_when_the_registry_refreshes(tmp_path):
    """User Given workflow metadata was loaded by a registry When its YAML file changes and the registry refreshes Then the refreshed manifest uses the new metadata."""
    workflow_dir = tmp_path / "configs" / "workflow"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "metadata-refresh.json").write_text("{}", encoding="utf-8")
    metadata_path = workflow_dir / "workflow_config.yaml"
    metadata_path.write_text(
        yaml.safe_dump(
            {
                "workflows": {
                    "metadata-refresh": {
                        "summary": "First contract",
                        "required_assets": [
                            {
                                "name": "first-model.safetensors",
                                "kind": "checkpoint",
                                "target_dir": "models/checkpoints",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    registry = AssetRegistry(tmp_path / "agentic", models_root=tmp_path / "assets")
    assert registry.get_manifest("metadata-refresh").summary == "First contract"

    metadata_path.write_text(
        yaml.safe_dump(
            {
                "workflows": {
                    "metadata-refresh": {
                        "summary": "Updated contract",
                        "required_assets": [
                            {
                                "name": "second-model.safetensors",
                                "kind": "checkpoint",
                                "target_dir": "models/checkpoints",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    registry.refresh()

    refreshed = registry.get_manifest("metadata-refresh")
    assert refreshed.summary == "Updated contract"
    assert refreshed.required_assets[0].name == "second-model.safetensors"


@pytest.mark.parametrize(
    "entrypoint", [("-m", "agentic.app.main"), ("run_media_interface.py",)]
)
def test_user_given_the_cli_when_viewing_help_then_only_implemented_asset_capabilities_are_advertised(
    entrypoint,
):
    """User Given a generation CLI When viewing help Then it does not promise automatic asset downloads that no runtime can execute."""
    result = subprocess.run(
        [sys.executable, *entrypoint, "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--auto-download-assets" not in result.stdout


def test_user_given_a_missing_model_when_the_goal_runs_then_readiness_explains_installation_and_no_media_is_generated(
    tmp_path,
):
    """User Given an image and a workflow with a missing model When its upscale goal runs Then it fails with an installation action and produces no generated media."""
    workflow_dir = tmp_path / "configs/workflow"
    shutil.copytree(REPO / "configs/workflow", workflow_dir)
    name = "upscale_acceptance"
    (workflow_dir / f"{name}.json").write_text(
        json.dumps({"1": {"class_type": "SaveImage", "inputs": {}}}),
        encoding="utf-8",
    )
    (workflow_dir / "workflow_config.yaml").write_text(
        yaml.safe_dump(
            {
                "workflows": {
                    name: {
                        "media_types": ["image_upscale"],
                        "required_assets": [
                            {
                                "name": "acceptance-model.safetensors",
                                "kind": "upscale_model",
                                "target_dir": "models/upscale_models",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    image = tmp_path / "source.png"
    Image.new("RGB", (320, 320), "green").save(image)
    output = tmp_path / "output"
    planner, runner, _ = build_runtime(
        tmp_path, output_root=output, models_root=tmp_path / "empty_models"
    )
    runner.portfolio_memory = None
    result = runner.run(
        planner.build_plan(
            GoalRequest(
                prompt="Enlarge the source image",
                media_type="image_upscale",
                constraints={"workflow_name": name, "input_image_path": str(image)},
            )
        )
    )
    assert result.status == "failed"
    readiness = result.state.node_outputs["asset-check"]
    assert "auto_download" not in readiness
    assert readiness["asset_status"][0]["status"] == "missing"
    assert readiness["asset_status"][0]["action"] == "manual_setup"
    assert any(
        "acceptance-model.safetensors" in log
        for record in result.records
        for log in record.logs
    )
    assert not any(
        path.suffix.lower() in {".png", ".mp4"} for path in output.rglob("*")
    )


def _family_asset_registry(tmp_path, models_root):
    workflow_dir = tmp_path / "configs" / "workflow"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "family-model.json").write_text("{}", encoding="utf-8")
    (workflow_dir / "workflow_config.yaml").write_text(
        yaml.safe_dump(
            {
                "workflows": {
                    "family-model": {
                        "required_assets": [
                            {
                                "name": "acme/acme-model.safetensors",
                                "kind": "diffusion_model",
                                "target_dir": "diffusion_models",
                                "expected_size": 4,
                            }
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return AssetRegistry(tmp_path / "agentic", models_root=models_root)


def test_user_given_a_model_in_its_family_folder_when_assets_are_checked_then_it_is_ready(tmp_path):
    """User Given a model stored under its family folder of the models root When the assets are checked Then it is ready, and a wrong-sized file is corrupt."""
    models = tmp_path / "models"
    model = models / "diffusion_models" / "acme" / "acme-model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"abcd")
    registry = _family_asset_registry(tmp_path, models)

    assert registry.ensure_workflow_ready("family-model")["asset_status"][0]["status"] == "ready"

    model.write_bytes(b"abc")
    assert registry.ensure_workflow_ready("family-model")["asset_status"][0]["status"] == "corrupt"


def test_user_given_no_models_root_when_assets_are_checked_then_every_asset_is_missing(tmp_path):
    """User Given no models root is configured When the assets are checked Then the asset is reported missing instead of searching elsewhere."""
    registry = _family_asset_registry(tmp_path, None)

    assert registry.ensure_workflow_ready("family-model")["asset_status"][0]["status"] == "missing"


def test_user_given_a_family_path_when_it_is_sent_to_comfyui_then_it_uses_windows_separators():
    """User Given a registry model path When it is sent to ComfyUI Then it matches the backslash name ComfyUI lists."""
    assert comfy_model_name("minimax/clip.gguf") == "minimax\\clip.gguf"
    assert comfy_model_name("qwen_image_vae.safetensors") == "qwen_image_vae.safetensors"
