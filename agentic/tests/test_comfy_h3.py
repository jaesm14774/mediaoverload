"""H3 input and delivery contracts; real GPU acceptance runs separately."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from PIL import Image

from agentic.assets.registry import AssetRegistry
from agentic.runtime.h3_modes import mode_contract
from agentic.tools.comfyui.h3 import ComfyH3Toolset, build_h3_workflow, deliver_video

REPO = Path(__file__).resolve().parents[2]


def test_user_given_ref2va_when_a_different_step_count_is_requested_then_it_is_rejected(tmp_path: Path):
    """User Given the 8-step distilled Ref2VA route When another step count is requested Then the request is rejected instead of silently degrading quality."""
    registry = AssetRegistry(REPO)
    template = registry.load_workflow_template(registry.get_manifest(mode_contract("ref2va").workflow_name))
    reference = tmp_path / "reference.png"
    Image.new("RGB", (512, 640), "pink").save(reference)
    base = {"prompt": "A hero naps.", "reference_image_paths": [str(reference)]}
    for steps in (16, 20):
        with pytest.raises(ValueError, match="distilled"):
            build_h3_workflow(template, "ref2va", {**base, "steps": steps})
    for profile in ("q4", "q2"):
        graph, _ = build_h3_workflow(template, "ref2va", {**base, "steps": 8, "model_profile": profile})
        assert graph["7"]["inputs"]["steps"] == 8


@pytest.mark.parametrize("mode", ["t2va", "i2va", "fl2va", "l2va"])
def test_user_given_a_distilled_h3_mode_when_a_different_step_count_or_profile_is_requested_then_it_is_rejected(
    tmp_path: Path, mode: str
):
    """User Given the 8-step distilled H3 route When another step count or a GGUF profile is requested Then the request is rejected instead of silently degrading quality."""
    registry = AssetRegistry(REPO)
    template = registry.load_workflow_template(registry.get_manifest(mode_contract(mode).workflow_name))
    frame = tmp_path / "frame.png"
    Image.new("RGB", (608, 352), "green").save(frame)
    base = {"prompt": "A hero jumps.", "image_path": str(frame), "last_image_path": str(frame)}
    base = {key: value for key, value in base.items()
            if (key == "prompt") or (key == "image_path" and mode in {"i2va", "fl2va"})
            or (key == "last_image_path" and mode in {"l2va", "fl2va"})}
    for override in ({"steps": 16}, {"model_profile": "q4"}):
        with pytest.raises(ValueError, match="distilled"):
            build_h3_workflow(template, mode, {**base, **override})
    graph, _ = build_h3_workflow(template, mode, {**base, "steps": 8})
    assert graph["7"]["inputs"]["steps"] == 8


def test_user_given_a_reference_file_without_video_when_preparing_ref2va_then_it_is_rejected(tmp_path: Path):
    """User Given an audio-only reference file When preparing a Ref2VA request Then the file is rejected before ComfyUI submission."""
    audio = tmp_path / "motion.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:a", "aac", str(audio)],
        check=True,
        capture_output=True,
    )
    registry = AssetRegistry(REPO)
    manifest = registry.get_manifest(mode_contract("ref2va").workflow_name)

    with pytest.raises(ValueError, match="not readable media"):
        build_h3_workflow(
            registry.load_workflow_template(manifest),
            "ref2va",
            {"prompt": "A dancer turns slowly.", "reference_video_paths": [str(audio)]},
        )


@pytest.mark.parametrize("mode,payload", [
    ("i2va", {}), ("fl2va", {}), ("l2va", {}), ("ref2va", {}),
    ("t2va", {"image_path": "forbidden.png"}),
    ("t2va", {"prompt": {"description": "A hero jumps."}}),
    ("ref2va", {"model_profile": "unknown", "reference_image_paths": ["missing.png"]}),
    ("t2va", {"fps": 30}), ("t2va", {"length": 500}),
])
def test_user_given_an_invalid_render_request_when_called_then_it_fails_before_gpu_submission(tmp_path: Path, mode: str, payload: dict):
    """User Given missing conditioning or unsupported settings When the H3 tool is called Then it rejects the request before reaching the GPU service."""
    tool = ComfyH3Toolset(AssetRegistry(REPO), tmp_path, comfy_port=1)
    with pytest.raises(ValueError):
        tool.execute({"workflow_name": mode_contract(mode).workflow_name, "run_dir": str(tmp_path),
                      "prompt": "A hero jumps.", **payload})


def test_user_given_missing_models_when_rendering_then_no_media_is_fabricated(tmp_path: Path):
    """User Given missing model assets When rendering Then an actionable asset error is returned and no video is fabricated."""
    tool = ComfyH3Toolset(AssetRegistry(REPO, models_root=tmp_path / "missing"), tmp_path, comfy_port=1)
    with pytest.raises(RuntimeError, match="assets missing or corrupt"):
        tool.execute({"workflow_name": mode_contract("t2va").workflow_name,
                      "run_dir": str(tmp_path), "prompt": "A hero jumps."})
    assert not list(tmp_path.rglob("*.mp4"))


@pytest.mark.parametrize("video_count", [0, 5, 2.5, True, "invalid"])
def test_user_given_an_invalid_h3_video_count_when_the_tool_is_called_then_it_fails_before_asset_readiness(
    tmp_path: Path,
    video_count: object,
):
    """User Given an invalid H3 candidate count When the tool is called Then it rejects the count before checking model assets."""
    tool = ComfyH3Toolset(
        AssetRegistry(REPO, models_root=tmp_path / "missing"),
        tmp_path,
        comfy_port=1,
    )
    run_dir = tmp_path / "run"

    with pytest.raises(ValueError, match="video_count must"):
        tool.execute(
            {
                "workflow_name": mode_contract("t2va").workflow_name,
                "run_dir": str(run_dir),
                "prompt": "A hero jumps.",
                "video_count": video_count,
            }
        )

    assert not run_dir.exists()


def test_user_given_an_unaligned_delivery_when_exported_then_both_anchors_canvas_duration_and_audio_are_kept(tmp_path: Path):
    """User Given a real native MP4 with a distinct last frame When exported to the requested grid Then the last anchor, exact canvas, frame count and stereo audio are preserved."""
    source, target = tmp_path / "native.mp4", tmp_path / "delivered.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:size=608x352:rate=24:duration=5.125",
                    "-f", "lavfi", "-i", "color=c=blue:size=608x352:rate=24:duration=0.04166667",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000", "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a", "-t", str(124 / 24),
                    "-ac", "2", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(source)], check=True, capture_output=True)
    requested = {"width": 640, "height": 360, "length": 120, "fps": 24}
    actual = deliver_video(source, target, requested)
    assert {key: actual[key] for key in requested} == requested
    assert actual["audio"]["channels"] == 2
    assert actual["duration_seconds"] == pytest.approx(120 / 24, abs=1 / 24)
    frame = tmp_path / "last.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(target), "-vf", "select=eq(n\\,119)",
                    "-frames:v", "1", str(frame)], check=True, capture_output=True)
    red, green, blue = Image.open(frame).convert("RGB").getpixel((320, 180))
    assert blue > red + green
