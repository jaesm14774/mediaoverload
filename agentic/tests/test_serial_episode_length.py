import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml

from agentic.app.main import _apply_series_look
from agentic.app.serial_look import serial_series_look
from agentic.assets.registry import AssetRegistry
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.planner import TaskPlanner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KIRBY_CONFIG = PROJECT_ROOT.parent / "configs" / "characters" / "kirby.yaml"


def _planned_segments(duration_seconds: int) -> list[str]:
    return sorted(
        node.node_id
        for node in _plan(duration_seconds).nodes
        if node.node_id.startswith("segment-review-")
    )


def _plan(duration_seconds: int):
    planner = TaskPlanner(
        asset_registry=AssetRegistry(PROJECT_ROOT, models_root=PROJECT_ROOT)
    )
    with TemporaryDirectory() as temporary:
        identity = Path(temporary) / "identity.png"
        identity.write_bytes(b"identity")
        goal = GoalRequest(
            prompt="Kirby follows a hum into a cave",
            media_type="long_video",
            duration_seconds=duration_seconds,
            style="watercolor",
            constraints={
                "serial_mode": True,
                "series_id": "kirby-drama",
                "character": "Kirby",
                "reference_manifest": [
                    {"path": str(identity), "type": "image", "role": "subject"}
                ],
                "longvideo_review_policy": "every_segment",
                "require_human_review": True,
            },
        )
        return planner.build_plan(goal)


@pytest.mark.parametrize(
    ("duration_seconds", "clips"), [(15, 1), (30, 2), (45, 3)]
)
def test_user_given_a_short_episode_when_it_is_planned_then_every_clip_is_fifteen_seconds_and_carries_one_beat(
    duration_seconds, clips
):
    """User Given a 15-45 second episode When it is planned Then it is cut into fifteen-second clips (360 frames), halving continuation seams on a 30-second episode."""
    plan = _plan(duration_seconds)

    assert len(_planned_segments(duration_seconds)) == clips
    assert plan.metadata["segment_count"] == clips
    render_lengths = {
        node.inputs["length"]
        for node in plan.nodes
        if node.node_id.startswith("segment-video-")
    }
    assert render_lengths == {360}


def test_user_given_a_ref2va_serial_episode_when_it_is_planned_then_segment_one_uses_q4_text_encoder():
    """User Given a serial episode that uses Ref2VA for segment 1 When it is planned Then segment 1 defaults to the q4 text encoder instead of the degraded q2 quantization."""
    plan = _plan(30)
    first_video = next(node for node in plan.nodes if node.node_id == "segment-video-01")
    assert first_video.inputs["model_profile"] == "q4"


def test_user_given_episode_one_with_opening_keyframe_when_it_is_planned_then_krea2_opening_keyframe_feeds_fasth3_i2va_across_all_segments():
    """User Given a solo episode 1 configured to open from a reviewed Krea2 keyframe When it is planned Then Krea2 generates six opening candidates for Discord selection and every segment runs FastH3 I2VA."""
    planner = TaskPlanner(
        asset_registry=AssetRegistry(PROJECT_ROOT, models_root=PROJECT_ROOT)
    )
    with TemporaryDirectory() as temporary:
        identity = Path(temporary) / "identity.png"
        identity.write_bytes(b"identity")
        goal = GoalRequest(
            prompt="Kirby chases a runaway balloon across a sunny meadow",
            media_type="long_video",
            duration_seconds=30,
            style="watercolor",
            constraints={
                "serial_mode": True,
                "serial_opening_keyframe": True,
                "series_id": "kirby-drama",
                "character": "Kirby",
                "reference_manifest": [
                    {"path": str(identity), "type": "image", "role": "subject"}
                ],
                "longvideo_review_policy": "every_segment",
                "require_human_review": True,
            },
        )
        plan = planner.build_plan(goal)

    by_id = {node.node_id: node for node in plan.nodes}
    assert plan.metadata["recipe_sequence"] == ["anchor_first", "anchor_first"]
    assert "opening-frame-prompt-variants" in by_id
    assert "opening-keyframe" in by_id
    assert "opening-frame-review" in by_id
    assert by_id["opening-keyframe"].inputs["image_count"] == 6
    assert by_id["opening-frame-review"].inputs["require_human_review"] is True
    assert by_id["segment-video-01"].inputs["recipe"] == "anchor_first"
    assert by_id["segment-video-01"].inputs["workflow_name"] == "minimax_h3_i2va"
    assert by_id["segment-video-01"].inputs["anchor_nodes"]["first"] == "opening-frame-review"
    assert by_id["segment-h3-prompt-01"].inputs["anchor_nodes"]["first"] == "opening-frame-review"
    assert by_id["segment-video-02"].inputs["anchor_nodes"]["first"] == "segment-tail-01"


def test_user_given_solo_episode_with_master_identity_reference_when_planned_then_flux_klein_anchors_style_locked_opening_keyframe_for_fasth3_i2va():
    """User Given any solo episode with an approved master protagonist identity image When it is planned Then FLUX 3 Image Klein generates six style-locked opening candidates anchored on that identity image for Discord selection, and every segment runs FastH3 I2VA."""
    planner = TaskPlanner(
        asset_registry=AssetRegistry(PROJECT_ROOT, models_root=PROJECT_ROOT)
    )
    with TemporaryDirectory() as temporary:
        prior_tail = Path(temporary) / "ep1_tail.png"
        prior_tail.write_bytes(b"tail-frame")
        identity = Path(temporary) / "identity.png"
        identity.write_bytes(b"identity")
        goal = GoalRequest(
            prompt="Kirby steers the soaring red rocket past the cloud ridge toward the glowing lighthouse",
            media_type="long_video",
            duration_seconds=30,
            style="storybook",
            constraints={
                "serial_mode": True,
                "serial_episode_number": 2,
                "serial_opening_keyframe": True,
                "serial_opening_reference_image": str(identity),
                "series_id": "kirby-rocket",
                "character": "Kirby",
                "reference_manifest": [
                    {"path": str(prior_tail), "type": "image", "role": "continuation"},
                    {"path": str(identity), "type": "image", "role": "identity"},
                ],
                "longvideo_review_policy": "every_segment",
                "require_human_review": True,
            },
        )
        plan = planner.build_plan(goal)

    by_id = {node.node_id: node for node in plan.nodes}
    assert plan.metadata["recipe_sequence"] == ["anchor_first", "anchor_first"]
    assert "segment-reference-check-01" not in by_id
    assert by_id["opening-image-asset-check"].inputs["workflow_name"] == "flux3_image_klein_img2img"
    assert by_id["opening-keyframe"].inputs["workflow_name"] == "flux3_image_klein_img2img"
    assert by_id["opening-keyframe"].inputs["reference_image_path"] == str(identity)
    assert by_id["opening-keyframe"].inputs["image_count"] == 6
    assert by_id["opening-frame-review"].inputs["require_human_review"] is True
    assert by_id["segment-video-01"].inputs["recipe"] == "anchor_first"
    assert by_id["segment-video-01"].inputs["workflow_name"] == "minimax_h3_i2va"
    assert by_id["segment-video-01"].inputs["anchor_nodes"]["first"] == "opening-frame-review"
    assert by_id["segment-h3-prompt-01"].inputs["anchor_nodes"]["first"] == "opening-frame-review"
    assert by_id["segment-video-02"].inputs["anchor_nodes"]["first"] == "segment-tail-01"


def test_user_given_a_series_when_any_episode_runs_then_it_uses_the_same_look_the_references_were_made_in(tmp_path):
    """User Given a series whose references were made in its locked look When one of its episodes runs Then the episode's style and canvas are that same look."""
    generation = yaml.safe_load(KIRBY_CONFIG.read_text(encoding="utf-8"))["generation"]
    args = argparse.Namespace(character="Kirby", character_config=str(KIRBY_CONFIG))

    _apply_series_look(args, {"series_id": "auto-kirby-series-7"}, tmp_path)

    look = serial_series_look(generation, "auto-kirby-series-7", output_root=tmp_path)
    assert args.style == look["style"]["label"]
    assert (args.width, args.height) == (look["canvas"]["width"], look["canvas"]["height"])
    assert args.serial_style_profile == look["style"]


def test_user_given_solo_episode_two_with_prior_ending_frame_when_resolving_opening_reference_then_prior_tail_anchors_visual_continuity(tmp_path):
    """User Given a solo series with an approved master identity image and a real Episode 1 ending frame When Episode 1 and Episode 2 resolve their opening keyframe references Then Episode 1 anchors on the master identity image while Episode 2+ anchors on Episode N-1's real ending frame so setting, lighting, and props continue seamlessly."""
    from agentic.runtime.serial_video import resolve_serial_opening_reference

    identity = tmp_path / "kirby_identity.png"
    identity.write_bytes(b"identity")
    prior_tail = tmp_path / "ep1_tail.png"
    prior_tail.write_bytes(b"ep1-tail")
    manifest = [{"path": str(identity), "type": "image", "role": "identity"}]

    ref1, mode1 = resolve_serial_opening_reference(
        episode_number=1,
        serial_cast="",
        reference_manifest=manifest,
        prior_ending_frame=str(prior_tail),
    )
    assert (ref1, mode1) == (str(identity), "identity")

    ref2, mode2 = resolve_serial_opening_reference(
        episode_number=2,
        serial_cast="",
        reference_manifest=manifest,
        prior_ending_frame=str(prior_tail),
    )
    assert (ref2, mode2) == (str(prior_tail), "prior_episode_tail")

    # Missing prior tail falls back cleanly to master identity.
    ref_missing, mode_missing = resolve_serial_opening_reference(
        episode_number=2,
        serial_cast="",
        reference_manifest=manifest,
        prior_ending_frame=str(tmp_path / "missing.png"),
    )
    assert (ref_missing, mode_missing) == (str(identity), "identity")

    # Multi-character episode uses Ref2VA, not solo opening keyframe.
    ref_cast, mode_cast = resolve_serial_opening_reference(
        episode_number=2,
        serial_cast="- Momo：橘色小貓",
        reference_manifest=manifest,
        prior_ending_frame=str(prior_tail),
    )
    assert (ref_cast, mode_cast) == ("", "")


def test_user_given_solo_episode_two_with_prior_episode_tail_mode_when_planned_then_flux_klein_receives_tail_and_continuity_mode():
    """User Given Episode 2+ planned with prior_episode_tail opening continuity When the execution plan is built Then opening-keyframe passes the prior episode's tail frame and reference_mode='prior_episode_tail' to FLUX 3 Image Klein."""
    planner = TaskPlanner(
        asset_registry=AssetRegistry(PROJECT_ROOT, models_root=PROJECT_ROOT)
    )
    with TemporaryDirectory() as temporary:
        prior_tail = Path(temporary) / "ep1_tail.png"
        prior_tail.write_bytes(b"tail-frame")
        identity = Path(temporary) / "identity.png"
        identity.write_bytes(b"identity")
        goal = GoalRequest(
            prompt="Kirby opens the gate right beside him",
            media_type="long_video",
            duration_seconds=30,
            style="storybook",
            constraints={
                "serial_mode": True,
                "serial_episode_number": 2,
                "serial_opening_keyframe": True,
                "serial_opening_reference_image": str(prior_tail),
                "serial_opening_reference_mode": "prior_episode_tail",
                "series_id": "kirby-garden",
                "character": "Kirby",
                "reference_manifest": [
                    {"path": str(prior_tail), "type": "image", "role": "continuation"},
                    {"path": str(identity), "type": "image", "role": "identity"},
                ],
                "longvideo_review_policy": "every_segment",
                "require_human_review": True,
            },
        )
        plan = planner.build_plan(goal)

    by_id = {node.node_id: node for node in plan.nodes}
    assert by_id["opening-keyframe"].inputs["workflow_name"] == "flux3_image_klein_img2img"
    assert by_id["opening-keyframe"].inputs["reference_image_path"] == str(prior_tail)
    assert by_id["opening-keyframe"].inputs["reference_mode"] == "prior_episode_tail"
