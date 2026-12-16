import argparse
from pathlib import Path

import yaml

from agentic.app.main import _apply_series_look
from agentic.app.serial_look import serial_series_look

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KIRBY_CONFIG = PROJECT_ROOT.parent / "configs" / "characters" / "kirby.yaml"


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
