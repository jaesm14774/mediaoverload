"""Acceptance tests for serial-video selection in the existing MediaOverload CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import run_media_interface
from agentic.app.character_requests import (
    CharacterGenerationOptions,
    CharacterReviewOptions,
    CharacterWorkflowRequest,
)
from agentic.app.serial_video_dispatch import dispatch_serial_video_request


def _write_config(
    path: Path,
    *,
    episodes_per_run: int = 2,
    weighted_serial_only: bool = False,
    style_model: str = "krea2",
) -> Path:
    generation = {
        "output_dir": "output",
        "creative_profile": {
            "canvas": {
                "mode": "random",
                "random_weights": {"square_1_1": 1},
                "profiles": {
                    "square_1_1": {"aspect_ratio": "1:1", "width": 512, "height": 512}
                },
            },
            "style": {"mode": "random", "model": style_model},
        },
        "serial_video": {
            "enabled": True,
            "default_duration_seconds": 30,
            "episodes_per_run": episodes_per_run,
            "discord_review_timeout_seconds": 720,
            "identity_references": ["assets/kirby_identity.png"],
            "hashtags": ["#Kirby", "#連載"],
        },
    }
    if weighted_serial_only:
        generation["generation_type_weights"] = {"serial_video": 1}
        generation["routing_overrides"] = {"strategy_candidates": ["serial_video"]}
    path.write_text(
        yaml.safe_dump(
            {
                "character": {"name": "Kirby"},
                "generation": generation,
                "social_media": {
                    "platforms": {
                        "instagram_graph": {"enabled": True},
                        "facebook": {"enabled": True},
                        "threads": {"enabled": True},
                        "youtube": {"enabled": True},
                    },
                    "default_hashtags": ["#MediaOverload"],
                },
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


class SerialRunnerBoundary:
    """Captures the serial CLI contract without invoking external media providers."""

    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        result: dict[str, object] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call
        self.result = result if result is not None else {"status": "success"}

    def __call__(self, argv: list[str]) -> dict[str, object] | None:
        self.calls.append(argv)
        if self.fail_on_call == len(self.calls):
            raise SystemExit(3)
        return self.result


def test_user_given_serial_video_is_selected_when_interface_runs_then_yaml_defaults_reach_the_serial_runner(tmp_path, capsys):
    """User Given the creator selects serial_video in the existing interface When YAML enables the strategy Then YAML defaults route to the serial runner and do not invoke the ordinary workflow."""
    config_path = _write_config(tmp_path / "kirby.yaml")
    serial = SerialRunnerBoundary()

    run_media_interface.main(
        ["--config", str(config_path), "--generation-type", "serial_video"],
        serial_runner=serial,
    )

    assert len(serial.calls) == 2
    first = serial.calls[0]
    assert "--serial-auto-next" in first
    assert "--serial-mode" in first
    assert "--execute" in first
    assert "--character" in first and first[first.index("--character") + 1] == "Kirby"
    assert "--duration-seconds" in first and first[first.index("--duration-seconds") + 1] == "30"
    # The look belongs to the series, so no run-level style or canvas travels in the arguments.
    assert "--style" not in first
    assert "--width" not in first and "--height" not in first
    assert "--discord-review-timeout-seconds" in first
    assert "--serial-character-reference" in first
    assert first[first.index("--character-config") + 1] == str(config_path.resolve())
    assert "--platform" not in first
    assert "--hashtag" in first
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "success"
    assert result["episodes_started"] == 2


@pytest.mark.parametrize("seconds", [60, 35, 10])
def test_user_given_an_episode_that_is_not_one_to_three_whole_fifteen_second_clips_when_serial_video_is_requested_then_it_is_refused_before_any_episode_runs(tmp_path, seconds):
    """User Given a series made of whole 15-second clips up to 45 seconds When an invalid episode length is requested Then the request is refused with the reason and no episode starts."""
    config_path = _write_config(tmp_path / "kirby.yaml")
    serial = SerialRunnerBoundary()
    request = CharacterWorkflowRequest(
        repo_root=tmp_path,
        config_path=config_path,
        generation=CharacterGenerationOptions(prompt="A firefly finds a way home.", duration_seconds=seconds),
        review=CharacterReviewOptions(dry_run_publish=True),
    )

    with pytest.raises(ValueError, match="whole 15 second clips"):
        dispatch_serial_video_request(request, serial_runner=serial)

    assert serial.calls == []


@pytest.mark.parametrize("seconds", [15, 30, 45])
def test_user_given_an_episode_of_whole_fifteen_second_clips_within_forty_five_seconds_when_serial_video_is_requested_then_it_starts(tmp_path, seconds):
    """User Given a 15, 30 or 45 second episode When serial video is requested Then the episode starts at that length."""
    config_path = _write_config(tmp_path / "kirby.yaml", episodes_per_run=1)
    serial = SerialRunnerBoundary()
    request = CharacterWorkflowRequest(
        repo_root=tmp_path,
        config_path=config_path,
        generation=CharacterGenerationOptions(prompt="A firefly finds a way home.", duration_seconds=seconds),
        review=CharacterReviewOptions(dry_run_publish=True),
    )

    dispatch_serial_video_request(request, serial_runner=serial)

    assert len(serial.calls) == 1
    argv = serial.calls[0]
    assert argv[argv.index("--duration-seconds") + 1] == str(seconds)


def test_user_given_a_character_config_naming_a_model_without_a_style_file_when_serial_video_starts_then_it_fails_before_any_episode_runs(tmp_path):
    """User Given a serial character config whose model has no style file in configs/styles When serial_video is selected Then the run stops naming the model before the serial runner starts any review."""
    config_path = _write_config(tmp_path / "kirby.yaml", style_model="no-such-model")
    serial = SerialRunnerBoundary()

    with pytest.raises(ValueError, match="no-such-model"):
        run_media_interface.main(
            ["--config", str(config_path), "--generation-type", "serial_video"],
            serial_runner=serial,
        )

    assert serial.calls == []


def test_user_given_new_series_reaches_story_review_when_direct_serial_cli_runs_then_no_episode_starts(tmp_path, capsys):
    """User Given auto-next chooses a new series When the direct serial CLI reaches story review Then it returns the onboarding draft and does not start another episode."""
    config_path = _write_config(tmp_path / "kirby.yaml", episodes_per_run=2)
    serial = SerialRunnerBoundary(
        result={
            "status": "success",
            "workflow_stage": "story_onboarding",
            "onboarding_stage": "story_draft",
            "automation_mode": "new",
            "series_id": "auto-kirby-123456789abc",
            "story_plan_id": "a" * 32,
        }
    )

    run_media_interface.main(
        ["--config", str(config_path), "--generation-type", "serial_video"],
        serial_runner=serial,
    )

    result = json.loads(capsys.readouterr().out)
    assert len(serial.calls) == 1
    assert result["episodes_started"] == 0
    assert result["onboarding_stage"] == "story_draft"
    assert result["onboarding_series_id"] == "auto-kirby-123456789abc"
    assert result["story_plan_id"] == "a" * 32


def test_user_given_cli_overrides_and_an_episode_limit_when_serial_video_runs_then_only_the_first_episode_uses_the_supplied_story(tmp_path):
    """User Given explicit duration, story, topic, output, and episode-count choices When serial_video runs Then overrides are honored and later episodes return to automatic idea generation."""
    config_path = _write_config(tmp_path / "kirby.yaml", episodes_per_run=1)
    serial = SerialRunnerBoundary()
    output_dir = tmp_path / "renders"

    run_media_interface.main(
        [
            "--config", str(config_path),
            "--generation-type", "serial_video",
            "--duration-seconds", "30",
            "--serial-episodes", "3",
            "--prompt", "A new firefly adventure",
            "--episode-topic", "火螢的新冒險",
            "--publish-platform", "youtube",
            "--output-dir", str(output_dir),
            "--dry-run-publish",
        ],
        serial_runner=serial,
    )

    assert len(serial.calls) == 3
    first, second, third = serial.calls
    assert first[first.index("--duration-seconds") + 1] == "30"
    assert first[first.index("--goal") + 1] == "A new firefly adventure"
    assert first[first.index("--episode-topic") + 1] == "火螢的新冒險"
    assert first[first.index("--output-dir") + 1] == str(output_dir)
    assert first.count("--platform") == 1
    assert first[first.index("--platform") + 1] == "youtube"
    assert "--dry-run-publish" in first
    for later in (second, third):
        assert "--goal" not in later
        assert "--episode-topic" not in later


def test_user_given_a_discord_failure_during_a_multi_episode_run_when_the_interface_invokes_serial_generation_then_it_stops_before_another_episode(tmp_path):
    """User Given a multi-episode serial request When a Discord-gated serial run fails Then the existing interface propagates failure and starts no later episode."""
    config_path = _write_config(tmp_path / "kirby.yaml", episodes_per_run=4)
    serial = SerialRunnerBoundary(fail_on_call=1)

    with pytest.raises(SystemExit) as failure:
        run_media_interface.main(
            ["--config", str(config_path), "--generation-type", "serial_video"],
            serial_runner=serial,
        )

    assert failure.value.code == 3
    assert len(serial.calls) == 1
