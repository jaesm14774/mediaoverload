"""Editorial rhythm contract: lulls are compressed, action keeps its time."""

import pytest

from agentic.editorial_pacing import (
    MAX_SPEED,
    MIN_SPEED,
    fit_speeds_to_minimum_duration,
    motion_pacing_speeds,
)


def _duration(durations, speeds):
    return sum(length / speed for length, speed in zip(durations, speeds))


def test_user_given_quiet_beats_around_an_action_peak_when_pacing_then_the_quiet_beats_play_faster_than_the_peak():
    """User Given a clip with quiet beats and one action burst When pace is decided Then the quiet beats are faster than the action."""
    speeds = motion_pacing_speeds([0.008, 0.012, 0.07, 0.01, 0.009])

    peak = speeds[2]
    assert all(speed > peak for index, speed in enumerate(speeds) if index != 2)
    assert min(speeds) >= MIN_SPEED and max(speeds) <= MAX_SPEED


def test_user_given_a_uniformly_quiet_clip_when_pacing_then_the_dead_time_is_compressed():
    """User Given a clip that is quiet throughout When pace is decided Then it plays clearly faster than real time instead of staying at 1x."""
    speeds = motion_pacing_speeds([0.007, 0.008, 0.007, 0.009])

    assert min(speeds) >= 1.4


def test_user_given_a_uniformly_energetic_clip_when_pacing_then_the_action_is_not_rushed():
    """User Given a clip that is action throughout When pace is decided Then it stays at real time."""
    speeds = motion_pacing_speeds([0.08, 0.09, 0.085, 0.08])

    assert all(speed == pytest.approx(1.0, abs=0.1) for speed in speeds)


def test_user_given_lively_beats_and_one_high_energy_spike_when_pacing_then_normal_action_beats_keep_real_time():
    """User Given a lively TV episode where one scene transition spikes high When pace is decided Then normal lively action beats stay at 1.0x instead of being fast-forwarded, while only genuinely quiet lulls tighten."""
    speeds = motion_pacing_speeds([0.045, 0.05, 0.14, 0.042, 0.01])

    assert speeds[0] == pytest.approx(1.0, abs=0.05)
    assert speeds[1] == pytest.approx(1.0, abs=0.05)
    assert speeds[2] == pytest.approx(1.0, abs=0.05)
    assert speeds[3] == pytest.approx(1.0, abs=0.05)
    assert speeds[4] > 1.3


def test_user_given_a_frozen_clip_when_pacing_then_the_original_timing_is_kept():
    """User Given a clip with no visible change When pace is decided Then there is nothing to re-time."""
    assert motion_pacing_speeds([0.0, 0.0, 0.0]) == [1.0, 1.0, 1.0]


def test_user_given_a_rhythmic_plan_shorter_than_the_minimum_when_fitting_then_the_result_reaches_the_minimum_and_keeps_the_rhythm():
    """User Given a paced plan shorter than the platform minimum When it is fitted Then it reaches the minimum and the quiet beats are still faster than the action."""
    durations = [2.0, 2.0, 2.0, 2.0, 2.04]
    speeds = motion_pacing_speeds([0.008, 0.012, 0.07, 0.01, 0.009])
    assert _duration(durations, speeds) < 10

    fitted = fit_speeds_to_minimum_duration(durations, speeds, minimum=10)

    assert _duration(durations, fitted) >= 10 - 0.05
    assert fitted[0] > fitted[2] and fitted[3] > fitted[2]
    assert min(fitted) >= MIN_SPEED


def test_user_given_a_plan_with_spare_length_when_fitting_then_the_speed_up_is_kept():
    """User Given a quiet 15 s clip and a 10 s minimum When it is fitted Then the output is clearly shorter than the source."""
    durations = [3.0] * 5
    speeds = motion_pacing_speeds([0.008, 0.009, 0.007, 0.01, 0.008])

    fitted = fit_speeds_to_minimum_duration(durations, speeds, minimum=10)

    assert 10 - 0.05 <= _duration(durations, fitted) < 13


def test_user_given_a_short_quiet_clip_when_fitting_then_it_gets_as_close_to_the_minimum_as_the_slowest_allowed_speed_permits():
    """User Given a quiet 8 s clip and a 10 s minimum When it is fitted Then it is at least as long as the unfitted source and never plays slower than the slowest allowed speed."""
    durations = [2.0] * 4
    speeds = motion_pacing_speeds([0.007, 0.008, 0.007, 0.009])

    fitted = fit_speeds_to_minimum_duration(durations, speeds, minimum=10)

    assert _duration(durations, fitted) >= 8 - 0.05
    assert min(fitted) >= MIN_SPEED
