from __future__ import annotations

MIN_SPEED = 0.5
MAX_SPEED = 2.0
# Playback speed of a beat with no action. The busiest beat keeps 1x.
HOLD_SPEED = 1.8
# Motion energy (mean frame difference, 0-1) that counts as action by itself, so a
# clip that is quiet throughout is still compressed instead of being stretched
# against its own peak.
ACTION_REFERENCE = 0.04
# Below this the picture is frozen and re-timing would only re-encode it.
FROZEN_MOTION = 0.002


def motion_pacing_speeds(scores: list[float]) -> list[float]:
    """Give quiet beats more speed and let the action keep its time."""
    if not scores:
        return []
    peak = max(scores)
    if peak < FROZEN_MOTION:
        return [1.0] * len(scores)
    # Any beat already at or above ACTION_REFERENCE is active action and plays at 1.0x
    # so one high-energy cut or burst never fast-forwards normal lively scenes.
    return [
        HOLD_SPEED - (HOLD_SPEED - 1.0) * min(1.0, score / ACTION_REFERENCE)
        for score in scores
    ]


def fit_speeds_to_minimum_duration(
    durations: list[float],
    speeds: list[float],
    minimum: float,
) -> list[float]:
    """Scale every speed by one factor so the paced video reaches the minimum.

    One factor keeps the ratio between quiet and busy beats, so the rhythm
    survives; the action beat slows below 1x to pay for the faster lulls. No speed
    goes below MIN_SPEED, so a very short quiet source may still end under the minimum.
    """
    planned = sum(length / speed for length, speed in zip(durations, speeds))
    if planned <= 0 or planned >= minimum:
        return list(speeds)
    scale = planned / minimum
    return [max(MIN_SPEED, speed * scale) for speed in speeds]
