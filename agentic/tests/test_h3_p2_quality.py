from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentic.runtime.h3_modes import validate_h3_payload
from agentic.tools.media_services import MediaServiceTools


def test_user_given_frame_inputs_that_do_not_fit_the_mode_when_validated_then_they_are_refused() -> None:
    """User Given inputs meant for another H3 mode, or a first-and-last-frame request with neither frame, When the request is validated, Then it is refused before rendering."""
    wrong = [
        ("l2va", {"image_path": "opening.png", "last_image_path": "landing.png"}),
        ("i2va", {"image_path": "opening.png", "last_image_path": "landing.png"}),
        ("ref2va", {"reference_manifest": [{"type": "image", "path": "a.png"}], "reference_audio_paths": ["voice.wav"]}),
        ("fl2va", {}),
    ]
    for mode, payload in wrong:
        with pytest.raises(ValueError):
            validate_h3_payload(mode, payload)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
def test_user_given_a_clip_without_sound_when_it_is_checked_then_the_missing_audio_is_rejected(tmp_path: Path) -> None:
    """User Given a video with no audio stream, When quality is checked with sound required, Then it fails and says the audio is missing."""
    clip = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=24:d=10",
         "-c:v", "libx264", "-preset", "ultrafast", str(clip)],
        check=True,
    )

    result = MediaServiceTools(tmp_path).video_qa(
        {"video_path": str(clip), "target_duration": 10.0, "require_audio": True, "require_stereo_audio": True}
    )

    assert not result["passed"]
    assert "audio stream is required but missing" in result["errors"]
