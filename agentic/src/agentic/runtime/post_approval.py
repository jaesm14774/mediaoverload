"""Swap a Discord-approved video for a higher-resolution copy before publishing.

The reviewer approves a draft (for example Google Flow's 360p). An operator-supplied
command then builds the upgraded file, and only that file moves on to publishing.
The command runs as an argv list, never through a shell, and receives
``--input <approved video> --output <path to create>``. Every failure raises
``PostApprovalError``; the caller must not fall back to the approved draft.
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from agentic.tools.ffmpeg_adapter import FFmpegAdapter

DEFAULT_POST_APPROVAL_TIMEOUT_SECONDS = 1800
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
MAX_DURATION_DRIFT_SECONDS = 0.1
MAX_ASPECT_DRIFT = 0.01


class PostApprovalError(RuntimeError):
    """The approved video could not be replaced, so nothing may be published."""


def replace_approved_video(
    approved_path: str,
    command: Sequence[str],
    work_root: Path,
    timeout_seconds: int = DEFAULT_POST_APPROVAL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    source = Path(approved_path).resolve()
    if source.suffix.lower() not in VIDEO_EXTENSIONS or not source.is_file():
        raise PostApprovalError(f"The approved media is not an existing video file: {source}")
    argv = [str(part) for part in command]
    if not argv:
        raise PostApprovalError("The post-approval command is empty.")

    source_hash = _sha256(source)
    work_root.mkdir(parents=True, exist_ok=True)
    # A fresh directory per run, so a leftover file can never pass as this run's output.
    target = Path(tempfile.mkdtemp(prefix="run_", dir=work_root)).resolve() / f"{source.stem}_upgraded{source.suffix}"
    log_path = target.with_name("command.log")
    try:
        with log_path.open("wb") as log:
            completed = subprocess.run(
                [*argv, "--input", str(source), "--output", str(target)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise PostApprovalError(
            f"The post-approval command ran longer than {timeout_seconds}s. Log: {log_path}"
        ) from exc
    except OSError as exc:
        raise PostApprovalError(f"The post-approval command could not start: {exc}") from exc
    if completed.returncode != 0:
        raise PostApprovalError(
            f"The post-approval command exited with code {completed.returncode}. Log: {log_path}"
        )
    if not target.is_file() or target.stat().st_size == 0:
        raise PostApprovalError(f"The post-approval command did not create {target}. Log: {log_path}")
    if _sha256(source) != source_hash:
        raise PostApprovalError("The post-approval command changed the approved file.")
    replacement_hash = _sha256(target)
    if replacement_hash == source_hash:
        raise PostApprovalError("The replacement is byte-identical to the approved draft.")

    before = _probe(source)
    after = _probe(target)
    _check_replacement(before, after)
    return {
        "approved_path": str(source),
        "approved_sha256": source_hash,
        "approved_probe": before,
        "replacement_path": str(target),
        "replacement_sha256": replacement_hash,
        "replacement_probe": after,
        "command": argv,
        "log_path": str(log_path),
    }


def _check_replacement(before: dict[str, Any], after: dict[str, Any]) -> None:
    width, height = before["width"], before["height"]
    new_width, new_height = after["width"], after["height"]
    if min(width, height, new_width, new_height) <= 0:
        raise PostApprovalError("Could not read the video size of the draft or the replacement.")
    if new_width * new_height <= width * height:
        raise PostApprovalError(
            f"The replacement is not higher resolution: {new_width}x{new_height} vs {width}x{height}."
        )
    if abs((new_width / new_height) / (width / height) - 1) > MAX_ASPECT_DRIFT:
        raise PostApprovalError(
            f"The replacement changed the aspect ratio: {new_width}x{new_height} vs {width}x{height}."
        )
    if before["duration"] <= 0 or abs(after["duration"] - before["duration"]) > MAX_DURATION_DRIFT_SECONDS:
        raise PostApprovalError(
            f"The replacement changed the duration: {after['duration']:.3f}s vs {before['duration']:.3f}s."
        )
    if before["has_audio"] and not after["has_audio"]:
        raise PostApprovalError("The replacement lost the audio track.")


def _probe(path: Path) -> dict[str, Any]:
    try:
        probe = FFmpegAdapter().probe_media(str(path))
    except Exception as exc:
        raise PostApprovalError(f"Could not probe {path}: {exc}") from exc
    if not probe.get("has_video"):
        raise PostApprovalError(f"No video stream in {path}")
    return {
        "width": int(probe.get("width") or 0),
        "height": int(probe.get("height") or 0),
        "duration": float(probe.get("duration") or 0.0),
        "has_audio": bool(probe.get("has_audio")),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
