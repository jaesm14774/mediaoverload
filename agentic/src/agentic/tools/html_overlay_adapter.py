from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from agentic.tools.ffmpeg_adapter import FFmpegAdapter
from agentic.tools.frame_renderer import HtmlFrameRenderer
from agentic.tools.motion_graphics_adapter import MotionGraphicsAdapter


class HtmlOverlayAdapter:
    """Lay a deterministic HTML page (code as frame) over a video, keeping its size, timing and audio."""

    def __init__(self, ffmpeg: FFmpegAdapter | None = None) -> None:
        self.ffmpeg = ffmpeg or FFmpegAdapter()

    def compose(
        self,
        *,
        video_path: str,
        page_path: str,
        output_path: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, object]:
        source = Path(video_path).expanduser().resolve()
        destination = Path(output_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"HTML overlay source video does not exist: {source}")
        if source == destination:
            raise ValueError("HTML overlay output_path must differ from the source video")
        probe = self.ffmpeg.probe_media(str(source))
        width, height = int(probe.get("width") or 0), int(probe.get("height") or 0)
        fps = float(probe.get("frame_rate") or 0.0)
        duration = float(probe.get("video_duration") or probe.get("duration") or 0.0)
        if not probe.get("has_video") or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0 or duration <= 0:
            raise ValueError("HTML overlay source is missing usable video dimensions, frame rate, or duration")
        frame_count = max(1, round(duration * fps))
        with HtmlFrameRenderer(page_path, width, height, fps, params=params) as renderer:
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.ffmpeg.overlay_rgba_frames(
                video_path=str(source),
                frames=renderer.rgba_frames(frame_count),
                output_path=str(destination),
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
            )
        output_probe = self.ffmpeg.probe_media(str(destination))
        MotionGraphicsAdapter.verify_contract(probe, output_probe, fps)
        return {
            "video_path": str(destination),
            "source_video_path": str(source),
            "probe": output_probe,
            "frame_count": frame_count,
        }
