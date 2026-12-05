"""Film a finished clip inside a code-drawn notebook (headless Chrome pages, FFmpeg picture and sound)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from agentic.tools.ffmpeg_adapter import FFmpegAdapter
from agentic.tools.notebook_layout import (
    FPS,
    PAGE_HEIGHT,
    PAGE_WIDTH,
    beat_source_frames,
    build_book,
    build_timeline,
    cover_subject,
    find_breakouts,
    photo_rect,
)

PAGE = Path(__file__).parent / "notebook_web" / "notebook.html"
SAMPLE_RATE = 48000
OUTLINE = 4  # die-cut sticker border, clip pixels


def _read_matte(path: Path, width: int, height: int) -> np.ndarray:
    raw = FFmpegAdapter.run_binary(["-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width)


def _write_cut(frame: Path, blob: np.ndarray, matte: np.ndarray, subject: Path, outline: Path) -> list[int]:
    """The subject's own pixels with their soft edge, and the white sticker border behind them."""
    picture = np.asarray(Image.open(frame).convert("RGB"))
    near = ndimage.binary_dilation(blob, iterations=2)
    alpha = np.where(near, matte, 0).astype(np.uint8)
    Image.fromarray(np.dstack([picture, alpha]), "RGBA").save(subject)
    grown = ndimage.binary_dilation(blob, structure=ndimage.generate_binary_structure(2, 2), iterations=OUTLINE)
    edge = (np.clip(ndimage.gaussian_filter(grown.astype(np.float32), 0.8), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.dstack([np.full(picture.shape, 255, np.uint8), edge]), "RGBA").save(outline)
    ys, xs = np.nonzero(blob)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _effect(kind: str) -> np.ndarray:
    rng = np.random.default_rng(len(kind) * 31)
    if kind == "rustle":
        t = np.linspace(0, 1, int(SAMPLE_RATE * 0.7))
        noise = rng.standard_normal(t.size)
        noise -= np.convolve(noise, np.ones(24) / 24, mode="same")  # keep the papery highs
        return 0.11 * noise * (0.6 + 0.4 * np.abs(np.sin(t * 47))) * np.sin(np.pi * t) ** 1.6
    t = np.arange(int(SAMPLE_RATE * (0.22 if kind == "pop" else 0.35))) / SAMPLE_RATE
    if kind == "pop":
        return 0.3 * np.sin(2 * np.pi * (260 * t + 1500 * t**2)) * np.exp(-t * 18)
    if kind == "thud":
        return 0.55 * np.sin(2 * np.pi * 92 * t) * np.exp(-t * 14) + 0.12 * rng.standard_normal(t.size) * np.exp(-t * 45)
    return sum(0.11 * np.sin(2 * np.pi * f * t) * np.exp(-t * 9) for f in (1318, 1760, 2637))  # sparkle


def _soundtrack(clip: Path, book: list[dict], timeline: list[dict]) -> bytes:
    """The clip's own sound wherever its frames run on, plus page, pop, sparkle and stamp sounds."""
    raw = FFmpegAdapter.run_binary(["-i", str(clip), "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"])
    source = np.frombuffer(raw, np.float32).reshape(-1, 2)
    per = SAMPLE_RATE // FPS
    out = np.zeros((len(timeline) * per + SAMPLE_RATE, 2), np.float32)
    shown = [None if "flip" in f or "src" not in book[f["page"]] else book[f["page"]]["src"][f["n"]] for f in timeline]
    fade = np.linspace(0, 1, 240, dtype=np.float32)[:, None]
    start = 0
    while start < len(timeline):  # copy each unbroken run of clip frames in one piece
        if shown[start] is None or (start and shown[start - 1] == shown[start]):
            start += 1
            continue
        end = start + 1
        while end < len(timeline) and shown[end] is not None and shown[end] == shown[end - 1] + 1:
            end += 1
        piece = source[shown[start] * per : (shown[end - 1] + 1) * per].copy()
        if len(piece) > 480:
            piece[:240] *= fade
            piece[-240:] *= fade[::-1]
        out[start * per : start * per + len(piece)] += piece
        start = end

    def add(kind: str, at: int) -> None:
        sound = _effect(kind).astype(np.float32)
        out[at * per : at * per + len(sound)] += sound[:, None]

    for index, frame in enumerate(timeline):
        if "flip" in frame:
            if index == 0 or "flip" not in timeline[index - 1]:
                add("rustle", index)
            continue
        page = book[frame["page"]]
        if page["kind"] == "cover" and frame["n"] in (4, 18):
            add("pop", index)
        elif page["kind"] == "chapter":
            if frame["n"] == page["pop"]:
                add("pop", index)
            if frame["n"] == page["shout"]["from"]:
                add("sparkle", index)
            if page["stamp"] is not None and frame["n"] == page["stamp"] + 5:
                add("thud", index)
    out = out[: len(timeline) * per]
    out *= min(1.0, 0.97 / max(float(np.abs(out).max()), 1e-6))
    return out.tobytes()


class NotebookFilmAdapter:
    def __init__(self, ffmpeg: FFmpegAdapter | None = None) -> None:
        self.ffmpeg = ffmpeg or FFmpegAdapter()

    def compose(
        self,
        *,
        video_path: str,
        matte_path: str,
        shots: list[dict[str, Any]],
        pacing_segments: list[dict[str, Any]],
        lettering: dict[str, Any],
        output_path: str,
    ) -> dict[str, Any]:
        from agentic.tools.frame_renderer import HtmlFrameRenderer  # needs a browser only when a film is made

        clip = Path(video_path).resolve()
        output = Path(output_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        work = output.parent / f"{output.stem}_work"
        frames_dir, cut_dir = work / "frames", work / "cut"
        frames_dir.mkdir(parents=True)
        cut_dir.mkdir()
        info = self.ffmpeg.probe_media(str(clip))
        width, height = int(info["width"]), int(info["height"])
        self.ffmpeg.run_binary(["-i", str(clip), "-q:v", "2", str(frames_dir / "f_%05d.jpg")])
        mattes = _read_matte(Path(matte_path), width, height)
        total = len(mattes)
        if total != len(list(frames_dir.glob("f_*.jpg"))):
            raise ValueError("The matte does not match the clip frame for frame")

        starts = beat_source_frames(shots, pacing_segments, total)
        crop_top, breakouts, bodies = find_breakouts(mattes)
        cuts: dict[int, list[int]] = {}
        for index, blob in breakouts.items():
            cuts[index] = _write_cut(
                frames_dir / f"f_{index + 1:05d}.jpg", blob, mattes[index],
                cut_dir / f"h_{index:05d}.png", cut_dir / f"o_{index:05d}.png",
            )
        cover_frame, cover_blob = cover_subject(mattes)
        cover_box = None
        if cover_blob is not None:
            cover_box = _write_cut(
                frames_dir / f"f_{cover_frame + 1:05d}.jpg", cover_blob, mattes[cover_frame],
                cut_dir / "cover_h.png", cut_dir / "cover_o.png",
            )
        book = build_book(starts, total, crop_top, cuts, bodies, (width, height))
        timeline = build_timeline(book)
        chapters = [entry for entry in book if entry["kind"] == "chapter"]
        leaps = [number for number, entry in enumerate(chapters, start=1) if entry["leap"]]
        crop_top = crop_top if leaps else 0
        photo = photo_rect(width, height, crop_top)
        params = {
            "frames_url": frames_dir.as_uri(), "cut_url": cut_dir.as_uri(), "cuts": cuts, "frame_size": [width, height],
            "pages": book, "timeline": timeline,
            "cover_box": cover_box, "cover_frame": total // 3, "lettering": lettering,
        }

        silent, sound = work / "silent.mp4", work / "sound.f32"
        with HtmlFrameRenderer(PAGE, PAGE_WIDTH, PAGE_HEIGHT, FPS, params=params, ready_timeout_seconds=180) as renderer:
            self.ffmpeg.encode_rgba_frames(
                renderer.rgba_frames(len(timeline)), str(silent),
                width=PAGE_WIDTH, height=PAGE_HEIGHT, frame_rate=FPS, frame_count=len(timeline),
            )
        sound.write_bytes(_soundtrack(clip, book, timeline))
        self.ffmpeg.run_binary(
            ["-i", str(silent), "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-i", str(sound),
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output)]
        )
        shutil.rmtree(work)

        chapter_starts = [
            next(i for i, f in enumerate(timeline) if f["page"] == page and "n" in f)
            for page, entry in enumerate(book) if entry["kind"] == "chapter"
        ]
        leaping = {frame for entry in chapters for frame in entry["out"]}
        layout = {
            # The photo of a leap page; the other pages show the whole frame.
            "crop_top": crop_top,
            "photo": photo,
            "leap_chapters": leaps,
            # The clip frame each leap page holds on.
            "held_source_frames": [entry["src"][entry["hold"][0]] for entry in chapters if entry["leap"]],
            "beat_source_frames": starts,
            "chapter_starts": chapter_starts,
            # Film frames where a body is leaping out of the photo.
            "breakout_frames": [
                i for i, f in enumerate(timeline)
                if "n" in f and book[f["page"]]["kind"] == "chapter" and book[f["page"]]["src"][f["n"]] in leaping
            ],
        }
        output.with_name(f"{output.stem}_layout.json").write_text(
            json.dumps({**layout, "lettering": lettering}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "video_path": str(output),
            "saved_files": [str(output)],
            "duration_seconds": len(timeline) / FPS,
            "layout": layout,
        }
