"""Where the notebook film cuts, crops and lets the subject out: derived from the story beats and the matte."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy import ndimage

from agentic.runtime.contracts import NOTEBOOK_FPS as FPS

PAGE_WIDTH, PAGE_HEIGHT = 720, 1280
CLIP_MAX_WIDTH = 720  # the clip the matte and the film both read is at FPS and no wider than the page
COVER_FRAMES, FLIP_FRAMES, FREEZE_FRAMES = 48, 18, 18
STAMP_LEAD = 36  # the closing stamp lands this many frames before the film ends
# A matte blob smaller than this is noise; a larger one is scenery, not something that can pop out.
SUBJECT_AREA = (0.01, 0.55)
# The photo keeps at least 65 % of the clip's height; below this nothing counts as leaving it.
CROP_RANGE = (0.12, 0.35)
CROSS_MARGIN = 6
# Bodies decide where the photo is cut and when something leaps; whatever leaves it is cut out whole.
# A leap is a body leaving the photo while this far above where it sits low on the same page, as a share of
# the clip's height. The crop sits just under the usual height, so a body that merely overlaps it does so all
# the time; and a closer shot on another page puts its body high without anything leaping.
LEAP_RISE = 0.10
LOW_REST = 90  # the percentile of a page's body tops that counts as sitting low; a jump may fill most of a page
# Parts thinner than about twice this share of the clip's width (antennae, whiskers) are not the body.
THIN_PART = 0.008
MIN_RUN, MAX_GAP = 4, 2
# Story beats are timed "0-3" or "0s-3s", as the native storyboard parser accepts.
_BEAT_TIME = re.compile(r"\s*(\d+(?:\.\d+)?)\s*s?\s*-", re.IGNORECASE)


def beat_start_seconds(shots: list[dict[str, Any]]) -> list[float]:
    """When every story beat starts in the rendered clip."""
    starts = []
    for shot in shots:
        match = _BEAT_TIME.match(str(shot.get("time") or ""))
        if not match:
            raise ValueError(f"Story beat has no start time: {shot.get('time')!r}")
        starts.append(float(match.group(1)))
    return starts


def beat_source_frames(shots: list[dict[str, Any]], pacing: list[dict[str, Any]], total: int) -> list[int]:
    """The first clip frame of every story beat, after editorial pacing moved it."""

    def delivered(seconds: float) -> float:
        return sum(
            min(max(seconds - float(part["start_seconds"]), 0.0), float(part["end_seconds"]) - float(part["start_seconds"]))
            / float(part["speed_factor"])
            for part in pacing
        )

    starts = [round(delivered(seconds) * FPS) for seconds in beat_start_seconds(shots)]
    starts[0] = 0
    if any(later <= earlier for earlier, later in zip(starts, starts[1:])) or starts[-1] >= total:
        raise ValueError(f"Story beats do not fit the delivered clip of {total} frames: {starts}")
    return starts


def subject_blobs(matte: np.ndarray) -> list[np.ndarray]:
    labels, count = ndimage.label(matte > 127)
    low, high = (bound * matte.size for bound in SUBJECT_AREA)
    blobs = []
    for index, area in enumerate(np.bincount(labels.ravel(), minlength=count + 1)[1:], start=1):
        if low <= area <= high:
            blobs.append(ndimage.binary_fill_holes(labels == index))
    return blobs


def _top(blob: np.ndarray) -> int:
    return int(np.argmax(blob.any(axis=1)))


def _box(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _highest_body(blobs: list[np.ndarray], radius: int) -> list[int] | None:
    """The box of the body that reaches highest, thin parts left out."""
    pieces = [
        piece
        for blob in blobs
        for piece in ndimage.find_objects(ndimage.label(ndimage.binary_opening(blob, iterations=radius))[0])
    ]
    if not pieces:
        return None
    ys, xs = min(pieces, key=lambda piece: piece[0].start)
    return [xs.start, ys.start, xs.stop - 1, ys.stop - 1]


def find_breakouts(mattes: np.ndarray) -> tuple[int, dict[int, np.ndarray], list[list[int] | None]]:
    """The top crop of the photo window, what leaves it frame by frame, and each frame's highest body."""
    height, width = mattes.shape[1:]
    # A subject already cut by the clip's own top edge would pop out with a flat head, so it stays in.
    blobs = [[blob for blob in subject_blobs(matte) if _top(blob) > 1] for matte in mattes]
    radius = max(1, round(width * THIN_PART))
    bodies = [_highest_body(found, radius) for found in blobs]
    tops = [body[1] for body in bodies if body]
    lowest, highest = (round(bound * height) for bound in CROP_RANGE)
    if not tops or min(tops) >= highest - CROSS_MARGIN:
        return 0, {}, bodies
    crop = int(np.clip(np.quantile(tops, 0.25) + 0.05 * height, lowest, highest)) // 2 * 2
    if min(tops) >= crop - CROSS_MARGIN:
        return 0, {}, bodies

    crossing: dict[int, np.ndarray] = {}
    for index, found in enumerate(blobs):
        out = [blob for blob in found if _top(blob) < crop - CROSS_MARGIN]
        if out:
            crossing[index] = np.logical_or.reduce(out)
    kept: dict[int, np.ndarray] = {}
    run: list[int] = []
    for index in [*sorted(crossing), None]:
        if run and (index is None or index - run[-1] > MAX_GAP + 1):
            if len(run) >= MIN_RUN:
                kept.update({frame: crossing[frame] for frame in run})
            run = []
        if index is not None:
            run.append(index)
    return (crop, kept, bodies) if kept else (0, {}, bodies)


def cover_subject(mattes: np.ndarray) -> tuple[int, np.ndarray | None]:
    """The frame with the largest subject that is whole inside the clip."""
    best: tuple[int, int, np.ndarray | None] = (0, -1, None)
    for index in range(0, len(mattes), 3):
        for blob in subject_blobs(mattes[index]):
            x0, y0, x1, y1 = _box(blob)
            whole = x0 > 1 and y0 > 1 and x1 < blob.shape[1] - 2 and y1 < blob.shape[0] - 2
            if whole and blob.sum() > best[0]:
                best = (int(blob.sum()), index, blob)
    return best[1], best[2]


def photo_rect(width: int, height: int, crop_top: int) -> list[float]:
    shown = height - crop_top
    scale = min(600 / width, 700 / shown)
    w, h = width * scale, shown * scale
    return [round(380 - w / 2, 1), round(372 + (700 - h) * 0.35, 1), round(w, 1), round(h, 1)]


def build_book(
    starts: list[int],
    total: int,
    crop_top: int,
    cuts: dict[int, list[int]],
    bodies: list[list[int] | None],
    size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Cover and one page per story beat, closing on the last one.

    A beat in which a body truly leaps gets the cropped photo, the cut-out and a short hold on the top of the
    leap; every other beat shows the whole frame and keeps running.
    """
    width, height = size

    def leaping(frame: int, low: float) -> bool:
        body = bodies[frame]
        if frame not in cuts or body is None:
            return False
        return body[1] < crop_top - CROSS_MARGIN and low - body[1] >= LEAP_RISE * height

    chapters: list[dict[str, Any]] = []
    for number, (start, end) in enumerate(zip(starts, [*starts[1:], total])):
        frames = list(range(start, end))
        tops = [bodies[frame][1] for frame in frames if bodies[frame]]
        low = float(np.percentile(tops, LOW_REST)) if tops else 0.0
        risen = [frame for frame in frames if leaping(frame, low)]
        leap = bool(risen)
        present = risen or [frame for frame in frames if bodies[frame]]
        peak = min(present, key=lambda frame: bodies[frame][1]) if present else (start + end) // 2
        crop = crop_top if leap else 0
        photo = photo_rect(width, height, crop)
        pop = None
        if leap:
            first = peak
            while earlier := [frame for frame in risen if first - MAX_GAP - 1 <= frame < first]:
                first = earlier[0]
            pop = frames.index(first)  # where the body leaves for the leap the page holds on
            at = frames.index(peak)
            frames[at:at] = [peak] * FREEZE_FRAMES
            hero_center = photo[0] + (bodies[peak][0] + bodies[peak][2]) / 2 * photo[2] / width
        else:
            at = len(frames) // 3
            hero_center = 0.0
        left = hero_center > PAGE_WIDTH / 2
        chapters.append(
            {
                "kind": "chapter",
                "src": frames,
                "leap": leap,
                "out": risen,  # the clip frames in which a body is leaping out of the photo
                "pop": pop,
                "stamp": None,
                "crop_top": crop,
                "photo": photo,
                "hold": [at, at + FREEZE_FRAMES] if leap else None,
                "tilt": (-0.018, 0.016)[number % 2],
                "shout": {
                    "from": at,
                    "to": at + 46,
                    "x": round(photo[0] + 100 if left else photo[0] + photo[2] - 100),
                    "y": round(photo[1] - 40),
                    "angle": -0.08 if left else 0.08,
                },
            }
        )
    # The story closes on the last page while its clip is still running, so no footage is replayed.
    chapters[-1]["stamp"] = max(0, len(chapters[-1]["src"]) - STAMP_LEAD)
    return [{"kind": "cover", "length": COVER_FRAMES}, *chapters]


def build_timeline(book: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for index, page in enumerate(book):
        page["length"] = page.get("length") or len(page["src"])
        if index:
            frames += [{"page": index, "flip": round((k + 1) / (FLIP_FRAMES + 1), 4)} for k in range(FLIP_FRAMES)]
        frames += [{"page": index, "n": n} for n in range(page["length"])]
    return frames
