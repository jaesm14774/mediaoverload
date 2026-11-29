"""Code as frame: a deterministic HTML page becomes transparent overlay frames on a real video.

Acceptance scenarios are written first. Chrome and FFmpeg both run for real; the
pages under fixtures/frame_pages are the only inputs. Whether H3 or a free LLM can
use this boundary is covered by the experiments recorded in docs/cinecode-study.md.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

from agentic.tools.ffmpeg_adapter import FFmpegAdapter

pytest.importorskip("playwright")
from agentic.tools.frame_renderer import FrameRenderError, HtmlFrameRenderer  # noqa: E402
from agentic.tools.html_overlay_adapter import HtmlOverlayAdapter  # noqa: E402

PAGES = Path(__file__).parent / "fixtures" / "frame_pages"
SIZE = (360, 640)
FPS = 24

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and ffprobe required",
)


@pytest.fixture(scope="module", autouse=True)
def chrome_available():
    try:
        with HtmlFrameRenderer(PAGES / "headline.html", *SIZE, FPS, params={"headline": "x"}):
            pass
    except FrameRenderError as exc:
        if "browser" in str(exc).lower():
            pytest.skip(f"Chrome unavailable: {exc}")
        raise


@pytest.fixture
def clip(tmp_path) -> Path:
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", f"testsrc2=size={SIZE[0]}x{SIZE[1]}:rate={FPS}:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )
    return path


def frame_at(video: Path, seconds: float, target: Path) -> Image.Image:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(seconds), "-i", str(video), "-frames:v", "1", str(target)],
        check=True,
    )
    return Image.open(target).convert("RGB")


def region_difference(a: Image.Image, b: Image.Image, top: float, bottom: float) -> float:
    box = (0, int(SIZE[1] * top), SIZE[0], int(SIZE[1] * bottom))
    diff = ImageChops.difference(a.crop(box), b.crop(box)).convert("L")
    return ImageStat.Stat(diff).mean[0]


def test_user_given_a_headline_page_when_composed_over_a_clip_then_the_headline_appears_and_the_clip_is_otherwise_intact(
    clip, tmp_path
):
    """User Given a news clip and a headline page When the overlay is composed Then the video keeps its size,
    length and audio, the headline area visibly changes, and the rest of the picture is left alone."""
    output = tmp_path / "out.mp4"

    HtmlOverlayAdapter().compose(
        video_path=str(clip), page_path=str(PAGES / "headline.html"), output_path=str(output),
        params={"headline": "美國加息一碼"},
    )

    ffmpeg = FFmpegAdapter()
    source, result = ffmpeg.probe_media(str(clip)), ffmpeg.probe_media(str(output))
    assert (result["width"], result["height"]) == (source["width"], source["height"])
    assert abs(float(result["video_duration"]) - float(source["video_duration"])) < 0.1
    assert result["has_audio"] is True
    before = frame_at(clip, 1.5, tmp_path / "before.png")
    after = frame_at(output, 1.5, tmp_path / "after.png")
    assert region_difference(before, after, 0.62, 0.84) > 15
    assert region_difference(before, after, 0.0, 0.4) < 6


def test_user_given_a_clip_longer_than_the_page_animation_when_composed_then_the_final_frame_is_held(clip, tmp_path):
    """User Given a 2 s clip and a 1 s page animation When composed Then the headline is still on screen at the
    end of the clip."""
    output = tmp_path / "out.mp4"

    HtmlOverlayAdapter().compose(
        video_path=str(clip), page_path=str(PAGES / "headline.html"), output_path=str(output),
        params={"headline": "還在畫面上"},
    )

    before = frame_at(clip, 1.9, tmp_path / "before.png")
    after = frame_at(output, 1.9, tmp_path / "after.png")
    assert region_difference(before, after, 0.62, 0.84) > 15


def test_user_given_different_headlines_when_rendered_then_the_pictures_differ(tmp_path):
    """User Given two headlines When the same frame is rendered Then the pictures differ, so the text really came
    from the parameters."""
    last = 23
    with HtmlFrameRenderer(PAGES / "headline.html", *SIZE, FPS, params={"headline": "甲"}) as first:
        picture_a = first.render(last)
    with HtmlFrameRenderer(PAGES / "headline.html", *SIZE, FPS, params={"headline": "乙丙丁戊己庚辛"}) as second:
        picture_b = second.render(last)

    assert picture_a != picture_b


def test_user_given_a_deterministic_page_when_frames_are_rendered_out_of_order_then_each_frame_is_identical():
    """User Given a page that depends only on the frame number When a frame is rendered again after other frames
    Then its pixels are identical."""
    with HtmlFrameRenderer(PAGES / "headline.html", *SIZE, FPS, params={"headline": "同樣的畫面"}) as renderer:
        first = renderer.render(12)
        renderer.render(0)
        renderer.render(23)
        again = renderer.render(12)

    assert first == again
    assert len(first) == SIZE[0] * SIZE[1] * 4


def test_user_given_a_page_using_randomness_when_opened_then_it_is_rejected_as_not_deterministic():
    """User Given a page whose frames change between renders of the same frame When it is opened Then the user is
    told it is not deterministic, instead of getting flickering video."""
    with pytest.raises(FrameRenderError, match="deterministic"):
        with HtmlFrameRenderer(PAGES / "random.html", *SIZE, FPS):
            pass


def test_user_given_a_page_without_the_frame_contract_when_opened_then_the_error_names_the_missing_part():
    """User Given a page that never defines READY When it is opened Then the error says READY is missing."""
    with pytest.raises(FrameRenderError, match="READY"):
        with HtmlFrameRenderer(PAGES / "no_ready.html", *SIZE, FPS, ready_timeout_seconds=3):
            pass


def test_user_given_a_page_whose_script_throws_when_opened_then_the_error_carries_the_script_message():
    """User Given a page whose renderFrame throws When it is opened Then the error quotes the page's own message so
    the author can fix it."""
    with pytest.raises(FrameRenderError, match="oops"):
        with HtmlFrameRenderer(PAGES / "throws.html", *SIZE, FPS):
            pass


def test_user_given_a_finished_renderer_when_used_again_then_closing_is_harmless_and_rendering_is_refused():
    """User Given a renderer whose block has ended When it is closed again or asked for a frame Then closing does
    nothing and the frame request is refused with a clear error."""
    renderer = HtmlFrameRenderer(PAGES / "headline.html", *SIZE, FPS, params={"headline": "x"})
    with renderer:
        pass

    renderer.__exit__(None, None, None)
    with pytest.raises(FrameRenderError, match="closed"):
        renderer.render(0)
