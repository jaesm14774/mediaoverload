import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic.runtime.prompting import normalize_dynamic_sprite_beats
from agentic.tools.sprite_adapter import SpriteAdapter


def test_dynamic_sprite_normalizes_second_based_llm_timeline_as_one_sequence() -> None:
    """User Given second-based motion beats When normalized Then one contiguous unit interval is returned."""

    fallback = [
        {
            "time_start": 0.0,
            "time_end": 1.0,
            "purpose": "fallback",
            "action": "fallback action",
            "body_change": "fallback body change",
            "spatial_change": "fallback spatial change",
            "cause": "fallback cause",
            "transition": "fallback transition",
        }
    ] * 4
    beats = normalize_dynamic_sprite_beats(
        [
            {
                "time_start": index,
                "time_end": index + 1,
                "purpose": f"beat_{index}",
                "action": "continue the action",
                "body_change": "change pose",
                "spatial_change": "move forward",
                "cause": "previous beat",
                "transition": "next beat",
            }
            for index in range(4)
        ],
        fallback,
    )

    assert beats[0]["time_start"] == 0.0
    assert beats[0]["time_end"] == 0.25
    assert beats[-1]["time_end"] == 1.0
    assert all(beats[index]["time_start"] >= beats[index - 1]["time_end"] for index in range(1, 4))


def test_dynamic_sprite_recovers_when_schema_clamps_later_beats_to_one() -> None:
    """User Given collapsed later beats When normalized Then the fallback timeline stays contiguous and bounded."""

    fallback = [
        {
            "time_start": index / 6,
            "time_end": (index + 1) / 6,
            "purpose": f"fallback_{index}",
            "action": "fallback action",
            "body_change": "fallback body change",
            "spatial_change": "fallback spatial change",
            "cause": "fallback cause",
            "transition": "fallback transition",
        }
        for index in range(6)
    ]
    beats = normalize_dynamic_sprite_beats(
        [
            {
                "time_start": 0.0 if index == 0 else 1.0,
                "time_end": 0.5 if index == 0 else 1.0,
                "purpose": f"beat_{index}",
                "action": "continue the action",
                "body_change": "change pose",
                "spatial_change": "move forward",
                "cause": "previous beat",
                "transition": "next beat",
            }
            for index in range(6)
        ],
        fallback,
    )

    assert len(beats) == len(fallback)
    assert beats[0]["time_start"] == 0.0
    assert beats[-1]["time_end"] == 1.0
    assert all(0.0 <= beat["time_start"] < beat["time_end"] <= 1.0 for beat in beats)
    assert all(beats[index]["time_start"] >= beats[index - 1]["time_end"] for index in range(1, len(beats)))


def _green_backdrop_frames(directory: Path, backdrops: list[tuple[int, int, int]]) -> list[str]:
    directory.mkdir()
    paths = []
    for index, backdrop in enumerate(backdrops):
        image = Image.new("RGB", (128, 96), backdrop)
        draw = ImageDraw.Draw(image)
        left = 30 + index * 2
        draw.ellipse((left, 24, left + 44, 70), fill=(250, 150, 190), outline=(120, 30, 70), width=2)
        draw.ellipse((left + 12, 38, left + 18, 48), fill=(20, 20, 60))
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))
    return paths


def _shaded_backdrop_frames(directory: Path) -> list[str]:
    """One shaded character on green, with a light speck drifting across the backdrop."""
    directory.mkdir()
    paths = []
    for index in range(16):
        image = Image.new("RGB", (192, 192), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        for step in range(40):
            tone = 120 + step * 3
            draw.ellipse(
                (60 + index + step // 2, 50 + step // 2, 140 + index - step // 2, 150 - step // 2),
                fill=(tone, 90 + step, 160 - step),
            )
        left = 4 + index * 4
        draw.ellipse((left, 6, left + 22, 28), fill=(235, 235, 250))
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))
    return paths


@pytest.fixture(scope="module")
def shaded_sprite(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One real packaging run shared by the scenarios that read its atlas, frames and review clip.

    Packaging always encodes the WebP preview and the review clip, which costs seconds per run,
    so the scenarios that only read different outputs of the same sprite share one run.
    """
    root = tmp_path_factory.mktemp("shaded-sprite")
    return SpriteAdapter().build_from_frames(
        _shaded_backdrop_frames(root / "source"),
        output_dir=str(root / "sprite"), cell_width=96, cell_height=96, fps=12, loop=True,
    )


def test_user_given_a_character_on_a_flat_green_backdrop_when_packaged_then_the_sprite_is_a_transparent_full_colour_atlas(
    shaded_sprite: dict,
) -> None:
    """User Given sixteen frames of one shaded character on a flat green backdrop When packaging runs Then the atlas shows only the character on transparency, keeps its shading and soft edges, and is not reduced to a block grid."""
    result = shaded_sprite
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    atlas = Image.open(result["atlas_path"])
    gif = Image.open(result["gif_path"])
    first_cell = atlas.crop((0, 0, 96, 96))
    alpha_values = set(first_cell.getchannel("A").getdata())
    opaque_colors = {pixel[:3] for pixel in first_cell.getdata() if pixel[3] == 255}

    assert manifest["grid"] == {"rows": 4, "columns": 4}
    assert atlas.size == (384, 384)
    assert first_cell.getpixel((0, 0))[3] == 0
    assert not any(color[1] > 200 and color[0] < 80 for color in opaque_colors)
    assert len(opaque_colors) > 64, "gradient shading must survive packaging"
    assert alpha_values - {0, 255}, "edges must be anti-aliased, not a hard cut"
    assert gif.n_frames == 16
    assert gif.info["loop"] == 0
    assert gif.convert("RGBA").getpixel((0, 0))[3] == 0


def test_user_given_light_specks_drifting_over_the_backdrop_when_packaged_then_only_the_character_remains(
    shaded_sprite: dict,
) -> None:
    """User Given a video whose backdrop gains a light speck that drifts while the character stays When packaging runs Then no speck is left beside the character in any frame."""
    for path in shaded_sprite["frame_paths"]:
        solid = np.asarray(Image.open(path).getchannel("A")) >= 128
        _, pieces = ndimage.label(solid)
        assert pieces == 1, f"{path} keeps {pieces} separate shapes"


def test_user_given_a_packaged_sprite_when_it_goes_to_review_then_the_clip_shows_the_cut_out_sprite_on_a_plain_backdrop_not_the_green_screen(
    shaded_sprite: dict, tmp_path: Path,
) -> None:
    """User Given a sprite rendered on a green screen When it is packaged and its media is collected for review Then the only clip offered is a looping video of the cut-out sprite on a plain backdrop, with no green in it."""
    from agentic.app.character_publishing import collect_media_paths_from_run_result
    from agentic.tools.ffmpeg_adapter import FFmpegAdapter

    result = shaded_sprite
    showcase = Path(result["showcase_path"])
    raw_clip = tmp_path / "videos" / "h3_i2va_01.mp4"
    raw_clip.parent.mkdir()
    raw_clip.write_bytes(showcase.read_bytes())

    offered = collect_media_paths_from_run_result(
        {
            "state": {
                "node_outputs": {
                    "sprite-motion-video": {"saved_files": [str(raw_clip)], "video_path": str(raw_clip)},
                    "sprite-package": {**result, "final_video_path": str(showcase), "source_video_path": str(raw_clip)},
                }
            }
        }
    )

    assert offered == [str(showcase)]
    probe = FFmpegAdapter().probe_media(str(showcase))
    assert float(probe["duration"]) >= 4
    frame = tmp_path / "frame.png"
    FFmpegAdapter().extract_frames_at(str(showcase), [str(frame)], [1.0])
    pixels = list(Image.open(frame).convert("RGB").getdata())
    assert not any(green > 200 and red < 80 and blue < 80 for red, green, blue in pixels)
    assert Image.open(frame).convert("RGB").getpixel((2, 2))[0] > 200


def test_user_given_a_character_that_travels_across_the_frame_when_packaged_then_it_is_kept_in_every_frame(
    tmp_path: Path,
) -> None:
    """User Given a bright character that moves far between sampled frames When packaging runs Then it is present in every frame instead of being erased as backdrop noise, and the preview GIF draws its edge as bright as its body, not as a dark ring."""
    directory = tmp_path / "travel"
    directory.mkdir()
    paths = []
    for index in range(16):
        image = Image.new("RGB", (240, 120), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        left = 4 + index * 12
        draw.rectangle((left, 40, left + 36, 76), fill=(250, 150, 190))
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "travel-output"), cell_width=96, cell_height=96
    )

    assert all(count > 0 for count in result["qa"]["opaque_pixel_count"])
    gif = Image.open(result["gif_path"]).convert("RGBA")
    brightness = [sum(pixel[:3]) / 3 for pixel in gif.getdata() if pixel[3] == 255]
    assert min(brightness) > 0.75 * (sum(brightness) / len(brightness))


NO_BACKDROP_FRAME = 4


@pytest.fixture(scope="module")
def varied_backdrop_sprite(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One packaging run whose green backdrop drifts in shade, with one solid red frame that has no backdrop at all."""
    root = tmp_path_factory.mktemp("varied-backdrop")
    shades = [(32, 180, 48), (60, 225, 90), (0, 255, 0), (20, 200, 30)] * 4
    paths = _green_backdrop_frames(root / "source", shades)
    Image.new("RGB", (128, 96), (224, 14, 0)).save(paths[NO_BACKDROP_FRAME])
    return SpriteAdapter().build_from_frames(
        paths, output_dir=str(root / "sprite"), cell_width=64, cell_height=64
    )


def test_user_given_a_backdrop_whose_green_drifts_between_frames_when_packaged_then_every_frame_is_cut_out(
    varied_backdrop_sprite: dict,
) -> None:
    """User Given a video whose green backdrop shifts shade from frame to frame When packaging runs Then no frame keeps a backdrop."""
    for index, path in enumerate(varied_backdrop_sprite["frame_paths"]):
        if index == NO_BACKDROP_FRAME:
            continue
        frame = Image.open(path).convert("RGBA")
        assert frame.getpixel((1, 1))[3] == 0, path
        assert frame.getpixel((32, 32))[3] == 255, path


def test_user_given_a_frame_without_any_green_backdrop_when_packaged_then_it_stays_visible(
    varied_backdrop_sprite: dict,
) -> None:
    """User Given one solid red, screen-filling frame among green-backdrop frames When packaging runs Then the red frame is not erased and the character keeps a readable size in the other frames instead of shrinking to fit it."""
    frame = Image.open(varied_backdrop_sprite["frame_paths"][NO_BACKDROP_FRAME]).convert("RGBA")
    assert frame.getpixel((32, 32))[3] == 255
    ordinary = Image.open(varied_backdrop_sprite["frame_paths"][0]).getchannel("A").getbbox()
    assert ordinary[2] - ordinary[0] >= 0.5 * 64
