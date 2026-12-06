"""Native H3 notebook film: the finished clip is shown inside a code-drawn notebook, and its hero leaves the photo.

Acceptance scenarios are written first. FFmpeg, headless Chrome and the film step
run for real on a synthetic clip. The LLM provider and the ComfyUI matte are
injected at their public boundaries; the fake matte is held to the same contract
as the real BiRefNet tool, which is exercised only when MEDIAOVERLOAD_REAL_COMFY=1
(GPU, ComfyUI and the model are outside the local run).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agentic.app.character_payload import build_goal_payload_from_character_config
from agentic.app.character_publishing import collect_media_paths_from_run_result
from agentic.app.main import build_runtime
from agentic.runtime.llm_client import PromptClient
from agentic.runtime.prompt_tasks.notebook import generate_notebook_copy
from agentic.runtime.registry import ToolRegistry
from agentic.tools.ffmpeg_adapter import FFmpegAdapter
from agentic.tools.media_services import register_media_service_tools
from character_workflow_helpers import make_character_workflow_request
from provider_fakes import ScriptedLLMManager

pytest.importorskip("playwright")
from agentic.skills.notebook import NotebookSkills  # noqa: E402
from agentic.tools.frame_renderer import FrameRenderError  # noqa: E402
from agentic.tools.notebook_layout import beat_source_frames, build_book, build_timeline  # noqa: E402

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and ffprobe required",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HERO = (0, 200, 60)  # no page ink is this green, so hero pixels can be told from the notebook
RADIUS = 45
SHOTS = [
    {"time": "0-1s", "title": "Looking", "action": "The hero looks at a cherry."},
    {"time": "1-2s", "title": "Jumping", "action": "The hero jumps straight up."},
    {"time": "2-3s", "title": "Landing", "action": "The hero lands."},
    {"time": "3-4s", "title": "Resting", "action": "The hero rests."},
]
AS_RENDERED = [{"start_seconds": 0.0, "end_seconds": 4.0, "speed_factor": 1.0}]
NEWS = {"title": "嘉義市夜市新推出草莓冰沙", "keyword": "夜市", "content": "攤位前擺滿新鮮草莓。"}


def copy_payload(chapters: int = 4) -> dict:
    return {
        "cover_title": "草莓觀察手帳",
        "cover_subtitle": "第一天　目標是那顆草莓",
        "kicker": "觀察",
        "chapters": [
            {"title": f"第{index}次嘗試", "note": "比想像中順利很多", "shout": "好高！"} for index in range(chapters)
        ],
        "conclusion": "結論：明天還要再來",
        "stamp": "觀察完畢",
    }


def render_clip(
    path: Path, size: tuple[int, int], *, jumps: bool, seconds: int = 4,
    apex: float | None = None, rest: float | None = None, antenna: range | None = None,
) -> Path:
    """A grey scene with one green hero that, when it jumps, rises in the second second.

    It rises to the top of the frame, or only until its head is `apex` of the height down from the top, from
    the floor or from `rest` of the height down. During the `antenna` frames a thin feeler reaches from its
    head to the top of the frame.
    """
    width, height = size
    frames = 24 * seconds
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "24",
            "-i", "-", "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
            "-ac", "2", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        stdin=subprocess.PIPE,
    )
    yy, xx = np.mgrid[0:height, 0:width]
    floor = height - RADIUS - 20 if rest is None else RADIUS + rest * height
    for index in range(frames):
        lift = max(0.0, np.sin(np.pi * (index - 24) / 24)) if jumps and 24 <= index < 48 else 0.0
        lift = min(1.0, lift * 1.3)  # stays up long enough to be seen
        highest = RADIUS + (8 if apex is None else apex * height)
        cy = floor - lift * (floor - highest)
        picture = np.full((height, width, 3), 120, np.uint8)
        picture[(xx - width // 2) ** 2 + (yy - cy) ** 2 <= RADIUS**2] = HERO
        if antenna is not None and index in antenna:
            picture[8 : int(cy), width // 2 - 3 : width // 2 + 3] = HERO
        encoder.stdin.write(picture.tobytes())
    encoder.stdin.close()
    assert encoder.wait() == 0
    return path


def read_frames(video: Path) -> np.ndarray:
    info = FFmpegAdapter().probe_media(str(video))
    width, height = int(info["width"]), int(info["height"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def frame_png(video: Path, index: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{index})", "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "png", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(int)


def hero_pixels(picture: np.ndarray) -> np.ndarray:
    return (picture[..., 1] > 140) & (picture[..., 0] < 90) & (picture[..., 2] < 120)


def assert_matte_contract(result: dict, source: Path) -> None:
    """Both the real tool and the fake return a matte that lines up with the given clip frame for frame."""
    matte = Path(result["matte_path"])
    assert matte.is_file()
    frames, masks = read_frames(source), read_frames(matte)
    assert frames.shape == masks.shape
    assert len(frames) == result["frame_count"]
    assert float(result["fps"]) == pytest.approx(float(FFmpegAdapter().probe_media(str(source))["frame_rate"]))


def assert_film_clip(clip: Path, rendered: Path) -> None:
    """The clip the matte and the film both read: 24 fps, at most 720 wide, with sound, nothing cut off."""
    info = FFmpegAdapter().probe_media(str(clip))
    assert float(info["frame_rate"]) == pytest.approx(24)
    assert info["has_audio"] is True
    assert int(info["width"]) <= 720
    duration = FFmpegAdapter().probe_media(str(rendered))["video_duration"]
    assert float(info["video_duration"]) == pytest.approx(float(duration), abs=0.1)


class FakeMatte:
    """Stands in for BiRefNet: the synthetic hero is the only green thing, so colour is a faithful matte."""

    def __init__(self) -> None:
        self.last: dict = {}
        self.clip = Path()

    def __call__(self, payload: dict) -> dict:
        self.clip = Path(payload["video_path"])
        frames = read_frames(self.clip)
        masks = (hero_pixels(frames.astype(int)) * 255).astype(np.uint8)
        matte = Path(payload["run_dir"]) / "video" / "matte.mp4"
        matte.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
             f"{frames.shape[2]}x{frames.shape[1]}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "10",
             "-pix_fmt", "yuv420p", str(matte)],
            input=masks.tobytes(), check=True,
        )
        self.last = {"matte_path": str(matte), "frame_count": len(frames),
                     "width": frames.shape[2], "height": frames.shape[1], "fps": 24}
        return self.last


def make_film(tmp_path: Path, size: tuple[int, int], *, jumps: bool, **motion):
    clip = render_clip(tmp_path / "h3.mp4", size, jumps=jumps, **motion)
    tools = ToolRegistry()
    register_media_service_tools(tools, tmp_path / "out")
    matte = FakeMatte()
    tools.register("comfy.subject_matte", matte, "fake matte")
    llm = SimpleNamespace(client=PromptClient(mode="llm", manager=ScriptedLLMManager([copy_payload()], repeat_last=True)))
    skills = NotebookSkills(tools, tmp_path / "out", llm_engine=llm)
    node_outputs = {
        "native-h3-render": {"generated_storyboard": {"native_shots": SHOTS}, "news_context": NEWS},
        "native-h3-editorial-pacing": {"pacing_segments": AS_RENDERED},
        "native-h3-nvidia-vfx": {"saved_files": [str(clip)], "final_video_path": str(clip)},
    }
    context = SimpleNamespace(
        plan=SimpleNamespace(goal=SimpleNamespace(prompt="", constraints={"character": "Kirby"})),
        node=SimpleNamespace(inputs={"video_node": "native-h3-nvidia-vfx", "render_node": "native-h3-render",
                                     "pacing_node": "native-h3-editorial-pacing"}),
        state=SimpleNamespace(node_outputs=node_outputs),
    )
    try:
        result = skills.compose(context)
    except FrameRenderError as exc:
        if "browser could not start" in str(exc).lower():
            pytest.skip(f"Chrome unavailable: {exc}")
        raise
    assert_film_clip(matte.clip, clip)
    assert_matte_contract(matte.last, matte.clip)
    published = collect_media_paths_from_run_result(
        {"state": {"node_outputs": {**node_outputs, "native-h3-notebook": result.outputs}}}
    )
    assert published == [result.outputs["final_video_path"]], "review and publishing must get the notebook film"
    return result.outputs


@pytest.mark.parametrize("size", [(512, 640), (640, 360), (512, 512)])
def test_user_given_a_clip_whose_hero_jumps_when_the_notebook_film_is_made_then_the_hero_leaves_the_photo(tmp_path, size):
    """User Given a clip on any native canvas whose hero jumps up, When the notebook film is made, Then it is a portrait film with sound, longer than the clip, and during the jump the hero is drawn on the paper above the photo."""
    outputs = make_film(tmp_path, size, jumps=True)
    film = Path(outputs["final_video_path"])

    info = FFmpegAdapter().probe_media(str(film))
    assert (int(info["width"]), int(info["height"])) == (720, 1280)
    assert float(info["frame_rate"]) == pytest.approx(24)
    assert info["has_audio"] is True
    assert int(info["channels"]) == 2
    assert float(info["video_duration"]) > 4 + 3
    assert outputs["saved_files"] == [str(film)]

    layout = outputs["layout"]
    assert layout["leap_chapters"] == [2], "only the page with the jump is a leap"
    assert layout["breakout_frames"], "a jumping hero must leave the photo at least once"
    photo_top = layout["photo"][1]
    middle = layout["breakout_frames"][len(layout["breakout_frames"]) // 2]
    above_photo = hero_pixels(frame_png(film, middle))[: int(photo_top) - 20]
    assert above_photo.sum() > 300


def test_user_given_a_clip_whose_hero_stays_low_when_the_notebook_film_is_made_then_a_film_is_still_produced_without_breakout(tmp_path):
    """User Given a clip whose hero never rises toward the top, When the notebook film is made, Then the film is produced with the whole frame in the photo and nothing drawn outside it."""
    outputs = make_film(tmp_path, (512, 640), jumps=False)
    film = Path(outputs["final_video_path"])
    layout = outputs["layout"]

    assert film.is_file()
    assert layout["breakout_frames"] == []
    assert layout["crop_top"] == 0
    photo_top = int(layout["photo"][1])
    for start in layout["chapter_starts"]:
        assert hero_pixels(frame_png(film, start + 10))[: photo_top - 20].sum() == 0


def test_user_given_a_tall_clip_whose_photo_fills_the_page_when_the_film_closes_then_the_stamp_leaves_the_lettering_under_the_photo_clear(tmp_path):
    """User Given a tall clip whose photo leaves little room under it, When the notebook film closes, Then the stamp lands on the photo's lower corner and stays off the caption and the note below."""
    outputs = make_film(tmp_path, (512, 640), jumps=False)
    film, photo = Path(outputs["final_video_path"]), outputs["layout"]["photo"]
    seconds = float(FFmpegAdapter().probe_media(str(film))["video_duration"])

    last = frame_png(film, round(seconds * 24) - 2)
    stamp_red = (last[..., 0] > 170) & (last[..., 1] < 100) & (last[..., 2] < 100)
    bottom = int(photo[1] + photo[3])

    assert stamp_red[bottom - 160 : bottom + 18, 360:].sum() > 1000, "the closing stamp is on the photo's lower right"
    assert stamp_red[bottom + 18 :].sum() == 0


def test_user_given_a_hero_that_always_overlaps_the_photo_edge_when_the_notebook_film_is_made_then_no_page_stops_for_it(tmp_path):
    """User Given a hero that stands high enough to overlap the top of the photo all the time and only bobs, When the notebook film is made, Then that is not treated as a leap: no page holds or cuts the hero out, and every page shows the whole frame."""
    layout = make_film(tmp_path, (512, 640), jumps=True, rest=0.30, apex=0.25)["layout"]

    assert layout["leap_chapters"] == []
    assert layout["breakout_frames"] == []
    assert layout["crop_top"] == 0


def test_user_given_a_thin_feeler_that_reaches_past_the_photo_while_the_body_stays_low_when_the_film_is_made_then_no_page_stops_for_it(tmp_path):
    """User Given a hero whose thin feeler reaches to the top of the frame while its body stays on the floor, When the notebook film is made, Then no page holds for it."""
    layout = make_film(tmp_path, (512, 640), jumps=False, antenna=range(24, 48))["layout"]

    assert layout["leap_chapters"] == []
    assert layout["breakout_frames"] == []
    assert layout["crop_top"] == 0


def test_user_given_a_jumping_hero_with_a_feeler_when_the_film_is_made_then_the_page_holds_on_the_top_of_the_jump(tmp_path):
    """User Given a hero whose feeler reaches highest while it is still taking off, When it then jumps, Then the page holds at the top of the jump, not where the feeler was highest."""
    layout = make_film(tmp_path, (512, 640), jumps=True, apex=0.15, antenna=range(25, 29))["layout"]

    assert layout["leap_chapters"] == [2]
    held = layout["held_source_frames"]
    assert len(held) == 1 and 31 <= held[0] <= 41, "the body is at the top of its jump in these frames"
    # The page starts at clip frame 24; until frame 29 only the feeler is past the photo.
    assert min(layout["breakout_frames"]) >= layout["chapter_starts"][1] + 5, "nothing counts as out before the body is"


def test_user_given_a_hero_whose_feeler_stays_high_all_clip_when_it_jumps_then_the_page_still_holds(tmp_path):
    """User Given a hero whose thin feeler reaches to the top of the frame the whole time, When it jumps, Then the jump page still holds on the jump."""
    layout = make_film(tmp_path, (512, 640), jumps=True, apex=0.15, antenna=range(0, 96))["layout"]

    assert layout["leap_chapters"] == [2]
    assert 31 <= layout["held_source_frames"][0] <= 41


def test_user_given_a_neighbour_across_the_frame_when_the_hero_leaps_then_the_shout_is_written_away_from_the_hero():
    """User Given a hero leaping on the left while a neighbour's feeler also leaves the photo on the right, When the page is laid out, Then the shout is written on the side away from the hero."""
    total = 60
    bodies = [[60, 40 if 20 <= frame < 40 else 400, 150, 480] for frame in range(total)]
    cuts = {frame: [60, 8, 505, 600] for frame in range(total)}

    page = build_book([0], total, 224, cuts, bodies, (512, 640))[1]

    assert page["leap"] is True
    assert page["shout"]["x"] > page["photo"][0] + page["photo"][2] / 2


def test_user_given_leaps_close_together_when_the_pages_are_laid_out_then_every_leap_page_pops_as_its_body_leaves():
    """User Given a body still in the air as one page ends and the next begins, with a higher jump soon after, When the pages are laid out, Then each leap page pops once, at the moment the body leaves for the leap it holds on."""
    total = 120
    airborne = {**{frame: 60 for frame in range(40, 64)}, **{frame: 20 for frame in range(75, 90)}}
    bodies = [[100, airborne.get(frame, 400), 300, 480] for frame in range(total)]
    cuts = {frame: bodies[frame] for frame in airborne}

    pages = build_book([0, 60], total, 224, cuts, bodies, (512, 640))[1:3]

    assert [page["src"][page["pop"]] for page in pages] == [40, 75]


def test_user_given_a_story_full_of_leaps_when_the_pages_are_laid_out_then_the_clip_never_stands_still_for_more_than_a_second():
    """User Given a hero that leaps in every story beat, When the pages are laid out, Then every leap gets its moment but the clip is never held on one picture for more than a second, ending included."""
    starts, total = [0, 60, 120, 180], 240
    bodies = [[100, 20 if 20 <= frame % 60 < 40 else 400, 300, 480] for frame in range(total)]
    cuts = {frame: body for frame, body in enumerate(bodies) if body[1] < 224}

    book = build_book(starts, total, 224, cuts, bodies, (512, 640))
    shown = [book[f["page"]]["src"][f["n"]] for f in build_timeline(book) if "n" in f and "src" in book[f["page"]]]

    longest = run = 1
    for before, after in zip(shown, shown[1:]):
        run = run + 1 if before == after else 1
        longest = max(longest, run)
    assert [page["leap"] for page in book if page["kind"] == "chapter"] == [True] * 4
    assert 1 < longest <= 24


def test_user_given_a_close_up_shot_among_wider_ones_when_the_pages_are_laid_out_then_it_is_not_mistaken_for_a_leap():
    """User Given a film of separate shots where one is a close-up whose body sits high from its first moment and only sways, When the pages are laid out, Then no page holds or cuts anyone out."""
    total = 240
    bodies = [[100, 60 + frame % 9 if 120 <= frame < 180 else 400, 300, 600] for frame in range(total)]
    cuts = {frame: bodies[frame] for frame in range(120, 180)}

    pages = build_book([0, 60, 120, 180], total, 224, cuts, bodies, (512, 640))[1:]

    assert [page["leap"] for page in pages] == [False] * 4


def test_user_given_a_finished_story_when_the_pages_are_laid_out_then_no_moment_of_the_clip_is_shown_twice():
    """User Given a four-beat clip, When the notebook pages are laid out, Then every moment of the clip plays once and in order, and the closing stamp lands on the last page while the clip is still running."""
    total = 240
    bodies = [[100, 400, 300, 480]] * total

    book = build_book([0, 60, 120, 180], total, 0, {}, bodies, (512, 640))
    shown = [book[f["page"]]["src"][f["n"]] for f in build_timeline(book) if "n" in f and "src" in book[f["page"]]]

    assert shown == list(range(total))
    last = book[-1]
    assert last["kind"] == "chapter" and 0 < last["stamp"] < len(last["src"]) - 5


def test_user_given_a_retimed_clip_when_the_chapters_are_cut_then_they_follow_the_story_beats_through_the_pacing():
    """User Given editorial pacing that played the first story beat twice as fast, When the chapters are cut, Then the second chapter starts at the moment that beat now starts in the delivered clip."""
    pacing = [
        {"start_seconds": 0.0, "end_seconds": 1.0, "speed_factor": 2.0},
        {"start_seconds": 1.0, "end_seconds": 4.0, "speed_factor": 0.857142857},
    ]

    assert beat_source_frames(SHOTS, AS_RENDERED, 96) == [0, 24, 48, 72]
    with_units = [{**shot, "time": shot["time"].replace("-", "s-")} for shot in SHOTS]
    assert beat_source_frames(with_units, AS_RENDERED, 96) == [0, 24, 48, 72]
    starts = beat_source_frames(SHOTS, pacing, 96)
    assert starts[0] == 0
    assert starts[1] == pytest.approx(12, abs=1)
    assert starts == sorted(starts) and starts[-1] < 96


def test_user_given_a_news_story_when_the_notebook_copy_is_written_then_every_beat_has_chinese_lettering():
    """User Given a four-beat story, When the notebook lettering is written, Then the writer is told the beats and the news, and a reply that skips a beat or is not in Chinese is refused."""
    manager = ScriptedLLMManager([copy_payload()])
    copy = generate_notebook_copy(PromptClient(mode="llm", manager=manager), character="Kirby", shots=SHOTS, news_context=NEWS)

    assert len(copy["chapters"]) == len(SHOTS)
    asked = json.dumps(manager.text_model.requests[0]["messages"], ensure_ascii=False)
    assert "The hero jumps straight up." in asked and NEWS["title"] in asked

    for bad in (copy_payload(chapters=3), {**copy_payload(), "conclusion": "The end"}):
        client = PromptClient(mode="llm", manager=ScriptedLLMManager([bad], repeat_last=True))
        with pytest.raises(ValueError, match="notebook"):
            generate_notebook_copy(client, character="Kirby", shots=SHOTS, news_context=NEWS)


def build_story_plan(tmp_path, **constraints):
    planner, _, _ = build_runtime(REPO_ROOT, output_root=tmp_path)
    goal = planner.create_goal(
        prompt="",
        media_type="native_h3_story",
        duration_seconds=15,
        style="cute 2D cartoon",
        constraints={
            "character": "Kirby",
            "require_human_review": False,
            "native_h3_storyboard_path": "configs/storyboards/native_h3_15s.yaml",
            **constraints,
        },
    )
    return {node.node_id: node for node in planner.build_plan(goal).nodes}


def test_user_given_the_notebook_is_requested_when_a_native_story_is_planned_then_review_and_package_get_the_notebook_film(tmp_path):
    """User Given the notebook is requested, When a native H3 story is planned, Then it is made after the clip's last repaint and quality check, preview and package all read the notebook film at its own frame rate."""
    nodes = build_story_plan(tmp_path, enable_notebook=True)

    assert nodes["native-h3-notebook"].depends_on == ["native-h3-nvidia-vfx"]
    for node_id in ("native-h3-qa", "native-h3-preview", "native-h3-package"):
        assert "native-h3-notebook" in nodes[node_id].depends_on
    assert nodes["native-h3-package"].inputs["video_node"] == "native-h3-notebook"
    assert nodes["native-h3-qa"].inputs["expected_fps"] == 24
    assert nodes["native-h3-qa"].inputs.get("target_duration") is None


def test_user_given_no_notebook_request_when_a_native_story_is_planned_then_the_clip_is_delivered_as_before(tmp_path):
    """User Given a normal scheduled run, When a native H3 story is planned, Then no notebook step exists and the clip itself is packaged."""
    nodes = build_story_plan(tmp_path)

    assert "native-h3-notebook" not in nodes
    assert nodes["native-h3-package"].inputs["video_node"] == "native-h3-nvidia-vfx"


def test_user_given_the_notebook_flag_when_another_strategy_is_chosen_then_the_run_is_refused(tmp_path):
    """User Given --notebook with a strategy that has no story beats, When the request is built, Then it is refused instead of silently ignored."""
    request = make_character_workflow_request(
        REPO_ROOT,
        REPO_ROOT / "configs" / "characters" / "kirby.yaml",
        preferred_generation_type="text2img",
        notebook=True,
        output_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="notebook"):
        build_goal_payload_from_character_config(request)


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("MEDIAOVERLOAD_REAL_COMFY") != "1", reason="set MEDIAOVERLOAD_REAL_COMFY=1 to run BiRefNet on the real ComfyUI")
def test_user_given_a_real_comfyui_when_the_matte_is_cut_then_it_honours_the_same_contract_as_the_fake(tmp_path):
    """User Given the real ComfyUI with BiRefNet, When a clip is matted, Then the result has the contract the fake promises and the matte is bright on the subject and dark on the background."""
    from agentic.tools.comfyui.matte import ComfySubjectMatteToolset

    clip = render_clip(tmp_path / "h3.mp4", (512, 512), jumps=True, seconds=6)
    result = ComfySubjectMatteToolset().execute({"video_path": str(clip), "run_dir": str(tmp_path / "matte")})

    assert_matte_contract(result, clip)
    frames, masks = read_frames(clip), read_frames(Path(result["matte_path"]))
    subject = hero_pixels(frames[10].astype(int))
    assert masks[10][..., 0][subject].mean() > 180
    assert masks[10][..., 0][~subject].mean() < 40
