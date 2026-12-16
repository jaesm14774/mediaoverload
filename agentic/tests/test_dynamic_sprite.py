import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_engine import LLMPromptEngine
from provider_fakes import ScriptedLLMManager
from agentic.runtime.prompting import build_game_sprite_reference_context, normalize_dynamic_sprite_beats
from agentic.app.generation_routing import _load_global_routing_config
from agentic.tools.sprite_adapter import SpriteAdapter


def test_user_given_the_game_sprite_route_when_its_context_is_built_then_it_asks_for_a_readable_character_in_the_selected_style_and_no_list_of_moves() -> None:
    """User Given the game-sprite route When its context is built Then it lets the selected style render the character, never asks for pixel art, and has no fixed list of moves to copy."""

    repo_root = Path(__file__).resolve().parents[2]
    strategy_context = _load_global_routing_config(repo_root)["strategy_contexts"]["game_sprite"]
    goal = GoalRequest(
        prompt="a jelly star folds into a paper plane and circles back",
        media_type="game_sprite",
        constraints={"strategy_context": strategy_context},
    )

    context = build_game_sprite_reference_context(goal)

    contract = context["visual_contract"].casefold()
    assert "selected style" in contract and "silhouette" in contract
    assert "pixel" not in contract
    assert "creative_inspiration" not in strategy_context
    assert set(context) == {"pack_version", "visual_contract"}


def test_user_given_a_news_happening_when_sprite_prompts_are_prepared_then_the_model_is_asked_to_act_it_out_not_to_fight() -> None:
    """User Given a run whose news happening is mapped to a scene When sprite prompts are prepared Then the model is asked to act out that happening as an everyday action and is told it is never an attack, with no list of game moves."""

    repo_root = Path(__file__).resolve().parents[2]
    class FakeTextModel:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def chat_completion(self, messages: list[dict], **_kwargs: object) -> str:
            self.calls.append({"messages": messages})
            beats = [
                {
                    "time_start": index / 4,
                    "time_end": (index + 1) / 4,
                    "purpose": f"beat_{index + 1}",
                    "action": f"the subject continues beat {index + 1}",
                    "body_change": "the silhouette changes with the force",
                    "spatial_change": "the subject follows one readable path",
                    "cause": "the previous beat supplies momentum",
                    "transition": "the motion continues directly",
                }
                for index in range(4)
            ]
            return json.dumps(
                {
                    "motion_name": "reference_inspired_motion",
                    "layout_mode": "single_motion",
                    "motion_plan_mode": "choreographed_action_graph",
                    "creative_twist": "a redirected physical consequence",
                    "background_color": "cyan",
                    "image_prompt": "one clean jelly star",
                    "video_prompt": "The jelly star follows one continuous physical action.",
                    "negative_prompt": "clutter",
                    "animation_kind": "one_shot",
                    "fps": 12,
                    "video_duration_seconds": 8,
                    "beats": beats,
                }
            )

    class FakeManager:
        def __init__(self) -> None:
            self.text_model = FakeTextModel()

    manager = FakeManager()
    plan = LLMPromptEngine(mode="llm", manager=manager).build_dynamic_sprite_motion_plan(
        GoalRequest(
            prompt="a jelly star folds into a paper plane and circles back",
            media_type="game_sprite",
            style="bright toy game art",
            constraints={
                "character": "jelly star",
                "news_source_anchors": [
                    {"source_excerpt": "x", "visual_mapping": "the jelly star hugs an empty pot"}
                ],
                "strategy_context": _load_global_routing_config(repo_root)["strategy_contexts"]["game_sprite"],
            },
        )
    )

    prompt = str(manager.text_model.calls[0]["messages"][1]["content"])
    system = str(manager.text_model.calls[0]["messages"][0]["content"])
    assert "the jelly star hugs an empty pot" in prompt
    assert "never an attack" in system
    assert "inspiration notes" not in prompt.casefold()
    assert "chroma-key" not in prompt.casefold()
    assert "atlas" not in prompt.casefold()
    assert "-second clip" not in prompt.casefold()
    assert "do not assign or register abilities" not in prompt
    assert "action_reference_pack" in plan
    assert "chroma_color" not in plan
    assert "chroma_threshold" not in plan
    assert "action_references" not in plan
    assert "idle, walk, jump, attack" not in prompt.lower()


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


def test_user_given_a_model_motion_prompt_when_planned_then_it_is_not_rewritten_by_a_creative_gate() -> None:
    """User Given a model motion prompt When the plan is normalized Then the motion prompt is preserved."""
    manager = ScriptedLLMManager([{'motion_name': 'unsafe_generated_motion', 'layout_mode': 'single_motion', 'image_prompt': 'one clean jelly star', 'video_prompt': 'The body compresses its round body into a tight spring coil.', 'negative_prompt': 'no clutter', 'animation_kind': 'one_shot', 'fps': 12, 'video_duration_seconds': 5, 'frame_map': [{'index': index, 'beat': f'beat_{index}', 'description': 'motion'} for index in range(16)]}])
    plan = LLMPromptEngine(mode='llm', manager=manager).build_dynamic_sprite_motion_plan(GoalRequest(prompt='a jelly star compresses into a spring and returns', media_type='game_sprite', style='bright toy game art', constraints={'character': 'jelly star'}))
    assert 'compresses its round body into a tight spring coil' in plan['video_prompt'].lower()
    assert plan['negative_prompt'] == ''


def test_user_given_a_game_sprite_prompt_when_no_model_is_available_then_fallback_keeps_the_prompt() -> None:
    """User Given a game-sprite prompt When no model is available Then the fallback keeps the prompt."""

    plan = LLMPromptEngine(mode="template").build_dynamic_sprite_motion_plan(
        GoalRequest(
            prompt="a jelly star compresses into a spring and returns",
            media_type="game_sprite",
            style="bright toy game art",
            constraints={"character": "jelly star"},
        )
    )

    assert "compresses into a spring" in plan["video_prompt"].lower()
    assert "a jelly star compresses into a spring and returns" in plan["image_prompt"].lower()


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


def _shaded_backdrop_frames(directory: Path, specks: bool) -> list[str]:
    """One shaded character on green; optionally a light speck drifting on the backdrop."""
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
        if specks:
            left = 4 + index * 4
            draw.ellipse((left, 6, left + 22, 28), fill=(235, 235, 250))
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))
    return paths


def test_user_given_a_character_on_a_flat_green_backdrop_when_packaged_then_the_sprite_is_a_transparent_full_colour_atlas(
    tmp_path: Path,
) -> None:
    """User Given sixteen frames of one shaded character on a flat green backdrop When packaging runs Then the atlas shows only the character on transparency, keeps its shading and soft edges, and is not reduced to a block grid."""
    paths = _shaded_backdrop_frames(tmp_path / "source", specks=False)

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "sprite"), cell_width=96, cell_height=96, fps=12, loop=True
    )

    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    atlas = Image.open(result["atlas_path"])
    gif = Image.open(result["gif_path"])
    first_cell = atlas.crop((0, 0, 96, 96))
    alpha_values = set(first_cell.getchannel("A").getdata())
    opaque_colors = {pixel[:3] for pixel in first_cell.getdata() if pixel[3] == 255}

    assert manifest["grid"] == {"rows": 4, "columns": 4}
    assert manifest["frame_count"] == 16
    assert manifest["qa"]["passed"] is True
    assert atlas.size == (384, 384)
    assert first_cell.getpixel((0, 0))[3] == 0
    assert first_cell.getchannel("A").getbbox() is not None
    assert not any(color[1] > 200 and color[0] < 80 for color in opaque_colors)
    assert len(opaque_colors) > 64, "gradient shading must survive packaging"
    assert alpha_values - {0, 255}, "edges must be anti-aliased, not a hard cut"
    assert gif.n_frames == 16
    assert gif.info["loop"] == 0
    assert gif.size[0] > 96 and gif.size[1] > 96
    assert gif.convert("RGBA").getpixel((0, 0))[3] == 0


def test_user_given_light_specks_drifting_over_the_backdrop_when_packaged_then_only_the_character_remains(
    tmp_path: Path,
) -> None:
    """User Given a video whose backdrop gains light specks that drift while the character stays When packaging runs Then no speck is left beside the character in any frame."""
    clean = SpriteAdapter().build_from_frames(
        _shaded_backdrop_frames(tmp_path / "clean", specks=False),
        output_dir=str(tmp_path / "clean-output"), cell_width=96, cell_height=96,
    )
    specked = SpriteAdapter().build_from_frames(
        _shaded_backdrop_frames(tmp_path / "specked", specks=True),
        output_dir=str(tmp_path / "specked-output"), cell_width=96, cell_height=96,
    )

    for clean_path, specked_path in zip(clean["frame_paths"], specked["frame_paths"]):
        clean_box = Image.open(clean_path).getchannel("A").point(lambda v: 255 if v >= 128 else 0).getbbox()
        specked_box = Image.open(specked_path).getchannel("A").point(lambda v: 255 if v >= 128 else 0).getbbox()
        assert specked_box == clean_box


def test_user_given_a_character_that_travels_across_the_frame_when_packaged_then_it_is_kept_in_every_frame(
    tmp_path: Path,
) -> None:
    """User Given a skill where the character moves far between sampled frames When packaging runs Then the character is present in every frame instead of being erased as backdrop noise."""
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

    assert result["qa"]["passed"] is True
    assert all(count > 0 for count in result["qa"]["opaque_pixel_count"])


def test_user_given_a_bright_character_when_the_gif_preview_is_made_then_its_edge_is_not_darkened(
    tmp_path: Path,
) -> None:
    """User Given a bright character with soft edges When the preview GIF is written Then its outline pixels are about as bright as the character, not a dark ring."""
    directory = tmp_path / "bright"
    directory.mkdir()
    paths = []
    for index in range(16):
        image = Image.new("RGB", (128, 128), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((34 + index, 34, 94 + index, 94), fill=(255, 235, 60))
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "bright-output"), cell_width=96, cell_height=96
    )

    gif = Image.open(result["gif_path"]).convert("RGBA")
    opaque = [pixel for pixel in gif.getdata() if pixel[3] == 255]
    brightness = [sum(pixel[:3]) / 3 for pixel in opaque]
    assert min(brightness) > 0.75 * (sum(brightness) / len(brightness))


def test_user_given_a_backdrop_whose_green_drifts_between_frames_when_packaged_then_every_frame_is_cut_out(
    tmp_path: Path,
) -> None:
    """User Given a video whose green backdrop shifts shade from frame to frame When packaging runs Then no frame keeps a backdrop."""
    shades = [(32, 180, 48), (60, 225, 90), (0, 255, 0), (20, 200, 30)] * 4
    paths = _green_backdrop_frames(tmp_path / "drift", shades)

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "drift-output"), cell_width=64, cell_height=64
    )

    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    for record in manifest["frames"]:
        frame = Image.open(record["path"]).convert("RGBA")
        assert frame.getpixel((1, 1))[3] == 0
        assert frame.getpixel((32, 32))[3] == 255
    assert all(check for check in result["qa"]["checks"].values())


def test_user_given_one_screen_filling_burst_when_packaged_then_the_character_stays_large_in_the_other_frames(
    tmp_path: Path,
) -> None:
    """User Given a skill where one frame flashes a screen-filling burst When packaging runs Then the character keeps a readable size in the ordinary frames instead of shrinking to fit the burst."""
    directory = tmp_path / "burst"
    directory.mkdir()
    paths = []
    for index in range(16):
        image = Image.new("RGB", (192, 192), (0, 255, 0))
        draw = ImageDraw.Draw(image)
        if index == 9:
            draw.ellipse((4, 4, 188, 188), fill=(255, 140, 40))
        draw.ellipse((78, 80, 118, 120), fill=(250, 150, 190), outline=(120, 30, 70), width=2)
        path = directory / f"frame-{index + 1:02d}.png"
        image.save(path)
        paths.append(str(path))

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "burst-output"), cell_width=128, cell_height=128
    )

    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    ordinary = Image.open(manifest["frames"][0]["path"]).convert("RGBA")
    bbox = ordinary.getchannel("A").getbbox()
    assert bbox is not None
    assert (bbox[2] - bbox[0]) >= 0.5 * 128


def test_user_given_a_frame_without_any_green_backdrop_when_packaged_then_it_stays_visible(
    tmp_path: Path,
) -> None:
    """User Given one solid red frame among green-backdrop frames When packaging runs Then the red frame is not erased."""
    source_dir = tmp_path / "varied"
    paths = _green_backdrop_frames(source_dir, [(0, 255, 0)] * 16)
    Image.new("RGB", (128, 96), (224, 14, 0)).save(paths[4])

    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "varied-output"), cell_width=32, cell_height=32
    )

    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    fifth_frame = Image.open(manifest["frames"][4]["path"]).convert("RGBA")
    assert result["qa"]["passed"] is True
    assert fifth_frame.getpixel((16, 16))[3] == 255
    assert len(manifest["frames"]) == 16


def test_user_given_sprite_touches_a_non_floor_edge_when_packaged_then_discord_can_review_it(tmp_path: Path) -> None:
    """User Given a generated frame touches an edge When it is packaged Then it remains available for Discord review."""

    source_dir = tmp_path / "clipped-subject"
    source_dir.mkdir()
    source_paths = []
    for index in range(16):
        image = Image.new("RGB", (128, 96), (255, 0, 255))
        draw = ImageDraw.Draw(image)
        left = 0 if index == 7 else 40
        draw.rectangle((left, 24, left + 28, 60), fill=(30, 180, 255))
        path = source_dir / f"frame-{index:02d}.png"
        image.save(path)
        source_paths.append(str(path))

    result = SpriteAdapter().build_from_frames(
        source_paths,
        output_dir=str(tmp_path / "clipped-output"),
        cell_width=64,
        cell_height=64,
    )

    assert result["qa"]["passed"] is True
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    packaged_frame = Image.open(manifest["frames"][7]["path"]).convert("RGBA")
    assert packaged_frame.getchannel("A").getbbox() is not None


def test_user_given_a_packaged_sprite_when_it_goes_to_review_then_the_clip_shows_the_cut_out_sprite_on_a_plain_backdrop_not_the_green_screen(
    tmp_path: Path,
) -> None:
    """User Given a sprite rendered on a green screen When it is packaged and its media is collected for review Then the only clip offered is a looping video of the cut-out sprite on a plain backdrop, with no green in it."""
    from agentic.app.character_publishing import collect_media_paths_from_run_result
    from agentic.tools.ffmpeg_adapter import FFmpegAdapter

    paths = _green_backdrop_frames(tmp_path / "source", [(0, 255, 0)] * 16)
    result = SpriteAdapter().build_from_frames(
        paths, output_dir=str(tmp_path / "sprite"), cell_width=32, cell_height=32, fps=12, loop=True
    )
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
