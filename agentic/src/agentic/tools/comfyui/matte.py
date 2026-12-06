"""Subject matte of a clip through ComfyUI's BiRefNet nodes.

Contract: given a video, produce a grayscale matte video that matches it frame for frame, at its own size and rate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic.runtime.registry import ToolRegistry
from agentic.tools.comfyui.adapter import ComfyAdapter
from agentic.tools.comfyui.client import require_node_types
from agentic.tools.comfyui.process import comfy_endpoint, render_alone
from agentic.tools.ffmpeg_adapter import FFmpegAdapter

# A mask tensor for this many 720 px frames stays well inside host memory.
CHUNK_FRAMES = 96
MODEL_NAME = "birefnet\\birefnet.safetensors"


def build_matte_workflow(
    video_name: str, *, frame_count: int, skip_first_frames: int, frame_rate: float, output_prefix: str
) -> dict[str, dict[str, Any]]:
    return {
        "1": {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": video_name,
                "force_rate": 0,
                "custom_width": 0,
                "custom_height": 0,
                "frame_load_cap": frame_count,
                "skip_first_frames": skip_first_frames,
                "select_every_nth": 1,
                "format": "None",
            },
        },
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": MODEL_NAME}},
        "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "5": {"class_type": "CreateVideo", "inputs": {"images": ["4", 0], "fps": frame_rate, "bit_depth": 8}},
        "6": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["5", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
                "codec.encoding": "re-encode",
                "codec.encoding.crf": 12.0,
            },
        },
    }


class ComfySubjectMatteToolset:
    REQUIRED_NODES = {
        "VHS_LoadVideo",
        "LoadBackgroundRemovalModel",
        "RemoveBackground",
        "MaskToImage",
        "CreateVideo",
        "SaveVideo",
    }

    def __init__(self, comfy_host: str | None = None, comfy_port: int | None = None, adapter: ComfyAdapter | None = None) -> None:
        self.comfy_host, self.comfy_port = comfy_endpoint(comfy_host, comfy_port)
        self.adapter = adapter or ComfyAdapter()

    def register_tools(self, registry: ToolRegistry) -> None:
        registry.register("comfy.subject_matte", self.execute, "Cut the foreground subject of a clip with BiRefNet")

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        source = Path(str(payload["video_path"])).resolve()
        run_dir = Path(str(payload["run_dir"])).resolve()
        ffmpeg = FFmpegAdapter()
        info = ffmpeg.probe_media(str(source))
        total = ffmpeg.count_video_frames(str(source))
        chunk_dir = run_dir / "matte_chunks"
        chunks: list[str] = []
        # The upscaler that ran just before may still be resident, and so would BiRefNet afterwards.
        with render_alone(
            self.comfy_host,
            self.comfy_port,
            lambda: self.adapter.build_generator(host=self.comfy_host, port=self.comfy_port),
        ) as generator:
            require_node_types(generator, self.REQUIRED_NODES, description="subject matte node(s)")
            uploaded = generator.upload_image(str(source)).comfy_path
            for number, start in enumerate(range(0, total, CHUNK_FRAMES), start=1):
                count = min(CHUNK_FRAMES, total - start)
                paths = generator.generate(
                    workflow_path=str(source),
                    workflow=build_matte_workflow(
                        uploaded,
                        frame_count=count,
                        skip_first_frames=start,
                        frame_rate=info["frame_rate"],
                        output_prefix=f"MediaOverload/Matte/{run_dir.name}/chunk_{number:03d}",
                    ),
                    updates=[],
                    output_dir=str(chunk_dir),
                    file_prefix=f"chunk_{number:03d}",
                )
                videos = [path for path in paths if Path(path).suffix.lower() == ".mp4"]
                if len(videos) != 1 or ffmpeg.count_video_frames(videos[0]) != count:
                    raise RuntimeError(f"ComfyUI matte chunk {number} did not return {count} frames: {paths}")
                chunks.append(videos[0])

        matte = ffmpeg.concat_videos(chunks, str(run_dir / "video" / "matte.mp4"))
        if ffmpeg.count_video_frames(matte) != total:
            raise RuntimeError("The joined matte does not match the clip frame for frame")
        return {
            "matte_path": matte,
            "frame_count": total,
            "width": info["width"],
            "height": info["height"],
            "fps": info["frame_rate"],
        }


def register_comfy_subject_matte_tools(registry: ToolRegistry, comfy_host: str | None = None, comfy_port: int | None = None) -> None:
    ComfySubjectMatteToolset(comfy_host, comfy_port).register_tools(registry)
