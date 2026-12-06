"""Skill: retell a finished native story clip as a notebook film."""

from __future__ import annotations

import os
from pathlib import Path

from agentic.runtime.contracts import SkillContext, SkillResult
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.prompt_tasks.notebook import generate_notebook_copy
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.skills.shared import VIDEO_SUFFIXES, build_run_dir, first_file
from agentic.tools.notebook_layout import CLIP_MAX_WIDTH, FPS, beat_start_seconds


class NotebookSkills:
    def __init__(self, tools: ToolRegistry, output_root: Path, llm_engine: LLMPromptEngine | None = None) -> None:
        self.tools = tools
        self.output_root = Path(output_root)
        self._llm_engine = llm_engine

    @property
    def llm_engine(self) -> LLMPromptEngine:
        if self._llm_engine is None:
            self._llm_engine = LLMPromptEngine(mode=os.environ.get("AGENTIC_LLM_MODE", "llm"))
        return self._llm_engine

    def compose(self, context: SkillContext) -> SkillResult:
        inputs = context.node.inputs
        outputs = context.state.node_outputs
        clip = first_file(outputs.get(str(inputs["video_node"])), ("saved_files", "final_video_path", "video_path"), VIDEO_SUFFIXES)
        if not clip:
            raise RuntimeError("The notebook film needs the finished clip")
        render = outputs.get(str(inputs["render_node"])) or {}
        shots = list((render.get("generated_storyboard") or {}).get("native_shots") or [])
        if not shots:
            raise RuntimeError("The notebook film needs the clip's story beats")
        beat_start_seconds(shots)  # refuse unreadable beats before paying for the lettering and the matte
        pacing = (outputs.get(str(inputs["pacing_node"])) or {}).get("pacing_segments")
        if not pacing:
            raise RuntimeError("The notebook film needs the pacing timeline to place its chapters")
        lettering = generate_notebook_copy(
            self.llm_engine.client,
            character=str(context.plan.goal.constraints.get("character") or "the protagonist"),
            shots=shots,
            news_context=dict(render.get("news_context") or {}),
        )
        run_dir = build_run_dir(self.output_root, context.plan.goal.prompt, "notebook", default_slug="notebook")
        working = self.tools.call(
            "media.conform_clip",
            {"video_path": clip, "output_path": str(run_dir / "video" / "working.mp4"), "frame_rate": FPS, "max_width": CLIP_MAX_WIDTH},
        )["video_path"]
        matte = self.tools.call("comfy.subject_matte", {"video_path": working, "run_dir": str(run_dir)})
        film = self.tools.call(
            "media.notebook_film",
            {
                "video_path": working,
                "matte_path": matte["matte_path"],
                "shots": shots,
                "pacing_segments": list(pacing),
                "lettering": lettering,
                "output_path": str(run_dir / "video" / "notebook.mp4"),
            },
        )
        return SkillResult(
            status="success",
            outputs={**film, "final_video_path": film["video_path"], "source_video_path": clip, "lettering": lettering},
            metrics={"duration_seconds": film["duration_seconds"], "breakout_frames": len(film["layout"]["breakout_frames"])},
            logs=[
                f"Filmed the clip as a notebook ({film['duration_seconds']:.1f} s, "
                f"{len(film['layout']['breakout_frames'])} frames of a leap out of the photo)."
            ],
        )


def register_notebook_skills(
    skill_registry: SkillRegistry, tool_registry: ToolRegistry, output_root: Path, llm_engine: LLMPromptEngine | None = None
) -> None:
    skills = NotebookSkills(tool_registry, output_root, llm_engine=llm_engine)
    skill_registry.register("media.video.notebook", skills.compose, "Retell a native story clip as a code-drawn notebook film")
