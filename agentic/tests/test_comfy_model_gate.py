"""Changing models never happens inside a ComfyUI process that already holds other models (docs/comfyui_h3.md).

Entry point is the generator every render tool uses; ComfyUI is the fake in comfy_fake.py, which refuses and accepts
prompts with the add-on's real guard.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib import error, request

from comfy_fake import PICTURE, FakeComfy, graph

from agentic.tools.comfyui.client import AgenticMediaGenerator
from agentic.tools.comfyui.matte import ComfySubjectMatteToolset

KREA = graph("krea2_turbo.safetensors", "qwen_text_encoder.safetensors")
KLEIN = graph("flux2_klein.gguf")
H3 = graph("minimax_h3.safetensors")
VFX = graph(nodes=("VHS_LoadVideo", "RTXVideoSuperResolution", "SaveVideo"))


class _Studio(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def comfy(self, **options: bool) -> FakeComfy:
        server = FakeComfy(**options)
        server.__enter__()
        self.addCleanup(server.__exit__)
        return server

    def generator(self, comfy: FakeComfy) -> AgenticMediaGenerator:
        generator = AgenticMediaGenerator("127.0.0.1", comfy.port, timeout=20)
        generator.communicator.restart_poll_seconds = 0.01
        generator.communicator.restart_quiet_seconds = 0.3
        self.addCleanup(lambda: generator.communicator.ws.close())
        return generator

    def render(self, generator: AgenticMediaGenerator, workflow: dict) -> list[str]:
        return generator.generate(workflow_path="demo.json", workflow=workflow, updates=[], output_dir=str(self.folder))


class ModelSwitchTests(_Studio):
    def test_user_renders_two_pictures_with_the_same_models_given_a_fresh_comfyui_when_the_second_is_submitted_then_comfyui_is_not_restarted(self) -> None:
        """User renders two pictures with the same models Given a freshly started ComfyUI When the second one is submitted Then ComfyUI is not restarted and both pictures arrive."""
        comfy = self.comfy()
        generator = self.generator(comfy)

        first = self.render(generator, KREA)
        second = self.render(generator, KREA)

        self.assertEqual(comfy.restarts, 0)
        self.assertEqual([Path(path).read_bytes() for path in first + second], [PICTURE, PICTURE])

    def test_user_switches_models_given_comfyui_holds_another_model_when_the_picture_is_submitted_then_comfyui_is_restarted_first(self) -> None:
        """User switches models Given ComfyUI still holds the previous picture's model When a picture with another model is submitted Then ComfyUI restarts first and the new model only runs in the new process."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        self.render(generator, KREA)

        saved = self.render(generator, KLEIN)

        self.assertEqual(comfy.accepted, [(1, KREA), (2, KLEIN)])
        self.assertEqual(Path(saved[0]).read_bytes(), PICTURE)

    def test_user_upscales_with_nvidia_vfx_given_comfyui_just_rendered_h3_when_the_upscale_is_submitted_then_comfyui_is_restarted_first(self) -> None:
        """User upscales with NVIDIA VFX, which names no model file Given ComfyUI still holds H3 When the upscale is submitted Then ComfyUI restarts first."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        self.render(generator, H3)

        self.render(generator, VFX)

        self.assertEqual(comfy.accepted, [(1, H3), (2, VFX)])

    def test_user_upscales_inside_the_same_workflow_given_comfyui_holds_its_model_when_the_prompt_adds_a_node_that_loads_its_own_then_comfyui_is_restarted_first(self) -> None:
        """User adds NVIDIA VFX to a workflow Given ComfyUI already holds that workflow's model file When the prompt adds the upscaler, which loads its own model without naming a file Then ComfyUI restarts first."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        upscaled = graph("minimax_h3.safetensors", nodes=("RTXVideoSuperResolution", "SaveImage"))
        self.render(generator, H3)

        self.render(generator, upscaled)

        self.assertEqual(comfy.accepted, [(1, H3), (2, upscaled)])

    def _submit_from_the_web_page(self, comfy: FakeComfy, workflow: dict, prompt_id: str) -> int:
        body = json.dumps({"prompt": workflow, "client_id": "web-page", "prompt_id": prompt_id}).encode()
        submit = request.Request(f"http://127.0.0.1:{comfy.port}/prompt", data=body, headers={"Content-Type": "application/json"})
        with request.urlopen(submit, timeout=5) as response:
            return response.status

    def test_user_switches_models_in_the_web_page_given_comfyui_holds_another_model_when_the_prompt_is_submitted_then_it_is_accepted(self) -> None:
        """User switches models in the ComfyUI page Given ComfyUI holds the previous model When the page submits a prompt with another model Then it is accepted, not refused."""
        comfy = self.comfy()
        self.render(self.generator(comfy), KREA)

        status = self._submit_from_the_web_page(comfy, H3, "from-the-page")

        self.assertEqual(status, 200)
        self.assertEqual(comfy.accepted, [(1, KREA), (1, H3)])

    def test_user_renders_after_switching_models_in_the_web_page_given_the_page_loaded_other_models_when_the_run_submits_then_comfyui_is_restarted_first(self) -> None:
        """User renders after trying another model in the page Given the page left a different model in ComfyUI When a run submits its picture Then ComfyUI restarts first and the picture arrives."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        self.render(generator, KREA)
        self._submit_from_the_web_page(comfy, H3, "from-the-page")

        saved = self.render(generator, KREA)

        self.assertEqual(comfy.restarts, 1)
        self.assertEqual(Path(saved[0]).read_bytes(), PICTURE)

    def test_user_switches_models_given_comfyui_can_no_longer_restart_when_the_picture_is_submitted_then_nothing_runs_and_the_failure_says_why(self) -> None:
        """User switches models Given ComfyUI can no longer restart itself When a picture with another model is submitted Then nothing is loaded beside the old model and the failure says the restart was refused."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        self.render(generator, H3)
        comfy.can_restart = False

        with self.assertRaisesRegex(RuntimeError, "restart"):
            self.render(generator, KREA)

        self.assertEqual(comfy.accepted, [(1, H3)])

    def test_user_switches_models_given_another_run_is_rendering_when_the_picture_is_submitted_then_the_other_render_finishes_before_the_restart(self) -> None:
        """User switches models Given another run's render is still going When my picture with another model is submitted Then it waits for that render to finish instead of cutting it off, and then runs in a new process."""
        comfy = self.comfy()
        other, mine = self.generator(comfy), self.generator(comfy)
        comfy.hold_renders = True
        with ThreadPoolExecutor(max_workers=2) as pool:
            theirs = pool.submit(self.render, other, H3)
            comfy.wait_until(lambda: len(comfy.accepted) == 1)
            reads = comfy.queue_reads
            waiting = pool.submit(self.render, mine, KREA)
            comfy.wait_until(lambda: comfy.queue_reads >= reads + 3)
            self.assertEqual(comfy.restarts, 0)

            comfy.finish_renders()

            theirs.result(timeout=20)
            waiting.result(timeout=20)
        self.assertEqual(comfy.lost_renders, [])
        self.assertEqual(comfy.accepted, [(1, H3), (2, KREA)])

    def test_user_and_another_run_submit_at_the_same_moment_given_different_models_when_both_render_then_they_never_share_a_process(self) -> None:
        """User and another run submit at the same moment Given they use different models When both render Then each model gets its own ComfyUI process and both finish."""
        comfy = self.comfy()
        generators = [self.generator(comfy) for _ in range(4)]
        workflows = [KREA, KLEIN, KREA, KLEIN]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self.render, generators, workflows))

        self.assertEqual(len(results), 4)
        self.assertEqual(comfy.lost_renders, [])
        for process in {number for number, _ in comfy.accepted}:
            models = {json.dumps(workflow) for number, workflow in comfy.accepted if number == process}
            self.assertEqual(len(models), 1, f"process {process} loaded two model sets")

    def test_user_renders_again_given_someone_else_restarted_comfyui_in_between_when_the_picture_is_submitted_then_it_still_arrives(self) -> None:
        """User renders again Given another run restarted ComfyUI in between When the next picture is submitted Then it reconnects and the picture arrives."""
        comfy = self.comfy()
        generator = self.generator(comfy)
        self.render(generator, KREA)
        comfy.restart_by_someone_else()

        saved = self.render(generator, KREA)

        self.assertEqual(Path(saved[0]).read_bytes(), PICTURE)

    def test_user_presses_restart_in_the_browser_given_a_render_is_going_when_comfyui_receives_it_then_it_refuses_and_the_render_survives(self) -> None:
        """User presses Restart in the ComfyUI page Given a render is still going When ComfyUI receives it Then it refuses and the render survives."""
        comfy = self.comfy()
        comfy.hold_renders = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            rendering = pool.submit(self.render, self.generator(comfy), H3)
            comfy.wait_until(lambda: len(comfy.accepted) == 1)
            reboot = request.Request(f"http://127.0.0.1:{comfy.port}/v2/manager/reboot", data=b"{}",
                                     headers={"Content-Type": "application/json"}, method="POST")

            with self.assertRaises(error.HTTPError) as refused:
                request.urlopen(reboot, timeout=5)

            self.assertEqual(refused.exception.code, 409)
            comfy.finish_renders()
            rendering.result(timeout=20)
        self.assertEqual(comfy.restarts, 0)

    def test_user_renders_given_comfyui_lacks_the_addon_when_a_picture_is_submitted_then_nothing_runs_and_the_failure_names_the_addon(self) -> None:
        """User renders Given ComfyUI was installed without MediaOverload's add-on When a picture is submitted Then nothing runs unprotected and the failure says which add-on to install."""
        comfy = self.comfy(with_addon=False)

        with self.assertRaisesRegex(RuntimeError, "mediaoverload_guard"):
            self.render(self.generator(comfy), KREA)

        self.assertEqual(comfy.accepted, [])


class _ChunkFailsThenComfyStaysStuck:
    """The matte's generator: the chunk render fails, and from then on ComfyUI cannot restart."""

    def __init__(self, comfy: FakeComfy) -> None:
        self.comfy = comfy

    def close(self) -> None:
        pass

    def build_generator(self, **_options: object) -> "_ChunkFailsThenComfyStaysStuck":
        return self

    def get_object_info(self, node_type: str) -> dict:
        return {node_type: {}}

    def upload_image(self, _path: str) -> SimpleNamespace:
        return SimpleNamespace(comfy_path="working.mp4")

    def generate(self, **_job: object) -> list[str]:
        self.comfy.can_restart = False
        raise RuntimeError("the matte chunk ran out of memory")


class _CutsNothingThenComfyStaysStuck(_ChunkFailsThenComfyStaysStuck):
    """The matte's generator: the chunk renders, and from then on ComfyUI cannot restart."""

    def generate(self, **job: object) -> list[str]:
        self.comfy.can_restart = False
        matte = Path(str(job["output_dir"])) / "chunk.mp4"
        matte.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=white:size=64x64:rate=24:duration=0.5",
                        "-pix_fmt", "yuv420p", str(matte)], check=True)
        return [str(matte)]


class MatteFailureTests(_Studio):
    def _clip(self) -> Path:
        clip = self.folder / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=0.5",
                        "-f", "lavfi", "-i", "sine=duration=0.5", "-shortest", "-pix_fmt", "yuv420p", str(clip)], check=True)
        return clip

    def test_user_cuts_out_a_subject_given_the_render_succeeds_and_comfyui_then_cannot_restart_when_the_run_reports_then_it_fails_naming_the_restart(self) -> None:
        """User cuts a subject out of a clip Given the matte renders and ComfyUI then cannot restart When the run reports Then it fails naming the restart, instead of leaving a loaded model behind unnoticed."""
        comfy = self.comfy(down_seconds=2.5)
        matte = ComfySubjectMatteToolset("127.0.0.1", comfy.port, adapter=_CutsNothingThenComfyStaysStuck(comfy))

        with self.assertRaisesRegex(RuntimeError, "restart after render failed"):
            matte.execute({"video_path": str(self._clip()), "run_dir": str(self.folder / "run")})

        self.assertEqual(comfy.restarts, 1)

    def test_user_cuts_out_a_subject_given_the_render_fails_and_comfyui_then_cannot_restart_when_the_run_reports_then_the_render_failure_is_still_named(self) -> None:
        """User cuts a subject out of a clip Given the matte render fails and ComfyUI then cannot restart When the run reports the failure Then it names what went wrong with the render, not only the restart."""
        comfy = self.comfy(down_seconds=2.5)
        matte = ComfySubjectMatteToolset("127.0.0.1", comfy.port, adapter=_ChunkFailsThenComfyStaysStuck(comfy))

        with self.assertRaisesRegex(RuntimeError, "ran out of memory") as failure:
            matte.execute({"video_path": str(self._clip()), "run_dir": str(self.folder / "run")})

        self.assertIn("restart", " ".join(failure.exception.__notes__))


if __name__ == "__main__":
    unittest.main()
