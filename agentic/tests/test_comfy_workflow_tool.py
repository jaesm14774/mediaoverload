from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from agentic.tools.comfyui.workflow_tool import ComfyWorkflowSpec, ComfyWorkflowToolset, NodeBinding
from agentic.tools.comfyui.client import ComfyUploadResult


class _FakeGenerator:
    def __init__(self) -> None:
        self.upload_calls: list[str] = []
        self.generate_calls: list[dict[str, object]] = []

    def upload_image(self, image_path: str) -> ComfyUploadResult:
        self.upload_calls.append(image_path)
        return ComfyUploadResult("uploaded_input.png", None)

    def generate(
        self,
        *,
        workflow_path: str,
        updates: list[dict[str, object]],
        output_dir: str,
        file_prefix: str,
        workflow: dict[str, object] | None = None,
        timing_sink: list[dict[str, float | bool]] | None = None,
    ) -> list[str]:
        del workflow
        self.generate_calls.append(
            {
                "workflow_path": workflow_path,
                "updates": updates,
                "output_dir": output_dir,
                "file_prefix": file_prefix,
            }
        )
        saved_file = Path(output_dir) / f"{file_prefix}.png"
        saved_file.parent.mkdir(parents=True, exist_ok=True)
        saved_file.write_text("stub", encoding="utf-8")
        if timing_sink is not None:
            timing_sink.append(
                {
                    "websocket_connect_seconds": 0.0,
                    "workflow_prepare_seconds": 0.0,
                    "queue_submit_seconds": 0.0,
                    "execution_wait_seconds": 0.0,
                    "queue_wait_seconds": 0.0,
                    "server_execution_seconds": 0.0,
                    "execution_start_observed": False,
                    "result_retrieval_seconds": 0.0,
                    "total_seconds": 0.0,
                }
            )
        return [str(saved_file)]


class _OomOnceGenerator(_FakeGenerator):
    def __init__(self) -> None:
        super().__init__()
        self.failed_once = False
        self.restarts = 0

    def restart(self) -> None:
        self.restarts += 1

    def generate(
        self,
        *,
        workflow_path: str,
        updates: list[dict[str, object]],
        output_dir: str,
        file_prefix: str,
        workflow: dict[str, object] | None = None,
        timing_sink: list[dict[str, float | bool]] | None = None,
    ) -> list[str]:
        if not self.failed_once:
            self.failed_once = True
            if timing_sink is not None:
                timing_sink.append({"total_seconds": 0.0})
            raise RuntimeError("Allocation on device 0 would exceed allowed memory (out of memory)")
        return super().generate(
            workflow_path=workflow_path,
            updates=updates,
            output_dir=output_dir,
            file_prefix=file_prefix,
            workflow=workflow,
            timing_sink=timing_sink,
        )


class _OomThenStuckGenerator(_OomOnceGenerator):
    def restart(self) -> None:
        raise RuntimeError("restart refused")


class _FakeAdapter:
    def __init__(self) -> None:
        self.generator = _FakeGenerator()
        self.last_generate_updates: dict[str, object] | None = None

    def load_workflow(self, workflow_path: Path | str) -> dict[str, object]:
        return {
            "42": {"class_type": "PrimitiveString", "inputs": {"value": ""}},
            "84": {"class_type": "LoadImage", "inputs": {"image": ""}},
        }

    def build_generator(self, host: str | None = None, port: int | None = None) -> _FakeGenerator:
        del host, port
        return self.generator

    def resolve_alias(self, workflow_path: str, alias: str) -> str | None:
        del workflow_path
        return {"positive_prompt": "42", "load_image": "84"}.get(alias)

    def generate_updates(
        self,
        *,
        workflow: dict[str, object],
        updates_config: list[dict[str, object]],
        description: str | None,
        seed: int | None,
        workflow_path: str,
    ) -> list[dict[str, object]]:
        self.last_generate_updates = {
            "workflow": workflow,
            "updates_config": updates_config,
            "description": description,
            "seed": seed,
            "workflow_path": workflow_path,
        }
        return updates_config


class _FakeAssetRegistry:
    def __init__(self, temp_root: Path) -> None:
        self.temp_root = temp_root
        self.manifest_requests: list[str] = []

    def get_manifest(self, workflow_name: str) -> SimpleNamespace:
        self.manifest_requests.append(workflow_name)
        return SimpleNamespace(name=workflow_name)

    def materialize_workflow(self, manifest: SimpleNamespace) -> Path:
        workflow_path = self.temp_root / f"{manifest.name}.json"
        workflow_path.write_text("{}", encoding="utf-8")
        return workflow_path


class _NodeInfoGenerator:
    def __init__(self) -> None:
        self.available = {"SamplerSelect": {"input": {}, "output": []}}

    def get_object_info(self, node_type: str) -> dict[str, object]:
        if node_type == "UnavailableNode":
            raise OSError("ComfyUI metadata request failed")
        metadata = self.available.get(node_type)
        return {node_type: metadata} if metadata is not None else {}


class _ComfyStatsHandler(BaseHTTPRequestHandler):
    """The one ComfyUI endpoint execute() checks before rendering."""

    def do_GET(self) -> None:
        body = b"{}" if self.path == "/system_stats" else b""
        self.send_response(200 if body else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class ComfyWorkflowToolsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comfy_server = ThreadingHTTPServer(("127.0.0.1", 0), _ComfyStatsHandler)
        cls.comfy_port = cls.comfy_server.server_port
        cls.comfy_thread = Thread(target=cls.comfy_server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        cls.comfy_thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.comfy_server.shutdown()
        cls.comfy_thread.join(timeout=2)
        cls.comfy_server.server_close()

    def test_user_given_required_nodes_include_a_missing_and_unreachable_type_when_preflight_runs_then_it_reports_both(self) -> None:
        """User Given a workflow requires present, missing, and unreachable ComfyUI nodes When preflight runs Then it reports the unavailable node types together."""
        generator = _NodeInfoGenerator()
        spec = ComfyWorkflowSpec(
            name="comfy.workflow.demo",
            workflow_name="demo",
            output_folder="images",
            file_prefix="demo",
            required_node_types=("SamplerSelect", "MissingNode", "UnavailableNode"),
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"ComfyUI is missing required node type\(s\): MissingNode, UnavailableNode",
        ):
            ComfyWorkflowToolset._check_required_node_types(generator, spec)

    def test_execute_retries_same_workflow_after_provider_oom(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            asset_registry = _FakeAssetRegistry(temp_root)
            toolset = ComfyWorkflowToolset(
                asset_registry=asset_registry, output_root=temp_root, comfy_host="127.0.0.1", comfy_port=self.comfy_port
            )
            adapter = _FakeAdapter()
            adapter.generator = _OomOnceGenerator()
            toolset.adapter = adapter
            toolset.specs = {
                "comfy.workflow.image_to_video": ComfyWorkflowSpec(
                    name="comfy.workflow.image_to_video",
                    workflow_name="demo",
                    output_folder="videos",
                    file_prefix="agentic_i2v",
                    count_payload_key="video_count",
                )
            }
            result = toolset.execute(
                "comfy.workflow.image_to_video",
                {"workflow_name": "demo", "run_dir": str(temp_root), "video_count": 1,
                 "prompt": "Kirby crosses a meadow. The camera follows his steps."},
            )

        self.assertEqual(result["memory_retry_count"], 1)
        self.assertEqual(len(result["saved_files"]), 1)


    def test_user_requests_a_render_given_another_project_is_restarting_comfyui_when_it_starts_then_it_waits_and_renders(self) -> None:
        """User requests a render Given another project is restarting ComfyUI right then When the render starts Then it waits for ComfyUI to answer and renders instead of failing."""
        drops = [True] * 2

        class RestartingComfy(_ComfyStatsHandler):
            def do_GET(self) -> None:
                if drops:
                    drops.pop()
                    self.close_connection = True
                    return
                super().do_GET()

        server = ThreadingHTTPServer(("127.0.0.1", 0), RestartingComfy)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            toolset = ComfyWorkflowToolset(
                asset_registry=_FakeAssetRegistry(temp_root), output_root=temp_root,
                comfy_host="127.0.0.1", comfy_port=server.server_port,
            )
            toolset.adapter = _FakeAdapter()
            toolset.specs = {
                "comfy.workflow.image_to_video": ComfyWorkflowSpec(
                    name="comfy.workflow.image_to_video",
                    workflow_name="demo",
                    output_folder="videos",
                    file_prefix="agentic_i2v",
                    count_payload_key="video_count",
                )
            }
            result = toolset.execute(
                "comfy.workflow.image_to_video",
                {"workflow_name": "demo", "run_dir": str(temp_root), "video_count": 1,
                 "prompt": "Kirby crosses a meadow. The camera follows his steps."},
            )

        self.assertEqual(len(result["saved_files"]), 1)

    def test_user_runs_out_of_memory_given_comfyui_cannot_restart_when_the_retry_is_prepared_then_both_problems_are_reported(self) -> None:
        """User runs out of GPU memory Given ComfyUI cannot restart for the retry When the failure is reported Then it names both the memory problem and the restart problem."""
        with TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            asset_registry = _FakeAssetRegistry(temp_root)
            toolset = ComfyWorkflowToolset(
                asset_registry=asset_registry, output_root=temp_root, comfy_host="127.0.0.1", comfy_port=self.comfy_port
            )
            adapter = _FakeAdapter()
            adapter.generator = _OomThenStuckGenerator()
            toolset.adapter = adapter
            toolset.specs = {
                "comfy.workflow.image_to_video": ComfyWorkflowSpec(
                    name="comfy.workflow.image_to_video",
                    workflow_name="demo",
                    output_folder="videos",
                    file_prefix="agentic_i2v",
                    count_payload_key="video_count",
                )
            }
            with self.assertRaisesRegex(RuntimeError, "out of memory.*restart refused"):
                toolset.execute(
                    "comfy.workflow.image_to_video",
                    {"workflow_name": "demo", "run_dir": str(temp_root), "video_count": 1,
                     "prompt": "Kirby crosses a meadow. The camera follows his steps."},
                )

    def _build_updates_on(self, workflow: dict[str, object], spec: ComfyWorkflowSpec, payload: dict[str, object], *, image_filename: str | None = None) -> list[dict[str, object]]:
        with TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            toolset = ComfyWorkflowToolset(asset_registry=_FakeAssetRegistry(temp_root), output_root=temp_root)
            return toolset._build_updates(
                spec,
                temp_root / f"{spec.workflow_name}.json",
                payload,
                image_filename=image_filename,
                workflow=workflow,
            )

    def test_user_requests_a_prompt_from_a_workflow_with_no_prompt_node_when_updates_are_built_then_the_run_fails_before_any_render(self) -> None:
        """User Given a workflow with no prompt node When a prompt is requested Then the run stops with a clear error instead of rendering something unrelated to the request."""
        workflow = {"7": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512}}}
        spec = ComfyWorkflowSpec(
            name="comfy.workflow.text_to_image",
            workflow_name="no_prompt_node",
            output_folder="images",
            file_prefix="x",
            prompt_binding=NodeBinding(kind="prompt", node_type="PrimitiveString", title="positive"),
        )

        with self.assertRaisesRegex(ValueError, "no_prompt_node.*prompt"):
            self._build_updates_on(workflow, spec, {"prompt": "Kirby in rain"})


class AgenticNodeManagerCustomUpdatesTests(unittest.TestCase):
    """BDD contracts for prompt binding when workflow node types vary."""

    # Minimal workflow that only has CLIPTextEncode nodes (hand-exported graphs look like this)
    CLIP_ONLY_WORKFLOW: dict = {
        "11": {
            "inputs": {"text": "original positive", "clip": ["45", 0]},
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "CLIP Text Encode (Positive Prompt)"},
        },
        "12": {
            "inputs": {"text": "original negative", "clip": ["45", 0]},
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "CLIP Text Encode (Negative Prompt)"},
        },
    }

    def _updates_for(self, prompt: str, negative: str) -> list[dict]:
        from agentic.tools.comfyui.node_manager import AgenticNodeManager
        return AgenticNodeManager.generate_updates(
            self.CLIP_ONLY_WORKFLOW,
            updates_config=[
                {"node_type": "PrimitiveString", "node_index": 0, "inputs": {"value": prompt}, "filter": {"title": "positive"}},
                {"node_type": "PrimitiveString", "node_index": 0, "inputs": {"value": negative}, "filter": {"title": "negative"}},
            ],
        )

    def test_user_given_positive_and_negative_prompt_nodes_when_generating_updates_then_each_prompt_targets_its_own_node(self) -> None:
        """User Given a workflow with separate positive and negative prompt nodes When prompt updates are generated Then each value targets its matching node."""
        updates = self._updates_for("positive text", "negative text")
        clip_updates = [u for u in updates if u["type"] == "CLIPTextEncode"]
        texts_by_title = {u["title"]: u["inputs"]["text"] for u in clip_updates}
        self.assertEqual(
            texts_by_title,
            {"positive": "positive text", "negative": "negative text"},
        )


if __name__ == "__main__":
    unittest.main()
