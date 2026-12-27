from __future__ import annotations

import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from agentic.assets.registry import AssetRegistry
from agentic.tools.comfyui.workflow_tool import ComfyWorkflowToolset

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_user_given_comfyui_is_unavailable_when_an_image_render_is_requested_then_run_directory_is_not_created(
    tmp_path: Path,
) -> None:
    """User Given ComfyUI is unavailable When an image render is requested Then no empty run directory is left behind."""
    run_dir = tmp_path / "run"
    toolset = ComfyWorkflowToolset(
        asset_registry=AssetRegistry(PROJECT_ROOT),
        output_root=tmp_path / "tool-output",
        comfy_host="127.0.0.1",
        comfy_port=_unused_loopback_port(),
    )

    toolset.restart_wait_seconds = 0

    with pytest.raises(RuntimeError, match="ComfyUI is not reachable"):
        toolset.execute(
            "comfy.workflow.text_to_image",
            {"run_dir": str(run_dir), "prompt": "A paper lantern over a quiet canal."},
        )

    assert not run_dir.exists()


class _BrokenServer(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_error(500)

    def log_message(self, *_args: object) -> None:
        pass


def test_user_given_the_comfyui_port_answers_with_an_error_when_an_image_render_is_requested_then_it_fails_without_waiting(
    tmp_path: Path,
) -> None:
    """User Given something on the ComfyUI port answers with an HTTP error When an image render is requested Then it fails at once instead of waiting for a restart."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BrokenServer)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    toolset = ComfyWorkflowToolset(
        asset_registry=AssetRegistry(PROJECT_ROOT),
        output_root=tmp_path / "tool-output",
        comfy_host="127.0.0.1",
        comfy_port=server.server_port,
    )
    toolset.restart_wait_seconds = 20
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="ComfyUI is not reachable"):
            toolset.execute(
                "comfy.workflow.text_to_image",
                {"run_dir": str(tmp_path / "run"), "prompt": "A paper lantern over a quiet canal."},
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert time.monotonic() - started < toolset.restart_wait_seconds
