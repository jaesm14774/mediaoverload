"""One model set per ComfyUI process.

Loading a big model while another one is still resident in the same process bluescreens this machine
(docs/comfyui_h3.md). Every prompt reaches ComfyUI through POST /prompt. The pipeline marks its prompts, and a marked
prompt that changes models is refused until ComfyUI has been restarted; the pipeline then restarts and resubmits. A
prompt from the web page is never refused (switching models there is the user's call), but it still records what it
loads, so the pipeline restarts before its next render. The check and the enqueue happen under one lock, so two
pipeline clients cannot both slip into a fresh process, and a restart is refused while anything is rendering.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from aiohttp import web

MODEL_SWITCH = "mediaoverload_model_switch"
STILL_RENDERING = "mediaoverload_still_rendering"
PIPELINE_MARK = "mediaoverload_pipeline"  # top-level key of a POST /prompt body; ComfyUI ignores unknown keys
_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin", ".sft", ".onnx")


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def models_of(graph: dict[str, Any]) -> list[str]:
    """What a prompt may leave in the process: the weight files it names, and its node types, because some nodes load
    a model of their own without naming one (NVIDIA VFX)."""
    nodes = [node for node in graph.values() if isinstance(node, dict)]
    weights = {text for node in nodes for text in _strings(node.get("inputs")) if text.lower().endswith(_WEIGHT_SUFFIXES)}
    return sorted(weights | {str(node.get("class_type")) for node in nodes})


def _refusal(kind: str, message: str) -> web.Response:
    # ComfyUI's own error shape, so the web page shows the message too.
    return web.json_response({"error": {"type": kind, "message": message, "details": ""}, "node_errors": {}}, status=409)


class ModelGuard:
    """The state of one ComfyUI process: what it holds. A restart starts from nothing."""

    def __init__(self, tasks_remaining: Callable[[], int]) -> None:
        self.process = uuid.uuid4().hex
        self.models: list[str] | None = None
        self._tasks_remaining = tasks_remaining
        self._lock = asyncio.Lock()

    @web.middleware
    async def middleware(self, request: web.Request, handler: Any) -> web.StreamResponse:
        path = request.path.removeprefix("/api")
        if path == "/prompt" and request.method == "POST":
            return await self._submit(request, handler)
        if path.endswith("/manager/reboot"):
            return await self._restart(request, handler)
        return await handler(request)

    async def status(self, _request: web.Request) -> web.Response:
        return web.json_response({"process": self.process, "models": self.models})

    async def _submit(self, request: web.Request, handler: Any) -> web.StreamResponse:
        async with self._lock:
            body = await request.json()
            graph = body.get("prompt")
            if not isinstance(graph, dict):
                return await handler(request)  # ComfyUI explains what is wrong with it
            wanted = models_of(graph)
            if body.get(PIPELINE_MARK) and self.models not in (None, wanted):
                return _refusal(
                    MODEL_SWITCH,
                    "MediaOverload: restart ComfyUI before changing models. "
                    f"The prompt adds {sorted(set(wanted) - set(self.models))} "
                    f"and drops {sorted(set(self.models) - set(wanted))}.",
                )
            response = await handler(request)
            if response.status == 200:
                self.models = wanted
            return response

    async def _restart(self, request: web.Request, handler: Any) -> web.StreamResponse:
        async with self._lock:
            if self._tasks_remaining():
                return _refusal(STILL_RENDERING, "MediaOverload: ComfyUI is still rendering; restart it when the queue is empty.")
            return await handler(request)


def install(prompt_server: Any) -> None:
    guard = ModelGuard(lambda: prompt_server.prompt_queue.get_tasks_remaining())
    prompt_server.app.middlewares.append(guard.middleware)
    prompt_server.routes.get("/mediaoverload/guard")(guard.status)
