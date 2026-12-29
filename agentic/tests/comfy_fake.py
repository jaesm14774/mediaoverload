"""A fake ComfyUI whose "processes" each run MediaOverload's real add-on guard.

Only ComfyUI and Manager are faked: what gets submitted is refused or accepted by the add-on's guard.py
itself. A restart replaces the process: a new guard, an empty queue, no history, every websocket closed. The same
contract is checked against a real ComfyUI by scripts run outside the suite (see docs/comfyui_h3.md).
"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aiohttp import web
from PIL import Image

_GUARD_PATH = Path(__file__).resolve().parents[1] / "src/agentic/tools/comfyui/custom_nodes/mediaoverload_guard/guard.py"
_SPEC = importlib.util.spec_from_file_location("mediaoverload_guard_under_test", _GUARD_PATH)
guard_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard_module)

def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "tan").save(buffer, "PNG")
    return buffer.getvalue()


PICTURE = _png()


def graph(*weights: str, nodes: tuple[str, ...] = ("SaveImage",)) -> dict[str, Any]:
    """A workflow that loads the named weight files, plus plain nodes without any."""
    loaders = {f"w{n}": {"class_type": "UNETLoader", "inputs": {"unet_name": name}} for n, name in enumerate(weights)}
    return loaders | {f"n{n}": {"class_type": kind, "inputs": {}} for n, kind in enumerate(nodes)}


class FakeComfy:
    """Use as a context manager; ``accepted`` lists (process number, graph) for every prompt a process took on."""

    def __init__(self, *, with_addon: bool = True, down_seconds: float = 0.2) -> None:
        self.with_addon = with_addon
        self.down_seconds = down_seconds
        self.can_restart = True
        self.hold_renders = False
        self.process = 0
        self.accepted: list[tuple[int, dict[str, Any]]] = []
        self.lost_renders: list[str] = []
        self.queue_reads = 0
        self.port = 0
        self._down_until = 0.0
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._runner: web.AppRunner | None = None
        self._new_process()

    # --- lifecycle -------------------------------------------------------------------------------

    def __enter__(self) -> "FakeComfy":
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._serve(), self._loop).result(timeout=10)
        return self

    def __exit__(self, *_args: object) -> None:
        asyncio.run_coroutine_threadsafe(self._shut_down(), self._loop).result(timeout=10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()

    async def _serve(self) -> None:
        app = web.Application(middlewares=[self._addon])
        app.router.add_get("/system_stats", self._system_stats)
        app.router.add_get("/queue", self._queue)
        app.router.add_post("/prompt", self._prompt)
        app.router.add_post("/v2/manager/reboot", self._reboot)
        app.router.add_get("/history/{prompt_id}", self._history_of)
        app.router.add_get("/view", self._view)
        app.router.add_post("/upload/image", self._upload)
        app.router.add_get("/ws", self._websocket)
        if self.with_addon:
            app.router.add_get("/mediaoverload/guard", lambda request: self.guard.status(request))
        self._runner = web.AppRunner(app, shutdown_timeout=0.5)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def _shut_down(self) -> None:
        await self._close_sockets()
        await self._runner.cleanup()

    # --- test controls ---------------------------------------------------------------------------

    @property
    def restarts(self) -> int:
        return self.process - 1

    def restart_by_someone_else(self) -> None:
        asyncio.run_coroutine_threadsafe(self._replace_process(), self._loop).result(timeout=10)

    def finish_renders(self) -> None:
        asyncio.run_coroutine_threadsafe(self._finish_all(), self._loop).result(timeout=10)

    def wait_until(self, condition: Callable[[], bool], seconds: float = 10) -> None:
        deadline = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError("the fake ComfyUI never reached the expected state")
            time.sleep(0.01)

    # --- one process -----------------------------------------------------------------------------

    def _new_process(self) -> None:
        self.process += 1
        self.rendering: dict[str, tuple[str, dict[str, Any]]] = {}
        self.history: dict[str, dict[str, Any]] = {}
        self.sockets: dict[str, tuple[web.WebSocketResponse, asyncio.Transport]] = {}
        self.guard = guard_module.ModelGuard(lambda: len(self.rendering))

    async def _replace_process(self) -> None:
        self.lost_renders.extend(self.rendering)
        await self._close_sockets()
        self._new_process()

    async def _close_sockets(self) -> None:
        # A dying process says no goodbye.
        for _, transport in list(self.sockets.values()):
            transport.abort()
        self.sockets = {}

    @web.middleware
    async def _addon(self, request: web.Request, handler: Any) -> web.StreamResponse:
        if self._loop.time() < self._down_until:  # between two processes nothing answers
            request.transport.close()
            return web.Response()
        if not self.with_addon:
            return await handler(request)
        return await self.guard.middleware(request, handler)

    # --- ComfyUI's own routes --------------------------------------------------------------------

    async def _system_stats(self, _request: web.Request) -> web.StreamResponse:
        return web.json_response({"system": {"comfyui_version": "0.45.3"}})

    async def _queue(self, _request: web.Request) -> web.StreamResponse:
        self.queue_reads += 1
        running = [[n, prompt_id, submitted, {}, []] for n, (prompt_id, (_, submitted)) in enumerate(self.rendering.items())]
        return web.json_response({"queue_running": running, "queue_pending": []})

    async def _prompt(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        prompt_id = body["prompt_id"]
        self.accepted.append((self.process, body["prompt"]))
        self.rendering[prompt_id] = (body.get("client_id", ""), body["prompt"])
        if not self.hold_renders:
            self._loop.call_later(0.05, lambda: self._loop.create_task(self._finish(prompt_id)))
        return web.json_response({"prompt_id": prompt_id, "number": len(self.accepted), "node_errors": {}})

    async def _finish_all(self) -> None:
        self.hold_renders = False
        for prompt_id in list(self.rendering):
            await self._finish(prompt_id)

    async def _finish(self, prompt_id: str) -> None:
        if prompt_id not in self.rendering:
            return
        client_id, _ = self.rendering.pop(prompt_id)
        picture = {"filename": f"{prompt_id}.png", "subfolder": "", "type": "output"}
        self.history[prompt_id] = {"outputs": {"n0": {"images": [picture]}},
                                   "status": {"completed": True, "status_str": "success"}}
        socket, _ = self.sockets.get(client_id, (None, None))
        if socket is not None and not socket.closed:
            await socket.send_json({"type": "executing", "data": {"prompt_id": prompt_id, "node": None}})

    async def _reboot(self, request: web.Request) -> web.StreamResponse:
        if request.headers.get("Content-Type") != "application/json":
            return web.Response(status=400)
        if not self.can_restart:
            return web.Response(status=500)
        await self._replace_process()
        self._down_until = self._loop.time() + self.down_seconds
        request.transport.close()
        return web.Response()

    async def _history_of(self, request: web.Request) -> web.StreamResponse:
        prompt_id = request.match_info["prompt_id"]
        return web.json_response({prompt_id: self.history[prompt_id]} if prompt_id in self.history else {})

    async def _upload(self, request: web.Request) -> web.Response:
        form = await request.post()
        return web.json_response({"name": form["image"].filename, "subfolder": str(form.get("subfolder") or ""), "type": "input"})

    async def _view(self, _request: web.Request) -> web.StreamResponse:
        return web.Response(body=PICTURE)

    async def _websocket(self, request: web.Request) -> web.StreamResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        client_id = request.query.get("clientId", "")
        self.sockets[client_id] = (socket, request.transport)
        async for _message in socket:
            pass
        return socket
