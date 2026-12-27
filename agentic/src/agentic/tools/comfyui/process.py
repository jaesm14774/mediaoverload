"""The ComfyUI process: where it listens, the add-on that guards it, and how it is replaced.

One process holds one set of models (docs/comfyui_h3.md). The add-on in custom_nodes/mediaoverload_guard
enforces that inside ComfyUI; the refusal codes below are its side of the wire.
"""

from __future__ import annotations

import http.client
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Protocol, TypeVar
from urllib import error, request

# The add-on refuses a prompt that would change the models in a process, and a restart while anything is rendering.
MODEL_SWITCH_REFUSAL = "mediaoverload_model_switch"
STILL_RENDERING_REFUSAL = "mediaoverload_still_rendering"
_ADDON_SOURCE = "agentic/src/agentic/tools/comfyui/custom_nodes/mediaoverload_guard"


def comfy_endpoint(host: str | None = None, port: int | None = None) -> tuple[str, int]:
    """Where ComfyUI listens: the caller's choice, then COMFYUI_HOST/COMFYUI_PORT, then the local default."""
    return (
        host or os.environ.get("COMFYUI_HOST") or "127.0.0.1",
        port or int(os.environ.get("COMFYUI_PORT") or 8188),
    )


def guarded_process_id(
    server_address: str, *, request_timeout: float, wait_seconds: float, poll_seconds: float
) -> str:
    """Identify the running ComfyUI process; nothing is submitted to one that lacks the add-on."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            with request.urlopen(f"http://{server_address}/mediaoverload/guard", timeout=request_timeout) as response:
                return str(json.loads(response.read())["process"])
        except error.HTTPError as exc:
            raise RuntimeError(
                f"ComfyUI at {server_address} lacks MediaOverload's add-on: copy {_ADDON_SOURCE} "
                "into ComfyUI/custom_nodes and restart ComfyUI (docs/comfyui_h3.md)"
            ) from exc
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"ComfyUI is not reachable at {server_address}: {exc}") from exc
            time.sleep(poll_seconds)


_CONNECTION_DROPPED = (ConnectionResetError, ConnectionAbortedError, http.client.RemoteDisconnected)
_DOWN_PROBES_REQUIRED = 3


def _comfy_answers(base_url: str) -> bool:
    try:
        with request.urlopen(f"{base_url}/system_stats", timeout=3):
            return True
    except Exception:
        return False


def restart_comfyui(
    host: str,
    port: int,
    *,
    timeout_seconds: float = 180.0,
    poll_seconds: float = 0.5,
    quiet_seconds: float = 5.0,
    idle_timeout_seconds: float = 3600.0,
) -> None:
    """Restart ComfyUI through ComfyUI-Manager and wait until the new process answers.

    Loading a large model under dynamic VRAM while another large model is still
    resident in the same process bluescreens this machine (dxgmms2 VidMm page-in
    race, see docs/comfyui_h3.md); a fresh process has nothing resident.
    Another run's render is never cut off: the reboot waits until the queue has
    been empty for ``quiet_seconds``, long enough for that run to collect its
    result.  ComfyUI is shared, so it may also be down because someone else is
    restarting it: that is waited out for up to ``timeout_seconds``.
    Manager answers the request by dropping the connection, so that is
    success; any other HTTP error means Manager refused, and carrying on with a
    stale process is never a fallback.
    """
    base_url = f"http://{host}:{port}"
    idle_deadline = time.monotonic() + idle_timeout_seconds
    while True:
        _wait_until_quiet(base_url, quiet_seconds, poll_seconds, idle_deadline, silent_seconds=timeout_seconds)
        if _request_reboot(base_url):
            break
        if time.monotonic() >= idle_deadline:
            raise RuntimeError(f"ComfyUI at {base_url} stayed busy, so it was not restarted")
        time.sleep(poll_seconds)

    # One dropped probe can be the old process closing a socket, so the restart
    # only counts as seen after several failed probes in a row.
    deadline = time.monotonic() + timeout_seconds
    failed_probes = 0
    while True:
        if _comfy_answers(base_url):
            if failed_probes >= _DOWN_PROBES_REQUIRED:
                return
            failed_probes = 0
        else:
            failed_probes += 1
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_seconds)
    if failed_probes < _DOWN_PROBES_REQUIRED:
        raise RuntimeError("ComfyUI did not restart after the Manager reboot request")
    raise RuntimeError(f"ComfyUI did not come back within {timeout_seconds:.0f}s after restarting")


def _wait_until_quiet(
    base_url: str, quiet_seconds: float, poll_seconds: float, deadline: float, *, silent_seconds: float
) -> None:
    quiet_since: float | None = None
    answered_at = time.monotonic()
    seen = False
    while True:
        # Refused or silent can be someone else's restart, so only a long silence is a failure.
        try:
            with request.urlopen(f"{base_url}/queue", timeout=10) as response:
                queue = json.loads(response.read())
            busy = bool(queue["queue_running"] or queue["queue_pending"])
            answered_at = time.monotonic()
            seen = True
        except error.HTTPError as exc:
            raise RuntimeError(f"ComfyUI at {base_url} did not report its queue (HTTP {exc.code})") from exc
        except OSError as exc:
            reason = getattr(exc, "reason", exc)
            if time.monotonic() - answered_at >= silent_seconds:
                problem = f"ComfyUI at {base_url} stopped answering, so it was not restarted" if seen else (
                    f"ComfyUI is not reachable at {base_url}")
                raise RuntimeError(f"{problem}: {reason}") from exc
            busy = True  # too busy to answer, or someone else is restarting it
        now = time.monotonic()
        quiet_since = None if busy else (quiet_since or now)
        if quiet_since is not None and now - quiet_since >= quiet_seconds:
            return
        if now >= deadline:
            raise RuntimeError(f"ComfyUI at {base_url} stayed busy, so it was not restarted")
        time.sleep(poll_seconds)


def _request_reboot(base_url: str) -> bool:
    """Ask Manager to restart ComfyUI; False means to wait again: a render or another restart got there first."""
    reboot = request.Request(
        f"{base_url}/v2/manager/reboot",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(reboot, timeout=30):
            pass
    except error.HTTPError as exc:
        if exc.code == 409 and STILL_RENDERING_REFUSAL in exc.read().decode("utf-8", "replace"):
            return False
        raise RuntimeError(
            f"ComfyUI-Manager refused the restart request (HTTP {exc.code}); "
            "enable Manager with --enable-manager and a security level that allows reboot"
        ) from exc
    except error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return False
        if not isinstance(exc.reason, _CONNECTION_DROPPED):
            raise RuntimeError(f"ComfyUI is not reachable at {base_url}: {exc.reason}") from exc
    except _CONNECTION_DROPPED:
        pass  # Manager drops the connection as ComfyUI goes down: that is success
    except TimeoutError as exc:
        raise RuntimeError(f"ComfyUI-Manager at {base_url} did not answer the restart request") from exc
    return True


class _Closable(Protocol):
    def close(self) -> None: ...


_Generator = TypeVar("_Generator", bound=_Closable)


def _untimed(_phase: str) -> AbstractContextManager[Any]:
    return nullcontext()


@contextmanager
def render_alone(
    host: str,
    port: int,
    connect: Callable[[], _Generator],
    *,
    timed: Callable[[str], AbstractContextManager[Any]] = _untimed,
    poll_seconds: float = 0.5,
    quiet_seconds: float = 5.0,
) -> Iterator[_Generator]:
    """One render alone in a ComfyUI process: a fresh one before it, and a fresh one left behind it.

    Video and matting models stay resident, and the next model loading on top of them bluescreens this machine
    (docs/comfyui_h3.md). A failed render keeps its own error, with a failed restart attached as a note.
    """
    with timed("comfy_restart_seconds"):
        restart_comfyui(host, port, poll_seconds=poll_seconds, quiet_seconds=quiet_seconds)
    with timed("generator_connect_seconds"):
        generator = connect()

    def leave_clean() -> None:
        generator.close()
        with timed("comfy_restart_after_seconds"):
            restart_comfyui(host, port, poll_seconds=poll_seconds, quiet_seconds=quiet_seconds)

    try:
        yield generator
    except BaseException as failure:
        try:
            leave_clean()
        except Exception as restart_error:
            failure.add_note(f"ComfyUI did not restart after the failed render: {restart_error}")
        raise
    try:
        leave_clean()
    except Exception as restart_error:
        raise RuntimeError(f"ComfyUI restart after render failed: {restart_error}") from restart_error
