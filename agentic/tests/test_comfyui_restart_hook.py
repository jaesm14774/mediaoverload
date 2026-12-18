"""ComfyUI-Manager restarts ComfyUI with os.execv; MediaOverload's ComfyUI add-on makes that survive for good.

Real processes: a small program installs the add-on's restart and then restarts itself the way ComfyUI-Manager
4.2.2 does (pre-quoted arguments, PATH and the CUDA allocator setting growing on every start). Without it, Windows
refuses the 114th restart with "Not enough space" (2026-12-05). Loading the add-on is checked against a stand-in
for ComfyUI's server module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

ADDON = Path(__file__).resolve().parents[1] / "src/agentic/tools/comfyui/custom_nodes/mediaoverload_guard"
RESTARTS = 120  # just past the 114th restart Windows refused without the add-on

PROGRAM = r'''
import ctypes, importlib.util, json, os, sys
from ctypes import wintypes

class STARTUPINFO(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("a", ctypes.c_void_p), ("b", ctypes.c_void_p), ("c", ctypes.c_void_p)] + [
        (n, wintypes.DWORD) for n in "defghijk"] + [("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p), ("i", ctypes.c_void_p), ("o", ctypes.c_void_p), ("e", ctypes.c_void_p)]

addon, log, number, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
spec = importlib.util.spec_from_file_location("mediaoverload_restart", os.path.join(addon, "restart.py"))
restart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restart)
restart.use_handle_free_restart()
info = STARTUPINFO()
ctypes.windll.kernel32.GetStartupInfoW(ctypes.byref(info))
os.environ["PATH"] = os.environ["PATH"] + os.pathsep + r"d:\comfy\python_embeded\lib\site-packages\comfy_angle\libs"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(filter(None, [os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "backend:cudaMallocAsync"]))

def write(**record):
    with open(log, "a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")

write(number=number, handles=info.cbReserved2, path=len(os.environ["PATH"]), alloc=os.environ["PYTORCH_CUDA_ALLOC_CONF"])
if number < last:
    command = [f'"{sys.executable}"', "-S", f'"{__file__}"', f'"{addon}"', f'"{log}"', str(number + 1), str(last)]
    try:
        os.execv(sys.executable, command)
    except OSError as exc:
        write(number=number, error=str(exc))
else:
    write(finished=True)
'''


@unittest.skipUnless(sys.platform == "win32", "the restart limit is a Windows behaviour")
class ComfyRestartHookTests(unittest.TestCase):
    def test_user_leaves_comfyui_running_for_weeks_given_the_addon_when_it_restarts_past_the_windows_limit_then_every_restart_works(self) -> None:
        """User leaves ComfyUI running for weeks Given MediaOverload's add-on is installed When ComfyUI restarts itself 120 times in a row, past the 114th that Windows refused Then every restart works and nothing handed from one process to the next keeps growing."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            program, log = Path(folder) / "comfy like program.py", Path(folder) / "restarts.jsonl"
            program.write_text(PROGRAM, encoding="utf-8")
            environment = {key: value for key, value in os.environ.items() if key.upper() != "PYTORCH_CUDA_ALLOC_CONF"}
            # The interpreter itself, not a venv launcher, which would hide what execv hands over.
            subprocess.run(
                # -S skips site-packages so each of the restarts starts quickly; the restart path is stdlib only.
                [getattr(sys, "_base_executable", sys.executable), "-S", str(program), str(ADDON), str(log), "1", str(RESTARTS)],
                env=environment, timeout=120, capture_output=True,
            )
            records = _wait_for_the_chain(log)

        self.assertEqual([r for r in records if "error" in r], [])
        starts = [r for r in records if "handles" in r]
        self.assertEqual([r["number"] for r in starts], list(range(1, RESTARTS + 1)))
        self.assertEqual({r["handles"] for r in starts[1:]}, {0})
        self.assertLessEqual(starts[-1]["path"], starts[1]["path"])
        self.assertEqual(starts[-1]["alloc"], starts[1]["alloc"])


def _load_addon(case: unittest.TestCase, comfy_server: ModuleType | None) -> None:
    """Import the add-on folder as a package, the way ComfyUI imports a custom node."""
    original = os.execv
    case.addCleanup(setattr, os, "execv", original)
    name = "mediaoverload_guard_loaded_by_test"
    case.addCleanup(lambda: [sys.modules.pop(key) for key in list(sys.modules) if key == name or key.startswith(name + ".")])
    if comfy_server is not None:
        sys.modules["server"] = comfy_server
        case.addCleanup(sys.modules.pop, "server")
    spec = importlib.util.spec_from_file_location(name, ADDON / "__init__.py", submodule_search_locations=[str(ADDON)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


class AddonLoadingTests(unittest.TestCase):
    def test_user_starts_comfyui_given_the_addon_is_copied_in_when_comfyui_loads_it_then_the_gate_and_the_restart_are_installed(self) -> None:
        """User starts ComfyUI Given MediaOverload's add-on is among its custom nodes When ComfyUI loads it Then the model gate is in front of the server and, on Windows, restarts go through the add-on."""
        routes: list[str] = []
        server = ModuleType("server")
        server.PromptServer = SimpleNamespace(instance=SimpleNamespace(
            app=SimpleNamespace(middlewares=[]),
            routes=SimpleNamespace(get=lambda path: lambda handler: routes.append(path)),
        ))
        original = os.execv

        _load_addon(self, server)

        self.assertEqual(len(server.PromptServer.instance.app.middlewares), 1)
        self.assertEqual(routes, ["/mediaoverload/guard"])
        self.assertEqual(os.execv is not original, sys.platform == "win32")

    def test_user_runs_the_pipeline_given_the_addon_ships_inside_the_package_when_it_is_imported_outside_comfyui_then_nothing_changes(self) -> None:
        """User runs the pipeline Given the add-on's source ships inside the package When something imports it outside ComfyUI Then the pipeline's own process is left alone."""
        original = os.execv

        _load_addon(self, None)

        self.assertIs(os.execv, original)


def _wait_for_the_chain(log: Path) -> list[dict]:
    """The restarted processes outlive the first one, so follow their log until it ends or stops moving."""
    records: list[dict] = []
    moved = time.monotonic()
    while time.monotonic() - moved < 20:
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        if len(lines) != len(records):
            records, moved = [json.loads(line) for line in lines if line.endswith("}")], time.monotonic()
        if records and ("finished" in records[-1] or "error" in records[-1]):
            break
        time.sleep(0.2)
    return records


if __name__ == "__main__":
    unittest.main()
