"""Restarts that never wear out.

ComfyUI-Manager restarts ComfyUI with os.execv. On Windows every such restart hands the new process a longer table
of inherited file handles (576 bytes more each time) until Windows refuses the 114th with "Not enough space", and the
old process then serves on without ever restarting again. Starting the new process without inherited handles and
ending the old one at once, as execv does, never reaches a limit.
"""

from __future__ import annotations

import os
import subprocess
import sys

# Every ComfyUI start appends to these again; left alone PATH passes Windows' 32767 characters a variable.
_LIST_VARIABLES = {"PATH": ";", "PYTORCH_CUDA_ALLOC_CONF": ","}


def _without_repeats(environment: dict[str, str]) -> dict[str, str]:
    cleaned = dict(environment)
    for name, separator in _LIST_VARIABLES.items():
        if cleaned.get(name):
            cleaned[name] = separator.join(dict.fromkeys(part for part in cleaned[name].split(separator) if part))
    return cleaned


def restart_in_a_new_process(executable: str, argv: list[str]) -> None:
    """What os.execv is on Windows, a new process and a hard exit of this one, minus the inherited handle table."""
    # Manager quotes the program and script for execv; subprocess quotes on its own.
    arguments = [a[1:-1] if len(a) > 1 and a[0] == a[-1] == '"' else a for a in argv[1:]]
    subprocess.Popen([executable, *arguments], env=_without_repeats(dict(os.environ)))
    os._exit(0)


def use_handle_free_restart() -> None:
    if sys.platform == "win32":
        os.execv = restart_in_a_new_process
