"""MediaOverload's ComfyUI add-on. It adds no nodes; copy this folder into ComfyUI/custom_nodes.

It installs the one-model-set-per-process gate (guard.py) and the restart that never wears out (restart.py).
Imported anywhere else, it does nothing. See docs/comfyui_h3.md.
"""

from __future__ import annotations

import sys

NODE_CLASS_MAPPINGS: dict = {}

if "server" in sys.modules:  # inside ComfyUI, which imports its server before any add-on
    from server import PromptServer

    from .guard import install
    from .restart import use_handle_free_restart

    use_handle_free_restart()
    install(PromptServer.instance)
