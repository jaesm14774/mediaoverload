"""scripts/flow_gflow.py: a gflow image that yields nothing is rendered by Krea2.

gflow (Google Flow CLI) and Krea2 (ComfyUI) are external; each test injects a fake that keeps their
contracts: gflow returns an exit code and writes the image only on success, Krea2 returns saved files.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "flow_gflow.py"
REQUEST = {"kind": "image", "prompt": "a\ncat", "count": 2, "width": 1000, "height": 576, "aspect": "16:9"}


@pytest.fixture(scope="module")
def adapter():
    spec = importlib.util.spec_from_file_location("flow_gflow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeGflow:
    """gflow that exits with ``code`` and never writes an image."""

    def __init__(self, code: int) -> None:
        self.code, self.calls = code, []

    def __call__(self, argv: list[str], dry: bool) -> int:
        self.calls.append(argv)
        return self.code


class FakeKrea:
    """Krea2 through ComfyUI: one saved image per workflow, or ComfyUI being down."""

    def __init__(self, down: bool = False) -> None:
        self.down, self.workflows = down, []

    def __call__(self, workflow: dict, directory: str) -> list[str]:
        if self.down:
            raise RuntimeError("ComfyUI is down")
        self.workflows.append(workflow)
        path = Path(directory) / "k.png"
        path.write_bytes(b"krea")
        return [str(path)]


def _out(tmp_path, seq):
    out = tmp_path / f"{seq:04d}.out"
    out.mkdir()
    return out


def test_user_given_gflow_yields_no_image_when_serving_requests_then_krea_renders_them_and_the_rest_of_the_run(adapter, tmp_path):
    """User Given gflow yields no image When the run asks for pictures Then Krea2 renders them and later requests do not wait for gflow again."""
    gflow, krea = FakeGflow(6), FakeKrea()
    first, second = _out(tmp_path, 1), _out(tmp_path, 2)
    assert adapter.serve_image(REQUEST, first, 1, "", False, run_gflow=gflow, render_krea=krea) == 0
    assert adapter.serve_image(REQUEST, second, 2, "", False, run_gflow=gflow, render_krea=krea) == 0
    assert len(gflow.calls) == 1  # later images and requests do not wait for gflow again
    assert sorted(p.name for p in first.iterdir()) == ["0001_01.png", "0001_02.png"]
    assert sorted(p.name for p in second.iterdir()) == ["0002_01.png", "0002_02.png"]
    inputs = {node: krea.workflows[0][node]["inputs"] for node in ("4", "7", "8")}
    assert (inputs["4"]["value"], inputs["7"]["value"], inputs["8"]["value"]) == ("a cat", 992, 576)


def test_user_given_both_renderers_fail_when_serving_a_request_then_it_stays_pending(adapter, tmp_path):
    """User Given gflow and Krea2 both fail When the request is served Then it stays pending for the operator."""
    result = adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False, run_gflow=FakeGflow(6), render_krea=FakeKrea(down=True))
    assert result == 1
    assert not (tmp_path / adapter.KREA_MARKER).exists()


def test_user_given_a_local_gflow_setup_problem_when_serving_a_request_then_it_stays_pending(adapter, tmp_path):
    """User Given gflow cannot start because its profile is busy When the request is served Then it stays pending instead of switching renderer."""
    krea = FakeKrea()
    result = adapter.serve_image(
        REQUEST, _out(tmp_path, 1), 1, "", False, run_gflow=FakeGflow(adapter.GFLOW_SETUP_EXIT), render_krea=krea
    )
    assert result == 1
    assert not krea.workflows and not (tmp_path / adapter.KREA_MARKER).exists()
