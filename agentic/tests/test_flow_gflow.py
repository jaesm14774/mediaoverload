"""scripts/flow_gflow.py: a gflow image that yields nothing is rendered by Krea2. No real gflow or ComfyUI."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "flow_gflow.py"


@pytest.fixture()
def adapter(monkeypatch):
    spec = importlib.util.spec_from_file_location("flow_gflow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.gflow_calls, module.krea_calls = [], []

    def render(workflow, directory):
        module.krea_calls.append(workflow)
        path = Path(directory) / "k.png"
        path.write_bytes(b"krea")
        return [str(path)]

    monkeypatch.setattr(module, "_render_krea", render)
    monkeypatch.setattr(module, "_run", lambda argv, dry: module.gflow_calls.append(argv) or 6)
    return module


REQUEST = {"kind": "image", "prompt": "a\ncat", "count": 2, "width": 1000, "height": 576, "aspect": "16:9"}


def _out(tmp_path, seq):
    out = tmp_path / f"{seq:04d}.out"
    out.mkdir()
    return out


def test_user_given_gflow_yields_no_image_when_serving_requests_then_krea_renders_them_and_the_rest_of_the_run(adapter, tmp_path):
    """User Given gflow yields no image When the run asks for pictures Then Krea2 renders them and later requests do not wait for gflow again."""
    first, second = _out(tmp_path, 1), _out(tmp_path, 2)
    assert adapter.serve_image(REQUEST, first, 1, "", False) == 0
    assert adapter.serve_image(REQUEST, second, 2, "", False) == 0
    assert len(adapter.gflow_calls) == 1  # later images and requests do not wait for gflow again
    assert sorted(p.name for p in first.iterdir()) == ["0001_01.png", "0001_02.png"]
    assert sorted(p.name for p in second.iterdir()) == ["0002_01.png", "0002_02.png"]
    inputs = {node: adapter.krea_calls[0][node]["inputs"] for node in ("4", "7", "8")}
    assert (inputs["4"]["value"], inputs["7"]["value"], inputs["8"]["value"]) == ("a cat", 992, 576)


def test_user_given_gflow_works_when_serving_a_request_then_krea_is_never_used(adapter, tmp_path, monkeypatch):
    """User Given gflow delivers the image When the request is served Then Krea2 is not used."""
    def ok(argv, dry):
        Path(argv[argv.index("--out-file") + 1]).with_suffix(".jpg").write_bytes(b"g")
        return 0

    monkeypatch.setattr(adapter, "_run", ok)
    assert adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False) == 0
    assert not adapter.krea_calls and not (tmp_path / adapter.KREA_MARKER).exists()


def test_user_given_both_renderers_fail_when_serving_a_request_then_it_stays_pending(adapter, tmp_path, monkeypatch):
    """User Given gflow and Krea2 both fail When the request is served Then it stays pending for the operator."""
    def broken(workflow, directory):
        raise RuntimeError("ComfyUI is down")

    monkeypatch.setattr(adapter, "_render_krea", broken)
    assert adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False) == 1
    assert not (tmp_path / adapter.KREA_MARKER).exists()


def test_user_given_a_request_without_a_size_when_krea_renders_it_then_the_size_follows_the_aspect(adapter):
    """User Given a request with only an aspect ratio When Krea2 renders it Then the size follows that ratio."""
    assert adapter.krea_size({"aspect": "9:16"}) == (576, 1024)
    assert adapter.krea_size({"aspect": "1:1"}) == (1024, 1024)


def test_user_given_a_local_gflow_setup_problem_when_serving_a_request_then_it_stays_pending(adapter, tmp_path, monkeypatch):
    """User Given gflow cannot start because its profile is busy When the request is served Then it stays pending instead of switching renderer."""
    monkeypatch.setattr(adapter, "_run", lambda argv, dry: adapter.GFLOW_SETUP_EXIT)
    assert adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False) == 1
    assert not adapter.krea_calls and not (tmp_path / adapter.KREA_MARKER).exists()


def test_user_given_an_old_fallback_when_serving_a_request_then_gflow_is_tried_again(adapter, tmp_path):
    """User Given the fallback happened longer ago than it lasts When a request is served Then gflow is tried again."""
    marker = tmp_path / adapter.KREA_MARKER
    marker.touch()
    old = marker.stat().st_mtime - (adapter.KREA_MARKER_HOURS + 1) * 3600
    os.utime(marker, (old, old))
    assert adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False) == 0
    assert len(adapter.gflow_calls) == 1


def test_user_given_a_long_krea_run_when_each_image_renders_then_the_run_stays_on_krea(adapter, tmp_path):
    """User Given a run that has been on Krea2 almost as long as the fallback lasts When another image renders Then the run stays on Krea2."""
    marker = tmp_path / adapter.KREA_MARKER
    marker.touch()
    nearly = marker.stat().st_mtime - (adapter.KREA_MARKER_HOURS * 3600 - 60)
    os.utime(marker, (nearly, nearly))
    assert adapter.serve_image(REQUEST, _out(tmp_path, 1), 1, "", False) == 0
    assert not adapter.gflow_calls and marker.stat().st_mtime > nearly + 3600
