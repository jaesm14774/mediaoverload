from __future__ import annotations

import json
import random
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from agentic.app.creative_profiles import resolve_creative_profile
from agentic.app.style_catalog import StyleLibrary
from agentic.tools.style_picker import create_server


@pytest.fixture
def library(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps({
        "source": {"url": "https://example.com/styles"},
        "preview_base_url": "https://example.com/",
        "scenes": [{"id": "animal-landscape", "label": "Animal and Landscape"}],
        "styles": [
            {"id": name, "name": name.title(), "descriptor": f"{name} visual texture",
             "categories": ["Illustration"], "order": index,
             "previews": {"animal-landscape": f"images/{name}.webp"}}
            for index, name in enumerate(("paper", "glass", "ink"))
        ],
    }), encoding="utf-8")
    (tmp_path / "krea2.yaml").write_text(yaml.safe_dump({"enabled": ["paper", "glass", "ink"]}), encoding="utf-8")
    return StyleLibrary("krea2", tmp_path)


@pytest.fixture
def picker(library):
    server = create_server(library=library, port=0)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", library
    server.shutdown()
    server.server_close()
    thread.join()


def read_state(base):
    with urlopen(base + "/api/styles") as response:
        return json.load(response)


def save(base, state, ids, **headers):
    request = Request(base + "/api/selection", method="PUT", data=json.dumps({
        "enabled_ids": ids, "revision": state["revision"], "token": state["token"],
    }).encode(), headers={"Content-Type": "application/json", **headers})
    with urlopen(request) as response:
        return json.load(response)


def creative_config():
    return {
        "canvas": {"mode": "fixed", "fixed": "wide", "profiles": {
            "wide": {"aspect_ratio": "16:9", "width": 640, "height": 360},
        }},
        "style": {"mode": "random", "model": "krea2"},
    }


def test_user_given_unwanted_styles_when_saving_then_reload_and_random_use_only_the_retained_styles(picker):
    """User Given unwanted styles When saving only paper and ink Then reloading preserves those choices and random never selects glass."""
    base, library = picker
    state = read_state(base)
    saved = save(base, state, ["ink", "paper"])
    reloaded = read_state(base)
    assert saved["revision"] == reloaded["revision"]
    assert set(reloaded["enabled_ids"]) == {"paper", "ink"}
    assert yaml.safe_load(library.model_path.read_text(encoding="utf-8"))["enabled"] == ["paper", "ink"]
    profiles = [resolve_creative_profile(creative_config(), rng=random.Random(seed), style_library=library)
                for seed in range(40)]
    assert {profile["style"]["id"] for profile in profiles} == {"paper", "ink"}
    for profile in profiles:
        assert profile["style"]["prompt"] == f'{profile["style"]["id"]} visual texture'


@pytest.mark.parametrize("ids", [[], ["missing"], ["paper", "paper"], [True]])
def test_user_given_an_invalid_selection_when_saving_then_the_saved_pool_is_unchanged(picker, ids):
    """User Given an empty, unknown, duplicate, or malformed selection When saving Then a clear error preserves the last valid pool."""
    base, library = picker
    before = library.model_path.read_bytes()
    with pytest.raises(HTTPError) as error:
        save(base, read_state(base), ids)
    assert error.value.code == 400
    assert library.model_path.read_bytes() == before


def test_user_given_an_older_page_when_saving_then_newer_config_changes_are_preserved(picker):
    """User Given two pages with the same starting state When one saves first Then the stale page cannot overwrite the newer choices."""
    base, library = picker
    original = read_state(base)
    save(base, original, ["ink"])
    with pytest.raises(HTTPError) as error:
        save(base, original, ["glass"])
    assert error.value.code == 409
    assert library.snapshot()["enabled_ids"] == ["ink"]


def test_user_given_an_unrelated_webpage_when_it_submits_a_selection_then_local_config_is_protected(picker):
    """User Given an unrelated website When it attempts to save a selection Then the local config remains unchanged."""
    base, library = picker
    with pytest.raises(HTTPError) as error:
        save(base, read_state(base), ["ink"], Origin="https://example.com")
    assert error.value.code == 403
    assert len(library.snapshot()["enabled_ids"]) == 3


def test_user_given_a_fixed_catalog_style_when_it_is_excluded_then_the_configuration_fails_clearly(library):
    """User Given a fixed style that was excluded When resolving a run Then the excluded style cannot bypass the chosen pool."""
    state = library.snapshot()
    library.save(["ink"], revision=state["revision"])
    config = creative_config()
    config["style"].update(mode="fixed", fixed="glass")
    with pytest.raises(ValueError, match="glass"):
        resolve_creative_profile(config, style_library=library)


def test_user_given_a_manually_broken_config_when_loading_then_the_page_reports_the_problem(picker):
    """User Given a manually edited config containing an unknown style When loading the picker Then it reports the invalid config instead of silently changing the pool."""
    base, library = picker
    library.model_path.write_text("enabled: [missing]\n", encoding="utf-8")
    with pytest.raises(HTTPError) as error:
        read_state(base)
    assert error.value.code == 500
    assert "missing" in json.load(error.value)["error"]


@pytest.mark.parametrize("body,content_type", [(b"not-json", "application/json"), (b"[]", "application/json"), (b"{}", "text/plain"), (b" " * 65537, "application/json")],
                         ids=["not-json", "array", "not-json-type", "oversized"])
def test_user_given_a_malformed_save_when_submitting_then_the_saved_pool_remains_valid(picker, body, content_type):
    """User Given a malformed, non-JSON-object, wrong-type or oversized save request When it reaches the picker Then it is rejected and the saved style pool remains intact."""
    base, library = picker
    request = Request(base + "/api/selection", method="PUT", data=body, headers={"Content-Type": content_type})
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert len(library.profiles()) == 3


def test_user_given_an_expired_page_token_when_saving_then_the_selection_is_not_changed(picker):
    """User Given an expired page token When saving Then the picker asks for a reload and preserves the selection."""
    base, library = picker
    state = read_state(base)
    state["token"] = "expired"
    with pytest.raises(HTTPError) as error:
        save(base, state, ["ink"])
    assert error.value.code == 403
    assert len(library.profiles()) == 3


@pytest.mark.parametrize("catalog", [{"styles": []}, {"styles": [{"id": "ink", "name": "Ink"}]}, {"styles": [
    {"id": "ink", "name": "Ink", "descriptor": "ink texture"},
    {"id": "ink", "name": "Ink duplicate", "descriptor": "other texture"},
]}])
def test_user_given_an_incomplete_catalog_when_loading_it_then_invalid_style_definitions_are_rejected(library, catalog):
    """User Given an incomplete or duplicate style catalog When loading it Then invalid definitions cannot enter the random pool."""
    library.catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    with pytest.raises(ValueError):
        library.profiles()


@pytest.mark.parametrize("style", [
    {"model": "unknown", "mode": "random"},
    {"mode": "random"},
    {"model": "krea2", "mode": "random", "profiles": {"x": {"label": "x", "prompt": "x"}}},
])
def test_user_given_a_character_that_defines_its_own_styles_when_starting_a_run_then_configuration_is_rejected(library, style):
    """User Given a character config that names no known model or defines styles inline When starting a run Then configuration is rejected, because styles come only from the model's file in configs/styles."""
    config = creative_config()
    config["style"] = style
    with pytest.raises(ValueError):
        resolve_creative_profile(config, style_library=library)


def test_user_given_a_character_without_a_creative_profile_when_a_run_starts_then_a_style_is_drawn_from_the_enabled_ones(library):
    """User Given a character with no creative profile When styles are unchecked in the picker Then the default still draws only from the remaining enabled styles instead of failing."""
    library.save(["glass"], revision=library.snapshot()["revision"])
    drawn = {resolve_creative_profile({}, rng=random.Random(seed), style_library=library)["style"]["id"] for seed in range(20)}
    assert drawn == {"glass"}


def test_user_given_a_model_without_a_style_file_when_starting_a_run_then_it_fails_naming_the_model(tmp_path, library):
    """User Given a character that names a model with no file in configs/styles When the library opens Then it fails naming the model instead of falling back to another model's styles."""
    with pytest.raises(ValueError, match="no-such-model"):
        StyleLibrary("no-such-model", library.config_dir)
