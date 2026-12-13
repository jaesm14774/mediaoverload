"""Instagram and Threads keep their 60-day tokens alive by renewing them on sign-in.

The fake Meta server follows the documented refresh contract: a token younger than
24 hours or already expired is refused; a renewal returns a token and expires_in.
https://developers.facebook.com/docs/instagram-platform/reference/refresh_access_token
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from dotenv import dotenv_values

from agentic.tools import threads_oauth
from agentic.tools.social_native import InstagramGraphPlatform, ThreadsPlatform

DAY = 24 * 60 * 60
SIXTY_DAYS = 5183944


@dataclass(frozen=True)
class Platform:
    publisher: type
    filename: str
    token_key: str
    grant_type: str

    @property
    def expires_key(self) -> str:
        return f"{self.token_key}_EXPIRES_AT"


INSTAGRAM = Platform(InstagramGraphPlatform, "instagram_graph.env", "IG_GRAPH_ACCESS_TOKEN", "ig_refresh_token")
THREADS = Platform(ThreadsPlatform, "threads.env", "THREADS_ACCESS_TOKEN", "th_refresh_token")


class FakeMeta:
    def __init__(self) -> None:
        # token -> "renewable" | "too_new" | "expired"
        self.tokens: dict[str, str] = {}
        self.grant_types = {"ig_refresh_token", "th_refresh_token"}
        meta = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _reply(self, status: int, body: dict) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _refuse(self, status: int, message: str) -> None:
                self._reply(status, {"error": {"message": message, "type": "OAuthException", "code": 190}})

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                if parsed.path == "/refresh_access_token":
                    token = query.get("access_token", "")
                    if query.get("grant_type") not in meta.grant_types:
                        self._refuse(400, "Unsupported grant_type")
                        return
                    state = meta.tokens.get(token, "expired")
                    if state != "renewable":
                        reason = "Token is not old enough" if state == "too_new" else "Session has expired"
                        self._refuse(400, reason)
                        return
                    renewed = f"{token}-renewed"
                    meta.tokens[renewed] = "too_new"
                    self._reply(200, {"access_token": renewed, "token_type": "bearer", "expires_in": SIXTY_DAYS})
                    return
                if parsed.path.endswith("/me"):
                    token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                    if meta.tokens.get(token, "expired") == "expired":
                        self._refuse(401, "Session has expired")
                        return
                    self._reply(200, {"id": "user-1", "user_id": "user-1", "username": "kirby"})
                    return
                self._refuse(404, "Unknown path")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def meta():
    fake = FakeMeta()
    yield fake
    fake.close()


@pytest.fixture(params=[INSTAGRAM, THREADS], ids=["instagram", "threads"])
def platform(request) -> Platform:
    return request.param


@pytest.fixture(autouse=True)
def away_from_real_env_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def save_credentials(folder: Path, platform: Platform, token: str, expires_in: int | None = None) -> Path:
    lines = ["# keep this note", f"{platform.token_key}={token}"]
    if expires_in is not None:
        lines.append(f"{platform.expires_key}={int(time.time()) + expires_in}")
    path = folder / platform.filename
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def sign_in(meta: FakeMeta, folder: Path, platform: Platform):
    publisher = type("LocalPublisher", (platform.publisher,), {"GRAPH_API_BASE": meta.url})
    return publisher(str(folder))


@pytest.mark.parametrize("expires_in", [None, 10 * DAY, -DAY], ids=["unknown", "soon", "stale-date"])
def test_user_given_a_token_due_for_renewal_when_signing_in_then_the_new_token_is_saved_and_used(
    meta, platform, tmp_path, expires_in
) -> None:
    """User Given a saved token with no, a near or an outdated expiry date When the publisher signs in Then it renews, saves and uses the new token."""
    meta.grant_types = {platform.grant_type}
    meta.tokens["old-token"] = "renewable"
    path = save_credentials(tmp_path, platform, "old-token", expires_in)
    started = int(time.time())

    publisher = sign_in(meta, tmp_path, platform)

    saved = dotenv_values(path)
    assert publisher.access_token == "old-token-renewed"
    assert saved[platform.token_key] == "old-token-renewed"
    assert started + SIXTY_DAYS <= int(saved[platform.expires_key]) <= int(time.time()) + SIXTY_DAYS
    assert "# keep this note" in path.read_text(encoding="utf-8")


def test_user_given_a_token_far_from_expiry_when_signing_in_then_nothing_is_renewed(meta, platform, tmp_path) -> None:
    """User Given a token with 45 days left When the publisher signs in Then the saved file is left as it is."""
    meta.tokens["fresh-token"] = "renewable"
    path = save_credentials(tmp_path, platform, "fresh-token", 45 * DAY)
    before = path.read_bytes()

    publisher = sign_in(meta, tmp_path, platform)

    assert publisher.access_token == "fresh-token"
    assert path.read_bytes() == before


def test_user_given_a_token_too_new_to_renew_when_signing_in_then_it_is_still_used(meta, platform, tmp_path) -> None:
    """User Given a token pasted today When Meta refuses to renew it Then the publisher signs in with it and leaves the file unchanged."""
    meta.tokens["new-token"] = "too_new"
    path = save_credentials(tmp_path, platform, "new-token")
    before = path.read_bytes()

    publisher = sign_in(meta, tmp_path, platform)

    assert publisher.access_token == "new-token"
    assert path.read_bytes() == before


def test_user_given_a_credential_file_that_cannot_be_written_when_signing_in_then_the_saved_token_still_works(
    meta, platform, tmp_path
) -> None:
    """User Given a read-only credential file When a renewal cannot be saved Then the publisher still signs in with the saved token."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores file permissions")
    folder = tmp_path / "locked"
    folder.mkdir()
    meta.tokens["old-token"] = "renewable"
    path = save_credentials(folder, platform, "old-token")
    before = path.read_bytes()
    path.chmod(0o400)
    folder.chmod(0o500)
    try:
        publisher = sign_in(meta, folder, platform)
    finally:
        folder.chmod(0o700)
        path.chmod(0o600)

    assert publisher.access_token == "old-token"
    assert path.read_bytes() == before


def test_user_given_an_expired_token_when_signing_in_then_metas_reason_is_reported(meta, platform, tmp_path) -> None:
    """User Given an expired token When the publisher signs in Then it fails with Meta's reason and without printing the token."""
    meta.tokens["dead-token"] = "expired"
    save_credentials(tmp_path, platform, "dead-token", -DAY)

    with pytest.raises(RuntimeError, match="Session has expired") as failure:
        sign_in(meta, tmp_path, platform)

    assert "dead-token" not in str(failure.value)


def test_user_given_a_replaced_token_when_the_process_keeps_running_then_the_next_sign_in_uses_it(
    meta, platform, tmp_path, monkeypatch
) -> None:
    """User Given a running scheduler holding an old token When the credential file is replaced Then the next publish uses the new token."""
    monkeypatch.setenv(platform.token_key, "stale-environment-token")
    meta.tokens.update({"first-token": "too_new", "second-token": "too_new"})
    save_credentials(tmp_path, platform, "first-token")
    assert sign_in(meta, tmp_path, platform).access_token == "first-token"

    save_credentials(tmp_path, platform, "second-token")

    assert sign_in(meta, tmp_path, platform).access_token == "second-token"


def test_user_given_the_threads_refresh_command_when_meta_renews_then_the_expiry_is_saved(
    meta, tmp_path, monkeypatch, capsys
) -> None:
    """User Given a saved Threads token When running `threads-token refresh` Then the renewed token and expiry are saved."""
    monkeypatch.setattr(threads_oauth, "GRAPH_API_BASE", meta.url)
    meta.tokens["old-token"] = "renewable"
    path = save_credentials(tmp_path, THREADS, "old-token", 45 * DAY)

    assert threads_oauth.main(["refresh", "--credentials", str(path)]) == 0

    assert dotenv_values(path)["THREADS_ACCESS_TOKEN"] == "old-token-renewed"
    assert "expires" in capsys.readouterr().out


def test_user_given_the_threads_refresh_command_when_meta_refuses_then_it_fails_without_changes(
    meta, tmp_path, monkeypatch, capsys
) -> None:
    """User Given a token Meta will not renew When running `threads-token refresh` Then it exits non-zero with the reason and changes nothing."""
    monkeypatch.setattr(threads_oauth, "GRAPH_API_BASE", meta.url)
    meta.tokens["dead-token"] = "expired"
    path = save_credentials(tmp_path, THREADS, "dead-token")
    before = path.read_bytes()

    assert threads_oauth.main(["refresh", "--credentials", str(path)]) == 1

    error = capsys.readouterr().err
    assert "Session has expired" in error
    assert "dead-token" not in error
    assert path.read_bytes() == before
