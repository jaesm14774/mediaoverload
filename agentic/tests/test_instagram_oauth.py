"""Authorizing Instagram locally, without the App Dashboard token generator.

The fake server follows the documented Business Login contract: the code is sent
as multipart form data, the short-lived token comes back under "data", the
long-lived exchange returns expires_in.
https://developers.facebook.com/docs/instagram-platform/instagram-api-with-instagram-login/business-login
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
from dotenv import dotenv_values

from agentic.tools import instagram_oauth
from agentic.tools.meta_token import MetaTokenError

SIXTY_DAYS = 5183944
APP_SECRET = "app-secret-value"
CODE = "one-time-code"
REDIRECT = "https://example.test/callback"


class FakeInstagram:
    def __init__(self) -> None:
        self.account = "user-1"
        self.refuse_code = False
        self.refuse_long_lived = False
        self.requests: list[str] = []
        fake = self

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

            def do_POST(self) -> None:
                fake.requests.append(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
                is_multipart = self.headers.get("Content-Type", "").startswith("multipart/form-data")
                if fake.refuse_code or not is_multipart or CODE not in body or f"{CODE}#_" in body:
                    # Meta echoes nothing secret, but the client must not rely on that.
                    self._reply(
                        400,
                        {"error_type": "OAuthException", "code": 400, "error_message": f"Matching code was not found {CODE}"},
                    )
                    return
                self._reply(200, {"data": [{"access_token": "short-token", "user_id": fake.account}]})

            def do_GET(self) -> None:
                fake.requests.append(self.path)
                parsed = urlsplit(self.path)
                query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                if parsed.path == "/access_token":
                    valid = (
                        query.get("grant_type") == "ig_exchange_token"
                        and query.get("client_secret") == APP_SECRET
                        and query.get("access_token") == "short-token"
                    )
                    if fake.refuse_long_lived or not valid:
                        self._reply(400, {"error": {"message": f"Bad secret {APP_SECRET}", "code": 190}})
                        return
                    self._reply(200, {"access_token": "long-token", "token_type": "bearer", "expires_in": SIXTY_DAYS})
                    return
                if parsed.path.endswith("/me") and self.headers.get("Authorization") == "Bearer long-token":
                    self._reply(200, {"user_id": fake.account, "username": "kirby"})
                    return
                self._reply(404, {"error": {"message": "Unknown path", "code": 1}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def instagram(monkeypatch):
    fake = FakeInstagram()
    monkeypatch.setattr(instagram_oauth, "API_BASE", fake.url)
    monkeypatch.setattr(instagram_oauth, "GRAPH_API_BASE", fake.url)
    yield fake
    fake.close()


@pytest.fixture
def credentials(tmp_path):
    path = tmp_path / "instagram_graph.env"
    path.write_text("# keep this note\nIG_GRAPH_ACCESS_TOKEN=dead-token\nIG_USER_ID=user-1\n", encoding="utf-8")
    return path


def authorize(credentials, callback: str = f"{REDIRECT}?code={CODE}&state=s1#_"):
    return instagram_oauth.save_authorized_token(
        callback,
        expected_state="s1",
        app_id="123",
        app_secret=APP_SECRET,
        redirect_uri=REDIRECT,
        credentials_path=credentials,
    )


def test_user_given_an_approved_login_when_pasting_the_callback_url_then_a_60_day_token_is_saved(
    instagram, credentials
) -> None:
    """User Given an approved Instagram login When pasting the redirected URL Then token, expiry and account are saved."""
    started = int(time.time())

    username = authorize(credentials)

    saved = dotenv_values(credentials)
    assert username == "kirby"
    assert saved["IG_GRAPH_ACCESS_TOKEN"] == "long-token"
    assert saved["IG_USER_ID"] == "user-1"
    assert started + SIXTY_DAYS <= int(saved["IG_GRAPH_ACCESS_TOKEN_EXPIRES_AT"]) <= int(time.time()) + SIXTY_DAYS
    assert "# keep this note" in credentials.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("callback", "reason"),
    [
        (f"{REDIRECT}?code={CODE}&state=someone-else", "state"),
        (f"{REDIRECT}?error=access_denied&error_reason=user_denied&state=s1", "access_denied"),
        (f"{REDIRECT}?state=s1", "code"),
    ],
    ids=["foreign-state", "denied", "no-code"],
)
def test_user_given_a_callback_that_is_not_an_approval_when_pasting_it_then_nothing_is_changed(
    instagram, credentials, callback, reason
) -> None:
    """User Given a denied, foreign or incomplete callback When pasting it Then nothing is sent to Meta or saved."""
    before = credentials.read_bytes()

    with pytest.raises(MetaTokenError, match=reason):
        authorize(credentials, callback)

    assert credentials.read_bytes() == before
    assert instagram.requests == []


@pytest.mark.parametrize(
    ("refused", "reason"),
    [("refuse_code", "Matching code was not found"), ("refuse_long_lived", "Bad secret")],
)
def test_user_given_meta_refusing_an_exchange_when_authorizing_then_the_reason_is_shown_without_secrets(
    instagram, credentials, refused, reason
) -> None:
    """User Given Meta refuses the code or the secret When authorizing Then the reason is shown, secrets are not."""
    setattr(instagram, refused, True)
    before = credentials.read_bytes()

    with pytest.raises(MetaTokenError, match=reason) as failure:
        authorize(credentials)

    assert APP_SECRET not in str(failure.value)
    assert CODE not in str(failure.value)
    assert credentials.read_bytes() == before


def test_user_given_a_login_on_another_account_when_authorizing_then_the_saved_account_is_kept(
    instagram, credentials
) -> None:
    """User Given the browser is logged in to another Instagram account When authorizing Then the file is not overwritten."""
    instagram.account = "someone-else"
    before = credentials.read_bytes()

    with pytest.raises(MetaTokenError, match="another account"):
        authorize(credentials)

    assert credentials.read_bytes() == before
