"""Authorize Instagram locally and save a long-lived token.

The App Dashboard token generator is not needed: this walks the documented
Business Login flow with a redirect URI registered in the app's Instagram settings.
"""

from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import requests
from dotenv import dotenv_values

from agentic.tools.meta_token import (
    INSTAGRAM_TOKEN,
    MetaTokenError,
    meta_error_details,
    write_credentials,
)


AUTHORIZE_URL = "https://www.instagram.com/oauth/authorize"
API_BASE = "https://api.instagram.com"
GRAPH_API_BASE = "https://graph.instagram.com"
GRAPH_API_VERSION = "v25.0"
SCOPES = "instagram_business_basic,instagram_business_content_publish"


def authorization_url(app_id: str, redirect_uri: str, state: str) -> str:
    query = urlencode(
        {
            "client_id": app_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": SCOPES,
            "state": state,
        }
    )
    return f"{AUTHORIZE_URL}?{query}"


def save_authorized_token(
    callback_url: str,
    *,
    expected_state: str,
    app_id: str,
    app_secret: str,
    redirect_uri: str,
    credentials_path: Path,
) -> str:
    """Trade the redirected callback URL for a 60-day token; return the username."""
    code = _code_from_callback(callback_url, expected_state)

    fields = {
        "client_id": app_id,
        "client_secret": app_secret,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
        "code": code,
    }
    body = _call(
        "code exchange",
        [app_secret, code],
        lambda: requests.post(
            f"{API_BASE}/oauth/access_token",
            files={name: (None, value) for name, value in fields.items()},
            timeout=30,
        ),
    )
    # The documentation wraps the token in "data"; a code works only once, so a
    # flat answer is read too instead of being thrown away.
    entries = body.get("data")
    entry = entries[0] if isinstance(entries, list) and entries else body
    short_token = str(entry.get("access_token") or "") if isinstance(entry, dict) else ""
    if not short_token:
        raise MetaTokenError(f"Instagram code exchange returned no token; response keys: {sorted(body)}")

    body = _call(
        "long-lived token exchange",
        [app_secret, short_token],
        lambda: requests.get(
            f"{GRAPH_API_BASE}/access_token",
            params={
                "grant_type": "ig_exchange_token",
                "client_secret": app_secret,
                "access_token": short_token,
            },
            timeout=30,
        ),
    )
    access_token = str(body.get("access_token") or "")
    try:
        expires_in = int(body.get("expires_in") or 0)
    except (ValueError, TypeError):
        expires_in = 0
    if not access_token or expires_in <= 0:
        raise MetaTokenError("Instagram long-lived token exchange returned no token and expiry.")
    expires_at = int(time.time()) + expires_in

    profile = _call(
        "account lookup",
        [access_token],
        lambda: requests.get(
            f"{GRAPH_API_BASE}/{GRAPH_API_VERSION}/me",
            params={"fields": "user_id,username"},
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30,
        ),
    )
    user_id = str(profile.get("user_id") or "")
    if not user_id:
        raise MetaTokenError("Instagram account lookup returned no user id.")
    saved_user_id = str(dotenv_values(credentials_path).get("IG_USER_ID") or "").strip()
    if saved_user_id and saved_user_id != user_id:
        raise MetaTokenError(
            f"Authorized another account (@{profile.get('username')}, {user_id}); "
            f"this file belongs to {saved_user_id}. Nothing was saved."
        )

    write_credentials(
        Path(credentials_path),
        {
            INSTAGRAM_TOKEN.token_key: access_token,
            INSTAGRAM_TOKEN.expires_key: str(expires_at),
            "IG_USER_ID": user_id,
        },
    )
    return str(profile.get("username") or "")


def _call(operation: str, sensitive_values: list[str], send) -> dict[str, Any]:
    # Errors never include the request URL: it can carry the secret and token.
    try:
        response = send()
    except requests.RequestException as exc:
        raise MetaTokenError(f"Instagram {operation} request failed ({type(exc).__name__}).") from None
    if not 200 <= response.status_code < 300:
        raise MetaTokenError(
            f"Instagram {operation} failed with HTTP {response.status_code}."
            f"{meta_error_details(response, sensitive_values)}"
        )
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise MetaTokenError(f"Instagram {operation} returned an invalid response.")
    return body


def _code_from_callback(callback_url: str, expected_state: str) -> str:
    # Meta appends "#_", which is a URL fragment and so never part of the query.
    query = parse_qs(urlsplit(callback_url.strip()).query)
    if query.get("error"):
        raise MetaTokenError(f"Instagram authorization was refused ({query['error'][0]}).")
    if (query.get("state") or [""])[0] != expected_state:
        raise MetaTokenError("The callback state does not match; start authorization again.")
    code = (query.get("code") or [""])[0].strip()
    if not code:
        raise MetaTokenError("The callback URL has no authorization code.")
    return code


def _default_credentials_path() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "configs" / "social_media" / "credentials" / "kirby" / "instagram_graph.env"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Authorize Instagram and save a long-lived token.")
    parser.add_argument("command", choices=["authorize"])
    parser.add_argument("--credentials", type=Path, default=_default_credentials_path())
    parser.add_argument("--app-id", help="Instagram App ID (not the Meta App ID).")
    parser.add_argument("--redirect-uri", help="Exactly as listed under Business login settings.")
    args = parser.parse_args(argv)
    credentials_path = args.credentials.expanduser().resolve()

    try:
        app_id = (args.app_id or os.getenv("IG_APP_ID") or input("Instagram App ID: ")).strip()
        redirect_uri = (
            args.redirect_uri or os.getenv("IG_REDIRECT_URI") or input("Registered OAuth redirect URI: ")
        ).strip()
        app_secret = os.getenv("IG_APP_SECRET") or ""
        if not app_secret:
            if not sys.stdin.isatty():
                raise MetaTokenError("Run this command in a local terminal to enter the App Secret securely.")
            app_secret = getpass.getpass("Instagram App Secret (input hidden; not saved): ").strip()
        state = secrets.token_urlsafe(32)
        url = authorization_url(app_id, redirect_uri, state)
        print("Approve with the Instagram account that publishes:")
        print(url)
        webbrowser.open(url, new=2)
        # Not hidden: a long URL pasted into a hidden prompt is easy to get wrong.
        callback_url = input("Paste the full address you were redirected to: ")
        username = save_authorized_token(
            callback_url,
            expected_state=state,
            app_id=app_id,
            app_secret=app_secret,
            redirect_uri=redirect_uri,
            credentials_path=credentials_path,
        )
    except (MetaTokenError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Instagram token saved for @{username}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
