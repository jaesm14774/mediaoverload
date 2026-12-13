"""Keep Instagram and Threads long-lived tokens alive.

Meta issues 60-day tokens and renews them only while they are older than 24 hours
and not yet expired. The credential file is the only source of the token, so a
renewal or a hand replacement reaches a running process on its next publish.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, quote_plus

import requests
from dotenv import dotenv_values, set_key


LOGGER = logging.getLogger(__name__)

# Renewal only happens when a platform publishes, so leave a month of chances.
RENEW_WINDOW_SECONDS = 30 * 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class MetaToken:
    label: str
    token_key: str
    grant_type: str

    @property
    def expires_key(self) -> str:
        return f"{self.token_key}_EXPIRES_AT"


INSTAGRAM_TOKEN = MetaToken("Instagram", "IG_GRAPH_ACCESS_TOKEN", "ig_refresh_token")
THREADS_TOKEN = MetaToken("Threads", "THREADS_ACCESS_TOKEN", "th_refresh_token")


class MetaTokenError(RuntimeError):
    """Raised when Meta does not hand out a token. Never carries a token or secret."""


def meta_error_details(response: requests.Response, sensitive_values: list[str]) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if not isinstance(error, dict):
        # Instagram's code exchange answers flat; OAuth answers name the error as a string.
        message = payload.get("error_message") or payload.get("error_description")
        if not message:
            return ""
        error = {"type": payload.get("error_type") or error, "code": payload.get("code"), "message": message}

    fields = [
        ("type", error.get("type")),
        ("code", error.get("code")),
        ("subcode", error.get("error_subcode")),
        ("message", error.get("message")),
        ("fbtrace_id", error.get("fbtrace_id")),
    ]
    details: list[str] = []
    redactions = {
        variant
        for value in sensitive_values
        if value
        for variant in (value, quote(value, safe=""), quote_plus(value, safe=""))
    }
    for name, raw_value in fields:
        if raw_value is None or str(raw_value) == "":
            continue
        value = str(raw_value).replace("\r", " ").replace("\n", " ")
        if name == "message":
            for secret in sorted(redactions, key=len, reverse=True):
                value = value.replace(secret, "[redacted]")
            value = value[:500]
        details.append(f"{name}={value}")
    return f" Meta response: {'; '.join(details)}" if details else ""


def write_credentials(credentials_path: Path, values: dict[str, str]) -> None:
    """Atomically set keys in a credential file, keeping its other lines."""
    credentials_path.parent.mkdir(parents=True, exist_ok=True)
    existing = credentials_path.read_text(encoding="utf-8") if credentials_path.exists() else ""
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{credentials_path.name}.",
        suffix=".tmp",
        dir=credentials_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(existing, encoding="utf-8")
        for key, value in values.items():
            set_key(temporary_path, key, value, quote_mode="always", encoding="utf-8")
        os.replace(temporary_path, credentials_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def renew_token(kind: MetaToken, credentials_path: Path, *, api_base: str) -> tuple[str, int]:
    """Renew the saved token now and save the successor with its expiry."""
    access_token = _saved_token(kind, credentials_path)
    # Errors never include the request URL: the token is part of it.
    try:
        response = requests.get(
            f"{api_base.rstrip('/')}/refresh_access_token",
            params={"grant_type": kind.grant_type, "access_token": access_token},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise MetaTokenError(f"{kind.label} token renewal request failed ({type(exc).__name__}).") from None
    if not 200 <= response.status_code < 300:
        raise MetaTokenError(
            f"{kind.label} token renewal failed with HTTP {response.status_code}."
            f"{meta_error_details(response, [access_token])}"
        )
    try:
        body = response.json()
        renewed = str(body["access_token"]).strip()
        expires_in = int(body["expires_in"])
    except (ValueError, KeyError, TypeError):
        raise MetaTokenError(f"{kind.label} token renewal returned no token and expiry.") from None
    if not renewed or expires_in <= 0:
        raise MetaTokenError(f"{kind.label} token renewal returned no token and expiry.")

    expires_at = int(time.time()) + expires_in
    write_credentials(
        Path(credentials_path),
        {kind.token_key: renewed, kind.expires_key: str(expires_at)},
    )
    return renewed, expires_at


def current_token(kind: MetaToken, credentials_path: Path, *, api_base: str) -> str:
    """Return the token to publish with, renewing it first when it is due.

    An unknown expiry is due: Meta's answer is how we learn it. A refused renewal
    keeps the saved token, because a token younger than 24 hours is refused yet
    valid; the account lookup that follows is what rejects a dead one. So does a
    renewal that cannot be written: the saved token outlives it.
    """
    access_token = _saved_token(kind, credentials_path)
    raw_expiry = str(dotenv_values(credentials_path).get(kind.expires_key) or "").strip()
    if raw_expiry:
        try:
            expires_at = int(raw_expiry)
        except ValueError:
            raise ValueError(f"{kind.expires_key} must be a Unix timestamp") from None
        if expires_at - time.time() > RENEW_WINDOW_SECONDS:
            return access_token
    try:
        renewed, _ = renew_token(kind, credentials_path, api_base=api_base)
    except (MetaTokenError, OSError) as exc:
        LOGGER.warning("%s token not renewed; using the saved one. %s", kind.label, exc)
        return access_token
    return renewed


def _saved_token(kind: MetaToken, credentials_path: Path) -> str:
    access_token = str(dotenv_values(credentials_path).get(kind.token_key) or "").strip()
    if not access_token or access_token.startswith("your_"):
        raise ValueError(f"Missing {kind.token_key} in {Path(credentials_path).name}")
    return access_token
