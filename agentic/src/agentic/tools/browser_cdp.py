"""Publish posts to Facebook Personal Profile and X (Twitter) via Chrome CDP."""

from __future__ import annotations

import base64
import binascii
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import BrowserContext, Locator, Page, Response, sync_playwright

from agentic.runtime.platform_limits import fit_twitter_text, join_post_text

DEFAULT_CDP_URL = "http://127.0.0.1:9222"
DEFAULT_FACEBOOK_URL = "https://www.facebook.com/"
DEFAULT_TWITTER_URL = "https://x.com/home"
DEFAULT_ACTION_DELAY_SECONDS = 3.0
TWITTER_MAX_MEDIA = 4
_TWITTER_EPOCH_MS = 1_288_834_974_657
_TWEET_CLOCK_TOLERANCE_SECONDS = 120

_FB_TRIGGER = (
    'div[role="button"]:has-text("在想些什麼")',
    'div[role="button"]:has-text("What\'s on your mind")',
)
# Group pages use a different composer trigger ("Write something..."), not the profile's.
_FB_GROUP_TRIGGER = (
    'div[role="button"]:has-text("留個言吧")',
    'div[role="button"]:has-text("Write something")',
)
_FB_GROUP_ID = re.compile(r"[0-9]{5,20}")  # ASCII digits only (\d accepts full-width digits)
_FB_LOGGED_OUT = ('input[name="email"]', 'input[name="pass"]')
_FB_AUTH_URLS = ("/login", "/checkpoint", "two_step_verification", "/recover")
_FB_EDITOR = '[role="textbox"][contenteditable="true"]'
# One remove button per attached image or video.
_FB_ATTACHMENT = (
    '[aria-label="移除相片"], [aria-label="Remove photo"], '
    '[aria-label="移除影片"], [aria-label="Remove video"]'
)
_FB_SUBMIT = '[role="button"][aria-label="發佈"], [role="button"][aria-label="Post"]'
# The profile composer is a dialog, or the same form as a full page when Facebook loads
# /post/create directly (observed 2026-12-26). Comment boxes are forms without a submit.
_FB_PROFILE_COMPOSER = (
    f"div[role=\"dialog\"]:has({_FB_EDITOR}), form:has({_FB_EDITOR}):has({_FB_SUBMIT})"
)
_FB_GROUP_VISIBLE_ATTEMPTS = 3
# The joined-groups page states how many groups the account is in; the list read must match it.
_FB_JOINED_HEADING = re.compile(r"(?:你加入的所有社團|All groups you['’]ve joined)\s*[（(]\s*([0-9,]+)\s*[)）]")
_FB_GROUP_HOME = re.compile(r"/groups/([^/?#]+)/?(?:\?.*)?$")
_FB_GROUP_PAGES = frozenset({"joins", "feed", "discover", "create"})
_FB_GROUP_BUTTONS = frozenset({"查看社團", "View group"})
_FB_JOINED_LINKS = '[role="main"] a[href*="/groups/"]'
_FB_AUDIENCE = re.compile("貼文分享對象|Post audience")
_FB_PUBLIC_AUDIENCES = frozenset({"所有人", "Public"})
_FB_CREATE_MUTATION = "ComposerStoryCreateMutation"
# Ordered from the story permalink to attachment links.
_FB_PERMALINK_TOKENS = ("/posts/", "/permalink", "story_fbid", "/reel/", "/videos/", "/photo")

_X_COMPOSER = ('form:has(textarea):has(input[type="file"])',)
_X_LOGGED_OUT = ('a[href*="mode=login"]', 'input[autocomplete="username"]')
_X_AUTH_URLS = ("/i/flow/login", "/account/access", "/login")
_X_PROFILE_LINK = 'nav a[aria-label="個人資料"], nav a[aria-label="Profile"]'
_X_SUBMIT_TEXT = re.compile(r"^\s*(貼文|Post)\s*$")
_X_ATTACHED = re.compile(r"^(移除|Remove) ")


class BrowserCdpError(RuntimeError):
    """Raised when Chrome CDP automation cannot complete a publish action."""


class BrowserCdpAuthError(BrowserCdpError):
    """Raised when the browser session is unauthenticated or hit a checkpoint."""


class BrowserCdpUnconfirmedError(BrowserCdpError):
    """Raised when submit was clicked but the platform did not confirm the post."""


@dataclass(frozen=True, slots=True)
class BrowserCdpConfig:
    cdp_url: str = DEFAULT_CDP_URL
    bridge_url: str = ""
    bridge_token: str = ""
    facebook_url: str = DEFAULT_FACEBOOK_URL
    twitter_url: str = DEFAULT_TWITTER_URL
    screenshot_dir: Path | None = None
    connect_timeout_ms: int = 15_000
    action_timeout_ms: int = 20_000
    post_submit_timeout_ms: int = 180_000
    # Pause between composer steps, so the accounts are not driven in bursts.
    action_delay_seconds: float = DEFAULT_ACTION_DELAY_SECONDS

    @classmethod
    def from_options(cls, options: dict[str, Any] | None = None) -> "BrowserCdpConfig":
        raw = dict(options or {})
        screenshot_raw = str(
            raw.get("screenshot_dir") or os.getenv("BROWSER_CDP_SCREENSHOT_DIR") or ""
        ).strip()
        return cls(
            cdp_url=str(
                raw.get("cdp_url") or os.getenv("BROWSER_CDP_URL") or DEFAULT_CDP_URL
            ).strip(),
            bridge_url=str(
                raw.get("bridge_url") or os.getenv("BROWSER_CDP_BRIDGE_URL") or ""
            )
            .strip()
            .rstrip("/"),
            bridge_token=str(
                raw.get("bridge_token") or os.getenv("BROWSER_CDP_BRIDGE_TOKEN") or ""
            ).strip(),
            facebook_url=str(
                raw.get("facebook_url")
                or os.getenv("BROWSER_CDP_FACEBOOK_URL")
                or DEFAULT_FACEBOOK_URL
            ).strip(),
            twitter_url=str(
                raw.get("twitter_url")
                or os.getenv("BROWSER_CDP_TWITTER_URL")
                or DEFAULT_TWITTER_URL
            ).strip(),
            screenshot_dir=Path(screenshot_raw) if screenshot_raw else None,
            connect_timeout_ms=int(raw.get("connect_timeout_ms") or 15_000),
            action_timeout_ms=int(raw.get("action_timeout_ms") or 20_000),
            post_submit_timeout_ms=int(raw.get("post_submit_timeout_ms") or 180_000),
            action_delay_seconds=float(
                raw.get("action_delay_seconds", DEFAULT_ACTION_DELAY_SECONDS)
            ),
        )


def check_browser_health(config: BrowserCdpConfig | None = None) -> dict[str, Any]:
    """Verify either the host bridge or the local Chrome CDP endpoint is reachable."""
    cfg = config or BrowserCdpConfig.from_options()
    if cfg.bridge_url:
        headers = (
            {"Authorization": f"Bearer {cfg.bridge_token}"} if cfg.bridge_token else {}
        )
        try:
            response = requests.get(
                f"{cfg.bridge_url}/health", headers=headers, timeout=5
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise BrowserCdpError(
                f"Chrome CDP bridge unreachable at {cfg.bridge_url}: {exc}"
            ) from exc
        if not payload.get("ok"):
            raise BrowserCdpError(
                f"Chrome CDP bridge reported unhealthy Chrome: {payload.get('error') or payload}"
            )
        return dict(payload)

    version_url = f"{cfg.cdp_url.rstrip('/')}/json/version"
    try:
        response = requests.get(version_url, timeout=5)
        response.raise_for_status()
        info = response.json()
    except Exception as exc:
        raise BrowserCdpError(
            f"Chrome CDP endpoint unreachable at {cfg.cdp_url}. "
            "Launch Chrome with --remote-debugging-port=9222 and a dedicated --user-data-dir."
        ) from exc
    return {"ok": True, "cdp_url": cfg.cdp_url, "browser": info.get("Browser", "")}


def publish_via_browser(
    platform: str,
    *,
    caption: str,
    hashtags: str | None = None,
    media_paths: list[str] | tuple[str, ...] = (),
    config: BrowserCdpConfig | None = None,
    submit: bool = True,
    group_id: str = "",
) -> dict[str, Any]:
    """Publish one post through either the host HTTP bridge or local Chrome CDP.

    With ``submit=False`` the composer is filled and checked but never submitted.
    ``group_id`` is required for (and only valid with) ``facebook_group``; it must be
    the numeric group id, never a URL.
    """
    cfg = config or BrowserCdpConfig.from_options()
    normalized = str(platform).strip().lower()
    if normalized not in {"facebook_profile", "twitter", "facebook_group"}:
        raise ValueError(f"Unsupported browser CDP platform: {platform}")
    group_id = str(group_id or "").strip()
    if normalized == "facebook_group":
        if not _FB_GROUP_ID.fullmatch(group_id):
            raise ValueError("facebook_group needs a numeric group_id")
    elif group_id:
        raise ValueError("group_id is only valid for facebook_group")

    if cfg.bridge_url:
        return _publish_via_bridge(
            normalized,
            caption=caption,
            hashtags=hashtags,
            media_paths=list(media_paths),
            config=cfg,
            submit=submit,
            group_id=group_id,
        )

    missing = [str(path) for path in media_paths if not Path(path).is_file()]
    if missing:
        raise BrowserCdpError(f"Media file not found: {', '.join(missing)}")
    resolved_media = [str(Path(path).resolve()) for path in media_paths]
    check_browser_health(cfg)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser-cdp") as pool:
        return pool.submit(
            _run_cdp_publish,
            normalized,
            caption=caption,
            hashtags=hashtags,
            media_paths=resolved_media,
            config=cfg,
            submit=submit,
            group_id=group_id,
        ).result()


def list_joined_facebook_groups(config: BrowserCdpConfig | None = None) -> list[dict[str, str]]:
    """Every group the logged-in account has joined, as {id, name} with the numeric id. Reads only.

    Raises rather than returning part of the list, so a half-loaded page never removes groups.
    """
    cfg = config or BrowserCdpConfig.from_options()
    if cfg.bridge_url:
        headers = {"Authorization": f"Bearer {cfg.bridge_token}"} if cfg.bridge_token else {}
        try:
            response = requests.get(f"{cfg.bridge_url}/groups", headers=headers, timeout=600)
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise BrowserCdpError(f"Chrome CDP bridge could not list groups at {cfg.bridge_url}: {exc}") from exc
        if response.status_code >= 400 or not payload.get("ok"):
            raise BrowserCdpError(str(payload.get("error") or f"HTTP {response.status_code}"))
        return list(payload["groups"])
    check_browser_health(cfg)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser-cdp") as pool:
        return pool.submit(_run_cdp_group_list, cfg).result()


def _run_cdp_group_list(config: BrowserCdpConfig) -> list[dict[str, str]]:
    playwright = sync_playwright().start()
    page: Page | None = None
    try:
        browser = playwright.chromium.connect_over_cdp(config.cdp_url, timeout=config.connect_timeout_ms)
        if not browser.contexts:
            raise BrowserCdpError("Connected Chrome instance has no active browser context")
        page = _automation_page(browser.contexts[0], config)
        return _read_joined_groups(page, config)
    except PlaywrightError as exc:
        _capture_failure_screenshot(page, "facebook_groups", config)
        raise BrowserCdpError(f"facebook_groups browser automation failed: {exc}") from exc
    finally:
        if page is not None:
            try:
                page.goto("about:blank")
            except PlaywrightError:
                pass
        try:
            playwright.stop()
        except PlaywrightError:
            pass


def _read_joined_groups(page: Page, config: BrowserCdpConfig) -> list[dict[str, str]]:
    replies: list[Response] = []
    page.on("response", lambda reply: replies.append(reply) if "/api/graphql" in reply.url else None)
    origin = urlparse(config.facebook_url)
    page.goto(f"{origin.scheme}://{origin.netloc}/groups/joins/", wait_until="domcontentloaded")
    _wait_for_composer(
        page,
        "facebook_groups",
        config,
        ready=(_FB_JOINED_LINKS,),
        logged_out=_FB_LOGGED_OUT,
        auth_urls=_FB_AUTH_URLS,
    )
    # The list loads further rows as it is scrolled; stop once it has stopped growing.
    deadline = time.monotonic() + (config.post_submit_timeout_ms / 1000.0)
    stable, last = 0, -1
    while stable < 3 and time.monotonic() < deadline:
        count = page.locator(_FB_JOINED_LINKS).count()
        stable = stable + 1 if count == last else 0
        last = count
        page.keyboard.press("End")
        _human_pause(config, scale=0.6)
        page.wait_for_timeout(250)

    links = page.locator(_FB_JOINED_LINKS).evaluate_all(
        "nodes => nodes.map(n => ({href: n.getAttribute('href') || '', text: n.innerText || ''}))"
    )
    names: dict[str, str] = {}
    for link in links:
        match = _FB_GROUP_HOME.search(link["href"])
        lines = [line.strip() for line in link["text"].splitlines() if line.strip()]
        if not match or match[1] in _FB_GROUP_PAGES or not lines or lines[0] in _FB_GROUP_BUTTONS:
            continue
        names.setdefault(match[1], lines[0])

    heading = _FB_JOINED_HEADING.search(page.locator('[role="main"]').first.inner_text())
    expected = int(heading[1].replace(",", "")) if heading else 0
    if not names or len(names) != expected:
        raise _fail(
            page, "facebook_groups", config,
            f"read {len(names)} groups but the page states {expected}; the list is left unchanged",
        )
    numeric_ids = _group_ids_by_address(page, replies)
    groups = []
    for segment, name in names.items():
        group_id = segment if segment.isdigit() else numeric_ids.get(segment.casefold(), "")
        if _FB_GROUP_ID.fullmatch(group_id):
            groups.append({"id": group_id, "name": name})
    if len(groups) != len(names):
        raise _fail(
            page, "facebook_groups", config,
            f"{len(names) - len(groups)} groups have no numeric id; the list is left unchanged",
        )
    return groups


def _group_ids_by_address(page: Page, replies: list[Response]) -> dict[str, str]:
    """Map a group's vanity address to its numeric id from the data the page itself loaded."""
    texts = list(page.locator('script[type="application/json"]').evaluate_all("n => n.map(s => s.textContent)"))
    for reply in replies:
        try:
            texts.append(reply.text())
        except PlaywrightError:
            continue
    ids: dict[str, str] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            ident, url = node.get("id"), node.get("url")
            if isinstance(ident, str) and ident.isdigit() and isinstance(url, str):
                match = _FB_GROUP_HOME.search(url)
                if match:
                    ids[match[1].casefold()] = ident
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for text in texts:
        for line in str(text or "").splitlines():
            try:
                walk(json.loads(line))
            except ValueError:
                continue
    return ids


def _publish_via_bridge(
    platform: str,
    *,
    caption: str,
    hashtags: str | None,
    media_paths: list[str],
    config: BrowserCdpConfig,
    submit: bool,
    group_id: str = "",
) -> dict[str, Any]:
    check_browser_health(config)
    headers = {"Content-Type": "application/json"}
    if config.bridge_token:
        headers["Authorization"] = f"Bearer {config.bridge_token}"
    # Upload wait, platform confirmation and page loads must all fit, otherwise the
    # caller reports a failure while the bridge is still posting.
    timeout_seconds = int(config.post_submit_timeout_ms / 1000) * (len(media_paths) + 3) + 120
    try:
        response = requests.post(
            f"{config.bridge_url}/publish",
            headers=headers,
            json={
                "platform": platform,
                "caption": caption,
                "hashtags": hashtags or "",
                "media_paths": media_paths,
                "submit": submit,
                **({"group_id": group_id} if group_id else {}),
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        message = f"Chrome CDP bridge request failed at {config.bridge_url}: {exc}"
        if not submit:
            raise BrowserCdpError(message) from exc
        # The bridge may still be posting after this side gave up.
        raise BrowserCdpUnconfirmedError(f"{platform}: 發佈結果不明，請先到帳號上確認。{message}") from exc
    try:
        payload = response.json()
    except ValueError:
        payload = {"error": response.text}
    if response.status_code >= 400 or not payload.get("ok"):
        error_type = str(payload.get("error_type") or "")
        message = str(payload.get("error") or f"HTTP {response.status_code}")
        if error_type == "BrowserCdpAuthError":
            raise BrowserCdpAuthError(message)
        if error_type == "BrowserCdpUnconfirmedError":
            raise BrowserCdpUnconfirmedError(message)
        raise BrowserCdpError(message)
    receipt = payload.get("receipt")
    if not isinstance(receipt, dict):
        raise BrowserCdpError("Chrome CDP bridge returned no receipt")
    return receipt


def _run_cdp_publish(
    platform: str,
    *,
    caption: str,
    hashtags: str | None,
    media_paths: list[str],
    config: BrowserCdpConfig,
    submit: bool,
    group_id: str = "",
) -> dict[str, Any]:
    full_text = join_post_text(caption, hashtags)
    if not full_text and not media_paths:
        raise BrowserCdpError("Cannot publish an empty post without text or media")

    playwright = sync_playwright().start()
    page: Page | None = None
    # An unconfirmed post may still be uploading, so that page is left alone.
    leave_page_running = False
    try:
        browser = playwright.chromium.connect_over_cdp(
            config.cdp_url, timeout=config.connect_timeout_ms
        )
        if not browser.contexts:
            raise BrowserCdpError(
                "Connected Chrome instance has no active browser context"
            )
        page = _automation_page(browser.contexts[0], config)
        if platform == "facebook_group":
            return _publish_facebook_group(
                page, full_text, media_paths, config, submit, group_id=group_id
            )
        publisher = (
            _publish_facebook_profile if platform == "facebook_profile" else _publish_twitter
        )
        return publisher(page, full_text, media_paths, config, submit)
    except BrowserCdpUnconfirmedError:
        leave_page_running = True
        raise
    except BrowserCdpError:
        raise
    except PlaywrightError as exc:
        _capture_failure_screenshot(page, platform, config)
        raise BrowserCdpError(f"{platform} browser automation failed: {exc}") from exc
    finally:
        if page is not None and not leave_page_running:
            try:
                # Drops the composer and stops the feed; the tab itself stays open.
                page.goto("about:blank")
            except PlaywrightError:
                pass
        try:
            playwright.stop()
        except PlaywrightError:
            pass


def _automation_page(context: BrowserContext, config: BrowserCdpConfig) -> Page:
    """The one tab every publish reuses; opening or closing tabs raises the window."""
    page = context.pages[0] if context.pages else context.new_page()
    page.set_default_timeout(config.action_timeout_ms)
    page.on(
        "dialog",
        lambda dialog: dialog.accept() if dialog.type == "beforeunload" else dialog.dismiss(),
    )
    return page


def _human_pause(config: BrowserCdpConfig, *, scale: float = 1.0) -> None:
    if config.action_delay_seconds <= 0:
        return
    jitter = random.uniform(0.75, 1.35)
    time.sleep(config.action_delay_seconds * scale * jitter)


def _paste_text(editor: Locator, text: str) -> None:
    # Pasted, not typed: the tag suggestion Facebook opens over a word takes the next Enter
    # and rewrites it ("PAY" became "LINE Pay").
    editor.evaluate(
        """(node, text) => {
            node.focus();
            const data = new DataTransfer();
            data.setData("text/plain", text);
            node.dispatchEvent(new ClipboardEvent("paste", {clipboardData: data, bubbles: true, cancelable: true}));
        }""",
        text,
    )


def _capture_failure_screenshot(
    page: Page | None, platform: str, config: BrowserCdpConfig
) -> str:
    if page is None or config.screenshot_dir is None:
        return ""
    try:
        config.screenshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = config.screenshot_dir / f"{platform}_failure_{stamp}.png"
        page.screenshot(path=str(target))
        return str(target)
    except Exception:
        return ""


def _first_visible(page_or_scope: Page | Locator, selectors: tuple[str, ...]) -> Locator | None:
    for selector in selectors:
        locator = page_or_scope.locator(selector).first
        try:
            if locator.count() > 0 and locator.is_visible():
                return locator
        except PlaywrightError:
            continue
    return None


def _wait_for_enabled(locator: Locator, *, timeout_ms: int) -> None:
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        try:
            aria_disabled = (locator.get_attribute("aria-disabled") or "").lower()
            if locator.is_visible() and locator.is_enabled() and aria_disabled != "true":
                return
        except PlaywrightError:
            pass
        time.sleep(0.25)
    raise BrowserCdpError("Publish button stayed disabled while media/composer was loading")


def _letters(text: str) -> str:
    """Letters and digits only, so editor markup, spacing and emoji images do not matter."""
    return "".join(char for char in text.casefold() if char.isalnum())


def _wait_for_composer(
    page: Page,
    platform: str,
    config: BrowserCdpConfig,
    *,
    ready: tuple[str, ...],
    logged_out: tuple[str, ...],
    auth_urls: tuple[str, ...],
) -> Locator:
    deadline = time.monotonic() + (config.action_timeout_ms / 1000.0)
    while True:
        path = urlparse(page.url).path.lower()
        blocked = any(token in path for token in auth_urls)
        if not blocked:
            found = _first_visible(page, ready)
            if found is not None:
                return found
            blocked = _first_visible(page, logged_out) is not None
        if blocked:
            shot = _capture_failure_screenshot(page, platform, config)
            raise BrowserCdpAuthError(
                f"{platform} is not logged in or needs verification in Chrome CDP "
                f"({page.url}). Screenshot: {shot}"
            )
        if time.monotonic() >= deadline:
            shot = _capture_failure_screenshot(page, platform, config)
            raise BrowserCdpError(f"{platform} composer not found. Screenshot: {shot}")
        time.sleep(0.25)


def _fail(page: Page, platform: str, config: BrowserCdpConfig, reason: str) -> BrowserCdpError:
    shot = _capture_failure_screenshot(page, platform, config)
    return BrowserCdpError(f"{platform}: {reason}. Screenshot: {shot}")


def _unconfirmed(
    page: Page, platform: str, config: BrowserCdpConfig, reason: str
) -> BrowserCdpUnconfirmedError:
    shot = _capture_failure_screenshot(page, platform, config)
    return BrowserCdpUnconfirmedError(
        f"{platform}: 已按下發佈但平台沒有確認結果；請先到帳號上確認再重跑，避免重複貼文。"
        f" {reason} Screenshot: {shot}"
    )


def _receipt(
    platform: str,
    *,
    post_url: str,
    external_id: str,
    visibility: str,
    media_count: int,
    **details: Any,
) -> dict[str, Any]:
    return {
        "platform": platform,
        "external_id": external_id,
        "status": "published",
        "verified": True,
        "visibility": visibility,
        "details": {
            "delivery": "chrome_cdp",
            "post_url": post_url,
            "media_count": media_count,
            **details,
        },
    }


def _ready_report(platform: str, *, media_count: int, **details: Any) -> dict[str, Any]:
    return {
        "platform": platform,
        "status": "ready",
        "verified": False,
        "details": {"delivery": "chrome_cdp", "media_count": media_count, **details},
    }


def _publish_facebook_profile(
    page: Page, text: str, media_paths: list[str], config: BrowserCdpConfig, submit: bool
) -> dict[str, Any]:
    platform = "facebook_profile"
    page.goto(config.facebook_url, wait_until="domcontentloaded")
    trigger = _wait_for_composer(
        page,
        platform,
        config,
        ready=_FB_TRIGGER,
        logged_out=_FB_LOGGED_OUT,
        auth_urls=_FB_AUTH_URLS,
    )
    _human_pause(config)
    trigger.click()
    dialog = page.locator(_FB_PROFILE_COMPOSER).first
    dialog.wait_for(state="visible")
    _human_pause(config)

    if dialog.locator(_FB_ATTACHMENT).count():
        raise _fail(page, platform, config, "composer already holds a leftover attachment")
    editor = dialog.locator(_FB_EDITOR).first
    editor.click()
    if editor.inner_text().strip():
        page.keyboard.press("ControlOrMeta+a")
        page.keyboard.press("Delete")
    _paste_text(editor, text)
    _human_pause(config)

    if media_paths:
        dialog.locator('input[type="file"]').first.set_input_files(media_paths)
        dialog.locator(_FB_ATTACHMENT).nth(len(media_paths) - 1).wait_for(
            state="visible", timeout=config.post_submit_timeout_ms
        )
        _human_pause(config)

    submit_btn = dialog.locator(_FB_SUBMIT).first
    submit_btn.wait_for(state="visible")
    _wait_for_enabled(submit_btn, timeout_ms=config.post_submit_timeout_ms)
    if _letters(editor.inner_text()) != _letters(text):
        raise _fail(page, platform, config, "composer text differs from the caption")
    audience = _facebook_audience(dialog)

    if not submit:
        return _ready_report(platform, media_count=len(media_paths), audience=audience)

    _human_pause(config)
    try:
        with page.expect_response(
            _is_facebook_create_response, timeout=config.post_submit_timeout_ms
        ) as pending:
            submit_btn.click()
        body = pending.value.text()
    except PlaywrightError as exc:
        raise _unconfirmed(page, platform, config, str(exc)) from exc
    post_url, post_id = _facebook_story_reference(body)
    if not (post_url or post_id):
        raise _unconfirmed(page, platform, config, f"Create response: {body[:300]}")
    return _receipt(
        platform,
        post_url=post_url,
        external_id=post_url or post_id,
        visibility="public" if audience in _FB_PUBLIC_AUDIENCES else audience,
        media_count=len(media_paths),
        audience=audience,
    )


_FB_GROUP_ATTACH_COUNT = re.compile(r"(\d+)")


def _wait_for_group_attachments(
    page: Page, dialog: Locator, expected: int, config: BrowserCdpConfig
) -> None:
    """Wait until the group composer reports ``expected`` attachments.

    The group composer (observed 2026-12-08) has no per-photo remove buttons, only one
    "移除貼文附件" button and an "相片／影片，已新增N張／段" counter button, so the profile
    check on ``_FB_ATTACHMENT`` never fires there. Either signal is accepted.
    """
    deadline = time.monotonic() + (config.post_submit_timeout_ms / 1000.0)
    counter = dialog.locator(
        '[role="button"][aria-label^="相片／影片"], [role="button"][aria-label^="Photo/video"]'
    )
    while time.monotonic() < deadline:
        try:
            if dialog.locator(_FB_ATTACHMENT).count() >= expected:
                return
            if counter.count():
                match = _FB_GROUP_ATTACH_COUNT.search(counter.first.get_attribute("aria-label") or "")
                if match and int(match.group(1)) >= expected:
                    return
        except PlaywrightError:
            pass
        time.sleep(0.25)
    raise _fail(page, "facebook_group", config, f"group composer never showed {expected} attachments")


def _publish_facebook_group(
    page: Page,
    text: str,
    media_paths: list[str],
    config: BrowserCdpConfig,
    submit: bool,
    *,
    group_id: str,
) -> dict[str, Any]:
    """Post into one Facebook group the logged-in account already belongs to.

    Same flow as the profile composer, but opened from the group page. The group's
    own rules (approval queue, required tags) are not modelled. A reply that names the
    post only by story id counts as published once the posting account can open it in
    the group; a reply that yields neither is reported as unconfirmed, which the caller
    must never auto-retry.
    """
    platform = "facebook_group"
    origin = urlparse(config.facebook_url)
    page.goto(
        f"{origin.scheme}://{origin.netloc}/groups/{group_id}/", wait_until="domcontentloaded"
    )
    trigger = _wait_for_composer(
        page,
        platform,
        config,
        ready=_FB_GROUP_TRIGGER,
        logged_out=_FB_LOGGED_OUT,
        auth_urls=_FB_AUTH_URLS,
    )
    # Never type into a page that is not this group: a redirect (numeric id -> vanity
    # slug is fine) must not land in a different numeric group or outside /groups/.
    path = urlparse(page.url).path
    segment = path.split("/groups/", 1)[1].split("/")[0] if "/groups/" in path else ""
    if not segment or (segment.isdigit() and segment != group_id):
        raise _fail(page, platform, config, f"group page mismatch, landed on {page.url}")
    _human_pause(config)
    trigger.click()
    dialog = page.locator('div[role="dialog"]').filter(has=page.locator(_FB_EDITOR)).first
    dialog.wait_for(state="visible")
    _human_pause(config)

    if dialog.locator(_FB_ATTACHMENT).count():
        raise _fail(page, platform, config, "composer already holds a leftover attachment")
    editor = dialog.locator(_FB_EDITOR).first
    editor.click()
    if editor.inner_text().strip():
        page.keyboard.press("ControlOrMeta+a")
        page.keyboard.press("Delete")
    _paste_text(editor, text)
    _human_pause(config)

    if media_paths:
        dialog.locator('input[type="file"]').first.set_input_files(media_paths)
        _wait_for_group_attachments(page, dialog, len(media_paths), config)
        _human_pause(config)

    submit_btn = dialog.locator(_FB_SUBMIT).first
    submit_btn.wait_for(state="visible")
    _wait_for_enabled(submit_btn, timeout_ms=config.post_submit_timeout_ms)
    if _letters(editor.inner_text()) != _letters(text):
        raise _fail(page, platform, config, "composer text differs from the caption")

    if not submit:
        return _ready_report(platform, media_count=len(media_paths), group_id=group_id)

    _human_pause(config)
    try:
        with page.expect_response(
            _is_facebook_create_response, timeout=config.post_submit_timeout_ms
        ) as pending:
            submit_btn.click()
        body = pending.value.text()
    except PlaywrightError as exc:
        raise _unconfirmed(page, platform, config, str(exc)) from exc
    try:
        post_url, post_id = _facebook_story_reference(body)
    except Exception as exc:  # noqa: BLE001 - the post was already submitted
        raise _unconfirmed(page, platform, config, f"Unreadable create response: {exc}") from exc
    seen_in_group = False
    if not (post_url or post_id):
        story_post_id = _facebook_story_id_post(body)
        if not story_post_id:
            raise _unconfirmed(page, platform, config, f"Create response: {body[:300]}")
        post_url = f"{origin.scheme}://{origin.netloc}/groups/{group_id}/posts/{story_post_id}/"
        seen_in_group = _group_post_is_visible(
            page, dialog, post_url, text, config, group_id=group_id
        )
        if not seen_in_group:
            raise _unconfirmed(page, platform, config, f"Not visible yet, check {post_url}")
    receipt = _receipt(
        platform,
        post_url=post_url,
        external_id=post_url or post_id,
        visibility="group",
        media_count=len(media_paths),
        group_id=group_id,
        note="Group posts may sit in an admin approval queue; confirm it is visible in the group.",
    )
    # The create response alone proves submission, not publication.
    receipt["verified"] = seen_in_group
    return receipt


def _facebook_story_id_post(body: str) -> str:
    """Return the post id packed in ``story_id``, the only one a group video reply carries."""
    for line in body.splitlines():
        try:
            story_id = json.loads(line)["data"]["story_create"]["story_id"]
            packed = base64.b64decode(story_id, validate=True).decode("ascii")
        except (ValueError, KeyError, TypeError, binascii.Error):
            continue
        match = re.fullmatch(r"S:_I[0-9]+:(?:[A-Z]+:)?([0-9]+)", packed)
        if match:
            return match.group(1)
    return ""


def _group_post_is_visible(
    page: Page,
    composer: Locator,
    post_url: str,
    text: str,
    config: BrowserCdpConfig,
    *,
    group_id: str,
) -> bool:
    """Open the permalink and look for the caption inside the opened post.

    Only the modal post dialog of this group counts: the feed behind it and the hidden
    notification dialog can show the same caption from another place. Never raises, because the post was already submitted.
    """
    opening = next((letters for line in text.splitlines() if (letters := _letters(line))), "")
    if not opening:
        return False
    opened_post = page.locator(
        f'div[role="dialog"][aria-modal="true"]:has(a[href*="/groups/{group_id}/"])'
    )
    try:
        # Leaving earlier could cut off a video that is still uploading.
        composer.wait_for(state="hidden", timeout=config.post_submit_timeout_ms)
        for _ in range(_FB_GROUP_VISIBLE_ATTEMPTS):
            page.goto(post_url, wait_until="domcontentloaded")
            deadline = time.monotonic() + (config.action_timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                if any(opening in _letters(shown) for shown in opened_post.all_inner_texts()):
                    return True
                time.sleep(0.25)
    except PlaywrightError:
        return False
    return False


def _facebook_audience(dialog: Locator) -> str:
    control = dialog.locator('[role="button"]').filter(has_text=_FB_AUDIENCE)
    if not control.count():
        return "unknown"
    lines = [line.strip() for line in control.first.inner_text().splitlines() if line.strip()]
    return lines[-1] if len(lines) > 1 else "unknown"


def _is_facebook_create_response(response: Response) -> bool:
    request = response.request
    if request.method != "POST" or "/api/graphql" not in request.url:
        return False
    form = parse_qs(request.post_data or "")
    return _FB_CREATE_MUTATION in form.get("fb_api_req_friendly_name", [])


def _facebook_story_reference(body: str) -> tuple[str, str]:
    """Return (permalink, post id) from the streamed create-post response."""
    urls: list[str] = []
    ids: list[str] = []


    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "url" and isinstance(value, str):
                    if any(token in value for token in _FB_PERMALINK_TOKENS):
                        urls.append(value)
                elif key == "post_id" and value:
                    ids.append(str(value))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for line in body.splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, dict):
            walk(data.get("story_create"))
    urls.sort(
        key=lambda url: next(i for i, token in enumerate(_FB_PERMALINK_TOKENS) if token in url)
    )
    return (urls[0] if urls else ""), (ids[0] if ids else "")


def _publish_twitter(
    page: Page, text: str, media_paths: list[str], config: BrowserCdpConfig, submit: bool
) -> dict[str, Any]:
    platform = "twitter"
    text = fit_twitter_text(text)
    media = media_paths[:TWITTER_MAX_MEDIA]
    _open_twitter_composer(page, config)
    profile_path = str(page.locator(_X_PROFILE_LINK).first.get_attribute("href") or "")
    if not profile_path:
        raise _fail(page, platform, config, "own profile link not found")
    profile_url = urljoin(page.url, profile_path)
    _human_pause(config)
    earlier_tweets = _own_tweet_ids(page, profile_url, config)
    _human_pause(config)
    form = _open_twitter_composer(page, config)
    _human_pause(config)

    if form.get_by_role("button", name=_X_ATTACHED).count():
        raise _fail(page, platform, config, "composer already holds a leftover attachment")
    editor = form.locator("textarea").first
    editor.fill(text)
    _human_pause(config)
    if media:
        form.locator('input[type="file"]').first.set_input_files(media)
        for path in media:
            # The per-file edit/remove buttons appear once X has accepted the file.
            form.get_by_role("button", name=re.compile(re.escape(Path(path).name))).first.wait_for(
                state="visible", timeout=config.post_submit_timeout_ms
            )
    submit_btn = form.locator("button").filter(has_text=_X_SUBMIT_TEXT).last
    _wait_for_enabled(submit_btn, timeout_ms=config.post_submit_timeout_ms)
    if editor.input_value() != text:
        raise _fail(page, platform, config, "composer text differs from the caption")

    if not submit:
        editor.fill("")
        _human_pause(config)
        return _ready_report(platform, media_count=len(media), profile_url=profile_url)

    _human_pause(config)
    clicked_at = time.time()
    try:
        submit_btn.click()
        _wait_until_cleared(editor, timeout_ms=config.post_submit_timeout_ms)
        post_url = _find_own_new_tweet(
            page, profile_url, text, clicked_at, earlier_tweets, config
        )
    except (PlaywrightError, BrowserCdpError) as exc:
        raise _unconfirmed(page, platform, config, str(exc)) from exc
    return _receipt(
        platform,
        post_url=post_url,
        external_id=post_url,
        visibility="public",
        media_count=len(media),
        dropped_media=len(media_paths) - len(media),
    )


def _wait_until_cleared(editor: Locator, *, timeout_ms: int) -> None:
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        if not editor.count() or not editor.input_value().strip():
            return
        time.sleep(0.25)
    raise BrowserCdpError("X composer never cleared after submit")


def _read_own_tweets(page: Page, profile_url: str) -> list[tuple[int, str, str]]:
    """Return (tweet id, url, article letters) for the user's tweets on their profile."""
    page.goto(profile_url, wait_until="domcontentloaded")
    try:
        page.locator("article").first.wait_for(state="visible")
    except PlaywrightError:
        return []
    own_status = re.compile(
        re.escape(urlparse(profile_url).path.rstrip("/")) + r"/status/(\d+)$", re.IGNORECASE
    )
    articles = page.locator("article").evaluate_all(
        """nodes => nodes.map(node => ({
            text: node.innerText,
            links: [...node.querySelectorAll('a[href*="/status/"]')]
                .map(link => link.getAttribute('href'))
        }))"""
    )
    return [
        (int(match[1]), urljoin(profile_url, match[0]), _letters(article["text"]))
        for article in articles
        for match in (own_status.fullmatch(href or "") for href in article["links"])
        if match
    ]


def _open_twitter_composer(page: Page, config: BrowserCdpConfig) -> Locator:
    page.goto(config.twitter_url, wait_until="domcontentloaded")
    return _wait_for_composer(
        page,
        "twitter",
        config,
        ready=_X_COMPOSER,
        logged_out=_X_LOGGED_OUT,
        auth_urls=_X_AUTH_URLS,
    )


def _own_tweet_ids(page: Page, profile_url: str, config: BrowserCdpConfig) -> set[int]:
    """Tweets that already existed before submitting."""
    tweets = _read_own_tweets(page, profile_url)
    if not tweets:
        # Without this list an earlier tweet could later pass for the new one.
        raise _fail(page, "twitter", config, "own profile tweets could not be read")
    return {tweet_id for tweet_id, _, _ in tweets}


def _find_own_new_tweet(
    page: Page,
    profile_url: str,
    text: str,
    clicked_at: float,
    earlier_tweets: set[int],
    config: BrowserCdpConfig,
) -> str:
    """Find the just-posted tweet on the user's own profile.

    It must not have existed before submitting, and its id (which encodes the
    creation time) must be recent, so nobody else's or older posts can match.
    """
    snippet = _letters(text.split("http", 1)[0])[:20]
    earliest_ms = (clicked_at - _TWEET_CLOCK_TOLERANCE_SECONDS) * 1000
    deadline = time.monotonic() + (config.post_submit_timeout_ms / 1000.0)
    while True:
        for tweet_id, url, letters in _read_own_tweets(page, profile_url):
            created_ms = (tweet_id >> 22) + _TWITTER_EPOCH_MS
            if tweet_id not in earlier_tweets and created_ms >= earliest_ms and snippet in letters:
                return url
        if time.monotonic() >= deadline:
            raise BrowserCdpError("New tweet did not appear on the profile page")
        time.sleep(min(3.0, max(0.0, deadline - time.monotonic())))
