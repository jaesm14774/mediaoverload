#!/usr/bin/env python3
"""Windows-host HTTP bridge connecting Docker/CLI callers to local Chrome CDP."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTIC_SRC = REPO_ROOT / "agentic" / "src"
for candidate in (REPO_ROOT, AGENTIC_SRC):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from agentic.tools.browser_cdp import (
    BrowserCdpAuthError,
    BrowserCdpConfig,
    BrowserCdpError,
    BrowserCdpUnconfirmedError,
    check_browser_health,
    list_joined_facebook_groups,
    publish_via_browser,
)

# Docker Desktop reaches loopback services through host.docker.internal, so the
# bridge never needs to be exposed to the local network.
DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 9225
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Host names a token-less bridge answers to; anything else is a rebound web page.
_TRUSTED_HOST_HEADERS = _LOOPBACK_HOSTS | {"host.docker.internal"}
CLONED_PROFILE_MARKER = ".cloned_profile"
_OFF_SCREEN_ORIGIN = (-32000, -32000)
_ON_SCREEN_ORIGIN = (80, 60)
# A normal (not headless) Chrome parked outside the desktop, told to keep rendering
# while nothing of it is visible.
_OFF_SCREEN_CHROME_FLAGS = (
    f"--window-position={_OFF_SCREEN_ORIGIN[0]},{_OFF_SCREEN_ORIGIN[1]}",
    "--window-size=1280,900",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling",
    "--disable-features=CalculateNativeWinOcclusion",
)
_SW_SHOWNOACTIVATE = 4
_SKIP_CLONE_DIRS = frozenset(
    {
        "Cache",
        "Code Cache",
        "GPUCache",
        "DawnGraphiteCache",
        "DawnWebGPUCache",
        "GrShaderCache",
        "ShaderCache",
        "CacheStorage",
        "ScriptCache",
        "Media Cache",
        "blob_storage",
    }
)
_SKIP_CLONE_FILES = frozenset(
    {
        "LOCK",
        "Lockfile",
        "SingletonLock",
        "SingletonCookie",
        "SingletonSocket",
        "DevToolsActivePort",
    }
)


def default_chrome_user_data_dir() -> Path:
    if sys.platform == "win32":
        local_app_data = os.getenv("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "Google" / "Chrome" / "User Data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Google" / "Chrome"
    return Path.home() / ".config" / "google-chrome"


def list_chrome_profiles(source_user_data_dir: Path | None = None) -> list[dict[str, str]]:
    root = Path(source_user_data_dir or default_chrome_user_data_dir()).expanduser()
    if not root.is_dir():
        return []
    info_cache: dict[str, Any] = {}
    local_state_path = root / "Local State"
    if local_state_path.is_file():
        try:
            data = json.loads(local_state_path.read_text(encoding="utf-8"))
            raw_cache = ((data.get("profile") or {}).get("info_cache")) or {}
            if isinstance(raw_cache, dict):
                info_cache = raw_cache
        except (OSError, ValueError, AttributeError):
            info_cache = {}
    profiles: list[dict[str, str]] = []
    if info_cache:
        for directory, meta in info_cache.items():
            if (root / directory).is_dir():
                display_name = (
                    str((meta or {}).get("name") or directory)
                    if isinstance(meta, dict)
                    else directory
                )
                profiles.append({"directory": str(directory), "name": display_name})
        return profiles
    for candidate in sorted(root.iterdir()):
        if candidate.is_dir() and (
            candidate.name == "Default" or candidate.name.startswith("Profile ")
        ):
            profiles.append({"directory": candidate.name, "name": candidate.name})
    return profiles


def clone_chrome_profile(
    *,
    source_user_data_dir: Path | None = None,
    target_user_data_dir: Path,
    profile_directory: str = "Default",
) -> dict[str, str]:
    src_root = Path(source_user_data_dir or default_chrome_user_data_dir()).expanduser().resolve()
    dst_root = Path(target_user_data_dir).expanduser().resolve()
    if src_root == dst_root:
        raise ValueError("Source and target Chrome User Data directories must differ")
    src_profile = src_root / profile_directory
    if not src_profile.is_dir():
        available = [item["directory"] for item in list_chrome_profiles(src_root)]
        raise FileNotFoundError(
            f"Chrome profile '{profile_directory}' not found in {src_root}. Available: {available}"
        )

    cookies_candidates = [src_profile / "Network" / "Cookies", src_profile / "Cookies"]
    for cookie_file in cookies_candidates:
        if cookie_file.is_file():
            try:
                with cookie_file.open("rb") as handle:
                    handle.read(16)
            except PermissionError as exc:
                raise RuntimeError(
                    "既有 Chrome 正在執行並鎖定 Cookies 檔案；請先完全關閉所有 Chrome 視窗後再執行一次 --clone-chrome-profile。"
                ) from exc

    dst_root.mkdir(parents=True, exist_ok=True)
    local_state = src_root / "Local State"
    if local_state.is_file():
        shutil.copy2(local_state, dst_root / "Local State")

    dst_profile = dst_root / profile_directory
    if dst_profile.exists():
        shutil.rmtree(dst_profile)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in _SKIP_CLONE_DIRS or name in _SKIP_CLONE_FILES:
                ignored.add(name)
        return ignored

    try:
        shutil.copytree(src_profile, dst_profile, ignore=_ignore)
    except PermissionError as exc:
        raise RuntimeError(
            "複製 Chrome Profile 時遭遇檔案鎖定；請先完全關閉所有 Chrome 視窗後重試。"
        ) from exc

    (dst_root / CLONED_PROFILE_MARKER).write_text(profile_directory, encoding="utf-8")
    return {
        "source_user_data_dir": str(src_root),
        "target_user_data_dir": str(dst_root),
        "profile_directory": profile_directory,
    }


def _resolve_host_media_paths(
    raw_paths: list[str], *, repo_root: Path, allowed_output_root: Path
) -> list[str]:
    allowed_root = allowed_output_root.expanduser().resolve()
    resolved_paths: list[str] = []
    for raw in raw_paths:
        text = str(raw or "").strip()
        if not text:
            continue
        if text.startswith("/app/"):
            candidate = repo_root / text.removeprefix("/app/")
        elif text == "/app":
            candidate = repo_root
        else:
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = repo_root / candidate
        resolved = candidate.expanduser().resolve(strict=True)
        resolved.relative_to(allowed_root)
        if not resolved.is_file():
            raise FileNotFoundError(f"Media path is not a file: {resolved}")
        resolved_paths.append(str(resolved))
    return resolved_paths


class ChromeCdpBridgeServer(ThreadingHTTPServer):
    # Windows would otherwise let a second bridge bind the same port, each with its own publish lock.
    allow_reuse_address = sys.platform != "win32"
    repo_root: Path
    allowed_output_root: Path
    auth_token: str
    base_config: BrowserCdpConfig


def create_bridge_server(
    *,
    host: str = DEFAULT_BRIDGE_HOST,
    port: int = DEFAULT_BRIDGE_PORT,
    repo_root: Path = REPO_ROOT,
    allowed_output_root: Path | None = None,
    auth_token: str = "",
    base_config: BrowserCdpConfig | None = None,
) -> ChromeCdpBridgeServer:
    resolved_repo = Path(repo_root).expanduser().resolve()
    output_root = (
        Path(allowed_output_root).expanduser().resolve()
        if allowed_output_root is not None
        else (resolved_repo / "output").resolve()
    )
    cfg = base_config or BrowserCdpConfig.from_options()
    if not auth_token and host not in _LOOPBACK_HOSTS:
        raise ValueError(
            "Set BROWSER_CDP_BRIDGE_TOKEN before exposing the bridge beyond this machine"
        )
    publish_lock = threading.Lock()

    class BridgeHandler(BaseHTTPRequestHandler):
        server: ChromeCdpBridgeServer

        def _authorized(self) -> bool:
            expected = self.server.auth_token
            if not expected:
                return True
            header = str(self.headers.get("Authorization") or "").strip()
            return hmac.compare_digest(header.encode(), f"Bearer {expected}".encode())

        def _trusted_host(self) -> bool:
            if self.server.auth_token:
                return True
            host = str(self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            return host in _TRUSTED_HOST_HEADERS

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            if self.path.rstrip("/") == "/groups":
                self._list_groups()
                return
            if self.path.rstrip("/") != "/health":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            try:
                info = check_browser_health(self.server.base_config)
                self._send_json(200, info)
            except BrowserCdpError as exc:
                self._send_json(503, {"ok": False, "error": str(exc)})

        def _list_groups(self) -> None:
            # Private data, so a page that rebinds its host name to loopback is turned away.
            if not self._trusted_host():
                self._send_json(403, {"ok": False, "error": "Untrusted Host header"})
                return
            try:
                # The listing drives the same tab as publishing.
                with publish_lock:
                    groups = list_joined_facebook_groups(self.server.base_config)
                self._send_json(200, {"ok": True, "groups": groups})
            except Exception as exc:  # noqa: BLE001 - the caller needs a reply, not a dropped socket
                self._send_json(503, {"ok": False, "error_type": type(exc).__name__, "error": str(exc)})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            if self.path.rstrip("/") != "/publish":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            if not self._trusted_host():
                self._send_json(403, {"ok": False, "error": "Untrusted Host header"})
                return
            # A web page can send plain-text or form requests to localhost without a
            # CORS preflight; only a real JSON request may publish.
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"ok": False, "error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                platform = str(payload.get("platform") or "").strip().lower()
                caption = str(payload.get("caption") or "")
                hashtags = str(payload.get("hashtags") or "")
                raw_media = [str(p) for p in payload.get("media_paths", [])]
                media_paths = _resolve_host_media_paths(
                    raw_media,
                    repo_root=self.server.repo_root,
                    allowed_output_root=self.server.allowed_output_root,
                )
                # One composer at a time in the shared browser.
                with publish_lock:
                    receipt = publish_via_browser(
                        platform,
                        caption=caption,
                        hashtags=hashtags,
                        media_paths=media_paths,
                        config=self.server.base_config,
                        submit=payload.get("submit", True) is True,
                        group_id=str(payload.get("group_id") or ""),
                    )
                self._send_json(200, {"ok": True, "receipt": receipt})
            except BrowserCdpAuthError as exc:
                self._send_json(
                    401,
                    {
                        "ok": False,
                        "error_type": "BrowserCdpAuthError",
                        "error": str(exc),
                    },
                )
            except BrowserCdpUnconfirmedError as exc:
                self._send_json(
                    502,
                    {
                        "ok": False,
                        "error_type": "BrowserCdpUnconfirmedError",
                        "error": str(exc),
                    },
                )
            except (BrowserCdpError, FileNotFoundError, ValueError) as exc:
                self._send_json(
                    400,
                    {
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            except Exception as exc:  # noqa: BLE001 - the caller needs a reply, not a dropped socket
                self._send_json(
                    500,
                    {
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ChromeCdpBridgeServer((host, port), BridgeHandler)
    server.repo_root = resolved_repo
    server.allowed_output_root = output_root
    server.auth_token = auth_token
    server.base_config = cfg
    return server


def _find_chrome_binary() -> str:
    candidates = [
        os.getenv("CHROME_EXECUTABLE_PATH", "").strip(),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "Chrome executable not found; set CHROME_EXECUTABLE_PATH"
    )


def _resolved_profile_directory(profile_dir: Path, explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    marker = profile_dir / CLONED_PROFILE_MARKER
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    return ""


def ensure_chrome_running(
    cdp_url: str, profile_dir: Path, *, profile_directory: str = ""
) -> None:
    """Reuse the automation Chrome, or start it off-screen without taking focus."""
    config = BrowserCdpConfig(cdp_url=cdp_url)
    try:
        check_browser_health(config)
        return
    except BrowserCdpError:
        pass
    chrome = _find_chrome_binary()
    port = cdp_url.rsplit(":", 1)[-1].split("/", 1)[0]
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        *_OFF_SCREEN_CHROME_FLAGS,
    ]
    selected_profile = _resolved_profile_directory(profile_dir, profile_directory)
    if selected_profile:
        cmd.append(f"--profile-directory={selected_profile}")
    cmd.append("about:blank")
    startup = None
    if sys.platform == "win32":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = _SW_SHOWNOACTIVATE
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        startupinfo=startup,
    )
    deadline = time.monotonic() + 30
    while True:
        try:
            check_browser_health(config)
            return
        except BrowserCdpError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.25)


def set_chrome_window(cdp_url: str, *, visible: bool) -> None:
    """Bring the automation Chrome on screen (to log in) or move it back off-screen."""
    left, top = _ON_SCREEN_ORIGIN if visible else _OFF_SCREEN_ORIGIN
    with sync_playwright() as playwright:
        context = playwright.chromium.connect_over_cdp(cdp_url).contexts[0]
        for page in context.pages:
            session = context.new_cdp_session(page)
            window_id = session.send("Browser.getWindowForTarget")["windowId"]
            for bounds in ({"windowState": "normal"}, {"left": left, "top": top}):
                session.send("Browser.setWindowBounds", {"windowId": window_id, "bounds": bounds})
        if visible and context.pages:
            context.pages[0].bring_to_front()


def check_setup(config: BrowserCdpConfig, media_paths: list[str]) -> bool:
    """Open both composers, fill them and report readiness without ever posting."""
    all_ready = True
    for platform in ("facebook_profile", "twitter"):
        try:
            report = publish_via_browser(
                platform,
                caption="MediaOverload 預檢（不會送出）",
                media_paths=media_paths,
                config=config,
                submit=False,
            )
            print(f"[OK]   {platform}: {json.dumps(report['details'], ensure_ascii=False)}")
        except BrowserCdpError as exc:
            all_ready = False
            print(f"[FAIL] {platform}: {exc}")
    return all_ready


def main(argv: list[str] | None = None) -> None:
    load_dotenv(REPO_ROOT / "media_overload.env", override=False)
    parser = argparse.ArgumentParser(description="MediaOverload Chrome CDP host bridge")
    parser.add_argument("--host", default=os.getenv("BROWSER_CDP_BRIDGE_HOST", DEFAULT_BRIDGE_HOST))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("BROWSER_CDP_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT))),
    )
    parser.add_argument("--cdp-url", default=os.getenv("BROWSER_CDP_URL", "http://127.0.0.1:9222"))
    parser.add_argument(
        "--profile-dir",
        default=os.getenv(
            "BROWSER_CDP_PROFILE_DIR",
            str(REPO_ROOT / "configs" / "social_media" / "chrome_cdp_profile"),
        ),
    )
    parser.add_argument(
        "--chrome-profile",
        default="",
        help="Chrome profile directory name (e.g. Default, Profile 1) to clone or launch",
    )
    parser.add_argument(
        "--list-chrome-profiles",
        action="store_true",
        help="List existing local Chrome profiles and exit",
    )
    parser.add_argument(
        "--clone-chrome-profile",
        action="store_true",
        help="Clone existing local Chrome profile cookies/session into --profile-dir before launching",
    )
    parser.add_argument(
        "--launch-chrome",
        action="store_true",
        help="Start the dedicated Chrome off-screen if not already listening, then serve",
    )
    window = parser.add_mutually_exclusive_group()
    window.add_argument(
        "--show-chrome",
        action="store_true",
        help="Bring the automation Chrome on screen (for logging in), then exit",
    )
    window.add_argument(
        "--hide-chrome",
        action="store_true",
        help="Move the automation Chrome back off-screen, then exit",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fill both composers without posting, report whether they are ready, and exit",
    )
    parser.add_argument(
        "--check-media",
        action="append",
        default=[],
        help="Image or video to attach during --check (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.list_chrome_profiles:
        print(json.dumps(list_chrome_profiles(), indent=2, ensure_ascii=False))
        return

    profile_dir = Path(args.profile_dir)
    if args.clone_chrome_profile:
        result = clone_chrome_profile(
            target_user_data_dir=profile_dir,
            profile_directory=args.chrome_profile or "Default",
        )
        print(f"Cloned Chrome profile: {json.dumps(result, ensure_ascii=False)}")

    if args.launch_chrome or args.show_chrome:
        ensure_chrome_running(
            args.cdp_url,
            profile_dir,
            profile_directory=args.chrome_profile,
        )
        set_chrome_window(args.cdp_url, visible=args.show_chrome)
    elif args.hide_chrome:
        set_chrome_window(args.cdp_url, visible=False)
    if args.show_chrome or args.hide_chrome:
        return

    base_config = BrowserCdpConfig(
        cdp_url=args.cdp_url,
        screenshot_dir=REPO_ROOT / "logs" / "browser_cdp",
    )
    if args.check:
        sys.exit(0 if check_setup(base_config, args.check_media) else 1)

    server = create_bridge_server(
        host=args.host,
        port=args.port,
        repo_root=REPO_ROOT,
        allowed_output_root=REPO_ROOT / "output",
        auth_token=os.getenv("BROWSER_CDP_BRIDGE_TOKEN", "").strip(),
        base_config=base_config,
    )
    print(f"Chrome CDP bridge listening on http://{args.host}:{args.port} -> {args.cdp_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
