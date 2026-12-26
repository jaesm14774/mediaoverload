"""The PC side of the publish hub (``cloudflare/publish-hub``): fetch queued posts, run them, report back.

The hub holds the group list, the queue and the media, so an assistant anywhere can queue a post. It
never holds a social credential and never posts: this machine does, after the Discord accept.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests
from dotenv import load_dotenv

from agentic.app.publish_jobs import (
    JOB_FILE,
    REPO_ROOT,
    RESULT_FILE,
    JobSettings,
    is_done,
    notification_text,
    run_job,
    write_result,
)
from agentic.tools.browser_cdp import (
    BrowserCdpConfig,
    BrowserCdpError,
    check_browser_health,
    list_joined_facebook_groups,
)
from agentic.tools.context_services import DiscordHumanReviewService, DiscordRunNotificationService

DEFAULT_BRIDGE_URL = "http://127.0.0.1:9225"
DEFAULT_POLL_SECONDS = 60.0
GROUP_SYNC_SECONDS = 24 * 60 * 60
GROUP_SYNC_RETRY_SECONDS = 60 * 60
_REPORTED = "reported"


class HubError(RuntimeError):
    """The hub could not be reached or refused the request."""

    def __init__(self, message: str, *, refused: bool = False) -> None:
        super().__init__(message)
        # Refused requests will be refused again; anything else is worth retrying.
        self.refused = refused


class HubClient:
    """The PC's side of the hub's ``/runner`` API."""

    def __init__(self, url: str, key: str) -> None:
        if not url or not key:
            raise HubError("Set PUBLISH_HUB_URL and PUBLISH_HUB_RUNNER_KEY in media_overload.env")
        self.url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {key}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            response = requests.request(
                method, f"{self.url}/runner/{path}", headers=self._headers, timeout=300, **kwargs
            )
        except requests.RequestException as exc:
            raise HubError(f"publish hub unreachable: {exc}") from exc
        if response.status_code >= 400:
            raise HubError(
                f"publish hub answered {response.status_code}: {response.text[:200]}",
                refused=response.status_code in (400, 404),
            )
        return response

    def claim(self) -> dict[str, Any]:
        return self._request("POST", "claim").json()

    def download(self, upload_id: str, name: str, destination: Path) -> None:
        destination.write_bytes(self._request("GET", f"media/{upload_id}/{quote(name)}").content)

    def start(self, job_id: str) -> None:
        self._request("POST", f"jobs/{job_id}/start")

    def report(self, job_id: str, result: dict[str, Any]) -> None:
        self._request("POST", f"jobs/{job_id}/result", json=result)

    def push_groups(self, groups: list[dict[str, str]]) -> None:
        self._request("PUT", "groups", json={"groups": groups})


class _TakenElsewhere(Exception):
    """Another runner started this post first."""


def _logger() -> logging.Logger:
    return logging.getLogger(os.getenv("AGENTIC_RUN_LOGGER_NAME", "mediaoverload.agentic"))


@contextmanager
def _only_runner(path: Path) -> Iterator[bool]:
    """Yield whether this process holds the runner lock; the system frees it if the process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _read_result(run_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Missing or damaged: treat the run as one that never finished.
        return {"job_id": run_dir.name, "status": "in_progress", "targets": []}


def _age_seconds(stamp: str, now: float) -> float:
    if not stamp:
        return float("inf")
    return now - datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


class HubRunner:
    """One post at a time: claim, download, review and publish, report."""

    def __init__(
        self,
        hub: HubClient,
        settings: JobSettings,
        *,
        review: DiscordHumanReviewService,
        notify: Callable[[str], object],
        list_groups: Callable[[], list[dict[str, str]]] = list_joined_facebook_groups,
        browser_ready: Callable[[], bool] = lambda: True,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.hub = hub
        self.settings = settings
        self.review = review
        self.notify = notify
        self.list_groups = list_groups
        self.browser_ready = browser_ready
        self.sleep = sleep
        self.clock = clock
        self._group_sync_after = 0.0

    def sync_groups(self) -> int:
        groups = self.list_groups()
        self.hub.push_groups(groups)
        _logger().info("publish_hub.groups_synced | count=%d", len(groups))
        return len(groups)

    def _sync_groups_when_due(self, claim: dict[str, Any]) -> None:
        stale = _age_seconds(str(claim.get("groups_synced_at") or ""), self.clock()) > GROUP_SYNC_SECONDS
        if not (claim.get("refresh_groups") or stale) or self.clock() < self._group_sync_after:
            return
        try:
            self.sync_groups()
        except (BrowserCdpError, HubError) as exc:
            _logger().warning("publish_hub.group_sync_failed | error=%s", exc)
            # A failing listing must not scroll Facebook on every poll.
            self._group_sync_after = self.clock() + GROUP_SYNC_RETRY_SECONDS

    def _report(self, run_dir: Path, result: dict[str, Any]) -> None:
        try:
            self.hub.report(run_dir.name, result)
        except HubError as exc:
            _logger().warning("publish_hub.report_failed | job=%s error=%s", run_dir.name, exc)
            if not exc.refused:
                return
        (run_dir / _REPORTED).touch()

    def _interrupted(self, job_id: str, error: str) -> dict[str, Any]:
        """Close a run that stopped part way, keeping what each target already did."""
        run_dir = self.settings.run_dir(job_id)
        result = _read_result(run_dir)
        result.update(status="interrupted", error=error)
        write_result(run_dir, result)
        return result

    def flush_reports(self) -> None:
        """Send results the hub has not acknowledged, including those of a run this machine never finished."""
        runs = self.settings.jobs_root / "runs"
        for run_dir in sorted(runs.iterdir()) if runs.is_dir() else []:
            if not (run_dir / RESULT_FILE).is_file() or (run_dir / _REPORTED).is_file():
                continue
            result = _read_result(run_dir)
            if result.get("status") == "in_progress":
                result = self._interrupted(run_dir.name, "電腦中途停止，重發前請先到各平台確認哪些已發出")
                self.notify(notification_text(result))
            self._report(run_dir, result)

    def _materialize(self, job: dict[str, Any]) -> Path:
        job_dir = self.settings.inbox / str(job["id"])
        job_dir.mkdir(parents=True, exist_ok=True)
        for name in job["media"]:
            if Path(name).name != name:
                raise HubError(f"unsafe media name from the hub: {name!r}", refused=True)
            self.hub.download(job["upload_id"], name, job_dir / name)
        (job_dir / JOB_FILE).write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        return job_dir

    def cycle(self) -> dict[str, Any] | None:
        """Handle at most one queued post; return its result."""
        with _only_runner(self.settings.jobs_root / "runner.lock") as alone:
            if not alone:
                _logger().warning("publish_hub.another_runner_is_working")
                return None
            return self._cycle()

    def _cycle(self) -> dict[str, Any] | None:
        self.flush_reports()
        # Without a browser nothing can be posted, so the post stays queued in the hub.
        if not self.browser_ready():
            return None
        claim = self.hub.claim()
        self._sync_groups_when_due(claim)
        job = claim.get("job")
        if not job:
            return None
        job_id = str(job["id"])
        run_dir = self.settings.run_dir(job_id)
        if is_done(job_id, self.settings):
            # The hub has not heard how this one ended.
            self._report(run_dir, _read_result(run_dir))
            return None
        def start() -> None:
            try:
                self.hub.start(job_id)
            except HubError as exc:
                if exc.refused:
                    raise _TakenElsewhere from exc
                raise

        try:
            # A download that fails for now raises; the hub offers the post again on a later poll.
            job_dir = self._materialize(job)
            result = run_job(
                job_dir, self.settings, start=start,
                review=self.review, notify=self.notify, sleep=self.sleep, clock=self.clock,
            )
        except _TakenElsewhere:
            (run_dir / RESULT_FILE).unlink()  # the other runner reports it
            return None
        except HubError as exc:
            if not exc.refused and not is_done(job_id, self.settings):
                raise
            result = self._failed(job_id, str(exc))
        except OSError:
            if not is_done(job_id, self.settings):
                raise
            result = self._failed(job_id, "寫入或讀取檔案失敗")
        except Exception as exc:  # noqa: BLE001 - one broken post must not stop the runner
            _logger().exception("publish_hub.job_failed | job=%s", job_id)
            result = self._failed(job_id, str(exc))
        self._report(run_dir, result)
        return result

    def _failed(self, job_id: str, error: str) -> dict[str, Any]:
        result = self._interrupted(job_id, error)
        self.notify(notification_text(result))
        return result

    def watch(self, *, interval_seconds: float = DEFAULT_POLL_SECONDS) -> None:
        while True:
            try:
                handled = self.cycle()
            except Exception:  # noqa: BLE001 - the hub or the network may be briefly unavailable
                _logger().exception("publish_hub.cycle_failed")
                handled = None
            if handled is None:
                self.sleep(interval_seconds)


def _listening(url: str) -> bool:
    address = urlparse(url)
    try:
        with socket.create_connection((address.hostname, address.port or 80), timeout=2):
            return True
    except OSError:
        return False


def ensure_bridge(config: BrowserCdpConfig) -> bool:
    """Make sure the Chrome bridge answers, starting it (and Chrome) when nothing does."""
    try:
        check_browser_health(config)
        return True
    except BrowserCdpError:
        pass
    command = [sys.executable, str(REPO_ROOT / "scripts" / "chrome_cdp_bridge.py"), "--launch-chrome"]
    if config.bridge_url and _listening(config.bridge_url):
        command.append("--hide-chrome")  # the bridge is up, only Chrome is gone: start it and leave
    log_path = REPO_ROOT / "logs" / "chrome_cdp_bridge.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        subprocess.Popen(
            command,
            stdout=log, stderr=log, cwd=REPO_ROOT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    for _ in range(60):
        time.sleep(1)
        try:
            check_browser_health(config)
            return True
        except BrowserCdpError:
            continue
    _logger().warning("publish_hub.bridge_unavailable | url=%s", config.bridge_url)
    return False


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agentic.app.publish_hub",
        description="Run the posts queued in the publish hub, after Discord approval.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser("watch", help="Keep picking up queued posts")
    watch.add_argument("--interval", type=float, default=DEFAULT_POLL_SECONDS)
    watch.add_argument("--once", action="store_true", help="Handle at most one post and exit")
    commands.add_parser("sync-groups", help="Send the joined Facebook groups to the hub now")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    load_dotenv(REPO_ROOT / "media_overload.env", override=False)
    # Every Chrome action goes through the one bridge, which lets one composer run at a time.
    os.environ.setdefault("BROWSER_CDP_BRIDGE_URL", DEFAULT_BRIDGE_URL)
    log_path = REPO_ROOT / "logs" / "publish_hub.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if sys.stderr is not None:  # pythonw has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)

    settings = JobSettings(
        group_gap_seconds=float(os.getenv("PUBLISH_GROUP_GAP_SECONDS") or JobSettings.group_gap_seconds)
    )
    browser = BrowserCdpConfig.from_options()
    runner = HubRunner(
        HubClient(os.getenv("PUBLISH_HUB_URL", ""), os.getenv("PUBLISH_HUB_RUNNER_KEY", "")),
        settings,
        review=DiscordHumanReviewService(settings.output_root),
        notify=DiscordRunNotificationService().notify,
        browser_ready=lambda: ensure_bridge(browser),
    )
    if args.command == "sync-groups":
        if not ensure_bridge(browser):
            return 1
        print(f"synced {runner.sync_groups()} groups")
        return 0
    if args.once:
        result = runner.cycle()
        print(json.dumps(result, indent=2, ensure_ascii=False) if result else "no queued post")
        return 0
    runner.watch(interval_seconds=args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
