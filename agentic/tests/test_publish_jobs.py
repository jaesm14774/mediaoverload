"""Publish jobs: a prepared post is approved in Discord and then sent to exactly the targets it names.

The Chrome bridge is a fake HTTP server that speaks the real bridge's wire contract
(scripts/chrome_cdp_bridge.py: GET /health, GET /groups -> {"ok", "groups"}, POST /publish ->
{"ok", "receipt"}; /groups is verified against the real bridge in test_browser_cdp_publishing.py);
the Discord click is injected through DiscordHumanReviewService's feedback_process boundary.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from agentic.app.publish_jobs import JobSettings, run_job
from agentic.tools.context_services import DiscordHumanReviewService

GROUPS = {"111111111": "繪圖練習社", "222222222": "影片研究社"}


class FakeClock:
    """Time that only moves when the code under test waits."""

    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeBridge:
    """Records every publish request; answers with the same receipt shape the real bridge returns."""

    def __init__(self, *, drop_after_submit: bool = False, group_seen: bool = True, failing: str = "") -> None:
        self.failing = failing  # the platform whose publish the bridge reports as failed
        self.posts: list[dict[str, object]] = []
        self.joined: dict[str, str] = dict(GROUPS)
        self.drop_after_submit = drop_after_submit
        # False: the group holds posts for admin approval, so the bridge proves submission only.
        self.group_seen = group_seen

    @contextmanager
    def serve(self) -> Iterator[str]:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                return

            def _send(self, status: int, payload: dict[str, object]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/groups":
                    self._send(200, {"ok": True, "groups": [
                        {"id": key, "name": name} for key, name in bridge.joined.items()]})
                    return
                self._send(200, {"ok": True, "cdp_url": "http://127.0.0.1:9222"})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bridge.posts.append(payload)
                if bridge.drop_after_submit:
                    self.connection.close()
                    return
                platform = payload["platform"]
                if platform == bridge.failing:
                    self._send(500, {"ok": False, "error": "composer text differs from the caption"})
                    return
                index = len(bridge.posts)
                post_url = (
                    f"https://www.facebook.com/groups/{payload['group_id']}/posts/{index}/"
                    if platform == "facebook_group"
                    else f"https://social.example/{platform}/{index}"
                )
                self._send(200, {"ok": True, "receipt": {
                    "platform": platform, "external_id": str(index), "status": "published",
                    "verified": platform != "facebook_group" or bridge.group_seen,
                    "visibility": "group" if platform == "facebook_group" else "public",
                    "details": {"delivery": "chrome_cdp", "post_url": post_url,
                                "media_count": len(payload["media_paths"])},
                }})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class DiscordClick:
    """The reviewer's button press, delivered through the review service's transport boundary."""

    def __init__(self, status: str = "accept") -> None:
        self.status = status
        self.requests: list[dict[str, object]] = []

    async def __call__(self, **request: object) -> tuple:
        self.requests.append(request)
        return self.status, "johnson", request["text"], None, {"status": "delivered"}


@pytest.fixture
def discord_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("discord_review_bot_token", "test-token")
    monkeypatch.setenv("discord_review_channel_id", "123")


def _repo(root: Path, bridge_url: str) -> JobSettings:
    characters = root / "configs" / "characters"
    characters.mkdir(parents=True)
    browser = {"bridge_url": bridge_url}
    (characters / "kirby.yaml").write_text(json.dumps({"social_media": {"platforms": {
        "facebook_profile": {**browser, "enabled": False},
        "twitter": {**browser, "mode": "browser_cdp", "enabled": True},
        "facebook": {"enabled": True},
    }}}), encoding="utf-8")
    return JobSettings(repo_root=root, output_root=root / "output", group_gap_seconds=300)


def _job(folder: Path, **fields: object) -> Path:
    folder.mkdir(parents=True)
    Image.new("RGB", (64, 64), "orange").save(folder / "card.png")
    job = {"account": "kirby", "media": ["card.png"], "caption": "今天的 AI 小技巧", "hashtags": "#AI",
           "groups": GROUPS}
    job.update(fields)
    (folder / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    return folder


def test_user_given_a_job_for_profile_x_and_two_groups_when_approved_then_each_target_gets_one_post(
    tmp_path: Path, discord_env: None
) -> None:
    """User Given a job naming FB profile, X and two groups that queue posts for admin approval When the
    reviewer accepts in Discord Then the review names each group in full with its address, each target is
    posted once with its own caption, the groups go last with a pause before each and count as submitted,
    a following job still waits out the pause, and the same job can never run again."""
    bridge, click, clock, notes = FakeBridge(group_seen=False), DiscordClick(), FakeClock(), []
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(
            settings.inbox / "tip-001",
            targets=["fbgroup:222222222", "facebook_profile", "twitter", "fbgroup:111111111"],
            captions={"twitter": "X 短版"},
        )
        review = DiscordHumanReviewService(settings.output_root, feedback_process=click)
        run = {"review": review, "notify": notes.append, "sleep": clock.sleep, "clock": clock}
        result = run_job(job_dir, settings, **run)

        assert result["status"] == "published"
        assert [post["platform"] for post in bridge.posts] == [
            "facebook_profile", "twitter", "facebook_group", "facebook_group"]
        assert [post.get("group_id") for post in bridge.posts[2:]] == ["222222222", "111111111"]
        assert bridge.posts[1]["caption"] == "X 短版"
        assert bridge.posts[0]["caption"] == "今天的 AI 小技巧"
        assert clock.sleeps == [300, 300]
        assert all(entry["post_url"] for entry in result["targets"])
        assert [entry["state"] for entry in result["targets"]] == [
            "published", "published", "submitted", "submitted"]
        assert len(click.requests) == 1 and click.requests[0]["document_paths"]
        assert "影片研究社（https://www.facebook.com/groups/222222222/）" in click.requests[0]["text"]

        clock.now += 100
        run_job(_job(settings.inbox / "tip-001b", targets=["fbgroup:111111111"]), settings, **run)
        assert clock.sleeps[-1] == 200

        with pytest.raises(ValueError):
            run_job(job_dir, settings, **run)
        assert len(bridge.posts) == 5


def test_user_given_the_profile_post_fails_when_the_job_also_names_a_group_then_the_group_gets_nothing(
    tmp_path: Path, discord_env: None
) -> None:
    """User Given a job for FB profile and a group When the profile post fails Then the group post is held
    back, because a group post only earns when the profile post went first."""
    bridge = FakeBridge(failing="facebook_profile")
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(settings.inbox / "tip-005", targets=["fbgroup:111111111", "facebook_profile"])
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick())
        result = run_job(job_dir, settings, review=review, notify=[].append, sleep=lambda _seconds: None)

    assert [post["platform"] for post in bridge.posts] == ["facebook_profile"]
    assert [entry["state"] for entry in result["targets"]] == ["failed", "skipped"]
    assert result["status"] == "partial_failure"


@pytest.mark.parametrize("status", ["reject", "timeout"])
def test_user_given_a_job_when_the_review_is_not_accepted_then_nothing_is_posted(
    tmp_path: Path, discord_env: None, status: str
) -> None:
    """User Given a job When the reviewer rejects it or never answers Then nothing is posted."""
    bridge = FakeBridge()
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(settings.inbox / "tip-002", targets=["facebook_profile"])
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick(status))
        result = run_job(job_dir, settings, review=review, notify=[].append)

    assert result["status"] == "not_approved"
    assert bridge.posts == []


def test_user_given_discord_is_not_configured_when_a_job_runs_then_nothing_is_posted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User Given no Discord bot settings When a job runs Then it counts as not approved and nothing posts."""
    monkeypatch.delenv("discord_review_bot_token", raising=False)
    monkeypatch.delenv("discord_review_channel_id", raising=False)
    bridge = FakeBridge()
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(settings.inbox / "tip-003", targets=["twitter"])
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick())
        result = run_job(job_dir, settings, review=review, notify=[].append)

    assert result["status"] == "not_approved"
    assert bridge.posts == []


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"targets": ["fbgroup:999999999"]}, "numeric group id"),
        ({"targets": ["twitter"], "media": ["../outside.png"]}, "outside"),
        ({"targets": ["facebook"]}, "credentials"),
        ({"targets": ["tiktok"]}, "unknown target"),
        ({"targets": ["twitter"], "caption": "", "captions": {}}, "no caption"),
    ],
)
def test_user_given_a_job_that_cannot_run_as_written_when_it_runs_then_no_review_and_no_post(
    tmp_path: Path, discord_env: None, fields: dict[str, object], reason: str
) -> None:
    """User Given a job with an unknown group, escaping media path, missing credentials, unknown target
    or no caption When it runs Then it is marked invalid with the reason, before Discord and before posting."""
    (tmp_path / "outside.png").write_bytes(b"x")
    bridge, click, notes = FakeBridge(), DiscordClick(), []
    with bridge.serve() as url:
        settings = _repo(tmp_path / "repo", url)
        job_dir = _job(settings.inbox / "bad-job", **fields)
        if "outside" in reason:
            shutil.copyfile(tmp_path / "outside.png", settings.inbox / "outside.png")
        review = DiscordHumanReviewService(settings.output_root, feedback_process=click)
        result = run_job(job_dir, settings, review=review, notify=notes.append)

    assert result["status"] == "invalid"
    assert reason in result["error"]
    assert click.requests == [] and bridge.posts == []
    assert notes


def test_user_given_the_bridge_drops_after_submit_when_publishing_then_the_post_is_unconfirmed_and_never_resent(
    tmp_path: Path, discord_env: None
) -> None:
    """User Given the bridge connection drops after the post was submitted When the job is run again
    Then the target is reported unconfirmed and the post is not sent a second time."""
    bridge = FakeBridge(drop_after_submit=True)
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(settings.inbox / "tip-004", targets=["facebook_profile"])
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick())
        result = run_job(job_dir, settings, review=review, notify=[].append)
        with pytest.raises(ValueError):
            run_job(job_dir, settings, review=review, notify=[].append)

    assert result["status"] == "partial_failure"
    assert result["targets"][0]["state"] == "unconfirmed"
    assert len(bridge.posts) == 1
