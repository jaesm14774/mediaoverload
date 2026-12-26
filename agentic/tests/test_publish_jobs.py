"""Publish jobs: a prepared post is approved in Discord and then sent to exactly the targets it names.

The Chrome bridge is a fake HTTP server that speaks the real bridge's wire contract
(scripts/chrome_cdp_bridge.py: GET /health, POST /publish -> {"ok", "receipt"}); the Discord click is
injected through DiscordHumanReviewService's feedback_process boundary.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from agentic.app.publish_jobs import (
    JobSettings,
    import_git_jobs,
    main,
    plan_job,
    run_job,
    watch,
)
from agentic.tools.context_services import DiscordHumanReviewService

GROUPS = {"groups": [
    {"id": "111111111", "name": "AI 繪圖交流社", "short": "ai-art"},
    {"id": "222222222", "name": "生成式影片研究", "short": "video-lab"},
]}


class FakeBridge:
    """Records every publish request; answers with the same receipt shape the real bridge returns."""

    def __init__(self, *, drop_after_submit: bool = False, group_seen: bool = True) -> None:
        self.posts: list[dict[str, object]] = []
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
                self._send(200, {"ok": True, "cdp_url": "http://127.0.0.1:9222"})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bridge.posts.append(payload)
                if bridge.drop_after_submit:
                    self.connection.close()
                    return
                platform = payload["platform"]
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
    groups = root / "configs" / "social_media" / "facebook_groups.json"
    groups.parent.mkdir(parents=True)
    groups.write_text(json.dumps(GROUPS, ensure_ascii=False), encoding="utf-8")
    return JobSettings(repo_root=root, output_root=root / "output", groups_file=groups, group_gap_seconds=300)


def _job(folder: Path, **fields: object) -> Path:
    folder.mkdir(parents=True)
    Image.new("RGB", (64, 64), "orange").save(folder / "card.png")
    job = {"account": "kirby", "media": ["card.png"], "caption": "今天的 AI 小技巧", "hashtags": "#AI"}
    job.update(fields)
    (folder / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    return folder


def test_user_given_a_job_for_profile_x_and_two_groups_when_approved_then_each_target_gets_one_post(
    tmp_path: Path, discord_env: None
) -> None:
    """User Given a job naming FB profile, X and two groups that queue posts for admin approval When the
    reviewer accepts in Discord Then each target is posted once with its own caption, the groups go last
    with a pause before each and count as submitted, and the same job can never run again."""
    bridge, click, sleeps, notes = FakeBridge(group_seen=False), DiscordClick(), [], []
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(
            settings.inbox / "tip-001",
            targets=["fbgroup:video-lab", "facebook_profile", "twitter", "fbgroup:111111111"],
            captions={"twitter": "X 短版"},
        )
        review = DiscordHumanReviewService(settings.output_root, feedback_process=click)
        result = run_job(job_dir, settings, review=review, notify=notes.append, sleep=sleeps.append)

        assert result["status"] == "published"
        assert [post["platform"] for post in bridge.posts] == [
            "facebook_profile", "twitter", "facebook_group", "facebook_group"]
        assert [post.get("group_id") for post in bridge.posts[2:]] == ["222222222", "111111111"]
        assert bridge.posts[1]["caption"] == "X 短版"
        assert bridge.posts[0]["caption"] == "今天的 AI 小技巧"
        assert sleeps == [300, 300]
        assert all(entry["post_url"] for entry in result["targets"])
        assert [entry["state"] for entry in result["targets"]] == [
            "published", "published", "submitted", "submitted"]
        assert len(click.requests) == 1 and click.requests[0]["document_paths"]
        assert "FB 社團：video-lab" in notes[0]

        with pytest.raises(ValueError):
            run_job(job_dir, settings, review=review, notify=notes.append, sleep=sleeps.append)
        assert len(bridge.posts) == 4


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
        ({"targets": ["fbgroup:unknown-group"]}, "allowlist"),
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
    """User Given the bridge connection drops after the post was submitted When the watcher runs twice
    Then the target is reported unconfirmed and the post is not sent a second time."""
    bridge = FakeBridge(drop_after_submit=True)
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        _job(settings.inbox / "tip-004", targets=["facebook_profile"])
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick())
        first = watch(settings, review=review, notify=[].append, once=True)
        second = watch(settings, review=review, notify=[].append, once=True)

    assert first[0]["status"] == "partial_failure"
    assert first[0]["targets"][0]["state"] == "unconfirmed"
    assert second == []
    assert len(bridge.posts) == 1
    assert json.loads((settings.inbox / "tip-004" / "result.json").read_text(encoding="utf-8"))["status"] == (
        "partial_failure")


def test_user_given_a_dry_run_when_checking_a_job_then_each_target_shows_its_post_and_nothing_is_sent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """User Given a job When it is run with --dry-run Then each target's caption shows and nothing posts."""
    bridge = FakeBridge()
    with bridge.serve() as url:
        settings = _repo(tmp_path, url)
        job_dir = _job(tmp_path / "jobs" / "tip-005", targets=["twitter", "fbgroup:ai-art"],
                       captions={"fbgroup:ai-art": "社團版"})
        plan = plan_job(job_dir, settings)
        exit_code = main(["--output-root", str(settings.output_root), "--groups-file", str(settings.groups_file),
                          "run", str(job_dir), "--dry-run"])

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"
    captions = {entry["target"]: entry["dispatch"]["caption"] for entry in plan["targets"]}
    assert captions == {"twitter": "今天的 AI 小技巧", "fbgroup:ai-art": "社團版"}
    assert bridge.posts == []


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_user_given_a_job_pushed_to_the_jobs_branch_when_the_watcher_polls_then_it_is_reviewed_and_posted_once(
    tmp_path: Path, discord_env: None
) -> None:
    """User Given the assistant pushed a job folder to the publish-jobs branch When the watcher polls twice
    Then the job is imported, approved, posted once, and not imported again."""
    origin, author, clone = tmp_path / "origin.git", tmp_path / "author", tmp_path / "clone"
    subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
    _git(tmp_path, "clone", str(origin), str(author))
    _git(author, "checkout", "-b", "publish-jobs")
    _job(author / "jobs" / "tip-006", targets=["twitter"])
    _git(author, "add", ".")
    _git(author, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-m", "job")
    _git(author, "push", "origin", "publish-jobs")
    _git(tmp_path, "clone", str(origin), str(clone))

    bridge = FakeBridge()
    with bridge.serve() as url:
        settings = _repo(clone, url)
        review = DiscordHumanReviewService(settings.output_root, feedback_process=DiscordClick())
        first = watch(settings, review=review, notify=[].append, git_branch="publish-jobs", once=True)
        second = watch(settings, review=review, notify=[].append, git_branch="publish-jobs", once=True)

    assert [result["status"] for result in first] == ["published"]
    assert second == []
    assert import_git_jobs("publish-jobs", settings) == []
    assert len(bridge.posts) == 1
