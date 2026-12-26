"""The publish hub end to end: an assistant queues a post in the cloud, the PC publishes it.

The Worker in cloudflare/publish-hub runs for real under ``wrangler dev`` with local D1, R2 and KV. The
assistant connects through its OAuth flow and MCP endpoint. Chrome is the fake bridge from
test_publish_jobs, and the Discord click is injected. Needs ``npm ci`` in cloudflare/publish-hub.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
import requests
from PIL import Image
from test_publish_jobs import DiscordClick, FakeBridge, FakeClock, _repo

from agentic.app.publish_hub import HubClient, HubError, HubRunner
from agentic.app.publish_jobs import write_result
from agentic.tools.browser_cdp import BrowserCdpConfig, list_joined_facebook_groups
from agentic.tools.context_services import DiscordHumanReviewService

WORKER_DIR = Path(__file__).resolve().parents[2] / "cloudflare" / "publish-hub"
WRANGLER = WORKER_DIR / "node_modules" / "wrangler" / "bin" / "wrangler.js"
RUNNER_KEY = "test-runner-key"
OWNER_PASSWORD = "test-owner-password"
REDIRECT_URI = "http://127.0.0.1:1/callback"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_tree(process: subprocess.Popen) -> None:
    """wrangler starts workerd as a child; both must go."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=20)


@pytest.fixture(scope="module")
def hub_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    node = shutil.which("node")
    if not node or not WRANGLER.is_file():
        pytest.skip("publish hub tests need Node and `npm ci` in cloudflare/publish-hub")
    state = tmp_path_factory.mktemp("hub-state")
    env = {**os.environ, "CI": "1", "WRANGLER_SEND_METRICS": "false"}
    env.pop("CLOUDFLARE_API_TOKEN", None)
    subprocess.run(
        [node, str(WRANGLER), "d1", "execute", "publish-hub", "--local", "--persist-to", str(state),
         "--file", "schema.sql"],
        cwd=WORKER_DIR, env=env, check=True, capture_output=True, timeout=120,
    )
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    with (state / "wrangler.log").open("wb") as log:
        process = subprocess.Popen(
            [node, str(WRANGLER), "dev", "--local", "--ip", "127.0.0.1", "--port", str(port),
             "--inspector-port", str(_free_port()), "--persist-to", str(state),
             "--var", f"RUNNER_KEY:{RUNNER_KEY}", "--var", f"OWNER_PASSWORD:{OWNER_PASSWORD}"],
            cwd=WORKER_DIR, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=sys.platform != "win32",
        )
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                requests.get(url, timeout=2)
                break
            except requests.RequestException:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError((state / "wrangler.log").read_text("utf-8", "replace")[-3000:]) from None
                time.sleep(0.2)
        yield url
    finally:
        _stop_tree(process)


@pytest.fixture
def discord_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("discord_review_bot_token", "test-token")
    monkeypatch.setenv("discord_review_channel_id", "123")


class Assistant:
    """An assistant connected the way claude.ai connects: register, owner consent, PKCE, MCP calls."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.token = ""

    def consent(self, password: str) -> requests.Response:
        client = requests.post(f"{self.url}/oauth/register", json={
            "client_name": "test assistant", "redirect_uris": [REDIRECT_URI],
            "token_endpoint_auth_method": "none",
        }, timeout=30).json()
        self.client_id = client["client_id"]
        self.verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self.verifier.encode()).digest()).rstrip(b"=")
        page = requests.get(f"{self.url}/authorize", params={
            "response_type": "code", "client_id": self.client_id, "redirect_uri": REDIRECT_URI,
            "scope": "posts", "state": "s", "code_challenge": challenge.decode(),
            "code_challenge_method": "S256", "resource": f"{self.url}/mcp",
        }, timeout=30)
        handle = re.search(r'name="handle" value="([^"]+)"', page.text).group(1)
        cookie = page.headers["Set-Cookie"].split(";", 1)[0]
        return requests.post(
            f"{self.url}/authorize", data={"handle": handle, "password": password, "decision": "approve"},
            headers={"Cookie": cookie, "Origin": self.url}, allow_redirects=False, timeout=30,
        )

    def connect(self) -> Assistant:
        approved = self.consent(OWNER_PASSWORD)
        code = parse_qs(urlparse(approved.headers["Location"]).query)["code"][0]
        self.token = requests.post(f"{self.url}/oauth/token", data={
            "grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT_URI,
            "client_id": self.client_id, "code_verifier": self.verifier, "resource": f"{self.url}/mcp",
        }, timeout=30).json()["access_token"]
        return self

    def call(self, tool: str, **arguments: Any) -> tuple[bool, Any]:
        response = requests.post(f"{self.url}/mcp", json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments},
        }, headers={"Authorization": f"Bearer {self.token}", "Accept": "application/json, text/event-stream"},
            timeout=30)
        response.raise_for_status()
        response.encoding = "utf-8"
        body = response.text
        if response.headers["Content-Type"].startswith("text/event-stream"):
            body = next(line[len("data: "):] for line in body.splitlines() if line.startswith("data: "))
        result = json.loads(body)["result"]
        text = result["content"][0]["text"]
        return (False, text) if result.get("isError") else (True, json.loads(text))

    def upload_photo(self, name: str = "card.png") -> str:
        _, upload = self.call("create_upload")
        picture = io.BytesIO()
        Image.new("RGB", (64, 64), "orange").save(picture, "PNG")
        requests.put(upload["put_url"] + name, data=picture.getvalue(), timeout=30).raise_for_status()
        return upload["upload_id"]

    def status(self, job_id: str) -> dict[str, Any]:
        return self.call("post_status", job_id=job_id)[1]["posts"][0]


class Computer:
    """The PC: a repo with the account, the Chrome bridge and the Discord reviewer."""

    def __init__(self, root: Path, hub_url: str, bridge_url: str, click: str = "accept") -> None:
        settings = _repo(root, bridge_url)
        self.settings = settings
        self.click = DiscordClick(click)
        self.clock = FakeClock()
        self.clock.now = time.time()
        self.notes: list[str] = []
        self.runner = HubRunner(
            HubClient(hub_url, RUNNER_KEY), settings,
            review=DiscordHumanReviewService(settings.output_root, feedback_process=self.click),
            notify=self.notes.append,
            list_groups=lambda: list_joined_facebook_groups(BrowserCdpConfig(bridge_url=bridge_url)),
            sleep=self.clock.sleep, clock=self.clock,
        )


def test_user_given_a_group_named_loosely_in_chat_when_the_post_is_accepted_then_it_reaches_that_group_once(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given the PC has sent its joined groups to the hub When the assistant looks a group up by part
    of its name, uploads a photo and queues a post, and the reviewer accepts in Discord Then the PC posts it
    once to that group and to X, and the assistant can read the links back."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        computer.runner.sync_groups()
        assistant = Assistant(hub_url).connect()
        found = assistant.call("find_groups", query="影片")[1]["groups"]
        ok, queued = assistant.call(
            "create_post", upload_id=assistant.upload_photo(), targets=[f"fbgroup:{found[0]['id']}", "twitter"],
            caption="今天的小技巧", captions={"twitter": "X 短版"}, hashtags="#AI",
        )
        assert ok, queued
        result = computer.runner.cycle()
        assert computer.runner.cycle() is None

    assert [group["name"] for group in found] == ["影片研究社"]
    assert result["status"] == "published"
    assert "影片研究社（https://www.facebook.com/groups/222222222/）" in computer.click.requests[0]["text"]
    assert [(post["platform"], post.get("group_id"), post["caption"]) for post in bridge.posts] == [
        ("twitter", None, "X 短版"), ("facebook_group", "222222222", "今天的小技巧")]
    posted = assistant.status(queued["job_id"])
    assert posted["status"] == "published"
    assert all(outcome["post_url"] for outcome in posted["outcomes"])


def test_user_given_a_stranger_without_the_password_when_they_try_to_get_in_then_everything_is_refused(
    hub_url: str,
) -> None:
    """User Given someone who knows the hub's address but not its secrets When they call the tools, the PC
    API, the consent page or a guessed upload link Then none of them answers."""
    mcp = requests.post(f"{hub_url}/mcp", json={}, timeout=30)
    runner = requests.post(f"{hub_url}/runner/claim", headers={"Authorization": "Bearer guess"}, timeout=30)
    groups = requests.put(f"{hub_url}/runner/groups", json={"groups": []}, timeout=30)
    consent = Assistant(hub_url).consent("wrong")
    upload = requests.put(f"{hub_url}/u/{'0' * 48}/card.png", data=b"x", timeout=30)

    assert [mcp.status_code, runner.status_code, groups.status_code] == [401, 401, 401]
    assert consent.status_code == 401 and "Location" not in consent.headers
    assert upload.status_code == 404


def test_user_given_a_post_that_cannot_be_sent_as_asked_when_queuing_it_then_it_is_refused_with_the_reason(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given a group the account has not joined, an upload with no file, or a file that is not media
    When the assistant queues or uploads it Then it is refused right away and nothing waits for the PC."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        computer.runner.sync_groups()
        assistant = Assistant(hub_url).connect()
        upload_id = assistant.upload_photo()
        _, empty = assistant.call("create_upload")
        unknown = assistant.call("create_post", upload_id=upload_id, targets=["fbgroup:999999999"], caption="x")
        no_file = assistant.call("create_post", upload_id=empty["upload_id"], targets=["twitter"], caption="x")
        script = requests.put(empty["put_url"] + "run.exe", data=b"x", timeout=30)
        for index in range(11):
            requests.put(f"{empty['put_url']}{index}.png", data=b"x", timeout=30).raise_for_status()
        too_many = assistant.call("create_post", upload_id=empty["upload_id"], targets=["twitter"], caption="x")
        nothing = computer.runner.cycle()

    assert unknown[0] is False and "not one of the joined groups" in unknown[1]
    assert no_file[0] is False and "no uploaded file" in no_file[1]
    assert script.status_code == 415
    assert too_many[0] is False and "at most 10" in too_many[1]
    assert nothing is None and bridge.posts == []


def test_user_given_a_queued_post_when_the_reviewer_rejects_it_then_nothing_is_posted_and_the_assistant_sees_why(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given a queued post When the reviewer rejects it in Discord Then nothing is posted and the
    assistant reads that it was not approved."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url, click="reject")
        assistant = Assistant(hub_url).connect()
        _, queued = assistant.call(
            "create_post", upload_id=assistant.upload_photo(), targets=["twitter"], caption="x")
        computer.runner.cycle()

    assert assistant.status(queued["job_id"])["status"] == "not_approved"
    assert bridge.posts == []


def test_user_given_the_pc_stopped_in_the_middle_of_a_post_when_it_starts_again_then_the_post_is_never_resent(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given the PC claimed a post and stopped before finishing When the runner starts again Then the
    assistant and Discord are told it was interrupted and nothing is posted again."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        assistant = Assistant(hub_url).connect()
        _, queued = assistant.call(
            "create_post", upload_id=assistant.upload_photo(), targets=["twitter"], caption="x")
        pc = HubClient(hub_url, RUNNER_KEY)
        claimed = pc.claim()["job"]
        pc.start(claimed["id"])
        # What a run leaves behind when the machine dies: claimed on disk, never finished.
        write_result(computer.settings.run_dir(claimed["id"]),
                     {"job_id": claimed["id"], "status": "in_progress", "targets": []})
        assert computer.runner.cycle() is None

    assert claimed["id"] == queued["job_id"]
    assert assistant.status(queued["job_id"])["status"] == "interrupted"
    assert computer.notes and bridge.posts == []


def _queue(assistant: Assistant, **fields: object) -> str:
    ok, queued = assistant.call(
        "create_post", upload_id=assistant.upload_photo(), targets=["twitter"], caption="x", **fields)
    assert ok, queued
    return queued["job_id"]


def test_user_given_the_pc_never_began_a_claimed_post_when_it_asks_again_then_the_post_is_sent_once(
    tmp_path: Path, discord_env: None, hub_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User Given the reply to a claim was lost and the next download failed When the PC polls again
    Then the post is not stuck: it is reviewed and posted exactly once."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        assistant = Assistant(hub_url).connect()
        job_id = _queue(assistant)
        HubClient(hub_url, RUNNER_KEY).claim()  # the reply never reached the PC

        def offline(*_args: object) -> None:
            raise HubError("connection reset")

        with monkeypatch.context() as network:
            network.setattr(computer.runner.hub, "download", offline)
            with pytest.raises(HubError):
                computer.runner.cycle()
        computer.runner.cycle()
        computer.runner.cycle()

    assert assistant.status(job_id)["status"] == "published"
    assert len(bridge.posts) == 1


def test_user_given_a_post_waiting_in_discord_when_a_second_runner_starts_then_it_leaves_the_post_alone(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given the runner is waiting for the Discord accept When someone starts another runner on the
    same PC Then the second does nothing and the post is published once, not reported as interrupted."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        second = HubRunner(
            HubClient(hub_url, RUNNER_KEY), computer.settings,
            review=computer.runner.review, notify=computer.notes.append, list_groups=computer.runner.list_groups,
        )
        meanwhile: list[object] = []

        class ClickAfterSecondRunner(DiscordClick):
            async def __call__(self, **request: object) -> tuple:
                meanwhile.append(second.cycle())
                return await super().__call__(**request)

        computer.runner.review = DiscordHumanReviewService(
            computer.settings.output_root, feedback_process=ClickAfterSecondRunner())
        assistant = Assistant(hub_url).connect()
        job_id = _queue(assistant)
        computer.runner.cycle()

    assert meanwhile == [None]
    assert assistant.status(job_id)["status"] == "published"
    assert len(bridge.posts) == 1


def test_user_given_another_copy_of_the_runner_when_one_is_waiting_in_discord_then_it_is_not_offered_the_post(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given a second checkout or machine also runs a runner When the first is waiting for the Discord
    accept Then the second gets nothing and the post is published once."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path / "main", hub_url, bridge_url)
        other = Computer(tmp_path / "worktree", hub_url, bridge_url)
        meanwhile: list[object] = []

        class ClickAfterOtherRunner(DiscordClick):
            async def __call__(self, **request: object) -> tuple:
                meanwhile.append(other.runner.cycle())
                return await super().__call__(**request)

        computer.runner.review = DiscordHumanReviewService(
            computer.settings.output_root, feedback_process=ClickAfterOtherRunner())
        assistant = Assistant(hub_url).connect()
        job_id = _queue(assistant)
        computer.runner.cycle()

    assert meanwhile == [None] and other.click.requests == []
    assert assistant.status(job_id)["status"] == "published"
    assert len(bridge.posts) == 1


def test_user_given_two_runners_fetched_the_same_post_when_one_starts_it_first_then_the_other_drops_it(
    tmp_path: Path, discord_env: None, hub_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User Given one runner is still downloading a post When another runner publishes it meanwhile
    Then the slow one neither asks in Discord, posts, nor reports it as interrupted."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        slow = Computer(tmp_path / "slow", hub_url, bridge_url)
        fast = Computer(tmp_path / "fast", hub_url, bridge_url)
        download = slow.runner.hub.download

        def overtaken(*args: object) -> None:
            download(*args)
            fast.runner.cycle()

        monkeypatch.setattr(slow.runner.hub, "download", overtaken)
        assistant = Assistant(hub_url).connect()
        job_id = _queue(assistant)
        assert slow.runner.cycle() is None
        assert slow.runner.cycle() is None

    assert slow.click.requests == [] and slow.notes == []
    assert assistant.status(job_id)["status"] == "published"
    assert len(bridge.posts) == 1


def test_user_given_hundreds_of_joined_groups_when_the_pc_sends_them_then_every_one_can_be_found(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given an account in hundreds of groups When the PC sends the list Then the hub keeps them all."""
    bridge = FakeBridge()
    bridge.joined = {str(500000000 + index): f"社團{index}" for index in range(300)}
    with bridge.serve() as bridge_url:
        Computer(tmp_path, hub_url, bridge_url).runner.sync_groups()
        found = Assistant(hub_url).connect().call("find_groups")[1]

    assert found["total"] == 300


def test_user_given_a_newly_joined_group_when_the_assistant_asks_for_a_refresh_then_it_can_be_found(
    tmp_path: Path, discord_env: None, hub_url: str
) -> None:
    """User Given the account just joined a group and renamed none When the assistant asks for a refresh
    Then the PC reads the groups again and the assistant finds the new one."""
    bridge = FakeBridge()
    with bridge.serve() as bridge_url:
        computer = Computer(tmp_path, hub_url, bridge_url)
        computer.runner.sync_groups()
        assistant = Assistant(hub_url).connect()
        bridge.joined["444444444"] = "新加入的社團"
        before = assistant.call("find_groups", query="新加入")[1]
        assistant.call("refresh_groups")
        computer.runner.cycle()
        after = assistant.call("find_groups", query="新加入")[1]

    assert before["matched"] == 0
    assert [group["id"] for group in after["groups"]] == ["444444444"]
