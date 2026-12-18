"""What the run log says when a publish fails on some or all platforms."""

from __future__ import annotations

import http.server
import json
import socket
import threading
from pathlib import Path

import pytest
import requests

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills
from agentic.tools.social_native import MediaPost, SocialMediaManager


def _publish_where_x_fails(tmp_path: Path):
    tools = ToolRegistry()

    def publish_social(payload: dict[str, object]) -> dict[str, object]:
        """A social provider that posts to Facebook and Instagram and cannot reach the browser for X."""
        return {
            "status": "partial_failure",
            "platforms": payload.get("platforms", []),
            "results": {"facebook": True, "instagram": True, "twitter": False},
            "errors": {"twitter": "BrowserCdpError: CDP endpoint http://127.0.0.1:9225 is unreachable"},
        }

    tools.register("publish.social", publish_social, "publish")
    platforms = ["facebook", "instagram", "twitter"]
    plan = ExecutionPlan(
        goal=GoalRequest(
            prompt="publish kirby clip",
            media_type="publish_review",
            style="social promo",
            constraints={"platforms": platforms},
        ),
        workflow_name="publish_review_v1",
        nodes=[],
    )
    node = ExecutionNode(
        node_id="dispatch-publish",
        skill_name="publish.social.dispatch",
        depends_on=["process-media", "prepare-caption"],
        inputs={"platforms": platforms},
    )
    bundle = {
        platform: {
            "caption": "Launch clip",
            "hashtags": "#kirby",
            "validation": {"has_caption": True, "has_media": True, "is_publish_ready": True},
        }
        for platform in platforms
    }
    state = RunState(
        goal={"prompt": "publish kirby clip"},
        metadata={},
        node_outputs={
            "process-media": {"media_paths": [str(tmp_path / "selected.mp4")]},
            "prepare-caption": {
                "caption": "Launch clip",
                "hashtags": "#kirby",
                "dispatch_ready": True,
                "platform_bundle": bundle,
            },
        },
    )
    skills = AgentSocialSkills(tools, tmp_path)
    return skills.publish_social(SkillContext(plan=plan, node=node, state=state))


def test_user_given_a_publish_that_reaches_only_some_platforms_when_it_finishes_then_the_log_names_what_failed_and_what_posted(tmp_path):
    """User Given a publish where Facebook and Instagram post but X cannot reach its browser, When the dispatch finishes, Then the run is not counted a success and its first log line, which the run log keeps as the failure reason, names X with its error and the platforms that did post."""
    result = _publish_where_x_fails(tmp_path)

    assert result.status == "failed"
    reason = result.logs[0]
    assert "twitter" in reason and "BrowserCdpError" in reason
    assert "facebook" in reason and "instagram" in reason
    assert "Dispatched a social publishing action" not in reason


class _GraphPlatform:
    """A platform that sends its access token in the query string, as the Graph API calls do."""

    def __init__(self, port: int) -> None:
        self.port = port

    def authenticate(self) -> None:
        return None

    def upload_post(self, post: MediaPost) -> bool:
        requests.get(
            f"http://127.0.0.1:{self.port}/v19.0/me/photos",
            params={"access_token": "EAAB-secret-token", "message": post.caption},
            timeout=5,
        ).raise_for_status()
        return True


class _RejectingGraphHandler(http.server.BaseHTTPRequestHandler):
    """Answers every call with a Graph-style error whose body repeats a page token."""

    def do_GET(self) -> None:
        body = json.dumps(
            {"error": {"message": "Invalid OAuth access token.", "page_access_token": "EAAB-page-token"}}
        ).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return None


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_user_given_a_platform_that_cannot_be_reached_when_its_publish_fails_then_the_error_never_carries_its_access_token():
    """User Given a platform whose upload carries its access token in the request URL and whose server cannot be reached, When the publish fails, Then the error the run log keeps names the platform and the failure but not the token."""
    manager = SocialMediaManager()
    manager.register_platform("facebook", _GraphPlatform(_closed_port()))

    with pytest.raises(RuntimeError) as failure:
        manager.upload_to_platform("facebook", MediaPost(media_paths=[], caption="Launch clip"))

    message = str(failure.value)
    assert "facebook" in message and "ConnectionError" in message
    assert "EAAB-secret-token" not in message


def test_user_given_a_platform_whose_server_rejects_the_call_when_its_publish_fails_then_neither_the_url_nor_the_body_carries_a_token():
    """User Given a platform whose upload carries its access token in the request URL and whose server answers with an error body that repeats a token, When the publish fails, Then the error the run log keeps names the platform and the HTTP status but neither token."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _RejectingGraphHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        manager = SocialMediaManager()
        manager.register_platform("facebook", _GraphPlatform(server.server_address[1]))
        with pytest.raises(RuntimeError) as failure:
            manager.upload_to_platform("facebook", MediaPost(media_paths=[], caption="Launch clip"))
    finally:
        server.shutdown()
        server.server_close()

    message = str(failure.value)
    assert "facebook" in message and "400" in message
    assert "EAAB-secret-token" not in message and "EAAB-page-token" not in message
