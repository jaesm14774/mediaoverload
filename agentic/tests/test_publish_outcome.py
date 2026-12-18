"""What the run log says when a publish reaches only some platforms."""

from __future__ import annotations

from pathlib import Path

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills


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
