"""The X version of a post: written to fit, shown to the reviewer, and the only text X gets.

The language model and Discord are external boundaries. The model is reached through
the real HTTP adapter against a local endpoint, or a scripted provider; Discord
decisions are scripted through the same discord.py View the real transport builds.
"""

import asyncio
import inspect
import json
from types import SimpleNamespace

import discord
from PIL import Image
import pytest

from agentic.assets.registry import AssetRegistry
from agentic.memory import RunMemory
from agentic.runtime.contracts import GoalRequest
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.planner import TaskPlanner
from agentic.runtime.registry import SkillRegistry, ToolRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_social import register_agent_social_skills
from agentic.tools.context_services import DiscordHumanReviewService
from agentic.tools.social_services import register_social_service_tools
from provider_fakes import ScriptedLLMManager
from test_provider_http_contract import adapter, completion, endpoint  # noqa: F401

LONG_POST = "春節車票分兩天開賣，台鐵東部幹線一月四日預訂。" * 12
SHORT_X = "春節車票分兩天開賣：台鐵東部幹線一月四日，西部幹線與高鐵一月五日。你的訂票日是哪一天？"
HASHTAGS = "#台鐵 #高鐵 #春節車票"


def x_weight(text):
    """X's published counting rule, restated so the tests do not trust the code under test."""
    light = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))
    return sum(1 if any(low <= ord(c) <= high for low, high in light) else 2 for c in text)


def x_text(entry):
    return "\n\n".join(part for part in (entry["caption"], entry["hashtags"]) if part)


def model_answer(x_version, hashtags=HASHTAGS):
    return {
        "caption": LONG_POST,
        "hashtags": hashtags,
        "platform_captions": {"facebook": LONG_POST, "twitter": x_version},
    }


class NoDelay:
    """The real adapter, without its wall-clock pause between retries."""

    def __init__(self, model):
        self.model = model

    def chat_completion(self, messages, images=None, **options):
        return self.model.chat_completion(messages, images=images, initial_retry_delay=0, **options)


def test_user_given_an_x_version_that_is_too_long_when_the_post_is_written_then_the_model_rewrites_it_to_fit(endpoint):  # noqa: F811
    """User Given the model's first X version is longer than X allows When the post is written Then the model is told so and the rewritten version that fits is used."""
    endpoint.responses.put((200, completion(json.dumps(model_answer(LONG_POST))), {}))
    endpoint.responses.put((200, completion(json.dumps(model_answer(SHORT_X))), {}))
    model = NoDelay(adapter(endpoint))
    engine = LLMPromptEngine(mode="llm", manager=SimpleNamespace(text_model=model, vision_model=model))

    result = engine.prepare_publish_caption(
        GoalRequest(prompt="train tickets", media_type="publish_review"),
        prefix="", hashtags=[], platforms=["facebook", "twitter"],
    )

    assert result["platform_captions"]["twitter"] == SHORT_X
    assert result["platform_captions"]["facebook"] == LONG_POST
    retry = " ".join(str(message["content"]) for message in endpoint.requests[1]["payload"]["messages"])
    assert "platform_captions.twitter weighs" in retry


class Interaction:
    def __init__(self, fill=None):
        self.user = SimpleNamespace(id=42)
        self.fill = fill
        self.messages = []
        self.response = self

    async def defer(self):
        pass

    async def send_message(self, content, *, ephemeral=False):
        self.messages.append(content)

    async def send_modal(self, modal):
        async def submit():
            for field, value in self.fill.items():
                getattr(modal, field)._refresh_state(self, {"value": value})
            await modal.on_submit(self)
            modal.stop()

        self.submission = asyncio.get_running_loop().create_task(submit())


class ReviewMessage:
    async def edit(self, **values):
        self.values = values


class Reviewer:
    """Scripts one person's clicks; reads what the review shows as the X version."""

    def __init__(self, x_edit=None):
        self.x_edit = x_edit
        self.shown_x_post = ""
        self.warnings = []

    async def __call__(self, **values):
        from agentic.tools.context_services import _run_discord_file_feedback_process
        from agentic.tools.discord_review_view import create_discord_review_view

        inspect.signature(_run_discord_file_feedback_process).bind(**values)
        view = create_discord_review_view(
            files=[], content=values["text"], timeout=values["timeout"],
            allow_asset_selection=False, x_post=values.get("x_post", ""),
        )
        view.message = ReviewMessage()
        self.shown_x_post = view.x_post
        buttons = {item.label: item for item in view.children if isinstance(item, discord.ui.Button)}
        if self.x_edit is not None:
            click = Interaction(fill={"caption": LONG_POST, "hashtags": HASHTAGS, "x_version": self.x_edit})
            await buttons["Edit"].callback(click)
            self.warnings = click.messages
        await buttons["Accept"].callback(Interaction())
        delivery = {"status": "decision_received", "x_post": view.x_post, "edit_requested": view.edit_requested}
        return view.result, view.user_name, view.content, view.selected_files, delivery


@pytest.fixture
def publish(tmp_path, monkeypatch):
    monkeypatch.setenv("discord_review_allowed_user_ids", "42")
    monkeypatch.setenv("discord_review_bot_token", "contract-fake")
    monkeypatch.setenv("discord_review_channel_id", "123")

    def run(reviewer, answer):
        media = tmp_path / "final.png"
        Image.new("RGB", (64, 40), "blue").save(media)
        goal = GoalRequest(prompt="train tickets", media_type="publish_review", constraints={
            "media_paths": [str(media)], "platforms": ["facebook", "twitter"], "dry_run": True,
            "require_human_review": True, "review_scope": "final_media", "review_all_candidates": True,
            "output_dir": str(tmp_path / "ready"),
        })
        plan = TaskPlanner(AssetRegistry(tmp_path)).build_plan(goal)
        plan.nodes = [node for node in plan.nodes if node.skill_name != "agent.summary.persist"]
        tools, skills = ToolRegistry(), SkillRegistry()
        register_social_service_tools(tools, tmp_path)
        register_agent_social_skills(
            skills, tools, tmp_path,
            prompt_engine=LLMPromptEngine(mode="llm", manager=ScriptedLLMManager([answer])),
            discord_review=DiscordHumanReviewService(tmp_path, feedback_process=reviewer),
        )
        result = WorkflowRunner(skills, run_memory=RunMemory()).run(plan).to_dict()
        assert result["status"] == "success", result["records"]
        return result["state"]["node_outputs"]["dispatch-publish"]["dispatch_plan"]

    return run


def test_user_given_an_accepted_review_when_the_post_goes_out_then_only_x_gets_the_short_version(publish):
    """User Given the reviewer saw a short X version next to the long post When they accept Then X posts the short version within its limit and Facebook posts the long one."""
    long_tags = "#台灣鐵路春節車票 #高速鐵路春節預售 #春節返鄉交通規劃 #連續假期出行提醒"
    x_version = "春節車票分兩天開賣，先記好自己的訂票日。" * 5
    reviewer = Reviewer()

    sent = publish(reviewer, model_answer(x_version, long_tags))

    assert x_version in reviewer.shown_x_post
    assert x_text(sent["twitter"]) == reviewer.shown_x_post
    assert x_weight(x_text(sent["twitter"])) <= 280
    assert sent["facebook"]["caption"] == LONG_POST
    assert x_version not in sent["facebook"]["caption"]


def test_user_given_a_reviewer_who_rewrites_the_x_version_when_they_accept_then_x_posts_their_words(publish):
    """User Given a final review When the reviewer rewrites the X version without hashtags and accepts Then X posts exactly those words and Facebook is unchanged."""
    rewritten = "自己改過的一句話：先查哪一天開賣。"

    sent = publish(Reviewer(x_edit=rewritten), model_answer(SHORT_X))

    assert x_text(sent["twitter"]) == rewritten
    assert sent["facebook"]["caption"] == LONG_POST


def test_user_given_a_reviewer_whose_x_rewrite_is_too_long_when_they_submit_it_then_they_are_told_and_nothing_is_cut(publish):
    """User Given a final review When the reviewer submits an X version over the limit Then they are told, the edit is not applied, and accepting posts the version that fits."""
    reviewer = Reviewer(x_edit=LONG_POST)

    sent = publish(reviewer, model_answer(SHORT_X))

    assert any("280" in warning for warning in reviewer.warnings)
    assert sent["twitter"]["caption"] == SHORT_X


def test_user_given_a_platform_name_written_with_capitals_when_the_post_is_written_then_the_x_version_is_still_recognised():
    """User Given X is configured as "Twitter" When the model answers under "twitter" Then its short version is accepted and used."""
    engine = LLMPromptEngine(mode="llm", manager=ScriptedLLMManager([model_answer(SHORT_X)]))

    result = engine.prepare_publish_caption(
        GoalRequest(prompt="train tickets", media_type="publish_review"),
        prefix="", hashtags=[], platforms=["Twitter"],
    )

    assert result["platform_captions"]["Twitter"] == SHORT_X


def test_user_given_a_reviewer_who_leaves_only_hashtags_for_x_when_they_submit_it_then_they_are_told_and_the_post_still_goes_out(publish):
    """User Given a final review When the reviewer submits an X version with hashtags and no words Then they are told, and accepting posts the version that had words."""
    reviewer = Reviewer(x_edit="#台鐵 #高鐵")

    sent = publish(reviewer, model_answer(SHORT_X))

    assert reviewer.warnings
    assert sent["twitter"]["caption"] == SHORT_X
