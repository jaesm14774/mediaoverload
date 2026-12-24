from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills
from agentic.tools.context_services import DiscordHumanReviewService
from env_override import set_env


class HardContractPromptEngine:
    """Test boundary for creative prompt generation after automatic DQ removal."""

    def prepare_publish_caption(self, goal, prefix, hashtags, platforms, media_paths=None, review_notes="", visual_paths=None):
        del goal, prefix, hashtags, platforms, media_paths, review_notes, visual_paths
        return {
            "caption": "Draft social post",
            "hashtags": "#kirby",
            "platform_captions": {},
            "platform_bundle": {},
            "dispatch_ready": True,
        }


class RecordingDiscordReview:
    """Approves what it is shown and records the request Discord would receive."""

    def __init__(self) -> None:
        self.request: dict[str, object] = {}

    def review_candidates(self, **request: object):
        self.request = request
        return SimpleNamespace(
            review_mode="discord",
            status="approved",
            selected_paths=request["media_paths"],
            reviewer="creator",
            session_id="review-1",
            session_path="",
            edited_text=request["text"],
            edit_requested=False,
            delivery={"status": "sent"},
        )


class FixedDiscordReview:
    """Answers every review with one scripted decision."""

    def __init__(self, **decision: object) -> None:
        fields: dict[str, object] = {
            "reviewer": "",
            "session_id": "review-1",
            "session_path": "",
            "edited_text": "",
            "selected_paths": [],
            "fallback_reason": "",
            "delivery": {},
        }
        self.decision = SimpleNamespace(**{**fields, **decision})

    def review_candidates(self, **_request: object):
        return self.decision


def review_context(goal: GoalRequest, inputs: dict[str, object], media_paths: list[str]) -> SkillContext:
    plan = ExecutionPlan(goal=goal, workflow_name="publish_review_v1", nodes=[])
    node = ExecutionNode(
        node_id="review-select",
        skill_name="review.assets.select",
        depends_on=["ingest-media"],
        inputs=inputs,
    )
    state = RunState(goal={"prompt": goal.prompt}, metadata={}, node_outputs={"ingest-media": {"media_paths": media_paths}})
    return SkillContext(plan=plan, node=node, state=state)


class AgentSocialSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[2]

    def skills(self, discord_review=None) -> AgentSocialSkills:
        return AgentSocialSkills(
            ToolRegistry(),
            self.project_root / ".tmp-tests",
            prompt_engine=HardContractPromptEngine(),
            discord_review=discord_review,
        )

    def test_publish_social_blocks_when_platform_bundle_is_not_ready(self) -> None:
        tool_registry = ToolRegistry()
        invoked = {"count": 0}

        def publish_social(payload: dict[str, object]) -> dict[str, object]:
            invoked["count"] += 1
            return {"status": "success", "payload": payload}

        tool_registry.register("publish.social", publish_social, "publish")
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish kirby clip",
                media_type="publish_review",
                style="social promo",
                constraints={"platforms": ["instagram"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="dispatch-publish",
            skill_name="publish.social.dispatch",
            depends_on=["process-media", "prepare-caption"],
            inputs={"platforms": ["instagram"], "dry_run": False},
        )
        state = RunState(
            goal={"prompt": "publish kirby clip"},
            metadata={},
            node_outputs={
                "process-media": {"media_paths": ["C:\\selected.mp4"]},
                "prepare-caption": {
                    "caption": "",
                    "hashtags": "#kirby",
                    "dispatch_ready": False,
                    "platform_bundle": {
                        "instagram": {
                            "caption": "",
                            "hashtags": "#kirby",
                            "validation": {"has_caption": False, "has_media": True, "is_publish_ready": False},
                        }
                    },
                },
            },
        )

        result = skills.publish_social(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "blocked")
        self.assertEqual(invoked["count"], 0)
        self.assertEqual(result.outputs["blocked_platforms"], ["instagram"])

    def test_user_given_a_publish_review_without_discord_when_selecting_then_nothing_is_selected_automatically(self) -> None:
        """User Given a publish review and Discord is not configured When media are selected Then the run is blocked instead of auto-approving."""
        skills = self.skills(FixedDiscordReview(review_mode="auto", status="skipped", fallback_reason="Discord is not configured"))
        context = review_context(
            GoalRequest(prompt="publish the selected Kirby clip", media_type="publish_review", style="anime"),
            {"limit": 1},
            ["C:\\selected.mp4"],
        )

        result = skills.select_best_assets(context)

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["selected_assets"], [])

    def test_user_given_a_failed_discord_review_without_fallback_when_selecting_then_the_run_is_blocked(self) -> None:
        """User Given Discord returns no valid human decision and no fallback policy When selecting frames Then nothing is selected."""
        skills = self.skills(
            FixedDiscordReview(
                review_mode="discord",
                status="failed",
                fallback_reason="discord review did not return a valid human decision",
            )
        )
        context = review_context(
            GoalRequest(
                prompt="pick the best kirby frame",
                media_type="text2img2video",
                style="anime",
                constraints={"enable_stage_review": True},
            ),
            {"limit": 2},
            ["C:\\frame_a.png", "C:\\frame_b.png"],
        )

        result = skills.select_best_assets(context)

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["selected_assets"], [])

    def test_user_misses_final_publish_review_when_discord_times_out_then_only_the_top_image_is_published(self) -> None:
        """User Given six publishable images and a failure fallback When the final publish review times out without a decision Then a single top-ranked image is published, not the whole set."""
        skills = self.skills(
            FixedDiscordReview(
                review_mode="discord",
                status="failed",
                fallback_reason="discord review timed out before any decision was received",
            )
        )
        candidate_paths = [f"C:\\final_{index}.png" for index in range(1, 7)]
        context = review_context(
            GoalRequest(
                prompt="publish the best Kirby image",
                media_type="text2img",
                style="anime",
                constraints={"pre_video_review_failure_policy": "fallback_to_top"},
            ),
            {
                "limit": len(candidate_paths),
                "review_all_candidates": True,
                "review_scope": "final_media",
                "require_human_review": True,
            },
            candidate_paths,
        )

        result = skills.select_best_assets(context)

        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.outputs["selected_assets"]), 1)

    def test_user_given_a_final_video_review_when_presented_then_only_the_video_reaches_the_reviewer(self) -> None:
        """User Given the package step left frames, a preview and the final video When the final video is reviewed Then only the playable video is shown and selected."""
        discord = RecordingDiscordReview()
        skills = self.skills(discord)
        video_path = r"C:\final\Kirby_H3.mp4"
        context = review_context(
            GoalRequest(
                prompt="Publish the rendered Kirby video",
                media_type="native_h3_story",
                style="anime",
                constraints={"enable_stage_review": True},
            ),
            {"limit": 1, "review_scope": "final_video"},
            [r"C:\frames\opening.png", r"C:\frames\ending.png", video_path, r"C:\preview\preview.gif"],
        )

        result = skills.select_best_assets(context)

        self.assertEqual(result.status, "success")
        self.assertEqual(discord.request["media_paths"], [video_path])
        self.assertEqual(result.outputs["selected_assets"], [video_path])

    def test_first_frame_review_blocks_accepting_all_candidates(self) -> None:
        paths = [f"C:\\frame_{index}.png" for index in range(1, 7)]
        skills = self.skills(FixedDiscordReview(review_mode="discord", status="approved", selected_paths=paths))
        context = review_context(
            GoalRequest(
                prompt="Kirby opening frame",
                media_type="native_h3_story",
                style="anime",
                constraints={"require_human_review": True},
            ),
            {"limit": 1, "review_all_candidates": True, "review_scope": "first_frame"},
            paths,
        )

        result = skills.select_best_assets(context)

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["selected_assets"], [])

    def test_user_given_an_approved_review_with_workflow_metadata_when_preparing_caption_then_only_public_copy_is_used(self) -> None:
        """User Given approved Discord copy contains workflow headings When preparing publication content Then only the caption and hashtags reach platform delivery."""
        class NoCaptionGeneration:
            def prepare_publish_caption(self, *_args, **_kwargs):
                raise AssertionError("Approved review copy should bypass caption generation")

        skills = AgentSocialSkills(
            ToolRegistry(),
            self.project_root / ".tmp-tests",
            prompt_engine=NoCaptionGeneration(),
        )
        review_text = "\n".join(
            (
                "Draft post:",
                "Strategy: single-story",
                "Workflow: serial-video-v1",
                "Stage: final-review",
                "Selection: approved asset",
                "Assets: C:/selected.mp4",
                "Caption: The approved story is ready to share.",
                "",
                "Hashtags: #Kirby #Lantern",
                "Accept to publish with these assets.",
            )
        )
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Publish the reviewed clip",
                media_type="video",
                style="social",
                constraints={"platforms": ["instagram_graph"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="prepare-caption",
            skill_name="publish.caption.prepare",
            depends_on=["review-select", "process-media"],
            inputs={"platforms": ["instagram_graph"]},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={
                "review-select": {"approved_review_text": review_text},
                "process-media": {"media_paths": ["C:/selected.mp4"]},
            },
        )

        result = skills.prepare_caption(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["caption"], "The approved story is ready to share.")
        self.assertEqual(result.outputs["hashtags"], "#Kirby #Lantern")
        self.assertEqual(
            result.outputs["platform_bundle"]["instagram_graph"]["caption"],
            "The approved story is ready to share.",
        )

    def test_user_given_a_serial_final_video_with_long_story_states_when_discord_review_starts_then_the_full_states_are_attached_and_public_copy_stays_separate(self) -> None:
        """User Given a serial final video has long approved and proposed story states When Discord review starts Then the reviewer gets every line of both states as an attachment, while the interactive copy stays caption and hashtags only."""
        long_end_state = "\n".join(
            [f"{index}. Kirby guides the firefly through chapter {index}. " + "lantern " * 60 for index in range(1, 9)]
        )
        discord = RecordingDiscordReview()
        skills = self.skills(discord)
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Kirby guides a lost firefly home.",
                media_type="long_video",
                style="watercolor",
                constraints={
                    "serial_mode": True,
                    "serial_episode_number": 2,
                    "episode_topic": "星花引路",
                    "platforms": ["instagram_graph", "facebook", "youtube"],
                    "hashtags": ["#Kirby"],
                    "serial_story_review_context": {
                        "approved_start_state": "The firefly is waiting beneath the old stone bridge.",
                        "proposed_end_state": long_end_state,
                    },
                },
            ),
            workflow_name="serial_video_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="serial-final-publish-review",
            skill_name="review.assets.select",
            depends_on=[],
            inputs={
                "media_paths": ["C:\\selected.mp4"],
                "review_scope": "final_video",
                "review_phase": "serial_final_publish",
                "require_human_review": True,
            },
        )

        skills.select_best_assets(
            SkillContext(
                plan=plan,
                node=node,
                state=RunState(goal={}, metadata={}, node_outputs={}),
            )
        )

        self.assertEqual(discord.request["text"], "Draft social post\n\n#kirby")
        self.assertLessEqual(len(discord.request["context_text"]), 500)
        documents = discord.request["document_paths"]
        self.assertEqual(len(documents), 1)
        attached = Path(documents[0]).read_text(encoding="utf-8")
        self.assertIn("The firefly is waiting beneath the old stone bridge.", attached)
        for line in long_end_state.splitlines():
            self.assertIn(line.rstrip(), attached)

    def test_prepare_caption_rebuilds_platform_native_metadata_after_edit(self) -> None:
        skills = self.skills()
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish kirby clip",
                media_type="publish_review",
                style="social promo",
                constraints={"platforms": ["youtube", "facebook"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="prepare-caption",
            skill_name="publish.caption.prepare",
            depends_on=["review-select", "process-media"],
            inputs={"platforms": ["youtube", "facebook"]},
        )
        state = RunState(
            goal={"prompt": "publish kirby clip"},
            metadata={},
            node_outputs={
                "review-select": {"edited_review_text": "Edited caption body\n\n#edited #tags"},
                "process-media": {"media_paths": ["C:\\selected.mp4"]},
            },
        )

        result = skills.prepare_caption(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.outputs["caption"], "Edited caption body")
        self.assertEqual(
            result.outputs["platform_bundle"]["youtube"]["additional_params"]["youtube_title"],
            "Edited caption body",
        )
        self.assertEqual(result.outputs["platform_bundle"]["facebook"]["hashtags"], "#edited #tags")

    def test_user_given_paths_typed_in_another_form_when_the_reviewer_picks_pictures_then_exactly_those_are_published(self) -> None:
        """User Given finished pictures named by a path the system would spell differently When the reviewer picks some of them in Discord Then exactly the picked pictures go on to publishing, in the order they were picked."""
        set_env(self, {"discord_review_bot_token": "test-token", "discord_review_channel_id": "123"})

        async def pick_third_then_first(**_request):
            return ("accept", "creator", "Final caption", [2, 0], {"status": "decision_received"})

        with tempfile.TemporaryDirectory(prefix="mediaoverload-review-paths-") as temp_dir:
            root = Path(temp_dir)
            (root / "drafts").mkdir()
            typed = [f"{root.as_posix()}/drafts/../{name}.png" for name in ("a", "b", "c")]
            for path in typed:
                Image.new("RGB", (8, 8), "blue").save(path)
            skills = AgentSocialSkills(
                ToolRegistry(),
                root,
                prompt_engine=HardContractPromptEngine(),
                discord_review=DiscordHumanReviewService(root, feedback_process=pick_third_then_first),
            )
            goal = GoalRequest(prompt="Publish these pictures", media_type="publish_review")

            result = skills.select_best_assets(review_context(goal, {"review_scope": "final_media", "limit": 4}, typed))

            self.assertEqual(result.status, "success")
            self.assertEqual([Path(path).name for path in result.outputs["selected_assets"]], ["c.png", "a.png"])


class DiscordHumanReviewServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[2]

    def review(self, feedback_process, name: str):
        service = DiscordHumanReviewService(self.project_root / ".tmp-tests", feedback_process=feedback_process)
        temp_file = self.project_root / ".tmp-tests" / name
        temp_file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(temp_file)
        self.addCleanup(temp_file.unlink)
        set_env(self, {"discord_review_bot_token": "test-token", "discord_review_channel_id": "123"})
        return service.review_candidates(text="review text", media_paths=[str(temp_file)], timeout_seconds=30)

    def test_review_candidates_treats_missing_discord_decision_as_failed(self) -> None:
        async def feedback_process(**_kwargs):
            return ("timeout", None, "review text", None, {"status": "timeout"})

        decision = self.review(feedback_process, "discord_review_candidate.png")

        self.assertEqual(decision.status, "failed")
        self.assertIn("timed out", decision.fallback_reason)

    def test_review_candidates_returns_failed_when_bot_start_errors_before_ready(self) -> None:
        async def feedback_process(**_kwargs):
            raise RuntimeError("login failed")

        decision = self.review(feedback_process, "discord_review_start_failure.png")

        self.assertEqual(decision.status, "failed")
        self.assertIn("failed before a decision", decision.fallback_reason)


if __name__ == "__main__":
    unittest.main()
