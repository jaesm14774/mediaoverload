from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills
from agentic.tools.context_services import DiscordHumanReviewService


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


class AgentSocialSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[2]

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
        self.assertFalse(result.outputs["dispatch_ready"])
        self.assertIn("dispatch_plan", result.outputs)

    def test_publish_social_passes_dispatch_plan_to_tool(self) -> None:
        tool_registry = ToolRegistry()

        def publish_social(payload: dict[str, object]) -> dict[str, object]:
            return {
                "status": "dry_run" if payload.get("dry_run") else "success",
                "platforms": payload.get("platforms", []),
                "dispatch_plan": payload.get("platform_bundle", {}),
            }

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
            inputs={"platforms": ["instagram"], "dry_run": True},
        )
        state = RunState(
            goal={"prompt": "publish kirby clip"},
            metadata={},
            node_outputs={
                "process-media": {"media_paths": ["C:\\selected.mp4"]},
                "prepare-caption": {
                    "caption": "Launch clip",
                    "hashtags": "#kirby",
                    "dispatch_ready": True,
                    "platform_bundle": {
                        "instagram": {
                            "caption": "IG launch",
                            "hashtags": "#kirby",
                            "validation": {"has_caption": True, "has_media": True, "is_publish_ready": True},
                        }
                    },
                },
            },
        )

        result = skills.publish_social(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertTrue(result.outputs["dispatch_ready"])
        self.assertEqual(result.outputs["dispatch_plan"]["instagram"]["caption"], "IG launch")

    def test_publish_social_marks_platform_ineligible_without_reporting_ready(self) -> None:
        tool_registry = ToolRegistry()

        def publish_social(payload: dict[str, object]) -> dict[str, object]:
            return {
                "status": "success",
                "dispatch_status": "skipped",
                "platforms": payload.get("platforms", []),
            }

        tool_registry.register("publish.social", publish_social, "publish")
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish kirby image",
                media_type="publish_review",
                constraints={"platforms": ["youtube"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="dispatch-publish",
            skill_name="publish.social.dispatch",
            depends_on=["process-media", "prepare-caption"],
            inputs={"platforms": ["youtube"], "dry_run": False},
        )
        state = RunState(
            goal={"prompt": "publish kirby image"},
            metadata={},
            node_outputs={
                "process-media": {"media_paths": ["C:\\selected.png"]},
                "prepare-caption": {
                    "caption": "Image caption",
                    "hashtags": "#kirby",
                    "dispatch_ready": True,
                    "platform_bundle": {
                        "youtube": {
                            "caption": "Image caption",
                            "validation": {
                                "has_caption": True,
                                "has_media": True,
                                "is_publish_ready": True,
                                "is_platform_publish_ready": False,
                                "issues": ["requires_video_media"],
                            },
                        }
                    },
                },
            },
        )

        result = skills.publish_social(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["platform_ineligible"], ["youtube"])
        self.assertFalse(result.outputs["dispatch_ready"])

    def test_review_select_uses_discord_decision_when_available(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="pick the best kirby frame",
                media_type="text2img2video",
                style="anime",
                constraints={"enable_stage_review": True},
            ),
            workflow_name="text2img2video_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="stage-review-select",
            skill_name="review.assets.select",
            depends_on=["render-image"],
            inputs={"limit": 2, "review_notes": "prefer stronger composition"},
        )
        state = RunState(
            goal={"prompt": "pick the best kirby frame"},
            metadata={},
            node_outputs={
                "render-image": {"saved_files": ["C:\\frame_a.png", "C:\\frame_b.png"]},
            },
        )

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={
                "caption": "Draft social post",
                "hashtags": "#kirby",
                "platform_captions": {},
                "platform_bundle": {},
                "dispatch_ready": True,
            },
        ), patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "approved",
                    "selected_paths": ["C:\\frame_b.png"],
                    "reviewer": "tester#0001",
                    "session_id": "sess-1",
                    "session_path": "C:\\session.json",
                    "edited_text": "keep frame b",
                },
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["selected_assets"], ["C:\\frame_b.png"])
        self.assertEqual(result.outputs["review_mode"], "discord")
        self.assertEqual(result.outputs["reviewer"], "tester#0001")
        self.assertEqual(result.outputs["approved_review_text"], "keep frame b")

    def test_publish_review_requires_discord_approval_even_without_explicit_flag(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish the selected Kirby clip",
                media_type="publish_review",
                style="anime",
                constraints={},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["ingest-media"],
            inputs={"limit": 1},
        )
        state = RunState(
            goal={"prompt": "publish the selected Kirby clip"},
            metadata={},
            node_outputs={"ingest-media": {"media_paths": ["C:\\selected.mp4"]}},
        )

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={"caption": "A caption", "hashtags": "#kirby", "dispatch_ready": True},
        ), patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "auto",
                    "status": "skipped",
                    "selected_paths": [],
                    "fallback_reason": "Discord is not configured",
                },
            )(),
        ) as discord_review:
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["review_mode"], "auto")
        discord_review.assert_called_once()

    def test_review_select_falls_back_to_llm_shortlist_when_discord_has_no_decision(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="pick the best kirby frame",
                media_type="text2img2video",
                style="anime",
                constraints={"enable_stage_review": True},
            ),
            workflow_name="text2img2video_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="stage-review-select",
            skill_name="review.assets.select",
            depends_on=["render-image"],
            inputs={"limit": 2, "review_notes": "prefer stronger composition"},
        )
        state = RunState(
            goal={"prompt": "pick the best kirby frame"},
            metadata={},
            node_outputs={
                "render-image": {"saved_files": ["C:\\frame_a.png", "C:\\frame_b.png"]},
            },
        )

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={
                "caption": "Draft social post",
                "hashtags": "#kirby",
                "platform_captions": {},
                "platform_bundle": {},
                "dispatch_ready": True,
            },
        ), patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "failed",
                    "selected_paths": [],
                    "reviewer": "",
                    "session_id": "sess-2",
                    "session_path": "C:\\session.json",
                    "edited_text": "keep the llm shortlist",
                    "fallback_reason": "discord review did not return a valid human decision",
                },
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["selected_assets"], [])
        self.assertEqual(result.outputs["review_mode"], "discord")
        self.assertEqual(
            result.outputs["fallback_reason"],
            "discord review did not return a valid human decision",
        )

    def test_pre_video_review_can_fallback_to_top_candidate_on_discord_failure(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="pick one opening Kirby frame",
                media_type="text2img2video",
                style="anime",
                constraints={
                    "enable_stage_review": True,
                    "pre_video_review_failure_policy": "fallback_to_top",
                },
            ),
            workflow_name="text2img2video_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="stage-review-select",
            skill_name="review.assets.select",
            depends_on=["render-image"],
            inputs={
                "limit": 1,
                "review_all_candidates": True,
                "review_scope": "first_frame",
                "review_phase": "opening_frame",
            },
        )
        state = RunState(
            goal={"prompt": "pick one opening Kirby frame"},
            metadata={},
            node_outputs={
                "render-image": {"saved_files": ["C:\\frame_a.png", "C:\\frame_b.png"]},
            },
        )

        with patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "failed",
                    "selected_paths": [],
                    "reviewer": "",
                    "session_id": "sess-fallback",
                    "session_path": "C:\\session-fallback.json",
                    "edited_text": "",
                    "fallback_reason": "discord review timed out before any decision was received",
                },
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["selected_assets"], ["C:\\frame_a.png"])
        self.assertTrue(result.outputs["review_fallback_used"])
        self.assertIn("timed out", result.outputs["fallback_reason"])

    def test_user_misses_final_publish_review_when_discord_times_out_then_only_the_top_image_is_published(self) -> None:
        """User Given six publishable images and a failure fallback When the final publish review times out without a decision Then a single top-ranked image is published, not the whole set."""
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        candidate_paths = [f"C:\\final_{index}.png" for index in range(1, 7)]
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish the best Kirby image",
                media_type="text2img",
                style="anime",
                constraints={"pre_video_review_failure_policy": "fallback_to_top"},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["ingest-media"],
            inputs={
                "limit": len(candidate_paths),
                "review_all_candidates": True,
                "review_scope": "final_media",
                "require_human_review": True,
            },
        )
        state = RunState(
            goal={"prompt": "publish the best Kirby image"},
            metadata={},
            node_outputs={"ingest-media": {"media_paths": candidate_paths}},
        )

        with patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "failed",
                    "selected_paths": [],
                    "reviewer": "",
                    "session_id": "sess-final-timeout",
                    "session_path": "C:\\session-final-timeout.json",
                    "edited_text": "",
                    "fallback_reason": "discord review timed out before any decision was received",
                },
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(len(result.outputs["selected_assets"]), 1)

    def test_user_given_stage_asset_review_when_discord_runs_then_caption_generation_is_skipped(self) -> None:
        """User Given a frame, anchor, or reference selection stage When Discord review runs Then no publish caption is requested from the LLM."""
        class NoCaptionPromptEngine:
            def prepare_publish_caption(self, *_args, **_kwargs):
                raise AssertionError("Stage asset review does not need a publish caption")

        for review_scope, candidate_count in (
            ("first_frame", 1),
            ("last_frame", 1),
            ("anchor_set", 2),
            ("reference", 2),
        ):
            with self.subTest(review_scope=review_scope):
                candidate_paths = [
                    rf"C:\frames\{review_scope}_{index}.png"
                    for index in range(candidate_count)
                ]
                skills = AgentSocialSkills(
                    ToolRegistry(),
                    self.project_root / ".tmp-tests",
                    prompt_engine=NoCaptionPromptEngine(),
                    discord_review=RecordingDiscordReview(),
                )
                plan = ExecutionPlan(
                    goal=GoalRequest(
                        prompt=f"Choose {review_scope} assets for Kirby",
                        media_type="native_h3_story",
                        style="anime",
                        constraints={"require_human_review": True},
                    ),
                    workflow_name="minimax_h3_fl2va",
                    nodes=[],
                )
                node = ExecutionNode(
                    node_id="stage-asset-review",
                    skill_name="review.assets.select",
                    depends_on=["render-stage-assets"],
                    inputs={
                        "limit": candidate_count,
                        "review_all_candidates": True,
                        "review_scope": review_scope,
                    },
                )
                state = RunState(
                    goal={"prompt": plan.goal.prompt},
                    metadata={},
                    node_outputs={
                        "render-stage-assets": {"saved_files": candidate_paths}
                    },
                )

                result = skills.select_best_assets(
                    SkillContext(plan=plan, node=node, state=state)
                )

                self.assertEqual(result.status, "success")
                self.assertEqual(result.outputs["selected_assets"], candidate_paths)

    def test_final_video_review_filters_frames_and_disables_asset_picker(self) -> None:
        """User: Given a final video enters Discord review, When it is presented, Then the prepared caption accompanies its media."""
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        video_path = r"C:\final\Kirby_H3.mp4"
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Publish the rendered Kirby video",
                media_type="native_h3_story",
                style="anime",
                constraints={"enable_stage_review": True, "review_notes": None},
            ),
            workflow_name="minimax_h3_fl2va",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["native-h3-package"],
            inputs={"limit": 1, "review_scope": "final_video"},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={
                "native-h3-package": {
                    "saved_files": [
                        r"C:\frames\opening.png",
                        r"C:\frames\ending.png",
                        video_path,
                        r"C:\preview\preview.gif",
                    ]
                }
            },
        )
        captured: dict[str, object] = {}

        def fake_review(**kwargs):
            captured.update(kwargs)
            return type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "approved",
                    "selected_paths": [video_path],
                    "reviewer": "tester#0001",
                    "session_id": "sess-video",
                    "session_path": r"C:\session-video.json",
                    "edited_text": "",
                    "fallback_reason": "",
                },
            )()

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={"caption": "Final caption", "hashtags": "#kirby", "dispatch_ready": True},
        ), patch.object(skills.discord_review, "review_candidates", side_effect=fake_review):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["selected_assets"], [video_path])
        self.assertEqual(captured["media_paths"], [video_path])
        self.assertEqual(result.outputs["approved_review_text"], "Final caption\n\n#kirby")
        self.assertFalse(captured["allow_asset_selection"])
        self.assertTrue(captured["allow_text_edit"])
        self.assertEqual(captured["text"], "Final caption\n\n#kirby")
        self.assertNotIn("Strategy:", captured["text"])
        self.assertNotIn("Workflow:", captured["text"])
        self.assertNotIn("Stage:", captured["text"])
        self.assertNotIn("None", captured["text"])
        self.assertNotIn("Candidates attached", captured["text"])

    def test_final_media_review_sends_images_to_discord_and_keeps_selection(self) -> None:
        """User: Given a human approves media for publishing, When Discord reviews the candidates, Then the prepared caption is included for approval."""
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        image_paths = [r"C:\final\Kirby_1.png", r"C:\final\Kirby_2.png"]
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Publish Kirby images",
                media_type="image",
                style="anime",
                constraints={"require_human_review": True, "platforms": ["instagram_graph", "facebook"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["ingest-media"],
            inputs={"limit": 1, "review_scope": "final_media", "review_all_candidates": True},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={"ingest-media": {"media_paths": image_paths}},
        )
        captured: dict[str, object] = {}

        def fake_review(**kwargs):
            captured.update(kwargs)
            return type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "approved",
                    "selected_paths": [image_paths[1]],
                    "reviewer": "tester#0001",
                    "session_id": "sess-images",
                    "session_path": r"C:\session-images.json",
                    "edited_text": "publish image 2",
                    "fallback_reason": "",
                    "delivery": {},
                },
            )()

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={"caption": "Kirby image", "hashtags": "#kirby", "dispatch_ready": True},
        ) as prepare_caption, patch.object(skills.discord_review, "review_candidates", side_effect=fake_review):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.outputs["selected_assets"], [image_paths[1]])
        self.assertEqual(captured["media_paths"], image_paths)
        self.assertTrue(captured["allow_asset_selection"])
        self.assertTrue(captured["allow_text_edit"])
        self.assertEqual(captured["text"], "Kirby image\n\n#kirby")
        prepare_caption.assert_called_once()
        self.assertNotIn("Candidates attached", captured["text"])

    def test_required_first_frame_review_blocks_when_discord_is_unavailable(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Kirby opening frame",
                media_type="native_h3_story",
                style="anime",
                constraints={"require_human_review": True},
            ),
            workflow_name="minimax_h3_fl2va",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="native-opening-review",
            skill_name="review.assets.select",
            depends_on=["native-opening-keyframe"],
            inputs={"limit": 1, "review_all_candidates": True, "review_scope": "first_frame"},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={"native-opening-keyframe": {"saved_files": ["C:\\frame_a.png", "C:\\frame_b.png"]}},
        )
        with patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {"review_mode": "auto", "status": "skipped", "fallback_reason": "not configured"},
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.outputs["selected_assets"], [])
        self.assertIn("no candidate was selected automatically", result.outputs["selection_rationale"])

    def test_first_frame_review_blocks_accepting_all_candidates(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        paths = [f"C:\\frame_{index}.png" for index in range(1, 7)]
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Kirby opening frame",
                media_type="native_h3_story",
                style="anime",
                constraints={"require_human_review": True},
            ),
            workflow_name="minimax_h3_fl2va",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="native-opening-review",
            skill_name="review.assets.select",
            depends_on=["native-opening-keyframe"],
            inputs={"limit": 1, "review_all_candidates": True, "review_scope": "first_frame"},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={"native-opening-keyframe": {"saved_files": paths}},
        )
        with patch.object(
            skills.discord_review,
            "review_candidates",
            return_value=type(
                "_Decision",
                (),
                {
                    "review_mode": "discord",
                    "status": "approved",
                    "selected_paths": paths,
                    "reviewer": "tester",
                    "session_id": "sess-many",
                    "session_path": "C:\\session-many.json",
                },
            )(),
        ):
            result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "blocked")
        self.assertIn("exactly one", result.outputs["selection_rationale"])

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

    def test_prepare_caption_uses_edited_review_text_as_final_caption(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="publish kirby clip",
                media_type="publish_review",
                style="social promo",
                constraints={"platforms": ["instagram"], "hashtags": ["kirby", "mediaoverload"]},
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="prepare-caption",
            skill_name="publish.caption.prepare",
            depends_on=["review-select", "process-media"],
            inputs={"platforms": ["instagram"]},
        )
        state = RunState(
            goal={"prompt": "publish kirby clip"},
            metadata={},
            node_outputs={
                "review-select": {"edited_review_text": "Edited caption body\n\n#edited #tags"},
                "process-media": {"media_paths": ["C:\\selected.png"]},
            },
        )

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={
                "caption": "Generated caption",
                "hashtags": "#kirby #mediaoverload",
                "platform_captions": {"instagram": "Generated caption"},
                "platform_bundle": {
                    "instagram": {
                        "caption": "Generated caption",
                        "hashtags": "#kirby #mediaoverload",
                        "character_count": 17,
                        "validation": {"has_caption": True, "has_media": True, "is_publish_ready": True},
                    }
                },
                "caption_strategy": "platform_adapted",
                "dispatch_ready": True,
                "prompt_mode": "llm",
            },
        ):
            result = skills.prepare_caption(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.outputs["caption"], "Edited caption body")
        self.assertEqual(result.outputs["hashtags"], "#edited #tags")
        self.assertEqual(result.outputs["platform_bundle"]["instagram"]["caption"], "Edited caption body")

    def test_user_given_a_serial_caption_is_approved_when_publish_content_is_prepared_then_no_episode_heading_is_added(self) -> None:
        """User Given a creator approves serial caption copy When publication content is prepared Then no episode number or topic heading is added to the public copy."""
        skills = AgentSocialSkills(ToolRegistry(), self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
        caption = "Kirby plants a fallen star seed and watches a tiny flower glow."
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="Kirby plants a fallen star seed and watches a star flower bloom.",
                media_type="publish_review",
                style="social promo",
                constraints={
                    "serial_mode": True,
                    "serial_episode_number": 1,
                    "episode_topic": "星種發芽，守護花園裡的星花",
                    "platforms": ["instagram_graph", "facebook", "youtube"],
                },
            ),
            workflow_name="publish_review_v1",
            nodes=[],
        )
        node = ExecutionNode(
            node_id="prepare-caption",
            skill_name="publish.caption.prepare",
            depends_on=["review-select", "process-media"],
            inputs={"platforms": ["instagram_graph", "facebook", "youtube"]},
        )
        state = RunState(
            goal={"prompt": plan.goal.prompt},
            metadata={},
            node_outputs={
                "review-select": {
                    "review_mode": "discord",
                    "approved_review_text": f"{caption}\n\n#Kirby #starflower",
                    "edited_review_text": f"{caption}\n\n#Kirby #starflower",
                },
                "process-media": {"media_paths": ["C:\\selected.mp4"]},
            },
        )

        result = skills.prepare_caption(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.outputs["caption"], caption)
        self.assertTrue(
            all("第 1 集｜主題：" not in value for value in result.outputs["platform_captions"].values())
        )
        youtube_title = result.outputs["platform_bundle"]["youtube"]["additional_params"]["youtube_title"]
        self.assertTrue(youtube_title)
        self.assertNotIn("第 1 集｜主題：", youtube_title)

    def test_user_given_a_serial_final_video_with_long_story_states_when_discord_review_starts_then_the_full_states_are_attached_and_public_copy_stays_separate(self) -> None:
        """User Given a serial final video has long approved and proposed story states When Discord review starts Then the reviewer gets every line of both states as an attachment, while the interactive copy stays caption and hashtags only."""
        long_end_state = "\n".join(
            [f"{index}. Kirby guides the firefly through chapter {index}. " + "lantern " * 60 for index in range(1, 9)]
        )
        discord = RecordingDiscordReview()
        skills = AgentSocialSkills(
            ToolRegistry(),
            self.project_root / ".tmp-tests",
            prompt_engine=HardContractPromptEngine(),
            discord_review=discord,
        )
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
        self.assertIn("上一集已核准狀態", attached)
        self.assertIn("The firefly is waiting beneath the old stone bridge.", attached)
        self.assertIn("本集結尾狀態提案", attached)
        for line in long_end_state.splitlines():
            self.assertIn(line.rstrip(), attached)

    def test_prepare_caption_rebuilds_platform_native_metadata_after_edit(self) -> None:
        tool_registry = ToolRegistry()
        skills = AgentSocialSkills(tool_registry, self.project_root / ".tmp-tests", prompt_engine=HardContractPromptEngine())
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

        with patch.object(
            skills.prompt_engine,
            "prepare_publish_caption",
            return_value={
                "caption": "Generated caption",
                "hashtags": "#kirby",
                "platform_captions": {
                    "youtube": "Generated YouTube caption",
                    "facebook": "Generated Facebook caption",
                },
                "platform_bundle": {},
                "caption_strategy": "platform_adapted",
                "dispatch_ready": True,
                "prompt_mode": "llm",
            },
        ):
            result = skills.prepare_caption(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(
            result.outputs["platform_bundle"]["youtube"]["additional_params"]["youtube_title"],
            "Edited caption body",
        )
        self.assertEqual(
            result.outputs["platform_bundle"]["facebook"]["format"],
            "reel",
        )
        self.assertEqual(
            result.outputs["platform_bundle"]["facebook"]["hashtags"],
            "#edited #tags",
        )


class DiscordHumanReviewServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project_root = Path(__file__).resolve().parents[2]

    def test_review_candidates_treats_missing_discord_decision_as_skipped(self) -> None:
        async def feedback_process(**_kwargs):
            return ("timeout", None, "review text", None, {"status": "timeout"})

        service = DiscordHumanReviewService(self.project_root / ".tmp-tests", feedback_process=feedback_process)
        temp_file = self.project_root / ".tmp-tests" / "discord_review_candidate.png"
        temp_file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(temp_file)
        self.addCleanup(temp_file.unlink)

        with patch.dict("os.environ", {"discord_review_bot_token": "test-token", "discord_review_channel_id": "123"}):
            decision = service.review_candidates(text="review text", media_paths=[str(temp_file)], timeout_seconds=30)

        self.assertEqual(decision.status, "failed")
        self.assertEqual(decision.review_mode, "discord")
        self.assertEqual(decision.selected_paths, [str(temp_file)])
        self.assertIn("timed out", decision.fallback_reason)

    def test_review_candidates_returns_failed_when_bot_start_errors_before_ready(self) -> None:
        async def feedback_process(**_kwargs):
            raise RuntimeError("login failed")

        service = DiscordHumanReviewService(self.project_root / ".tmp-tests", feedback_process=feedback_process)
        temp_file = self.project_root / ".tmp-tests" / "discord_review_start_failure.png"
        temp_file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(temp_file)
        self.addCleanup(temp_file.unlink)

        with patch.dict("os.environ", {"discord_review_bot_token": "test-token", "discord_review_channel_id": "123"}):
            decision = service.review_candidates(text="review text", media_paths=[str(temp_file)], timeout_seconds=30)

        self.assertEqual(decision.status, "failed")
        self.assertEqual(decision.review_mode, "discord")
        self.assertEqual(decision.selected_paths, [str(temp_file)])
        self.assertIn("failed before a decision", decision.fallback_reason)


if __name__ == "__main__":
    unittest.main()
