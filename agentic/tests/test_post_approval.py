from __future__ import annotations

import contextlib
import functools
import io
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from agentic.app import main as app_main
from agentic.app.main import build_runtime
from agentic.app.cli import parse_args
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.post_approval import PostApprovalError, replace_approved_video
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills
from agentic.tools.context_services import DiscordHumanReviewService
from agentic.tools.media_services import register_media_service_tools
from env_override import set_env
from test_character_regeneration import CaptionBoundary, ReviewTransportBoundary

PLATFORMS = ["instagram_graph", "facebook", "threads", "youtube", "twitter"]

# Stands in for the real upscale step; argv[1] picks the behaviour.
FAKE_COMMAND = textwrap.dedent(
    """
    import argparse, shutil, subprocess, sys
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(__file__).with_name("ran.marker").write_text(args.mode)

    def encode(*extra):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.input, *extra, "-preset", "ultrafast", args.output], check=True)

    if args.mode == "ok":
        encode("-vf", "scale=720:1280", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy")
    elif args.mode == "exit":
        sys.exit(3)
    elif args.mode == "copy":
        shutil.copyfile(args.input, args.output)
    elif args.mode == "same_size":
        encode("-c:v", "libx264", "-crf", "30", "-c:a", "copy")
    elif args.mode == "stretched":
        encode("-vf", "scale=1280:1280", "-c:v", "libx264", "-c:a", "copy")
    elif args.mode == "short":
        encode("-vf", "scale=720:1280", "-t", "0.5", "-c:v", "libx264")
    elif args.mode == "silent":
        encode("-vf", "scale=720:1280", "-c:v", "libx264", "-an")
    elif args.mode == "sleep":
        import time
        time.sleep(30)
    """
)


async def review_times_out(**request: object) -> tuple[object, ...]:
    """Discord delivers the review but nobody answers before the deadline."""
    return ("timeout", None, request["text"], None, {"status": "timeout"})


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is required")
class PostApprovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._draft_dir = tempfile.TemporaryDirectory()
        cls.draft = Path(cls._draft_dir.name).resolve() / "draft.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=360x640:rate=24",
             "-f", "lavfi", "-i", "sine=sample_rate=48000", "-t", "1", "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.draft)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._draft_dir.cleanup()

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.script = self.root / "fake_upscale.py"
        self.script.write_text(FAKE_COMMAND, encoding="utf-8")
        self.marker = self.root / "ran.marker"
        set_env(self, {
            "discord_review_bot_token": "contract-fake",
            "discord_review_channel_id": "123",
            "discord_review_allowed_user_ids": "42",
        })

    def command(self, mode: str) -> list[str]:
        return [sys.executable, str(self.script), mode]

    def test_user_given_an_unusable_replacement_when_checked_then_it_is_refused(self) -> None:
        expectations = {
            "exit": "exited with code 3",
            "nothing": "did not create",
            "copy": "byte-identical",
            "same_size": "not higher resolution",
            "stretched": "aspect ratio",
            "short": "duration",
            "silent": "audio",
        }
        for mode, message in expectations.items():
            with self.subTest(mode=mode), self.assertRaisesRegex(PostApprovalError, message):
                replace_approved_video(str(self.draft), self.command(mode), self.root / "work")

    def test_user_given_a_hanging_command_when_the_time_limit_passes_then_it_is_stopped(self) -> None:
        with self.assertRaisesRegex(PostApprovalError, "longer than 1s"):
            replace_approved_video(str(self.draft), self.command("sleep"), self.root / "work", timeout_seconds=1)

    def run_publish(self, mode: str, review: str = "Accept") -> tuple[Path, dict[str, object] | None]:
        """Run the publish_review CLI with a scripted Discord click; return its dry-run dispatch, if any."""
        output = self.root / "out"
        output.mkdir()
        draft = output / "draft.mp4"
        shutil.copyfile(self.draft, draft)
        runtime_builder = functools.partial(
            build_runtime,
            prompt_engine=CaptionBoundary(),
            discord_review=DiscordHumanReviewService(output, feedback_process=ReviewTransportBoundary([review])),
        )
        argv = ["--media-type", "publish_review", "--media-path", str(draft), "--goal", "a short loop",
                "--output-dir", str(output), "--character", "kirby", "--dry-run-publish", "--execute"]
        for platform in PLATFORMS:
            argv += ["--platform", platform]
        argv += ["--post-approval-command", *self.command(mode)]
        with contextlib.redirect_stdout(io.StringIO()):
            app_main.main(argv, runtime_builder=runtime_builder)
        summary_path = next(output.rglob("publish_review_summary.json"), None)
        if summary_path is None:
            return output, None
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return output, summary["dependency_outputs"].get("dispatch-publish")

    def test_user_given_discord_approval_when_publishing_then_every_platform_gets_only_the_replacement(self) -> None:
        output, dispatch = self.run_publish("ok")

        assert dispatch is not None
        self.assertEqual(dispatch["status"], "dry_run")
        replacement = dispatch["media_paths"]
        self.assertEqual(len(replacement), 1)
        self.assertTrue(replacement[0].endswith("_upgraded.mp4"), replacement)
        self.assertEqual(set(dispatch["dispatch_plan"]), set(PLATFORMS))
        for platform in PLATFORMS:
            self.assertEqual(dispatch["dispatch_plan"][platform]["media_paths"], replacement, platform)
        for platform, variant in dispatch["delivery_variants"].items():
            self.assertNotIn(str(output / "draft.mp4"), variant["media_paths"], platform)

    def test_user_given_a_failing_replacement_when_approved_then_nothing_is_published(self) -> None:
        _, dispatch = self.run_publish("exit")

        self.assertIsNone(dispatch)
        self.assertTrue(self.marker.exists())

    def test_user_given_a_rejected_review_when_publishing_then_the_command_never_runs(self) -> None:
        _, dispatch = self.run_publish("ok", "Reject")

        self.assertIsNone(dispatch)
        self.assertFalse(self.marker.exists())

    def test_user_given_a_review_timeout_fallback_when_replacing_then_the_draft_is_never_published(self) -> None:
        review = DiscordHumanReviewService(self.root, feedback_process=review_times_out)
        tools = ToolRegistry()
        register_media_service_tools(tools, self.root)
        skills = AgentSocialSkills(tools, self.root, prompt_engine=CaptionBoundary(), discord_review=review)
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["ingest-media"],
            inputs={"review_scope": "final_video", "post_approval_command": self.command("ok")},
        )
        plan = ExecutionPlan(
            goal=GoalRequest(
                prompt="loop", media_type="publish_review", style="",
                constraints={"pre_video_review_failure_policy": "fallback_to_top"},
            ),
            workflow_name="publish_review_v1",
            nodes=[node],
        )
        draft = self.root / "draft.mp4"
        shutil.copyfile(self.draft, draft)
        state = RunState(goal={}, metadata={}, node_outputs={"ingest-media": {"media_paths": [str(draft)]}})

        result = skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.outputs["media_paths"], [])
        self.assertFalse(self.marker.exists())


class PostApprovalArgumentTests(unittest.TestCase):
    def test_user_given_another_media_type_when_the_command_is_set_then_it_is_refused(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--media-type", "text2video", "--goal", "x", "--post-approval-command", "run"])


if __name__ == "__main__":
    unittest.main()
