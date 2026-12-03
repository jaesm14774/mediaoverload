from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic.app import main as app_main
from agentic.app.cli import parse_args
from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext
from agentic.runtime.llm_engine import LLMPromptEngine
from agentic.runtime.post_approval import PostApprovalError, replace_approved_video
from agentic.runtime.registry import ToolRegistry
from agentic.skills.agent_social import AgentSocialSkills
from agentic.tools.context_services import DiscordHumanReviewService
from agentic.tools.social_services import SocialServiceTools

PLATFORMS = ["instagram_graph", "facebook", "threads", "youtube", "twitter", "facebook_profile"]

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
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.input, *extra, args.output], check=True)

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


def approved_decision(**request: object) -> SimpleNamespace:
    return SimpleNamespace(
        review_mode="discord",
        status="approved",
        selected_paths=request["media_paths"],
        reviewer="creator",
        session_id="review-1",
        session_path="",
        edited_text="Approved caption\n\n#kirby",
        edit_requested=False,
        delivery={"status": "sent"},
    )


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is required")
class PostApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.script = self.root / "fake_upscale.py"
        self.script.write_text(FAKE_COMMAND, encoding="utf-8")
        self.marker = self.root / "ran.marker"
        self.draft = self.root / "draft.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=360x640:rate=24",
             "-f", "lavfi", "-i", "sine=sample_rate=48000", "-t", "3", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-c:a", "aac", str(self.draft)],
            check=True,
        )

    def command(self, mode: str) -> list[str]:
        return [sys.executable, str(self.script), mode]

    def test_user_given_an_approved_draft_when_upscaled_then_both_files_are_recorded(self) -> None:
        evidence = replace_approved_video(str(self.draft), self.command("ok"), self.root / "work")

        self.assertEqual(evidence["approved_path"], str(self.draft))
        self.assertNotEqual(evidence["replacement_path"], str(self.draft))
        self.assertNotEqual(evidence["replacement_sha256"], evidence["approved_sha256"])
        self.assertEqual(
            (evidence["replacement_probe"]["width"], evidence["replacement_probe"]["height"]), (720, 1280)
        )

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

    def run_publish(self, mode: str, decision=approved_decision) -> tuple[Path, list[dict[str, object]]]:
        output = self.root / "out"
        output.mkdir()
        draft = output / "draft.mp4"
        shutil.copyfile(self.draft, draft)
        dispatched: list[dict[str, object]] = []
        real_publish = SocialServiceTools.publish_social

        def record_publish(service, payload):
            self.assertTrue(payload["dry_run"])
            result = real_publish(service, payload)
            dispatched.append({"payload": payload, "result": result})
            return result

        argv = ["--media-type", "publish_review", "--media-path", str(draft), "--goal", "a short loop",
                "--output-dir", str(output), "--character", "kirby", "--dry-run-publish", "--execute"]
        for platform in PLATFORMS:
            argv += ["--platform", platform]
        argv += ["--post-approval-command", *self.command(mode)]
        with patch.object(app_main, "load_dotenv"), patch.object(
            DiscordHumanReviewService, "review_candidates", lambda service, **request: decision(**request)
        ), patch.object(
            LLMPromptEngine, "prepare_publish_caption",
            lambda *args, **kwargs: {"caption": "Draft", "hashtags": "#kirby"},
        ), patch.object(SocialServiceTools, "publish_social", record_publish), contextlib.redirect_stdout(io.StringIO()):
            app_main.main(argv)
        return output, dispatched

    def test_user_given_discord_approval_when_publishing_then_every_platform_gets_only_the_replacement(self) -> None:
        output, dispatched = self.run_publish("ok")

        self.assertEqual(len(dispatched), 1)
        replacement = dispatched[0]["payload"]["media_paths"]
        self.assertEqual(len(replacement), 1)
        self.assertTrue(replacement[0].endswith("_upgraded.mp4"), replacement)
        plan = dispatched[0]["result"]["dispatch_plan"]
        self.assertEqual(set(plan), set(PLATFORMS))
        for platform in PLATFORMS:
            self.assertEqual(plan[platform]["media_paths"], replacement, platform)
        variants = dispatched[0]["payload"]["delivery_variants"]
        for platform, variant in variants.items():
            self.assertNotIn(str(output / "draft.mp4"), variant["media_paths"], platform)
        summary_path = next(output.rglob("publish_review_summary.json"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        evidence = summary["dependency_outputs"]["review-select"]["post_approval"]
        self.assertEqual(evidence["replacement_path"], replacement[0])
        self.assertEqual(len(evidence["approved_sha256"]), 64)
        self.assertEqual(len(evidence["replacement_sha256"]), 64)

    def test_user_given_a_failing_replacement_when_approved_then_nothing_is_published(self) -> None:
        for mode in ("exit", "same_size"):
            with self.subTest(mode=mode):
                shutil.rmtree(self.root / "out", ignore_errors=True)
                _, dispatched = self.run_publish(mode)
                self.assertEqual(dispatched, [])
                self.assertTrue(self.marker.exists())

    def test_user_given_a_rejected_review_when_publishing_then_the_command_never_runs(self) -> None:
        def rejected(**request):
            decision = approved_decision(**request)
            decision.status = "rejected"
            decision.selected_paths = []
            return decision

        _, dispatched = self.run_publish("ok", rejected)

        self.assertEqual(dispatched, [])
        self.assertFalse(self.marker.exists())

    def select_directly(self, constraints: dict[str, object], decision):
        skills = AgentSocialSkills(ToolRegistry(), self.root, prompt_engine=LLMPromptEngine.__new__(LLMPromptEngine))
        node = ExecutionNode(
            node_id="review-select",
            skill_name="review.assets.select",
            depends_on=["ingest-media"],
            inputs={"review_scope": "final_video", "post_approval_command": self.command("ok")},
        )
        plan = ExecutionPlan(
            goal=GoalRequest(prompt="loop", media_type="publish_review", style="", constraints=constraints),
            workflow_name="publish_review_v1",
            nodes=[node],
        )
        state = RunState(goal={}, metadata={}, node_outputs={"ingest-media": {"media_paths": [str(self.draft)]}})
        with patch.object(
            skills.prompt_engine, "prepare_publish_caption", return_value={"caption": "Draft", "hashtags": ""}
        ), patch.object(skills, "_visual_evidence_paths", return_value=[]), patch.object(
            skills.discord_review, "review_candidates", side_effect=lambda **request: decision(**request)
        ):
            return skills.select_best_assets(SkillContext(plan=plan, node=node, state=state))

    def test_user_given_a_review_timeout_fallback_when_replacing_then_the_draft_is_never_published(self) -> None:
        def timed_out(**request):
            decision = approved_decision(**request)
            decision.status = "failed"
            decision.selected_paths = []
            return decision

        result = self.select_directly({"pre_video_review_failure_policy": "fallback_to_top"}, timed_out)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.outputs["media_paths"], [])
        self.assertFalse(self.marker.exists())


class PostApprovalArgumentTests(unittest.TestCase):
    def test_user_given_paths_with_spaces_when_parsed_then_each_argument_is_kept(self) -> None:
        args = parse_args(["--media-type", "publish_review", "--goal", "x",
                           "--post-approval-command", "C:\\Program Files\\py.exe", "C:\\a b\\run.py"])

        self.assertEqual(args.post_approval_command, ["C:\\Program Files\\py.exe", "C:\\a b\\run.py"])

    def test_user_given_another_media_type_when_the_command_is_set_then_it_is_refused(self) -> None:
        for argv in (
            ["--media-type", "text2video", "--goal", "x"],
            ["--media-type", "long_video", "--serial-mode", "--series-id", "s", "--goal", "x"],
        ):
            stderr = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                parse_args([*argv, "--post-approval-command", "run"])


if __name__ == "__main__":
    unittest.main()
