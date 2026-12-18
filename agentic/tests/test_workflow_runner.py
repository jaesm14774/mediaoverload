from __future__ import annotations

import unittest
import uuid
import shutil
from pathlib import Path
from types import SimpleNamespace

from agentic.runtime.contracts import ExecutionNode, ExecutionPlan, GoalRequest, RunState, SkillContext, SkillResult
from agentic.runtime.registry import SkillRegistry
from agentic.runtime.runner import WorkflowRunner
from agentic.skills.agent_primitives import AgentMediaSkills


class WorkflowRunnerTests(unittest.TestCase):
    def make_workspace_tempdir(self) -> Path:
        base_dir = Path(__file__).resolve().parents[2] / ".tmp-tests"
        base_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = base_dir / f"workflow-runner-{uuid.uuid4().hex}"
        temp_dir.mkdir()
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        return temp_dir

    def test_runner_converts_skill_exception_into_failed_result(self) -> None:
        """User Given a registered skill raises during execution When the workflow runs Then the node becomes an explicit failed result with the exception recorded."""
        registry = SkillRegistry()

        def broken_skill(context: SkillContext) -> SkillResult:
            raise RuntimeError("llm unavailable")

        registry.register("agent.goal.expand", broken_skill, "idea")
        runner = WorkflowRunner(skill_registry=registry)
        plan = ExecutionPlan(
            goal=GoalRequest(prompt="test prompt"),
            workflow_name="test_workflow",
            nodes=[ExecutionNode(node_id="idea-brief", skill_name="agent.goal.expand")],
        )

        result = runner.run(plan)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.records[0].status, "failed")
        self.assertIn("RuntimeError: llm unavailable", result.records[0].logs[0])

    def test_agent_media_asset_check_fails_when_required_assets_are_missing(self) -> None:
        """User Given a workflow whose model files are missing When the asset check runs Then it fails and names every missing file."""
        class FakeTools:
            @staticmethod
            def call(name: str, payload: dict[str, object]) -> dict[str, object]:
                del name, payload
                return {
                    "workflow_name": "minimax_h3_i2va",
                    "asset_status": [
                        {"asset": "minimax_h3_fl2va_pruned_fp8_Q4_0.gguf", "status": "missing", "action": "manual_setup"},
                        {"asset": "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", "status": "missing", "action": "manual_setup"},
                    ],
                }

        skills = AgentMediaSkills(FakeTools(), self.make_workspace_tempdir())
        context = SkillContext(
            plan=ExecutionPlan(
                goal=GoalRequest(prompt="kirby push-in shot"),
                workflow_name="text2img2video_v1",
                nodes=[],
            ),
            node=ExecutionNode(
                node_id="video-asset-check",
                skill_name="media.ensure_workflow",
                inputs={"workflow_name": "minimax_h3_i2va"},
            ),
            state=RunState(goal={}, metadata={}, node_outputs={}),
        )

        result = skills.ensure_workflow(context)

        self.assertEqual(result.status, "failed")
        self.assertIn("minimax_h3_fl2va_pruned_fp8_Q4_0.gguf", result.logs[0])
        self.assertIn("qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", result.logs[0])

    def test_collect_outputs_exposes_only_preferred_final_video_for_publish(self) -> None:
        final_video_path = r"C:\runs\merged_final.mp4"
        state = RunState(
            goal={},
            metadata={},
            node_outputs={
                "video-trim": {"video_path": final_video_path},
                "segment-video-01": {"video_path": r"C:\runs\segment_01.mp4"},
            },
        )
        skills = AgentMediaSkills(SimpleNamespace(), self.make_workspace_tempdir())
        context = SkillContext(
            plan=ExecutionPlan(goal=GoalRequest(prompt="publish long video"), workflow_name="longvideo", nodes=[]),
            node=ExecutionNode(
                node_id="collect-longvideo-outputs",
                skill_name="agent.output.collect",
                inputs={
                    "keys": ["video_path"],
                    "preferred_video_node": "video-trim",
                },
                depends_on=["video-trim", "segment-video-01"],
            ),
            state=state,
        )

        result = skills.collect_outputs(context)

        self.assertEqual(result.outputs["final_video_path"], [final_video_path])
        self.assertEqual(result.outputs["video_path"], [final_video_path])


if __name__ == "__main__":
    unittest.main()
