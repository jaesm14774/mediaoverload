from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agentic.runtime.editing import EditClip, EditPlan, EditPlanError, EditTransition
from agentic.runtime.registry import ToolRegistry
from agentic.skills.editing import EditingSkills
from agentic.tools.editing_adapter import EditRenderError, OpenCutEditAdapter


class EditPlanTests(unittest.TestCase):
    def test_rejects_unsafe_timeline_shapes(self) -> None:
        with self.assertRaises(EditPlanError):
            EditPlan(clips=(EditClip("/tmp/one.mp4"),), output_width=577).validate()
        with self.assertRaises(EditPlanError):
            EditPlan(
                clips=(EditClip("/tmp/one.mp4"), EditClip("/tmp/two.mp4")),
                transitions=(EditTransition("fade", 0.2), EditTransition("fade", 0.2)),
            ).validate()
        with self.assertRaises(EditPlanError):
            EditPlan(clips=(EditClip("/tmp/one.mp4", motion="freeform_ffmpeg"),)).validate()
        with self.assertRaises(EditPlanError):
            EditPlan(clips=(EditClip("/tmp/one.mp4"),), fps=float("nan")).validate()
        with self.assertRaises(EditPlanError):
            EditPlan.from_dict({"clips": None, "transitions": []})
        with self.assertRaises(EditPlanError):
            EditPlan.from_dict({"clips": [{"path": "/tmp/one.mp4"}], "audio_crossfade": "false"})

    def test_skill_keeps_outputs_under_configured_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            skills = EditingSkills(ToolRegistry(), Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "configured output root"):
                skills._resolve_output_path(
                    Path(temp_dir).parent / "escape.mp4",
                    Path(temp_dir) / "editing" / "compose" / "edited.mp4",
                )

    def test_adapter_rejects_unapproved_input_and_source_collision(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mp4"
            source.write_bytes(b"not a real video")
            outside = root.parent / "outside.mp4"
            outside.write_bytes(b"not a real video")
            adapter = OpenCutEditAdapter(output_root=root, input_roots=[root])
            with self.assertRaisesRegex(EditRenderError, "approved media roots"):
                adapter._validate_input_path(outside.resolve())
            with self.assertRaisesRegex(EditRenderError, "cannot overwrite source"):
                adapter._reject_artifact_collisions({source.resolve()}, {source.resolve()})

    def test_materialize_rejects_final_path_matching_original_source(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "original.mp4"
            original.write_bytes(b"original")
            candidate = root / "candidate.mp4"
            candidate.write_bytes(b"candidate")
            candidate_manifest = root / "candidate.edit_manifest.json"
            candidate_manifest.write_text(
                '{"sources":[{"path":"' + str(original).replace("\\", "\\\\") + '"}],'
                '"output":{"sha256":"candidate","probe":{}}}',
                encoding="utf-8",
            )
            adapter = OpenCutEditAdapter(output_root=root, input_roots=[root])

            with self.assertRaisesRegex(EditRenderError, "cannot overwrite source"):
                adapter.materialize_result(
                    {"video_path": str(candidate), "manifest_path": str(candidate_manifest)},
                    output_path=str(original),
                )

    def test_adapter_rejects_symlink_input_before_resolution(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mp4"
            source.write_bytes(b"not a real video")
            link = root / "link.mp4"
            try:
                link.symlink_to(source)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable in this environment")
            adapter = OpenCutEditAdapter(output_root=root, input_roots=[root])
            with self.assertRaisesRegex(EditRenderError, "symlink path"):
                adapter._validate_input_path(link)

if __name__ == "__main__":
    unittest.main()
