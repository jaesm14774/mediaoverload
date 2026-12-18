from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agentic.runtime.reference_video import ReferenceVideoAnalyzer, ReferenceVideoError
from agentic.runtime.reference_video import format_reference_video_directive


class ReferenceVideoTests(unittest.TestCase):
    def test_reference_analyzer_writes_structural_brief_and_visual_evidence(self) -> None:
        """User Given a local reference clip When it is analysed Then keyframes, a contact sheet and a brief are written, and the directive never leaks the source path."""
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg and ffprobe are required for the reference-video evidence test")
        with tempfile.TemporaryDirectory(prefix="mediaoverload-reference-test-") as temp_dir:
            root = Path(temp_dir)
            source = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=orange:s=320x180:r=12:d=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-y",
                    str(source),
                ],
                check=True,
                timeout=60,
            )
            brief = ReferenceVideoAnalyzer().analyze(str(source), output_root=root / "output", max_keyframes=4)

            self.assertEqual(len(brief["keyframes"]), 4)
            self.assertTrue(Path(brief["contact_sheet_path"]).is_file())
            self.assertTrue(Path(brief["brief_path"]).is_file())
            self.assertNotIn(str(source), format_reference_video_directive(brief))

    def test_url_reference_fails_explicitly_without_downloader(self) -> None:
        analyzer = ReferenceVideoAnalyzer(yt_dlp="missing-yt-dlp-for-test")
        with self.assertRaisesRegex(ReferenceVideoError, "yt-dlp"):
            analyzer.analyze(
                "https://www.youtube.com/watch?v=example",
                output_root=Path(tempfile.gettempdir()) / "mediaoverload-reference-url-test",
            )


if __name__ == "__main__":
    unittest.main()
