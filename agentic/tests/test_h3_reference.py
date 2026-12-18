from __future__ import annotations

import unittest

from agentic.h3_reference import normalize_reference_manifest


class H3ReferenceTests(unittest.TestCase):
    def test_rejects_reference_audio(self) -> None:
        with self.assertRaisesRegex(ValueError, "Reference audio"):
            normalize_reference_manifest([{"path": "voice.wav", "type": "audio"}])

    def test_rejects_audio_extension_without_declared_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "type=image or type=video"):
            normalize_reference_manifest([{"path": "voice.wav"}])


if __name__ == "__main__":
    unittest.main()
