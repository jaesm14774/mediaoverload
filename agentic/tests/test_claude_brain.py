"""User scenarios for running the pipeline with Claude Code as the LLM."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic.runtime.claude_brain import (
    BRAIN_DIR_ENV,
    pending_sequences,
    response_path,
)
from agentic.runtime.llm_client import PromptClient

SCHEMA = {
    "type": "object",
    "properties": {"caption": {"type": "string"}},
    "required": ["caption"],
}


def _operator(directory: Path, answers: list[str], served: list[Path]) -> threading.Thread:
    """The person (Claude Code) on the other side of the files."""

    def serve() -> None:
        remaining = list(answers)
        deadline = time.monotonic() + 20
        while remaining and time.monotonic() < deadline:
            pending = pending_sequences(directory)
            if pending:
                seq = pending[0]
                served.append(directory / f"{seq:04d}.request.md")
                response_path(directory, seq).write_text(remaining.pop(0), encoding="utf-8")
            time.sleep(0.05)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread


class ClaudeBrainScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name) / "brain"
        self.addCleanup(self._tmp.cleanup)
        env = patch.dict(os.environ, {BRAIN_DIR_ENV: str(self.directory)})
        env.start()
        self.addCleanup(env.stop)

    def _ask(self) -> dict:
        client = PromptClient(mode="llm")
        return client.generate_json(
            client.require_manager(),
            "You write captions.",
            "Caption this news: typhoon day off.",
            "caption_payload",
            SCHEMA,
        )

    def test_user_sees_an_invalid_answer_rejected_and_asked_again(self) -> None:
        """User: Given a run served by Claude that first answers in prose instead of JSON, When the pipeline validates it,
        Then the whole prompt is on disk for Claude, Claude is asked again as a provider retry would, and the valid second answer is used."""
        served: list[Path] = []
        operator = _operator(
            self.directory,
            ['Sure! Here is the caption you asked for.', '{"caption": "fixed"}'],
            served,
        )

        result = self._ask()
        operator.join(timeout=5)

        self.assertEqual(result["caption"], "fixed")
        self.assertEqual(len(served), 2)
        first_prompt = served[0].read_text(encoding="utf-8")
        self.assertIn("You write captions.", first_prompt)
        self.assertIn("typhoon day off", first_prompt)
        self.assertIn("attempt: 2 of", served[1].read_text(encoding="utf-8"))
        self.assertNotIn("Sure! Here is", served[1].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
