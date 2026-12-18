from __future__ import annotations

import time
import unittest

from agentic.runtime.model_backends import FallbackChatModel, ProviderRequestError


class _Provider:
    """A chat provider at the network boundary that keeps the deadline it was given."""

    def __init__(self, answer: str | None) -> None:
        self.answer = answer
        self.deadline: float | None = None

    def chat_completion(self, messages, **kwargs):
        self.deadline = kwargs.get("_deadline")
        if self.answer is None:
            raise ProviderRequestError("primary timed out")
        return self.answer


class FallbackDeadlineTests(unittest.TestCase):
    def test_user_given_a_primary_that_times_out_when_the_chain_falls_back_then_the_fallback_still_has_time_to_answer(self) -> None:
        """User Given a primary provider that times out When the chain falls back Then the primary was given less than the whole deadline, so the fallback still has time to answer."""
        primary, auxiliary = _Provider(None), _Provider("fallback-ok")
        deadline = time.monotonic() + 60

        self.assertEqual(FallbackChatModel(primary, auxiliary).chat_completion([], _deadline=deadline), "fallback-ok")
        self.assertLess(primary.deadline, deadline)
        self.assertLessEqual(auxiliary.deadline, deadline)
        self.assertGreater(auxiliary.deadline, primary.deadline)


if __name__ == "__main__":
    unittest.main()
