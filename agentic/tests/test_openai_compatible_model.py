from __future__ import annotations

import os
import time
import unittest
from unittest.mock import Mock, patch

from agentic.runtime.model_backends import (
    FallbackChatModel,
    ModelConfig,
    OpenRouterRotatingModel,
    ProviderRequestError,
)


class OpenAICompatibleModelTests(unittest.TestCase):
    def _response(self, content: str = "ok", status_code: int = 200, headers: dict | None = None) -> Mock:
        response = Mock(status_code=status_code, headers=headers or {})
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": content}}]}
        return response

    def test_openrouter_pool_exhaustion_reaches_auxiliary_fallback(self) -> None:
        with patch.dict(os.environ, {"open_router_token": "test-key"}, clear=False):
            primary = OpenRouterRotatingModel(
                ModelConfig(model_name="m1"),
                ["m1", "m2"],
                random_each_call=False,
            )
        with patch.object(
            primary._inner,
            "chat_completion_single_model",
            side_effect=ProviderRequestError("openrouter down"),
        ) as completion:
            auxiliary = Mock()
            auxiliary.chat_completion.return_value = "fallback-ok"
            chain = FallbackChatModel(primary, auxiliary)

            self.assertEqual(chain.chat_completion([]), "fallback-ok")

        self.assertEqual(completion.call_count, 2)
        self.assertEqual(auxiliary.chat_completion.call_count, 1)

    def test_fallback_chain_reserves_deadline_for_auxiliary_provider(self) -> None:
        primary = Mock()
        primary.chat_completion.side_effect = ProviderRequestError("primary timed out")
        auxiliary = Mock()
        auxiliary.chat_completion.return_value = "fallback-ok"

        chain = FallbackChatModel(primary, auxiliary)
        deadline = time.monotonic() + 60

        self.assertEqual(chain.chat_completion([], _deadline=deadline), "fallback-ok")
        primary_deadline = primary.chat_completion.call_args.kwargs["_deadline"]
        auxiliary_deadline = auxiliary.chat_completion.call_args.kwargs["_deadline"]
        self.assertLess(primary_deadline, deadline)
        self.assertLessEqual(auxiliary_deadline, deadline)
        self.assertGreater(auxiliary_deadline, primary_deadline)


if __name__ == "__main__":
    unittest.main()
