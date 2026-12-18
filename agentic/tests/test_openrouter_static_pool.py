from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from agentic.runtime.model_backends import (
    ModelConfig,
    OpenRouterRotatingModel,
)


class OpenRouterStaticPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._api_key_patch = patch.dict(
            os.environ,
            {
                "open_router_token": "test-openrouter-key",
                "OPENROUTER_API_KEY": "test-openrouter-key",
                "OPENROUTER_API_TOKEN": "test-openrouter-key",
            },
        )
        self._api_key_patch.start()
        self.addCleanup(self._api_key_patch.stop)

    def test_rotating_adapter_moves_to_next_model_on_invalid_validated_output(self) -> None:
        """User Given the first pool model answers with output the caller's validator rejects When the pool is asked Then the next model's valid answer is returned instead of failing."""
        model = OpenRouterRotatingModel(
            ModelConfig(model_name="m1"),
            ["m1", "m2"],
            random_each_call=False,
        )

        def fake_completion(model_name: str, *args: object, **kwargs: object) -> str:
            del args
            response = "<pad>" if model_name == "m1" else '{"ok":true}'
            validator = kwargs.get("_response_validator")
            if callable(validator):
                try:
                    validator(response)
                except Exception as exc:
                    from agentic.runtime.model_backends import ProviderRequestError

                    raise ProviderRequestError(str(exc)) from exc
            return response

        with patch.object(model._inner, "chat_completion_single_model", side_effect=fake_completion):
            result = model.chat_completion(
                messages=[{"role": "user", "content": "Return JSON."}],
                _response_validator=json.loads,
            )

        self.assertEqual(result, '{"ok":true}')


if __name__ == "__main__":
    unittest.main()
