"""OpenRouter model-pool rotation through the real HTTP adapter and a local TLS endpoint."""

import json

from agentic.runtime.model_backends import ModelConfig, OpenRouterRotatingModel
from test_provider_http_contract import completion, endpoint, tls_files  # noqa: F401


def test_user_given_the_first_pool_model_answers_unusable_output_when_the_pool_is_asked_then_the_next_model_answers(
    endpoint, monkeypatch  # noqa: F811
):
    """User Given the first OpenRouter pool model returns output the caller's validator rejects When the pool is asked Then the next model's valid answer is returned instead of failing."""
    monkeypatch.setenv("open_router_token", "test-openrouter-key")
    endpoint.responses.put((200, completion("<pad>"), {}))
    endpoint.responses.put((200, completion('{"ok":true}'), {}))
    model = OpenRouterRotatingModel(ModelConfig(model_name="m1"), ["m1", "m2"], random_each_call=False, base_url=endpoint.url)

    result = model.chat_completion(
        messages=[{"role": "user", "content": "Return JSON."}],
        _response_validator=json.loads,
    )

    assert result == '{"ok":true}'
    assert [request["payload"]["model"] for request in endpoint.requests] == ["m1", "m2"]
