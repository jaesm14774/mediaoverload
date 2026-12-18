from __future__ import annotations

import base64
import json
import os
import random
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv


MAX_PROVIDER_RETRIES = 5
MAX_OPENROUTER_MODELS_PER_CALL = 5
MAX_IMAGE_BYTES = 25 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
OPENAI_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
ATTEMPT_DIAGNOSTIC_FIELDS = frozenset(
    {"provider", "model", "duration_seconds", "request_count", "status", "tokens", "error_type", "error"}
)
ATTEMPT_ERROR_CHARS = 300


def _llm_attempt_record(
    model: Any,
    *,
    started_at: float,
    status: str,
    model_name: str | None = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    config = getattr(model, "config", None)
    name = str(
        model_name
        or getattr(model, "last_attempt_model", "")
        or getattr(model, "last_success_model", "")
        or getattr(config, "model_name", "")
    ).strip()
    record: dict[str, Any] = {
        "provider": str(getattr(model, "provider_name", "") or type(model).__name__),
        "model": name,
        "duration_seconds": round(max(0.0, time.monotonic() - started_at), 6),
        "status": status,
    }
    request_count = getattr(model, "last_request_attempts", None)
    if isinstance(request_count, int) and not isinstance(request_count, bool):
        record["request_count"] = request_count
    tokens = getattr(model, "last_token_usage", None)
    if isinstance(tokens, dict) and tokens:
        record["tokens"] = dict(tokens)
    if error is not None:
        record["error_type"] = type(error).__name__
        record["error"] = str(error)[:ATTEMPT_ERROR_CHARS]
    return record


def _attempt_records_for_model(
    model: Any,
    *,
    started_at: float,
    status: str,
    error: Exception | None = None,
) -> list[dict[str, Any]]:
    recorded = getattr(model, "last_attempts", None)
    if isinstance(recorded, list) and recorded:
        return [
            {
                key: attempt[key]
                for key in ATTEMPT_DIAGNOSTIC_FIELDS
                if key in attempt
            }
            for attempt in recorded
            if isinstance(attempt, dict)
        ]
    return [_llm_attempt_record(model, started_at=started_at, status=status, error=error)]
DEFAULT_STATIC_MODEL_POOLS = {
    "text": [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3.5-lightning:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "baidu/ernie-5.5-flash-preview:free",
        "particle-ai/particle-1:free",
        "nvidia/nemotron-3.5-super-vl:free",
    ],
    "vision": [
        "google/gemma-4-26b-a4b-it:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    ],
}
# How each pool model is called: structured sends response_format for ordinary
# JSON requests; prompt_only relies on the prompt plus the shared fence/fragment
# JSON parser; reasoning_off disables hidden reasoning that would otherwise
# consume the answer budget.
DEFAULT_STATIC_MODEL_MODES = {
    "nvidia/nemotron-3-ultra-550b-a55b:free": "structured",
    "nvidia/nemotron-3.5-lightning:free": "prompt_only",
    "google/gemma-4-26b-a4b-it:free": "structured",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": "reasoning_off",
    "baidu/ernie-5.5-flash-preview:free": "structured",
    "particle-ai/particle-1:free": "structured",
    "nvidia/nemotron-3.5-super-vl:free": "structured",
}

_MODEL_SEQUENCE_ACTIVE: ContextVar[bool] = ContextVar(
    "mediaoverload_model_sequence_active", default=False
)
_MODEL_SEQUENCE_PREFERRED_MODEL: ContextVar[str] = ContextVar(
    "mediaoverload_model_sequence_preferred_model", default=""
)


def scoped_model_sequence(function):
    """Keep related creative stages on one successful model without shared state."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        active_token = _MODEL_SEQUENCE_ACTIVE.set(True)
        model_token = _MODEL_SEQUENCE_PREFERRED_MODEL.set("")
        try:
            return function(*args, **kwargs)
        finally:
            _MODEL_SEQUENCE_PREFERRED_MODEL.reset(model_token)
            _MODEL_SEQUENCE_ACTIVE.reset(active_token)

    return wrapped


def _remember_sequence_model(model_id: str) -> None:
    if _MODEL_SEQUENCE_ACTIVE.get() and model_id:
        _MODEL_SEQUENCE_PREFERRED_MODEL.set(model_id)


def _load_project_env() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    for env_path in (repo_root / "media_overload.env", repo_root / ".env"):
        if env_path.exists():
            load_dotenv(env_path, override=False)


def static_openrouter_models(modality: str) -> list[str]:
    normalized = "vision" if modality.lower() in {"vision", "image", "multimodal"} else "text"
    return list(DEFAULT_STATIC_MODEL_POOLS[normalized])


@dataclass(slots=True)
class ModelConfig:
    model_name: str
    temperature: float = 0.3
    max_tokens: int | None = None
    reasoning_effort: str | None = None


class ChatModel(Protocol):
    def chat_completion(self, messages: list[dict], images: list[str] | None = None, **kwargs) -> str: ...


class ProviderRequestError(RuntimeError):
    """A provider request or provider response failed and may be retried/fallbacked."""


class ProviderConfigurationError(ValueError):
    """The local request or provider configuration is invalid."""


def _configured_timeout(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name, str(default)).strip()
    try:
        return max(0.1, float(raw))
    except (TypeError, ValueError):
        return max(0.1, float(default))


def _remaining_deadline(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = float(deadline) - time.monotonic()
    if remaining <= 0.1:
        raise ProviderRequestError("LLM provider total timeout exceeded before the next request.")
    return remaining


def _image_cache_for_call(value: Any = None) -> dict[str, str]:
    return value if isinstance(value, dict) else {}


def _take_image_cache(
    images: list[str] | None,
    options: dict[str, Any],
) -> dict[str, str] | None:
    supplied_cache = options.pop("_encoded_image_cache", None)
    return _image_cache_for_call(supplied_cache) if images else None


class FallbackChatModel:
    """Try the primary model, then configured auxiliary models in order."""

    def __init__(self, primary: ChatModel, fallback: ChatModel | None = None, *additional: ChatModel) -> None:
        models = [primary]
        if fallback is not None:
            models.append(fallback)
        models.extend(additional)
        self._models = models
        self._primary = models[0]
        self.last_success_model: str = ""
        self.last_attempt_model: str = ""
        self.last_attempts: list[dict[str, Any]] = []

    def chat_completion(
        self,
        messages: list[dict],
        images: list[str] | None = None,
        *,
        _deadline: float | None = None,
        **kwargs,
    ) -> str:
        errors: list[str] = []
        self.last_attempts = []
        encoded_image_cache = _take_image_cache(images, kwargs)
        models = list(self._models)
        preferred_model_id = _MODEL_SEQUENCE_PREFERRED_MODEL.get()
        if _MODEL_SEQUENCE_ACTIVE.get() and preferred_model_id:
            preferred_model = next(
                (model for model in models if self._model_id(model) == preferred_model_id),
                None,
            )
            if preferred_model is not None:
                models.remove(preferred_model)
                models.insert(0, preferred_model)
        for index, model in enumerate(models):
            if _deadline is not None and time.monotonic() >= _deadline:
                raise ProviderRequestError("LLM provider fallback chain exceeded its total timeout.")
            self.last_attempt_model = self._model_id(model)
            attempt_deadline = _deadline
            if _deadline is not None:
                # Reserve an equal share of the remaining chain budget for
                # every provider still available.  Without this slice, an
                # OpenRouter pool can consume the entire deadline before
                # Gemini/Groq ever gets a chance to run.
                remaining = _deadline - time.monotonic()
                providers_left = max(1, len(self._models) - index)
                attempt_deadline = time.monotonic() + (remaining / providers_left)
                attempt_deadline = min(attempt_deadline, _deadline)
            started_at = time.monotonic()
            try:
                result = model.chat_completion(
                    messages,
                    images=images,
                    _deadline=attempt_deadline,
                    **_provider_call_options(
                        model,
                        kwargs,
                        encoded_image_cache,
                    ),
                )
                self.last_attempts.extend(
                    _attempt_records_for_model(
                        model,
                        started_at=started_at,
                        status="success",
                    )
                )
                self.last_success_model = self._model_id(model)
                _remember_sequence_model(self.last_success_model)
                return result
            except ProviderRequestError as exc:
                self.last_attempts.extend(
                    _attempt_records_for_model(
                        model,
                        started_at=started_at,
                        status="failed",
                        error=exc,
                    )
                )
                errors.append(f"{self.last_attempt_model or type(model).__name__}: {type(exc).__name__}: {exc}")
            except (requests.RequestException, TimeoutError, ConnectionError) as exc:
                self.last_attempts.extend(
                    _attempt_records_for_model(
                        model,
                        started_at=started_at,
                        status="failed",
                        error=exc,
                    )
                )
                errors.append(f"{self.last_attempt_model or type(model).__name__}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                self.last_attempts.extend(
                    _attempt_records_for_model(
                        model,
                        started_at=started_at,
                        status="failed",
                        error=exc,
                    )
                )
                raise
        raise ProviderRequestError("All configured LLM providers failed: " + " | ".join(errors))

    @staticmethod
    def _model_id(model: Any) -> str:
        for attribute in ("last_success_model", "last_attempt_model"):
            raw_value = getattr(model, attribute, "")
            if isinstance(raw_value, str) and raw_value.strip():
                return raw_value.strip()
        config = getattr(model, "config", None)
        raw_model_name = getattr(config, "model_name", "")
        return raw_model_name.strip() if isinstance(raw_model_name, str) else ""


OPENAI_COMPATIBLE_PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": ("OPENAI_API_KEY",),
        "text_model": "gpt-6-luna",
        "vision_model": "gpt-6-luna",
        "supports_vision": True,
        "supports_response_format": True,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": ("GEMINI_API_KEY", "gemini_api_token"),
        "text_model": "gemini-3.5-flash-lite",
        "vision_model": "gemini-3.5-flash-lite",
        "supports_vision": True,
        "supports_response_format": True,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": ("GROQ_API_KEY",),
        "text_model": "qwen/qwen3.8-27b",
        "vision_model": "qwen/qwen3.8-27b",
        "supports_vision": True,
        # llama-3.3-70b-versatile accepts JSON prompting but rejects the
        # OpenAI `json_schema` response format with HTTP 400.  Omit the
        # structured-output parameter and keep the existing JSON validator.
        "supports_response_format": False,
    },
    # Experiential gateway: the free plan shares 1M tokens/day across GPT-6
    # Luna, DeepSeek V4.1 Flash and Clef.  Luna reasons before it answers and
    # that reasoning counts against any output cap, so no `max_tokens` is set.
    # Vision and `json_schema` stay off until verified against the live gateway.
    "experiential": {
        "base_url": "https://api.experientiallabs.ai/v1",
        "api_key_env": ("EXPERIENTIAL_API_KEY",),
        "text_model": "gpt-6-luna",
        "vision_model": "",
        "supports_vision": False,
        "supports_response_format": False,
    },
    # Free-tier providers below are text-only and omit the JSON-schema
    # parameter until it is verified against their live endpoints; the shared
    # JSON validator and repair loop remain the portable structured path.
    "cloudflare": {
        "base_url": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "base_url_env": {"account_id": "CLOUDFLARE_ACCOUNT_ID"},
        "api_key_env": ("CLOUDFLARE_API_TOKEN",),
        "text_model": "@cf/openai/gpt-oss-120b",
        "vision_model": "",
        "supports_vision": False,
        "supports_response_format": False,
        # Workers AI defaults to 256 output tokens, which this reasoning model
        # spends entirely on reasoning before it writes any answer.
        "max_tokens": 16384,
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": ("NVIDIA_API_KEY",),
        "text_model": "deepseek-ai/deepseek-v4.1-flash",
        "vision_model": "",
        "supports_vision": False,
        "supports_response_format": False,
    },
    # AMD Radeon Cloud Token Factory (China site only).  Model ids are the
    # catalog names; `GET /v1/models` lists what the key can call.
    "amd": {
        "base_url": "https://developer.amd.com.cn/radeon/api/v1",
        "api_key_env": ("RADEON_API_KEY",),
        "text_model": "DeepSeek-V4-Flash",
        "vision_model": "",
        "supports_vision": False,
        "supports_response_format": False,
    },
}


def provider_spec(provider: str) -> dict[str, Any]:
    normalized = str(provider or "").strip().lower()
    try:
        return OPENAI_COMPATIBLE_PROVIDER_SPECS[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported OpenAI-compatible provider: {provider}") from exc


def provider_default_model(provider: str, modality: str = "text") -> str:
    spec = provider_spec(provider)
    key = "vision_model" if modality.lower() in {"vision", "image", "multimodal"} else "text_model"
    return str(spec.get(key) or "").strip()


def provider_credentials_present(provider: str) -> bool:
    _load_project_env()
    spec = provider_spec(provider)
    url_settings = spec.get("base_url_env", {}).values()
    return any(bool(os.environ.get(name, "").strip()) for name in spec["api_key_env"]) and all(
        bool(os.environ.get(name, "").strip()) for name in url_settings
    )


def _provider_base_url(spec: dict[str, Any]) -> str:
    """Fill account-scoped placeholders from the environment, rejecting values
    that could change the request path (and so where the API token is sent)."""
    _load_project_env()
    values: dict[str, str] = {}
    for placeholder, env_name in spec.get("base_url_env", {}).items():
        value = os.environ.get(env_name, "").strip()
        if not value:
            raise ProviderConfigurationError(f"Set {env_name} to use this provider.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ProviderConfigurationError(f"{env_name} may only contain letters, digits, '-' and '_'.")
        values[placeholder] = value
    return str(spec["base_url"]).format(**values)


def _openai_reasoning_effort(configured: str | None) -> str:
    raw_effort = configured or os.environ.get("AGENTIC_REASONING_EFFORT", "xhigh")
    effort = str(raw_effort).strip().lower() or "xhigh"
    if effort not in OPENAI_REASONING_EFFORTS:
        options = ", ".join(sorted(OPENAI_REASONING_EFFORTS))
        raise ProviderConfigurationError(
            f"Unsupported OpenAI reasoning effort {effort!r}. Choose one of: {options}."
        )
    return effort


class OpenAICompatibleModel:
    """Small OpenAI Chat Completions adapter shared by cloud providers.

    Providers only need to supply a base URL, an environment-variable key list,
    and a model id. The request/response contract remains the same for
    OpenAI, OpenRouter, Gemini, Groq, and Experiential.
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        provider_name: str,
        base_url: str,
        api_key_env: tuple[str, ...] | list[str],
        default_headers: dict[str, str] | None = None,
        supports_vision: bool = True,
        supports_response_format: bool = True,
    ) -> None:
        _load_project_env()
        self.config = config
        self.provider_name = str(provider_name).strip().lower()
        self.reasoning_effort = (
            _openai_reasoning_effort(config.reasoning_effort) if self.provider_name == "openai" else None
        )
        self.api_key_env = tuple(api_key_env)
        self.api_key = next(
            (os.environ.get(name, "").strip() for name in self.api_key_env if os.environ.get(name, "").strip()),
            "",
        )
        if not self.api_key:
            names = ", ".join(self.api_key_env)
            raise ProviderConfigurationError(f"{self.provider_name} API key not found. Set one of: {names}.")
        self.base_url = self._resolve_endpoint(base_url)
        self.headers = {
            key: value
            for key, value in (default_headers or {}).items()
            if key.lower() not in {"authorization", "content-type"}
        }
        # Authentication and content type are owned by this adapter. Provider
        # metadata may add headers, but cannot redirect or de-authenticate it.
        self.headers["Authorization"] = f"Bearer {self.api_key}"
        self.headers["Content-Type"] = "application/json"
        self.supports_vision = bool(supports_vision)
        self.supports_response_format = bool(supports_response_format)
        self.last_success_model: str = ""
        self.last_attempt_model: str = ""
        self.last_request_attempts = 0
        self.last_attempts: list[dict[str, Any]] = []
        self.last_token_usage: dict[str, int] = {}

    @classmethod
    def from_provider(cls, provider: str, config: ModelConfig) -> "OpenAICompatibleModel":
        normalized = str(provider or "").strip().lower()
        spec = provider_spec(normalized)
        if config.max_tokens is None and spec.get("max_tokens"):
            config = replace(config, max_tokens=int(spec["max_tokens"]))
        return cls(
            config,
            provider_name=normalized,
            base_url=_provider_base_url(spec),
            api_key_env=tuple(spec["api_key_env"]),
            supports_vision=bool(spec.get("supports_vision", True)),
            supports_response_format=bool(spec.get("supports_response_format", True)),
        )

    @staticmethod
    def _resolve_endpoint(base_url: str) -> str:
        endpoint = str(base_url or "").rstrip("/")
        parsed = urlparse(endpoint)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ProviderConfigurationError("OpenAI-compatible provider endpoint must use HTTPS.")
        if endpoint.endswith("/chat/completions"):
            return endpoint
        return f"{endpoint}/chat/completions"

    def chat_completion_single_model(
        self,
        model_name: str,
        messages: list[dict],
        images: list[str] | None = None,
        max_retries: int = 3,
        initial_retry_delay: float = 1.0,
        request_timeout: float | None = None,
        _deadline: float | None = None,
        **kwargs: object,
    ) -> str:
        self.last_request_attempts = 0
        self.last_token_usage = {}
        response_validator = kwargs.pop("_response_validator", None)
        encoded_image_cache = _take_image_cache(images, kwargs)
        payload = self._build_chat_payload(
            model_name,
            messages,
            images,
            encoded_image_cache,
            kwargs,
        )
        self.last_attempt_model = model_name
        attempt_limit = min(MAX_PROVIDER_RETRIES, max(1, int(max_retries)))
        last_error: Exception | None = None
        base_messages = payload["messages"]
        for attempt in range(attempt_limit):
            self.last_request_attempts += 1
            text, error, response, failure_stage = self._chat_completion_attempt(
                model_name=model_name,
                payload=payload,
                response_validator=response_validator,
                request_timeout=request_timeout,
                deadline=_deadline,
            )
            if error is None:
                self.last_success_model = model_name
                return text or ""
            last_error = error
            if failure_stage == "request" and not self._is_retryable_error(error):
                break
            if attempt >= attempt_limit - 1:
                break
            if failure_stage == "validation":
                # Resending the same request repeats the same mistake; show the
                # model its rejected answer and why, replacing any earlier note.
                payload["messages"] = [
                    *base_messages,
                    {"role": "assistant", "content": text or ""},
                    {
                        "role": "user",
                        "content": (
                            f"That answer was rejected: {error}. "
                            "Return the corrected answer only, in the same format."
                        ),
                    },
                ]
            self._wait_before_retry(
                response,
                attempt,
                initial_retry_delay,
                _deadline,
            )
        detail = self._provider_error_detail(last_error)
        raise ProviderRequestError(
            f"{self.provider_name} API call failed for model {model_name!r} after {attempt_limit} attempts: {last_error}{detail}"
        )

    def _build_chat_payload(
        self,
        model_name: str,
        messages: list[dict],
        images: list[str] | None,
        encoded_image_cache: dict[str, str] | None,
        kwargs: dict[str, object],
    ) -> dict[str, object]:
        if images and not self.supports_vision:
            raise ProviderConfigurationError(f"{self.provider_name} does not support vision requests.")
        payload: dict[str, object] = {
            "model": model_name,
            "messages": self._process_messages_with_images(
                messages,
                images,
                encoded_image_cache=encoded_image_cache,
            ),
        }
        if self.provider_name == "openai":
            payload["reasoning_effort"] = self.reasoning_effort
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        for key, value in kwargs.items():
            if key not in {
                "images",
                "temperature",
                "reasoning_effort",
                "max_retries",
                "initial_retry_delay",
                "request_timeout",
                "max_models_per_call",
                "_deadline",
            }:
                if key == "response_format" and not self.supports_response_format:
                    continue
                payload[key] = value
        return payload

    def _chat_completion_attempt(
        self,
        *,
        model_name: str,
        payload: dict[str, object],
        response_validator: Callable[[str], Any] | None,
        request_timeout: float | None,
        deadline: float | None,
    ) -> tuple[str | None, Exception | None, requests.Response | None, str | None]:
        response: requests.Response | None = None
        finish_reason = ""
        try:
            remaining = _remaining_deadline(deadline)
            configured_read_timeout = (
                max(0.1, float(request_timeout))
                if request_timeout is not None
                else _configured_timeout("AGENTIC_LLM_REQUEST_TIMEOUT_SECONDS", 30.0)
            )
            read_timeout = (
                min(configured_read_timeout, remaining)
                if remaining is not None
                else configured_read_timeout
            )
            connect_timeout = min(10.0, read_timeout)
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=(connect_timeout, read_timeout),
                stream=deadline is not None,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            if deadline is not None and time.monotonic() >= deadline:
                raise ProviderRequestError(
                    f"{self.provider_name} request exceeded its total deadline for model {model_name!r}"
                ) from exc
            return None, exc, response, "request"
        try:
            body = (
                response.json()
                if deadline is None
                else self._read_streamed_json(response, deadline)
            )
            # Tokens are spent even when the answer is unusable, so record them
            # before the choice is validated.
            self._add_token_usage(body)
            choice = body["choices"][0]
            finish_reason = str(choice.get("finish_reason") or "")
            message = choice["message"]
            text = self._extract_message_text(message)
        except requests.RequestException as exc:
            if deadline is not None and time.monotonic() >= deadline:
                raise ProviderRequestError(
                    f"{self.provider_name} response exceeded its total deadline for model {model_name!r}"
                ) from exc
            return None, exc, response, "response"
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
            raise ProviderRequestError(
                f"{self.provider_name} returned an invalid chat completion for model {model_name!r} "
                f"(finish_reason={finish_reason or 'missing'}): {exc}"
            ) from exc
        if response_validator is not None:
            try:
                response_validator(text)
            except Exception as exc:
                error = ProviderRequestError(
                    f"{self.provider_name} returned invalid model output for model {model_name!r}: "
                    f"{type(exc).__name__}: {exc}"
                )
                return text, error, response, "validation"
        return text, None, response, None

    def _add_token_usage(self, body: object) -> None:
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict):
            return
        details = usage.get("completion_tokens_details")
        reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else 0
        spent = {
            "prompt": usage.get("prompt_tokens"),
            "completion": usage.get("completion_tokens"),
            "reasoning": reasoning,
        }
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in spent.values()):
            return
        totals = {key: self.last_token_usage.get(key, 0) + value for key, value in spent.items()}
        totals["total"] = totals["prompt"] + totals["completion"]
        self.last_token_usage = totals

    def _wait_before_retry(
        self,
        response: requests.Response | None,
        attempt: int,
        initial_retry_delay: float,
        deadline: float | None,
    ) -> None:
        retry_delay = self._retry_delay(response, attempt, initial_retry_delay)
        if deadline is not None:
            retry_delay = min(retry_delay, max(0.0, deadline - time.monotonic()))
        time.sleep(retry_delay)

    @staticmethod
    def _provider_error_detail(error: Exception | None) -> str:
        response = getattr(error, "response", None)
        if response is None:
            return ""
        try:
            body = str(response.text or "").strip()
            return f"; response={body[:1000]}" if body else ""
        except Exception:
            return ""

    @staticmethod
    def _read_streamed_json(response: requests.Response, deadline: float) -> Any:
        chunks: list[bytes] = []
        try:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if time.monotonic() >= deadline:
                    raise requests.Timeout("Provider response exceeded its total deadline.")
                if isinstance(chunk, str):
                    chunks.append(chunk.encode("utf-8"))
                elif chunk:
                    chunks.append(bytes(chunk))
        finally:
            response.close()
        encoding = getattr(response, "encoding", None) or "utf-8"
        return json.loads(b"".join(chunks).decode(encoding))

    def chat_completion(
        self,
        messages: list[dict],
        images: list[str] | None = None,
        max_retries: int = 3,
        initial_retry_delay: float = 1.0,
        request_timeout: float | None = None,
        _deadline: float | None = None,
        **kwargs: object,
    ) -> str:
        self.last_attempts = []
        started_at = time.monotonic()
        try:
            response = self.chat_completion_single_model(
                self.config.model_name,
                messages,
                images=images,
                max_retries=max_retries,
                initial_retry_delay=initial_retry_delay,
                request_timeout=request_timeout,
                _deadline=_deadline,
                **kwargs,
            )
        except Exception as exc:
            self.last_attempts = [
                _llm_attempt_record(
                    self,
                    started_at=started_at,
                    status="failed",
                    error=exc,
                )
            ]
            raise
        self.last_attempts = [
            _llm_attempt_record(self, started_at=started_at, status="success")
        ]
        return response

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code is None:
            return True
        return int(status_code) in {408, 409, 425, 429} or int(status_code) >= 500

    @staticmethod
    def _retry_delay(response: object, attempt: int, initial_retry_delay: float) -> float:
        headers = getattr(response, "headers", {}) or {}
        retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
        try:
            if retry_after is not None:
                return min(60.0, max(0.0, float(retry_after)))
        except (TypeError, ValueError):
            pass
        return min(60.0, max(0.0, float(initial_retry_delay)) * (1.5**attempt))

    @staticmethod
    def _extract_message_text(message: dict[str, object]) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                    continue
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str) and text:
                    text_parts.append(text)
                    continue
                if item.get("type") == "text":
                    nested_text = item.get("content")
                    if isinstance(nested_text, str) and nested_text:
                        text_parts.append(nested_text)
            merged = "\n".join(part for part in text_parts if part).strip()
            if merged:
                return merged
        raise ValueError(f"{message}")

    @classmethod
    def _image_data_url(
        cls,
        image_path: str,
        encoded_image_cache: dict[str, str] | None = None,
    ) -> str:
        if encoded_image_cache is not None and image_path in encoded_image_cache:
            return encoded_image_cache[image_path]
        data_url = cls._encode_image_to_base64(image_path)
        if encoded_image_cache is not None:
            encoded_image_cache[image_path] = data_url
        return data_url

    @classmethod
    def _process_messages_with_images(
        cls,
        messages: list[dict],
        images: list[str] | None = None,
        *,
        encoded_image_cache: dict[str, str] | None = None,
    ) -> list[dict]:
        if not images:
            return [dict(message) for message in messages]

        processed: list[dict] = []
        for message in messages:
            copied = dict(message)
            if copied.get("role") != "user":
                processed.append(copied)
                continue
            parts: list[dict[str, object]] = []
            content = copied.get("content")
            if isinstance(content, str) and content:
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                parts.extend(item for item in content if isinstance(item, dict))
            for image_path in images:
                encoded_image = cls._image_data_url(
                    image_path,
                    encoded_image_cache,
                )
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encoded_image},
                    }
                )
            copied["content"] = parts
            processed.append(copied)
        return processed

    @staticmethod
    def _encode_image_to_base64(image_path: str) -> str:
        path = Path(image_path).expanduser()
        if path.is_symlink():
            raise ProviderConfigurationError(f"Refusing symlink image path: {image_path}")
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ProviderConfigurationError(f"Image path is not readable: {image_path}") from exc
        repo_root = Path(__file__).resolve().parents[4]
        allowed_roots = [repo_root]
        for raw_root in os.environ.get("AGENTIC_ALLOWED_IMAGE_ROOTS", "").split(","):
            if raw_root.strip():
                allowed_roots.append(Path(raw_root.strip()).expanduser().resolve())
        if not any(resolved == root or root in resolved.parents for root in allowed_roots):
            raise ProviderConfigurationError(f"Image path is outside allowed roots: {image_path}")
        if not resolved.is_file() or resolved.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
            raise ProviderConfigurationError(f"Unsupported image file: {image_path}")
        if resolved.stat().st_size > MAX_IMAGE_BYTES:
            raise ProviderConfigurationError(f"Image file is too large: {image_path}")
        mime_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}
        mime_type = mime_types[resolved.suffix.lower()]
        encoded = base64.b64encode(resolved.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"


class OllamaModel:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.host = os.environ.get("OLLAMA_API_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.request_timeout = _configured_timeout("AGENTIC_OLLAMA_REQUEST_TIMEOUT_SECONDS", 30.0)

    def chat_completion(
        self,
        messages: list[dict],
        images: list[str] | None = None,
        _deadline: float | None = None,
        **kwargs,
    ) -> str:
        remaining = _remaining_deadline(_deadline)
        request_messages = [dict(message) for message in messages]
        if images:
            encoded_images: list[str] = []
            for image_path in images:
                data_url = OpenAICompatibleModel._encode_image_to_base64(image_path)
                encoded_images.append(data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url)
            request_messages[-1]["images"] = encoded_images
        options: dict[str, Any] = {"temperature": self.config.temperature}
        for env_name, option_name in (
            ("AGENTIC_OLLAMA_NUM_CTX", "num_ctx"),
            ("AGENTIC_OLLAMA_NUM_PREDICT", "num_predict"),
            ("AGENTIC_OLLAMA_TOP_P", "top_p"),
            ("AGENTIC_OLLAMA_PRESENCE_PENALTY", "presence_penalty"),
            ("AGENTIC_OLLAMA_REPEAT_PENALTY", "repeat_penalty"),
        ):
            raw_value = os.environ.get(env_name, "").strip()
            if not raw_value:
                continue
            try:
                options[option_name] = float(raw_value) if "." in raw_value else int(raw_value)
            except ValueError:
                continue

        think_raw = os.environ.get("AGENTIC_OLLAMA_THINK", "false").strip().lower()
        think: bool | str | None
        if think_raw in {"true", "1", "yes", "on"}:
            think = True
        elif think_raw in {"false", "0", "no", "off"}:
            think = False
        elif think_raw in {"low", "medium", "high"}:
            think = think_raw
        elif think_raw == "none":
            think = False
        else:
            think = None

        request_payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": request_messages,
            "stream": False,
            "options": options,
        }
        if think is not None:
            request_payload["think"] = think
        response_format = kwargs.get("response_format")
        if isinstance(response_format, dict):
            schema = (response_format.get("json_schema") or {}).get("schema")
            request_payload["format"] = schema if isinstance(schema, dict) else "json"

        request_timeout = self.request_timeout
        raw_request_timeout = kwargs.get("request_timeout")
        if raw_request_timeout is not None:
            try:
                request_timeout = max(0.1, float(raw_request_timeout))
            except (TypeError, ValueError):
                pass
        timeout = min(request_timeout, remaining) if remaining is not None else request_timeout
        try:
            response = requests.post(
                f"{self.host}/api/chat",
                json=request_payload,
                timeout=timeout,
            )
            response.raise_for_status()
            response_payload = response.json()
        except requests.RequestException as exc:
            raise ProviderRequestError(f"Ollama request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderRequestError("Ollama returned invalid JSON") from exc

        if isinstance(response_payload, dict) and response_payload.get("error"):
            raise ProviderRequestError(f"Ollama error: {response_payload['error']}")
        message = response_payload.get("message") if isinstance(response_payload, dict) else None
        if not isinstance(message, dict):
            raise ProviderRequestError("Ollama response did not contain a message object")
        return str(message.get("content") or "")


class GeminiModel(OpenAICompatibleModel):
    def __init__(self, config: ModelConfig) -> None:
        spec = provider_spec("gemini")
        super().__init__(
            config,
            provider_name="gemini",
            base_url=str(spec["base_url"]),
            api_key_env=tuple(spec["api_key_env"]),
            supports_vision=bool(spec.get("supports_vision", True)),
            supports_response_format=bool(spec.get("supports_response_format", True)),
        )


class OpenRouterModelCatalog:
    """Optional diagnostic discovery; normal scheduler runs use the static YAML pool."""

    ENDPOINT = "https://openrouter.ai/api/v1/models"
    EXCLUDED_TERMS = (
        "content-safety",
        "safety",
        "guard",
        "safeguard",
        "lyria",
        "alpha",
        "beta",
        "preview",
    )
    _cache: ClassVar[dict[str, tuple[float, list[dict[str, Any]]]]] = {}

    @classmethod
    def candidates(
        cls,
        modality: str = "text",
        *,
        limit: int | None = None,
        ttl_seconds: int | None = None,
        force_refresh: bool = False,
    ) -> list[str]:
        normalized = "vision" if modality.lower() in {"vision", "image", "multimodal"} else "text"
        ttl = max(0, int(ttl_seconds if ttl_seconds is not None else os.environ.get("AGENTIC_OPENROUTER_MODEL_CACHE_TTL_SECONDS", "21600")))
        now = time.time()
        cached = cls._cache.get(normalized)
        if not force_refresh and cached and now - cached[0] < ttl:
            entries = cached[1]
        else:
            entries = cls._fetch(normalized)
            cls._cache[normalized] = (now, entries)
        pool_size = int(limit or os.environ.get("AGENTIC_OPENROUTER_FREE_POOL_SIZE", "5"))
        pool_size = max(1, pool_size)
        selected = [str(item["id"]) for item in entries[:pool_size] if str(item.get("id") or "").strip()]
        if os.environ.get("AGENTIC_OPENROUTER_RANDOMIZE_MODELS", "true").lower() in {"1", "true", "yes"}:
            random.SystemRandom().shuffle(selected)
        return selected

    @classmethod
    def _fetch(cls, modality: str) -> list[dict[str, Any]]:
        try:
            response = requests.get(
                cls.ENDPOINT,
                headers={"Accept": "application/json", "User-Agent": "MediaOverload/agentic"},
                timeout=(5, 15),
            )
            response.raise_for_status()
            body = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            raise RuntimeError(f"OpenRouter model catalog unavailable: {exc}") from exc
        raw_models = body.get("data", []) if isinstance(body, dict) else []
        if not isinstance(raw_models, list):
            raise RuntimeError("OpenRouter model catalog returned an invalid data list")
        eligible = [model for model in raw_models if isinstance(model, dict) and cls._is_eligible(model, modality)]
        eligible.sort(key=cls._score, reverse=True)
        return eligible

    @classmethod
    def _is_eligible(cls, model: dict[str, Any], modality: str) -> bool:
        model_id = str(model.get("id") or "").strip().lower()
        label = " ".join(str(model.get(key) or "") for key in ("name", "description", "id")).lower()
        if not model_id or model_id == "openrouter/free" or any(term in label for term in cls.EXCLUDED_TERMS):
            return False
        pricing = model.get("pricing") or {}
        if not isinstance(pricing, dict):
            return False
        try:
            if float(pricing.get("prompt", 1)) != 0.0 or float(pricing.get("completion", 1)) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
        architecture = model.get("architecture") or {}
        if not isinstance(architecture, dict):
            architecture = {}
        input_modalities = {str(item).lower() for item in architecture.get("input_modalities", []) if item}
        output_modalities = {str(item).lower() for item in architecture.get("output_modalities", []) if item}
        if output_modalities and "text" not in output_modalities:
            return False
        if modality == "vision" and input_modalities and not ({"image", "video"} & input_modalities):
            return False
        if modality == "text" and input_modalities and "text" not in input_modalities:
            return False
        return True

    @staticmethod
    def _score(model: dict[str, Any]) -> tuple[float, float, float]:
        supported = {str(item).lower() for item in model.get("supported_parameters", []) if item}
        context_length = float(model.get("context_length") or 0)
        created = float(model.get("created") or 0)
        structured_bonus = 1.0 if {"response_format", "structured_outputs"} & supported else 0.0
        return (structured_bonus, min(context_length, 2_000_000) / 2_000_000, created)


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterModel(OpenAICompatibleModel):
    FREE_TEXT_MODELS = list(DEFAULT_STATIC_MODEL_POOLS["text"])
    FREE_VISION_MODELS = list(DEFAULT_STATIC_MODEL_POOLS["vision"])

    def __init__(self, config: ModelConfig, *, base_url: str = OPENROUTER_CHAT_URL) -> None:
        super().__init__(
            config,
            provider_name="openrouter",
            base_url=base_url,
            api_key_env=("open_router_token", "OPENROUTER_API_KEY", "OPENROUTER_API_TOKEN"),
            default_headers={
                "HTTP-Referer": "https://github.com/mediaoverload",
                "X-Title": "MediaOverload",
            },
            supports_vision=True,
            supports_response_format=True,
        )

    def chat_completion(
        self,
        messages: list[dict],
        images: list[str] | None = None,
        max_retries: int = MAX_PROVIDER_RETRIES,
        initial_retry_delay: float = 1.0,
        request_timeout: float | None = None,
        _deadline: float | None = None,
        **kwargs: object,
    ) -> str:
        return super().chat_completion(
            messages,
            images=images,
            max_retries=max_retries,
            initial_retry_delay=initial_retry_delay,
            request_timeout=request_timeout,
            _deadline=_deadline,
            **kwargs,
        )

class OpenRouterRotatingModel:
    """同一請求內：單一 model 重試後仍失敗則換池中下一個 model。"""

    def __init__(
        self,
        config: ModelConfig,
        candidate_models: list[str],
        *,
        max_models_per_call: int | None = None,
        model_modes: dict[str, str] | None = None,
        random_each_call: bool = True,
        base_url: str = OPENROUTER_CHAT_URL,
    ) -> None:
        if not candidate_models:
            raise ValueError("OpenRouterRotatingModel requires a non-empty candidate_models list.")
        limit = max_models_per_call if max_models_per_call and max_models_per_call > 0 else len(candidate_models)
        self._candidates = candidate_models[: min(limit, MAX_OPENROUTER_MODELS_PER_CALL)]
        self._inner = OpenRouterModel(
            ModelConfig(model_name=self._candidates[0], temperature=config.temperature), base_url=base_url
        )
        self._model_modes = dict(model_modes or {})
        self._random_each_call = random_each_call
        self.last_success_model: str = ""
        self.last_attempt_model: str = ""

    def chat_completion(
        self,
        messages: list[dict],
        images: list[str] | None = None,
        _deadline: float | None = None,
        **kwargs: object,
    ) -> str:
        last_error: Exception | None = None
        candidates = list(self._candidates)
        preferred_model_id = _MODEL_SEQUENCE_PREFERRED_MODEL.get()
        if _MODEL_SEQUENCE_ACTIVE.get() and preferred_model_id in candidates:
            candidates.remove(preferred_model_id)
            candidates.insert(0, preferred_model_id)
        elif self._random_each_call and len(candidates) > 1:
            random.SystemRandom().shuffle(candidates)
        requested_limit = kwargs.pop("max_models_per_call", None)
        if requested_limit is not None:
            candidates = candidates[: min(MAX_OPENROUTER_MODELS_PER_CALL, max(1, int(requested_limit)))]
        for model_name in candidates:
            _remaining_deadline(_deadline)
            self.last_attempt_model = model_name
            model_kwargs = dict(kwargs)
            call_max_retries = max(1, int(model_kwargs.pop("max_retries", 1)))
            call_initial_retry_delay = float(model_kwargs.pop("initial_retry_delay", 0.5))
            mode = self._model_modes.get(model_name, "structured")
            if mode == "prompt_only":
                model_kwargs.pop("response_format", None)
            elif mode == "reasoning_off":
                model_kwargs["reasoning"] = {"enabled": False}
            try:
                text = self._inner.chat_completion_single_model(
                    model_name,
                    messages,
                    images=images,
                    max_retries=call_max_retries,
                    initial_retry_delay=call_initial_retry_delay,
                    _deadline=_deadline,
                    **model_kwargs,
                )
                self.last_success_model = model_name
                _remember_sequence_model(model_name)
                return text
            except ProviderRequestError as exc:
                last_error = exc
                continue
        raise ProviderRequestError(f"OpenRouter: exhausted configured model candidates. Last error: {last_error}")


@dataclass(slots=True)
class AgenticLLMManager:
    text_model: ChatModel
    vision_model: ChatModel


def _provider_call_options(
    model: Any,
    options: dict[str, Any],
    encoded_image_cache: dict[str, str] | None,
) -> dict[str, Any]:
    if encoded_image_cache is None:
        return options
    cache_aware_models = (
        FallbackChatModel,
        OpenAICompatibleModel,
        OllamaModel,
        OpenRouterRotatingModel,
    )
    if isinstance(model, cache_aware_models):
        return {**options, "_encoded_image_cache": encoded_image_cache}
    return options


def build_model(provider: str, config: ModelConfig) -> ChatModel:
    normalized = str(provider or "").strip().lower()
    if normalized == "ollama":
        return OllamaModel(config)
    if normalized == "openrouter":
        return OpenRouterModel(config)
    if normalized in OPENAI_COMPATIBLE_PROVIDER_SPECS:
        if normalized == "gemini":
            return GeminiModel(config)
        return OpenAICompatibleModel.from_provider(normalized, config)
    raise ValueError(f"Unsupported model provider: {provider}")
