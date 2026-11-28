"""OpenAI and OpenAI-compatible structured-output provider adapter."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar
from urllib.parse import urlparse

import openai
from pydantic import BaseModel, ValidationError

from packgen.providers.base import (
    ProviderError,
    StructuredOutputError,
    UsageStats,
    extract_json_payload,
    is_transient_error,
    retry_with_backoff,
)

T = TypeVar("T", bound=BaseModel)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_AUTH_ERROR_STATUS_CODES = frozenset({401, 403})
_FALLBACK_STATUS_CODES = frozenset({400, 404, 422})
_FALLBACK_MESSAGE_MARKERS = (
    "json_schema",
    "response_format",
    "structured",
    "not supported",
    "unsupported",
    "does not support",
)


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    hostname = urlparse(base_url).hostname
    return bool(hostname and hostname.lower() in _LOCAL_HOSTS)


def _should_fallback_to_json_mode(exc: Exception) -> bool:
    """Return True when a structured parse failure indicates lack of strict json_schema support."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError, StructuredOutputError)):
        return False
    if is_transient_error(exc):
        return False

    status_code = getattr(exc, "status_code", None)
    if status_code in _AUTH_ERROR_STATUS_CODES:
        return False
    if isinstance(exc, (AttributeError, NotImplementedError)):
        return True
    if status_code in _FALLBACK_STATUS_CODES:
        return True

    msg = str(exc).lower()
    if any(marker in msg for marker in ("401", "403", "unauthorized", "forbidden", "invalid api key")):
        return False
    return any(marker in msg for marker in _FALLBACK_MESSAGE_MARKERS)


class OpenAICompatProvider:
    """Structured-output adapter for OpenAI and OpenAI-compatible endpoints (e.g., Ollama, vLLM)."""

    DEFAULT_MODEL = "gpt-4.1"
    DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        client: Any = None,
    ) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.base_url = base_url
        self.api_key_env = api_key_env or self.DEFAULT_API_KEY_ENV
        self.usage = UsageStats()

        if client is not None:
            self._client = client
        else:
            api_key = os.environ.get(self.api_key_env, "").strip()
            if not api_key:
                if _is_local_base_url(base_url):
                    api_key = "ollama"
                else:
                    raise ProviderError(
                        f"Missing OpenAI API key: environment variable {self.api_key_env} is not set."
                    )
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def _get_parse_fn(self) -> Any:
        beta = getattr(self._client, "beta", None)
        beta_chat = getattr(beta, "chat", None) if beta is not None else None
        beta_completions = getattr(beta_chat, "completions", None) if beta_chat is not None else None
        if beta_completions is not None and hasattr(beta_completions, "parse"):
            return beta_completions.parse

        chat = getattr(self._client, "chat", None)
        completions = getattr(chat, "completions", None) if chat is not None else None
        if completions is not None and hasattr(completions, "parse"):
            return completions.parse

        raise AttributeError("OpenAI client does not expose chat.completions.parse")

    def _record_usage(self, resp: Any) -> None:
        self.usage.calls += 1
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self.usage.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.usage.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Generate and validate a structured response_model via parse or JSON-mode fallback."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        def _invoke_parse() -> Any:
            parse_fn = self._get_parse_fn()
            return parse_fn(
                model=self.model,
                messages=messages,
                response_format=response_model,
            )

        def _invoke_json_fallback() -> Any:
            schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
            json_system = (
                f"{system_prompt}\n\n"
                "Respond ONLY with valid JSON matching this schema:\n"
                f"{schema_json}"
            )
            fallback_messages = [
                {"role": "system", "content": json_system},
                {"role": "user", "content": user_prompt},
            ]
            return self._client.chat.completions.create(
                model=self.model,
                messages=fallback_messages,
                response_format={"type": "json_object"},
            )

        try:
            resp = retry_with_backoff(_invoke_parse)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise StructuredOutputError(
                f"OpenAI parsed output failed validation for {response_model.__name__}: {exc}"
            ) from exc
        except Exception as parse_exc:
            if not _should_fallback_to_json_mode(parse_exc):
                if isinstance(parse_exc, ProviderError):
                    raise
                raise ProviderError(f"OpenAI request failed: {parse_exc}") from parse_exc
            try:
                resp = retry_with_backoff(_invoke_json_fallback)
            except ProviderError:
                raise
            except Exception as fallback_exc:
                raise ProviderError(
                    f"OpenAI JSON-mode fallback failed: {fallback_exc}"
                ) from fallback_exc

        self._record_usage(resp)

        choices = getattr(resp, "choices", None)
        if not choices:
            raise StructuredOutputError("OpenAI returned no completion choices.")

        message = choices[0].message
        refusal = getattr(message, "refusal", None)
        if refusal:
            raise StructuredOutputError(f"Model refused structured output: {refusal}")

        parsed = getattr(message, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, response_model):
                return parsed
            try:
                return response_model.model_validate(parsed)
            except ValidationError as exc:
                raise StructuredOutputError(
                    f"OpenAI parsed output failed validation for {response_model.__name__}: {exc}"
                ) from exc

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise StructuredOutputError("OpenAI returned an empty message content.")

        try:
            return response_model.model_validate_json(extract_json_payload(content))
        except (ValidationError, json.JSONDecodeError) as exc:
            raise StructuredOutputError(
                f"OpenAI returned invalid JSON for {response_model.__name__}: {exc}"
            ) from exc
