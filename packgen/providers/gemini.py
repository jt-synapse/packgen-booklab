"""Direct Google Gemini structured-output provider adapter."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from packgen.providers.base import (
    ProviderError,
    StructuredOutputError,
    UsageStats,
    extract_json_payload,
    retry_with_backoff,
)

T = TypeVar("T", bound=BaseModel)


class GeminiProvider:
    """Structured-output adapter backed by the official google-genai SDK."""

    DEFAULT_MODEL = "gemini-2.5-pro"
    DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"

    def __init__(
        self,
        model: str | None = None,
        api_key_env: str | None = None,
        client: Any = None,
    ) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.api_key_env = api_key_env or self.DEFAULT_API_KEY_ENV
        self.usage = UsageStats()

        if client is not None:
            self._client = client
        else:
            api_key = os.environ.get(self.api_key_env, "").strip()
            if not api_key:
                raise ProviderError(
                    f"Missing Gemini API key: environment variable {self.api_key_env} is not set."
                )
            self._client = genai.Client(api_key=api_key)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Generate and validate a structured response_model from Gemini."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_model,
        )

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )

        try:
            resp = retry_with_backoff(_invoke)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc

        self.usage.calls += 1
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            self.usage.input_tokens += int(getattr(meta, "prompt_token_count", 0) or 0)
            self.usage.output_tokens += int(getattr(meta, "candidates_token_count", 0) or 0)

        text = getattr(resp, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise StructuredOutputError("Gemini returned an empty response body.")

        try:
            return response_model.model_validate_json(extract_json_payload(text))
        except (ValidationError, json.JSONDecodeError) as exc:
            raise StructuredOutputError(
                f"Gemini returned invalid JSON for {response_model.__name__}: {exc}"
            ) from exc
