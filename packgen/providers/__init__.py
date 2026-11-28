"""Direct cloud and local-compatible LLM provider adapters."""

from __future__ import annotations

from typing import Literal

from packgen.providers.base import (
    LLMProvider,
    ProviderError,
    StructuredOutputError,
    UsageStats,
)
from packgen.providers.gemini import GeminiProvider
from packgen.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "GeminiProvider",
    "LLMProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "StructuredOutputError",
    "UsageStats",
    "create_provider",
]


def create_provider(
    provider: Literal["gemini", "openai"],
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
) -> LLMProvider:
    """Instantiate a configured LLMProvider adapter for Gemini or OpenAI-compatible endpoints."""
    if provider == "gemini":
        if base_url is not None:
            raise ProviderError("Custom base_url is only supported for the 'openai' provider.")
        return GeminiProvider(model=model, api_key_env=api_key_env)
    if provider == "openai":
        return OpenAICompatProvider(model=model, base_url=base_url, api_key_env=api_key_env)
    raise ProviderError(f"Unsupported provider {provider!r}; expected 'gemini' or 'openai'.")
