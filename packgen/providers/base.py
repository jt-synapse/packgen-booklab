"""Base abstractions, usage tracking, and retry helpers for LLM providers."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "RateLimitError",
        "InternalServerError",
        "ServerError",
        "APIConnectionError",
        "APITimeoutError",
        "TimeoutError",
        "ConnectionError",
    }
)

_NON_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
        "ClientError",
        "ValidationError",
        "JSONDecodeError",
    }
)

_NON_TRANSIENT_MARKERS = (
    "400",
    "401",
    "403",
    "404",
    "422",
    "unauthorized",
    "forbidden",
    "invalid api key",
    "authentication",
    "permission denied",
    "bad request",
)

_TRANSIENT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "resource exhausted",
    "resource_exhausted",
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "overloaded",
    "timeout",
    "timed out",
    "connection error",
    "connection reset",
    "temporarily unavailable",
)


@dataclass
class UsageStats:
    """Accumulated token and call usage counters for a provider instance."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0


class ProviderError(RuntimeError):
    """Raised when an LLM provider is misconfigured or fails to produce a valid output."""


class StructuredOutputError(ProviderError):
    """Raised when a provider returns malformed, empty, refused, or schema-invalid output."""


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for structured-output LLM provider adapters."""

    usage: UsageStats

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Generate a validated Pydantic response_model instance."""
        ...


def is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception represents a transient rate-limit, network, or 5xx failure."""
    if isinstance(exc, ProviderError):
        return False

    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        status_code = getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code == 429 or 500 <= status_code < 600:
            return True
        if 400 <= status_code < 500:
            return False

    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if mro_names & _TRANSIENT_ERROR_NAMES:
        return True
    if mro_names & _NON_TRANSIENT_ERROR_NAMES:
        return False

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    msg = str(exc).lower()
    if "429" not in msg and any(marker in msg for marker in _NON_TRANSIENT_MARKERS):
        return False
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def retry_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 4,
    base_delay: float = 1.0,
) -> T:
    """Invoke fn with exponential backoff on transient errors, re-raising non-transient errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if not is_transient_error(exc) or attempt == max_attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt))

    raise AssertionError("unreachable")  # pragma: no cover


def extract_json_payload(text: str) -> str:
    """Strip optional markdown code fences around a JSON payload."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned
