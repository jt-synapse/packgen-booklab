"""Offline unit tests for packgen LLM provider adapters."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from packgen.prompts import RepairedSnippet
from packgen.providers import (
    GeminiProvider,
    LLMProvider,
    OpenAICompatProvider,
    ProviderError,
    StructuredOutputError,
    UsageStats,
    create_provider,
)
from packgen.providers.base import retry_with_backoff
from packgen.schemas import ChapterBlueprint, DrillSpec


class _Mini(BaseModel):
    answer: str


def test_missing_api_key_raises_clear_provider_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        create_provider("gemini")

    monkeypatch.delenv("CUSTOM_GEMINI_KEY", raising=False)
    with pytest.raises(ProviderError, match="CUSTOM_GEMINI_KEY"):
        create_provider("gemini", api_key_env="CUSTOM_GEMINI_KEY")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        create_provider("openai")

    monkeypatch.delenv("CUSTOM_OPENAI_KEY", raising=False)
    with pytest.raises(ProviderError, match="CUSTOM_OPENAI_KEY"):
        create_provider("openai", api_key_env="CUSTOM_OPENAI_KEY")


def test_openai_allows_missing_key_for_localhost_and_requires_for_remote(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    captured: list[dict[str, object]] = []

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            captured.append({"api_key": api_key, "base_url": base_url})

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)

    local_1 = create_provider("openai", base_url="http://localhost:11434/v1")
    local_2 = create_provider("openai", base_url="http://127.0.0.1:8000/v1")
    assert isinstance(local_1, OpenAICompatProvider)
    assert isinstance(local_2, OpenAICompatProvider)
    assert captured == [
        {"api_key": "ollama", "base_url": "http://localhost:11434/v1"},
        {"api_key": "ollama", "base_url": "http://127.0.0.1:8000/v1"},
    ]

    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        create_provider("openai", base_url="https://api.example.com/v1")


def test_create_provider_rejects_unknown_provider():
    with pytest.raises(ProviderError, match="Unsupported provider"):
        create_provider("anthropic")  # type: ignore[arg-type]


def test_retry_with_backoff_recovers_from_transient_429(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("packgen.providers.base.time.sleep", sleeps.append)

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("429 Too Many Requests")
        return _Mini(answer="ok")

    res = retry_with_backoff(flaky, max_attempts=4, base_delay=0.05)
    assert res.answer == "ok" and attempts["n"] == 3
    assert sleeps == [0.05, 0.10]


def test_retry_with_backoff_retries_timeout_and_5xx(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("packgen.providers.base.time.sleep", sleeps.append)

    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("request timed out")
        if attempts["n"] == 2:
            raise RuntimeError("503 Service Unavailable")
        return _Mini(answer="recovered")

    res = retry_with_backoff(flaky, max_attempts=4, base_delay=0.1)
    assert res.answer == "recovered"
    assert attempts["n"] == 3
    assert sleeps == [0.1, 0.2]


def test_retry_with_backoff_does_not_retry_non_transient_errors(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("packgen.providers.base.time.sleep", sleeps.append)

    for err in [
        RuntimeError("401 Unauthorized: invalid api key"),
        RuntimeError("403 Forbidden"),
        RuntimeError("400 Bad Request"),
        ProviderError("bad config"),
    ]:
        attempts = {"n": 0}

        def failing(e: Exception = err, counter: dict[str, int] = attempts):
            counter["n"] += 1
            raise e

        with pytest.raises(type(err)):
            retry_with_backoff(failing, max_attempts=4, base_delay=0.1)
        assert attempts["n"] == 1
        assert sleeps == []


def test_retry_with_backoff_exhausts_max_attempts(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("packgen.providers.base.time.sleep", sleeps.append)

    attempts = {"n": 0}

    def always_429():
        attempts["n"] += 1
        raise RuntimeError("429 rate limit exceeded")

    with pytest.raises(RuntimeError, match="429"):
        retry_with_backoff(always_429, max_attempts=3, base_delay=0.02)
    assert attempts["n"] == 3
    assert sleeps == [0.02, 0.04]


def test_gemini_adapter_parses_structured_output_and_tracks_usage(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    calls: list[dict[str, object]] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                text='{"answer": "gemini-ok"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=5,
                ),
            )

    class FakeClient:
        def __init__(self, *, api_key: str):
            self.api_key = api_key
            self.models = FakeModels()

    monkeypatch.setattr("packgen.providers.gemini.genai.Client", FakeClient)

    provider = create_provider("gemini")
    assert isinstance(provider, GeminiProvider)
    assert isinstance(provider, LLMProvider)
    assert provider.model == "gemini-2.5-pro"

    result = provider.generate_structured("Be concise.", "Say ok.", _Mini)
    assert result == _Mini(answer="gemini-ok")
    assert provider.usage == UsageStats(input_tokens=12, output_tokens=5, calls=1)

    assert len(calls) == 1
    assert calls[0]["model"] == "gemini-2.5-pro"
    assert calls[0]["contents"] == "Say ok."
    cfg = calls[0]["config"]
    assert cfg.system_instruction == "Be concise."
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is _Mini


def test_openai_adapter_parses_structured_output_and_tracks_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    calls: list[dict[str, object]] = []

    class FakeBetaCompletions:
        def parse(self, *, model, messages, response_format):
            calls.append(
                {
                    "model": model,
                    "messages": messages,
                    "response_format": response_format,
                }
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=_Mini(answer="openai-ok"),
                            content='{"answer": "openai-ok"}',
                            refusal=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=7),
            )

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            self.api_key = api_key
            self.base_url = base_url
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeBetaCompletions())
            )
            self.chat = SimpleNamespace(completions=SimpleNamespace())

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)

    provider = create_provider("openai")
    assert isinstance(provider, OpenAICompatProvider)
    assert isinstance(provider, LLMProvider)
    assert provider.model == "gpt-4.1"

    result = provider.generate_structured("System msg", "User msg", _Mini)
    assert result == _Mini(answer="openai-ok")
    assert provider.usage == UsageStats(input_tokens=20, output_tokens=7, calls=1)

    assert len(calls) == 1
    assert calls[0]["model"] == "gpt-4.1"
    assert calls[0]["response_format"] is _Mini
    assert calls[0]["messages"] == [
        {"role": "system", "content": "System msg"},
        {"role": "user", "content": "User msg"},
    ]


def test_openai_adapter_falls_back_to_json_mode_when_parse_unsupported(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    fallback_calls: list[dict[str, object]] = []

    class UnsupportedSchemaError(RuntimeError):
        status_code = 400

    class FakeBetaCompletions:
        def parse(self, *, model, messages, response_format):
            raise UnsupportedSchemaError(
                "400 Bad Request: response_format json_schema is not supported"
            )

    class FakeCompletions:
        def create(self, *, model, messages, response_format):
            fallback_calls.append(
                {
                    "model": model,
                    "messages": messages,
                    "response_format": response_format,
                }
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='```json\n{"answer": "fallback-ok"}\n```')
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=9),
            )

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeBetaCompletions())
            )
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)

    provider = create_provider(
        "openai", model="qwen2.5-coder", base_url="http://localhost:11434/v1"
    )
    result = provider.generate_structured("System msg", "User msg", _Mini)
    assert result == _Mini(answer="fallback-ok")
    assert provider.usage == UsageStats(input_tokens=30, output_tokens=9, calls=1)
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["response_format"] == {"type": "json_object"}
    assert "answer" in str(fallback_calls[0]["messages"][0]["content"])


def test_openai_adapter_does_not_fallback_on_auth_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "bad-key")
    fallback_called = {"n": 0}

    class FakeAuthError(RuntimeError):
        status_code = 401

    class FakeBetaCompletions:
        def parse(self, *, model, messages, response_format):
            raise FakeAuthError("401 Unauthorized: Incorrect API key")

    class FakeCompletions:
        def create(self, **kwargs):
            fallback_called["n"] += 1
            raise AssertionError("Should not fall back on 401 auth error")

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeBetaCompletions())
            )
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)

    provider = create_provider("openai")
    with pytest.raises(ProviderError, match="401"):
        provider.generate_structured("System msg", "User msg", _Mini)
    assert fallback_called["n"] == 0


def test_gemini_adapter_retries_transient_and_rejects_invalid_json(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr("packgen.providers.base.time.sleep", lambda _: None)
    calls = {"n": 0}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("503 Service Unavailable")
            if calls["n"] == 2:
                return SimpleNamespace(text='{"answer": "retried-ok"}', usage_metadata=None)
            return SimpleNamespace(text="not-json", usage_metadata=None)

    class FakeClient:
        def __init__(self, *, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("packgen.providers.gemini.genai.Client", FakeClient)

    provider = create_provider("gemini")
    assert provider.generate_structured("sys", "usr", _Mini) == _Mini(answer="retried-ok")
    assert provider.usage == UsageStats(input_tokens=0, output_tokens=0, calls=1)

    with pytest.raises(ProviderError, match="invalid JSON"):
        provider.generate_structured("sys", "usr", _Mini)


def test_openai_adapter_uses_chat_completions_parse_when_beta_absent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")

    class FakeCompletions:
        def parse(self, *, model, messages, response_format):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=_Mini(answer="ga-parse-ok"),
                            content=None,
                            refusal=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
            )

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)

    provider = create_provider("openai")
    assert provider.generate_structured("sys", "usr", _Mini) == _Mini(answer="ga-parse-ok")
    assert provider.usage == UsageStats(input_tokens=10, output_tokens=4, calls=1)


def test_structured_output_models_accepted_by_real_gemini_and_openai_sdk_offline() -> None:
    import google.genai._transformers as genai_transformers
    import google.genai.models as genai_models
    from google import genai
    from google.genai import types as genai_types
    from openai.lib._parsing._completions import type_to_response_format_param

    client = genai.Client(api_key="offline-dummy-key")
    for model_cls in (ChapterBlueprint, DrillSpec, RepairedSnippet):
        transformed = genai_transformers.t_schema(client._api_client, model_cls)
        assert transformed is not None

        cfg = genai_types.GenerateContentConfig(
            system_instruction="System prompt.",
            response_mime_type="application/json",
            response_schema=model_cls,
        )
        params = genai_types._GenerateContentParameters(
            model="gemini-2.5-pro",
            contents="User prompt.",
            config=cfg,
        )
        mldev_payload = genai_models._GenerateContentParameters_to_mldev(
            client._api_client, params, None, params
        )
        assert "generationConfig" in mldev_payload

        rf_param = type_to_response_format_param(model_cls)
        assert isinstance(rf_param, dict)
        assert rf_param["type"] == "json_schema"
        assert rf_param["json_schema"]["strict"] is True


def test_providers_raise_structured_output_error_only_for_output_failures(monkeypatch) -> None:
    assert issubclass(StructuredOutputError, ProviderError)

    # Gemini: empty text and invalid JSON -> StructuredOutputError; transport -> base ProviderError
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    gemini_responses: list[object] = [
        SimpleNamespace(text="   ", usage_metadata=None),
        SimpleNamespace(text='{"wrong": 1}', usage_metadata=None),
        RuntimeError("401 Unauthorized"),
    ]

    class FakeGeminiModels:
        def generate_content(self, *, model, contents, config):
            item = gemini_responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    class FakeGeminiClient:
        def __init__(self, *, api_key: str):
            self.models = FakeGeminiModels()

    monkeypatch.setattr("packgen.providers.gemini.genai.Client", FakeGeminiClient)
    gem = create_provider("gemini")

    with pytest.raises(StructuredOutputError, match="empty"):
        gem.generate_structured("sys", "usr", _Mini)
    with pytest.raises(StructuredOutputError, match="invalid JSON"):
        gem.generate_structured("sys", "usr", _Mini)
    with pytest.raises(ProviderError) as exc_info:
        gem.generate_structured("sys", "usr", _Mini)
    assert type(exc_info.value) is ProviderError

    # OpenAI: ValidationError in parse() -> StructuredOutputError (no fallback);
    # refusal / empty / invalid JSON -> StructuredOutputError; auth -> base ProviderError
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    fallback_calls = {"n": 0}
    openai_outcomes: list[object] = []

    try:
        _Mini.model_validate({})
    except ValidationError as real_val_err:  # pragma: no branch
        sample_val_err = real_val_err

    openai_outcomes.extend(
        [
            sample_val_err,
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(parsed=None, content=None, refusal="unsafe")
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(parsed=None, content="   ", refusal=None)
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(parsed=None, content="not-json", refusal=None)
                    )
                ],
                usage=None,
            ),
            RuntimeError("401 Unauthorized"),
        ]
    )

    class FakeBetaCompletions:
        def parse(self, *, model, messages, response_format):
            item = openai_outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    class FakeCompletions:
        def create(self, **kwargs):
            fallback_calls["n"] += 1
            raise AssertionError("Should not fall back on ValidationError")

    class FakeOpenAI:
        def __init__(self, *, api_key: str, base_url: str | None = None):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=FakeBetaCompletions())
            )
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("packgen.providers.openai_compat.openai.OpenAI", FakeOpenAI)
    oai = create_provider("openai")

    with pytest.raises(StructuredOutputError, match="failed validation"):
        oai.generate_structured("sys", "usr", _Mini)
    assert fallback_calls["n"] == 0

    with pytest.raises(StructuredOutputError, match="refused"):
        oai.generate_structured("sys", "usr", _Mini)
    with pytest.raises(StructuredOutputError, match="empty"):
        oai.generate_structured("sys", "usr", _Mini)
    with pytest.raises(StructuredOutputError, match="invalid JSON"):
        oai.generate_structured("sys", "usr", _Mini)
    with pytest.raises(ProviderError) as oai_exc:
        oai.generate_structured("sys", "usr", _Mini)
    assert type(oai_exc.value) is ProviderError
