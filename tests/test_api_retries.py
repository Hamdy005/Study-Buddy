from __future__ import annotations

import importlib
from types import SimpleNamespace

import httpx
import pytest

from src.rag import crag_llm
from src.rag.constants import (
    DEFAULT_EVALUATOR_MODEL,
    DEFAULT_FALLBACK_MODEL,
    GROQ_RATE_LIMIT_FALLBACK_MODEL,
    DEFAULT_ROUTER_MODEL,
)
from src.rag.crag_llm import (
    LangChainLLM,
    _retry_after_seconds,
    astream_with_api_retries,
    is_retryable_api_error,
    ainvoke_with_api_retries,
    invoke_with_api_retries,
)
from src.rag.schemas import EvaluatorOutput, RouterOutput


def _http_error(status: int, headers: dict[str, str] | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(status, headers=headers, request=request)
    return httpx.HTTPStatusError("offline test error", request=request, response=response)


def _disable_retry_lock(monkeypatch):
    monkeypatch.setattr(crag_llm, "_acquire_retry_slot", lambda: object())
    monkeypatch.setattr(crag_llm, "_release_retry_slot", lambda _slot: None)

    async def acquire_async_slot():
        return object()

    async def release_async_slot(_slot):
        return None

    monkeypatch.setattr(crag_llm, "_acquire_async_retry_slot", acquire_async_slot)
    monkeypatch.setattr(crag_llm, "_release_async_retry_slot", release_async_slot)


def test_retry_after_supports_seconds_and_http_date():
    seconds_error = _http_error(429, {"Retry-After": "7"})
    assert _retry_after_seconds(seconds_error) == 7

    date_error = _http_error(429, {"Retry-After": "Thu, 01 Jan 1970 00:00:15 GMT"})
    assert _retry_after_seconds(date_error, now=10) == 5


def test_sync_retries_honor_retry_after(monkeypatch):
    _disable_retry_lock(monkeypatch)
    delays = []
    monkeypatch.setattr(crag_llm.time, "sleep", delays.append)
    calls = 0

    def call():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(429, {"Retry-After": "6"})
        return "ok"

    assert invoke_with_api_retries(call, operation="offline test") == "ok"
    assert calls == 2
    assert delays == [6]


def test_sync_fallback_delays_use_exponential_backoff_with_jitter(monkeypatch):
    _disable_retry_lock(monkeypatch)
    delays = []
    monkeypatch.setattr(crag_llm.time, "sleep", delays.append)
    monkeypatch.setattr(crag_llm.random, "uniform", lambda _low, _high: 0.5)
    calls = 0

    def call():
        nonlocal calls
        calls += 1
        raise _http_error(503)

    with pytest.raises(httpx.HTTPStatusError):
        invoke_with_api_retries(call, operation="offline test")

    assert calls == 4  # Initial attempt plus three API retries.
    assert delays == [2.5, 4.5, 8.5]


def test_non_retryable_4xx_is_not_retried(monkeypatch):
    _disable_retry_lock(monkeypatch)
    delays = []
    monkeypatch.setattr(crag_llm.time, "sleep", delays.append)
    calls = 0

    def call():
        nonlocal calls
        calls += 1
        raise _http_error(400)

    with pytest.raises(httpx.HTTPStatusError):
        invoke_with_api_retries(call, operation="offline test")

    assert calls == 1
    assert delays == []
    assert is_retryable_api_error(_http_error(429))
    assert is_retryable_api_error(_http_error(503))
    assert is_retryable_api_error(TimeoutError("temporary timeout"))
    assert not is_retryable_api_error(_http_error(401))
    assert not is_retryable_api_error(ValueError("not transient"))


def test_secondary_model_is_used_immediately_for_rate_limit(monkeypatch):
    _disable_retry_lock(monkeypatch)
    delays = []
    monkeypatch.setattr(crag_llm.time, "sleep", delays.append)
    primary_calls = 0
    secondary_calls = []

    def primary_call():
        nonlocal primary_calls
        primary_calls += 1
        raise _http_error(429)

    result = invoke_with_api_retries(
        primary_call,
        operation="offline primary",
        rate_limit_fallback=lambda: secondary_calls.append("used") or "secondary result",
    )

    assert primary_calls == 1
    assert secondary_calls == ["used"]
    assert result == "secondary result"
    assert delays == []


def test_secondary_model_is_not_used_for_other_transient_statuses(monkeypatch):
    _disable_retry_lock(monkeypatch)
    monkeypatch.setattr(crag_llm.time, "sleep", lambda _delay: None)
    secondary_calls = []

    with pytest.raises(httpx.HTTPStatusError):
        invoke_with_api_retries(
            lambda: (_ for _ in ()).throw(_http_error(503)),
            operation="offline primary",
            rate_limit_fallback=lambda: secondary_calls.append("used"),
        )

    assert secondary_calls == []


def test_provider_clients_disable_sdk_retries(monkeypatch):
    rag_module = importlib.import_module("src.rag.rag")
    captured = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(rag_module, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setenv("GROQ_API_KEY", "offline-test-key")

    rag_module.get_chat_model(model="qwen/qwen3.8-27b")
    rag_module.get_rag_router_llm(model="qwen/qwen3.8-27b")
    rag_module.get_rag_fallback_llm()

    assert len(captured) == 3
    assert all(call["max_retries"] == 0 for call in captured)
    assert [call["model"] for call in captured] == [
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-27b",
        GROQ_RATE_LIMIT_FALLBACK_MODEL,
    ]
    assert DEFAULT_FALLBACK_MODEL == "qwen/qwen3.8-27b"
    assert all(call["base_url"] == "https://api.groq.com/openai/v1" for call in captured)


@pytest.mark.anyio
async def test_async_model_path_honors_retry_after(monkeypatch):
    _disable_retry_lock(monkeypatch)
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)
    calls = 0

    async def call():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(429, {"Retry-After": "4"})
        return "ok"

    assert await ainvoke_with_api_retries(call, operation="offline async test") == "ok"
    assert calls == 2
    assert delays == [4]


@pytest.mark.anyio
async def test_async_rate_limit_uses_secondary_model_immediately(monkeypatch):
    _disable_retry_lock(monkeypatch)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)
    primary_calls = 0
    secondary_calls = []

    async def primary_call():
        nonlocal primary_calls
        primary_calls += 1
        raise _http_error(429)

    async def secondary_call():
        secondary_calls.append("used")
        return "secondary result"

    result = await ainvoke_with_api_retries(
        primary_call,
        operation="offline primary",
        rate_limit_fallback=secondary_call,
    )

    assert primary_calls == 1
    assert secondary_calls == ["used"]
    assert result == "secondary result"


@pytest.mark.anyio
async def test_langchain_llm_switches_to_groq_backup_after_primary_429(monkeypatch):
    _disable_retry_lock(monkeypatch)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)
    calls = {"primary": 0, "backup": 0}

    class FakeModel:
        async def ainvoke(self, _prompt):
            calls["primary"] += 1
            raise _http_error(429)

    class FakeBackupModel:
        async def ainvoke(self, _prompt):
            calls["backup"] += 1
            return SimpleNamespace(content="backup response")

    rag_module = importlib.import_module("src.rag.rag")

    def fake_get_chat_model(model, **_kwargs):
        assert model == GROQ_RATE_LIMIT_FALLBACK_MODEL
        return FakeBackupModel()

    monkeypatch.setattr(rag_module, "get_chat_model", fake_get_chat_model)
    result = await LangChainLLM(chat_model=FakeModel()).ainvoke("offline prompt")

    assert result == "backup response"
    assert calls == {"primary": 1, "backup": 1}


@pytest.mark.anyio
async def test_stream_uses_groq_backup_when_primary_is_rate_limited(monkeypatch):
    _disable_retry_lock(monkeypatch)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)
    calls = {"primary": 0, "backup": 0}

    class FakePrimaryModel:
        async def astream(self, _prompt):
            calls["primary"] += 1
            raise _http_error(429)
            yield

    class FakeBackupModel:
        async def astream(self, _prompt):
            calls["backup"] += 1
            yield SimpleNamespace(content="backup stream")

    rag_module = importlib.import_module("src.rag.rag")
    monkeypatch.setattr(
        rag_module,
        "get_chat_model",
        lambda model, **_kwargs: FakeBackupModel(),
    )
    tokens = [
        token
        async for token in LangChainLLM(chat_model=FakePrimaryModel()).astream(
            "offline prompt"
        )
    ]

    assert tokens == ["backup stream"]
    assert calls == {"primary": 1, "backup": 1}


@pytest.mark.anyio
async def test_fallback_priority_is_gpt_oss_then_gemini_35_then_gemini_31(monkeypatch):
    _disable_retry_lock(monkeypatch)
    calls = []

    class RateLimitedModel:
        async def ainvoke(self, _prompt):
            calls.append("primary")
            raise _http_error(429)

    class FakeGroqBackup:
        async def ainvoke(self, _prompt):
            calls.append("openai/gpt-oss-20b")
            raise _http_error(429)

    class FakeGemini:
        def __init__(self, model, **_kwargs):
            self.model = model

        async def ainvoke(self, _prompt):
            calls.append(self.model)
            if self.model == "gemini-3.5-flash-lite":
                raise _http_error(429)
            return SimpleNamespace(content="last fallback")

    rag_module = importlib.import_module("src.rag.rag")
    monkeypatch.setattr(
        rag_module,
        "get_chat_model",
        lambda **_kwargs: FakeGroqBackup(),
    )
    google_module = importlib.import_module("langchain_google_genai")
    monkeypatch.setattr(google_module, "ChatGoogleGenerativeAI", FakeGemini)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")

    result = await LangChainLLM(chat_model=RateLimitedModel()).ainvoke("offline")

    assert result == "last fallback"
    assert calls == [
        "primary",
        "openai/gpt-oss-20b",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


@pytest.mark.anyio
async def test_async_stream_retries_before_first_chunk(monkeypatch):
    _disable_retry_lock(monkeypatch)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)

    class FakeChatModel:
        def __init__(self):
            self.calls = 0

        async def astream(self, _prompt):
            self.calls += 1
            if self.calls == 1:
                raise _http_error(429, {"Retry-After": "0"})
            yield SimpleNamespace(content="streamed")

    model = FakeChatModel()
    result = [
        chunk
        async for chunk in astream_with_api_retries(
            lambda: model.astream("offline prompt")
        )
    ]

    assert model.calls == 2
    assert [chunk.content for chunk in result] == ["streamed"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("schema", "content", "expected", "model_name"),
    [
        (
            RouterOutput,
            "SEARCH_QUERY: transformer attention mechanism",
            "transformer attention mechanism",
            DEFAULT_ROUTER_MODEL,
        ),
        (
            EvaluatorOutput,
            "VERDICT: correct\nCAUSE: none\nMISSING:",
            "correct",
            DEFAULT_EVALUATOR_MODEL,
        ),
    ],
)
async def test_router_and_evaluator_paths_retry_rate_limits(
    monkeypatch, schema, content, expected, model_name
):
    _disable_retry_lock(monkeypatch)

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(crag_llm.asyncio, "sleep", fake_sleep)

    class FakeChatModel:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, _prompt):
            self.calls += 1
            raise _http_error(429, {"Retry-After": "45"})

    class FakeBackupModel:
        async def ainvoke(self, _prompt):
            return SimpleNamespace(content=content)

    rag_module = importlib.import_module("src.rag.rag")
    monkeypatch.setattr(
        rag_module,
        "get_chat_model",
        lambda model, **_kwargs: FakeBackupModel(),
    )

    model = FakeChatModel()
    result = await LangChainLLM(
        chat_model=model, model_name=model_name
    ).ainvoke_structured("offline prompt", schema)

    assert model.calls == 1
    if schema is RouterOutput:
        assert result.search_query == expected
    else:
        assert result.verdict == expected
