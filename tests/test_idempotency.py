"""
Offline unit & integration tests for API idempotency across:
  - src/idempotency.py (key validation, canonical hashing, Redis + memory fallback,
    concurrent in-flight lock coalescing, 409 timeout, 422 payload mismatch, error release)
  - POST /api/quiz/generate
  - POST /api/quiz/save-result
  - POST /api/materials/summarize
  - POST /api/tutor/ask
  - POST /api/tutor/sessions
  - POST /api/tutor/chat/save
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from src.dependencies import get_current_user, get_current_user_id
from src.idempotency import (
    IDEMPOTENCY_HEADER_NAME,
    IDEMPOTENCY_REPLAY_HEADER,
    acquire_idempotency,
    clear_idempotency_memory,
    complete_idempotency,
    compute_request_hash,
    release_idempotency,
    resolve_idempotency_key,
)
from src.quiz_generator.routes import router as quiz_router
from src.rag.routes import router as tutor_router
from src.summary_generator.routes import router as summary_router


class FakeRedis:
    """Minimal in-memory Redis mock supporting set(nx, ex), get, delete."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def delete(self, key: str) -> int:
        return 1 if self.data.pop(key, None) is not None else 0


@pytest.fixture(autouse=True)
def clean_idempotency_state():
    clear_idempotency_memory()
    with patch("src.idempotency.get_redis", return_value=None):
        yield
    clear_idempotency_memory()


def _build_test_app(user_id_box: list[str] | None = None) -> FastAPI:
    app = FastAPI()
    app.include_router(quiz_router)
    app.include_router(summary_router)
    app.include_router(tutor_router)

    uid_box = user_id_box or ["user-1"]

    async def fake_user_id() -> str:
        return uid_box[0]

    async def fake_user() -> dict:
        return {"id": uid_box[0], "email": f"{uid_box[0]}@example.com"}

    app.dependency_overrides[get_current_user_id] = fake_user_id
    app.dependency_overrides[get_current_user] = fake_user
    return app


# ── Unit tests for src/idempotency.py ────────────────────────────────────────


def test_resolve_idempotency_key_validation():
    assert resolve_idempotency_key(None, None) is None
    assert resolve_idempotency_key("  abc-123  ", "body-key") == "abc-123"
    assert resolve_idempotency_key(None, "body-key") == "body-key"

    with pytest.raises(HTTPException) as exc_empty:
        resolve_idempotency_key("   ")
    assert exc_empty.value.status_code == 400

    with pytest.raises(HTTPException) as exc_long:
        resolve_idempotency_key("x" * 129)
    assert exc_long.value.status_code == 400

    with pytest.raises(HTTPException) as exc_ws:
        resolve_idempotency_key("bad key")
    assert exc_ws.value.status_code == 400


def test_compute_request_hash_ignores_idempotency_key():
    h1 = compute_request_hash({"b": 2, "a": 1, "idempotency_key": "k1"})
    h2 = compute_request_hash({"a": 1, "b": 2, "idempotency_key": "k2"})
    h3 = compute_request_hash({"a": 1, "b": 3})
    assert h1 == h2
    assert h1 != h3


@pytest.mark.anyio
async def test_idempotency_redis_lifecycle_and_user_isolation():
    fake_redis = FakeRedis()
    with patch("src.idempotency.get_redis", return_value=fake_redis):
        h = compute_request_hash({"material_id": "m1"})
        lease_a = await acquire_idempotency(scope="summarize", user_id="user-a", key="k1", request_hash=h)
        assert lease_a is not None and not lease_a.is_replay
        assert lease_a.backend == "redis"

        # Different user with same key must NOT see user-a's lock/replay
        lease_b = await acquire_idempotency(scope="summarize", user_id="user-b", key="k1", request_hash=h)
        assert lease_b is not None and not lease_b.is_replay

        await complete_idempotency(lease_a, {"summary": "done-a"})
        replay_a = await acquire_idempotency(scope="summarize", user_id="user-a", key="k1", request_hash=h)
        assert replay_a is not None and replay_a.is_replay
        assert replay_a.replay_response == {"summary": "done-a"}

        # Payload mismatch returns 422
        with pytest.raises(HTTPException) as exc_422:
            await acquire_idempotency(
                scope="summarize",
                user_id="user-a",
                key="k1",
                request_hash=compute_request_hash({"material_id": "m2"}),
            )
        assert exc_422.value.status_code == 422


@pytest.mark.anyio
async def test_idempotency_in_flight_conflict_and_release():
    h = compute_request_hash({"x": 1})
    lease = await acquire_idempotency(scope="quiz_gen", user_id="u1", key="k-lock", request_hash=h)
    assert lease is not None and not lease.is_replay

    # Second concurrent caller times out if wait_s is tiny -> 409
    with pytest.raises(HTTPException) as exc_409:
        await acquire_idempotency(
            scope="quiz_gen",
            user_id="u1",
            key="k-lock",
            request_hash=h,
            wait_s=0.05,
            poll_interval_s=0.02,
        )
    assert exc_409.value.status_code == 409
    assert exc_409.value.headers["Retry-After"] == "2"

    # Releasing after failure allows retry
    await release_idempotency(lease)
    retry_lease = await acquire_idempotency(scope="quiz_gen", user_id="u1", key="k-lock", request_hash=h)
    assert retry_lease is not None and not retry_lease.is_replay


# ── Endpoint integration tests ───────────────────────────────────────────────


@pytest.mark.anyio
async def test_quiz_generate_idempotency_replay_and_concurrent_coalescing():
    app = _build_test_app()
    llm_calls = 0
    save_calls = 0
    quota_calls = 0

    def fake_quiz_gen(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        return {"mcq": [{"question": "Q1"}], "tf": []}

    def fake_save_quiz(**kwargs):
        nonlocal save_calls
        save_calls += 1
        return {"id": f"quiz-{save_calls}"}

    def fake_quota(*args, **kwargs):
        nonlocal quota_calls
        quota_calls += 1
        return True

    with (
        patch("src.quiz_generator.routes.atomic_check_and_increment_daily_limit", side_effect=fake_quota),
        patch("src.quiz_generator.routes.get_material", return_value={"id": "mat-1", "user_id": "user-1", "status": "ready"}),
        patch("src.quiz_generator.routes.get_chunks", return_value=[{"content": "chunk 1"}]),
        patch("src.quiz_generator.routes.get_summary", return_value={"summary": "sum"}),
        patch("src.quiz_generator.routes.smart_quiz_generator", side_effect=fake_quiz_gen),
        patch("src.quiz_generator.routes.save_quiz", side_effect=fake_save_quiz),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"source_type": "pdf", "material_id": "mat-1", "difficulty": "medium", "mcq_count": 1, "tf_count": 1}
            headers = {IDEMPOTENCY_HEADER_NAME: "quiz-req-1"}

            # Concurrent double-click with same key
            r1, r2 = await asyncio.gather(
                client.post("/api/quiz/generate", json=payload, headers=headers),
                client.post("/api/quiz/generate", json=payload, headers=headers),
            )
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json() == r2.json() == {"quiz": {"mcq": [{"question": "Q1"}], "tf": []}, "quiz_id": "quiz-1"}
            assert llm_calls == 1
            assert save_calls == 1
            assert quota_calls == 1
            assert sum(1 for r in (r1, r2) if r.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true") == 1

            # Sequential retry also replays without consuming quota or calling LLM
            r3 = await client.post("/api/quiz/generate", json=payload, headers=headers)
            assert r3.status_code == 200
            assert r3.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert llm_calls == 1
            assert quota_calls == 1

            # Reusing same key with different payload -> 422
            bad = await client.post(
                "/api/quiz/generate",
                json={**payload, "mcq_count": 3},
                headers=headers,
            )
            assert bad.status_code == 422


@pytest.mark.anyio
async def test_quiz_generate_releases_lock_and_refunds_quota_on_failure():
    app = _build_test_app()
    attempts = 0
    refunds = 0

    def flaky_quiz_gen(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient LLM failure")
        return {"mcq": [], "tf": []}

    def fake_decrement(user_id: str):
        nonlocal refunds
        refunds += 1

    with (
        patch("src.quiz_generator.routes.atomic_check_and_increment_daily_limit", return_value=True),
        patch("src.quiz_generator.routes.decrement_daily_usage", side_effect=fake_decrement),
        patch("src.quiz_generator.routes.get_material", return_value={"id": "mat-1", "user_id": "user-1", "status": "ready"}),
        patch("src.quiz_generator.routes.get_chunks", return_value=[{"content": "chunk"}]),
        patch("src.quiz_generator.routes.get_summary", return_value=None),
        patch("src.quiz_generator.routes.smart_quiz_generator", side_effect=flaky_quiz_gen),
        patch("src.quiz_generator.routes.save_quiz", return_value={"id": "quiz-ok"}),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"source_type": "pdf", "material_id": "mat-1", "difficulty": "easy", "mcq_count": 1, "tf_count": 1}
            headers = {IDEMPOTENCY_HEADER_NAME: "quiz-retry-1"}

            r1 = await client.post("/api/quiz/generate", json=payload, headers=headers)
            assert r1.status_code == 500
            assert refunds == 1

            # Same key can retry immediately after failure
            r2 = await client.post("/api/quiz/generate", json=payload, headers=headers)
            assert r2.status_code == 200
            assert r2.json()["quiz_id"] == "quiz-ok"


@pytest.mark.anyio
async def test_quiz_save_result_idempotency():
    app = _build_test_app()
    save_mock = MagicMock()

    with patch("src.quiz_generator.routes.save_quiz_result", save_mock):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"quiz_id": "q-1", "result_data": {"score": 4, "total": 5}}
            headers = {IDEMPOTENCY_HEADER_NAME: "attempt-1"}

            r1 = await client.post("/api/quiz/save-result", json=payload, headers=headers)
            r2 = await client.post("/api/quiz/save-result", json=payload, headers=headers)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r2.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert save_mock.call_count == 1


@pytest.mark.anyio
async def test_summarize_idempotency_prevents_duplicate_llm_call():
    app = _build_test_app()
    summarizer_mock = MagicMock(return_value="Clean summary")
    save_summary_mock = MagicMock()
    quota_mock = MagicMock(return_value=True)

    with (
        patch("src.summary_generator.routes.atomic_check_and_increment_daily_limit", quota_mock),
        patch("src.summary_generator.routes.get_material", return_value={"id": "mat-1", "user_id": "user-1", "source_type": "pdf"}),
        patch("src.summary_generator.routes.get_chunks", return_value=[{"content": "hello world"}]),
        patch("src.summary_generator.routes.summarizer", summarizer_mock),
        patch("src.summary_generator.routes.save_summary", save_summary_mock),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"material_id": "mat-1"}
            headers = {IDEMPOTENCY_HEADER_NAME: "sum-1"}

            r1 = await client.post("/api/materials/summarize", json=payload, headers=headers)
            r2 = await client.post("/api/materials/summarize", json=payload, headers=headers)

            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json() == r2.json()
            assert r2.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert summarizer_mock.call_count == 1
            assert save_summary_mock.call_count == 1
            assert quota_mock.call_count == 1


@pytest.mark.anyio
async def test_tutor_ask_idempotency_prevents_duplicate_crag_and_messages():
    app = _build_test_app()
    crag_mock = AsyncMock(return_value=SimpleNamespace(answer="Mitochondria is the powerhouse.", intent="simple", low_confidence=False))
    append_msg_mock = MagicMock()
    append_mem_mock = MagicMock()
    fake_tracer = MagicMock()
    fake_tracer.run_id = "run-123"

    with (
        patch("src.rag.routes.get_session_messages", return_value=[]),
        patch("src.rag.routes.get_or_create_memory", return_value=(None, "mem-1")),
        patch("src.rag.routes.append_session_message", append_msg_mock),
        patch("src.rag.routes.append_memory_message", append_mem_mock),
        patch("src.rag.routes.run_crag", crag_mock),
        patch("src.rag.routes.ChatTracer", return_value=fake_tracer),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {"query": "What is mitochondria?", "source_type": "web", "session_id": "sess-1"}
            headers = {IDEMPOTENCY_HEADER_NAME: "ask-1"}

            r1 = await client.post("/api/tutor/ask", json=payload, headers=headers)
            r2 = await client.post("/api/tutor/ask", json=payload, headers=headers)

            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json() == r2.json()
            assert r2.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert crag_mock.await_count == 1
            # Only 1 user + 1 assistant DB append, and 1 user + 1 assistant Redis memory append
            assert append_msg_mock.call_count == 2
            assert append_mem_mock.call_count == 2


@pytest.mark.anyio
async def test_tutor_sessions_and_chat_save_idempotency():
    app = _build_test_app()
    mat_uuid = str(uuid.uuid4())
    session_mock = MagicMock(return_value={"id": "sess-99", "material_id": mat_uuid, "title": "Chat Session"})
    save_chat_mock = MagicMock()

    with (
        patch("src.rag.routes.create_chat_session", session_mock),
        patch("src.rag.routes.save_chat_messages", save_chat_mock),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # POST /api/tutor/sessions double-click
            s1 = await client.post(
                "/api/tutor/sessions",
                json={"material_id": mat_uuid, "title": "Study"},
                headers={IDEMPOTENCY_HEADER_NAME: "sess-key-1"},
            )
            s2 = await client.post(
                "/api/tutor/sessions",
                json={"material_id": mat_uuid, "title": "Study"},
                headers={IDEMPOTENCY_HEADER_NAME: "sess-key-1"},
            )
            assert s1.status_code == 200 and s2.status_code == 200
            assert s1.json() == s2.json() == {"id": "sess-99", "material_id": mat_uuid, "title": "Chat Session"}
            assert s2.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert session_mock.call_count == 1

            # POST /api/tutor/chat/save retry (also tests body idempotency_key fallback)
            c1 = await client.post(
                "/api/tutor/chat/save",
                json={"material_id": mat_uuid, "messages": [{"role": "user", "content": "hi"}], "idempotency_key": "chat-save-1"},
            )
            c2 = await client.post(
                "/api/tutor/chat/save",
                json={"material_id": mat_uuid, "messages": [{"role": "user", "content": "hi"}]},
                headers={IDEMPOTENCY_HEADER_NAME: "chat-save-1"},
            )
            assert c1.status_code == 200 and c2.status_code == 200
            assert c2.headers.get(IDEMPOTENCY_REPLAY_HEADER) == "true"
            assert save_chat_mock.call_count == 1
