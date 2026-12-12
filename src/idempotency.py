"""
Prevents duplicate expensive LLM calls and duplicate database writes across
retries, timeouts, and UI double-clicks.

Design:
  - Accepts `Idempotency-Key` HTTP header (or optional `idempotency_key` body field).
  - Scopes keys by `(scope, user_id, sha256(key))` so users and endpoints are isolated.
  - Computes a canonical SHA-256 hash of the request payload and rejects key reuse
    with a mismatched payload (HTTP 422).
  - Acquires an atomic `in_progress` lock (`SET NX EX`) before executing the handler:
      * Concurrent duplicate requests wait briefly for the in-flight execution to
        complete and receive the exact cached response (avoiding a second LLM call),
        or receive HTTP 409 Conflict with `Retry-After` if still running.
      * Failed requests release the `in_progress` lock so clients can safely retry.
      * Completed responses are cached for the route's configured TTL and replayed
        with `X-Idempotent-Replay: true`.
  - Uses Redis when configured/reachable, with a thread-safe in-memory TTL fallback.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Optional

from fastapi import HTTPException, Response
from fastapi.encoders import jsonable_encoder
from loguru import logger
from pydantic import BaseModel

from src.redis_client import get_redis

# ── Shared Idempotency Constants ─────────────────────────────────────────────

IDEMPOTENCY_HEADER_NAME = "Idempotency-Key"
IDEMPOTENCY_REPLAY_HEADER = "X-Idempotent-Replay"
IDEMPOTENCY_KEY_MAX_LEN = 128
IDEMPOTENCY_REDIS_PREFIX = "idempotency"

IDEMPOTENCY_DEFAULT_TTL_S = 86400          # 24 hours for completed response cache
IDEMPOTENCY_DEFAULT_LOCK_TTL_S = 180       # 3 minutes for in-flight LLM generation
IDEMPOTENCY_IN_FLIGHT_WAIT_S = 15.0        # Wait window for concurrent duplicate before 409
IDEMPOTENCY_POLL_INTERVAL_S = 0.15         # Async poll cadence while waiting on in-flight    
IDEMPOTENCY_MEMORY_MAX_ENTRIES = 2000      # Cap for in-memory fallback store


@dataclass(frozen=True)
class IdempotencyLease:
    """Represents an acquired lock or a replayed cached response for a request."""

    key: str
    storage_key: str
    owner: str
    request_hash: str
    lock_ttl_s: int
    result_ttl_s: int
    backend: Literal["redis", "memory"]
    replay_response: Optional[dict[str, Any]] = None

    @property
    def is_replay(self) -> bool:
        return self.replay_response is not None


# ── In-memory fallback store (dev / no-Redis / test environments) ────────────

_memory_store: dict[str, tuple[float, dict[str, Any]]] = {}
_memory_lock = threading.Lock()


def clear_idempotency_memory() -> None:
    """Clear the in-memory idempotency store (primarily for unit tests)."""
    with _memory_lock:
        _memory_store.clear()


def _purge_expired_memory_locked(now: float) -> None:
    expired = [k for k, (exp, _) in _memory_store.items() if exp <= now]
    for k in expired:
        _memory_store.pop(k, None)
    if len(_memory_store) >= IDEMPOTENCY_MEMORY_MAX_ENTRIES:
        # Evict oldest entries by expiration timestamp
        oldest = sorted(_memory_store.items(), key=lambda item: item[1][0])
        to_remove = len(_memory_store) - IDEMPOTENCY_MEMORY_MAX_ENTRIES + 1
        for k, _ in oldest[:to_remove]:
            _memory_store.pop(k, None)


# ── Key & Payload Helpers ────────────────────────────────────────────────────


def resolve_idempotency_key(
    header_key: Optional[str] = None,
    body_key: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve and validate the idempotency key from the HTTP header or request body.
    Returns None if no key was supplied. Raises HTTP 400 if supplied but invalid.
    """
    raw = header_key if header_key is not None else body_key
    if raw is None:
        return None

    key = raw.strip()
    if not key:
        raise HTTPException(400, f"{IDEMPOTENCY_HEADER_NAME} must not be empty.")
    if len(key) > IDEMPOTENCY_KEY_MAX_LEN:
        raise HTTPException(
            400,
            f"{IDEMPOTENCY_HEADER_NAME} exceeds maximum length of {IDEMPOTENCY_KEY_MAX_LEN} characters.",
        )
    if any(ord(c) < 32 or c.isspace() for c in key):
        raise HTTPException(
            400,
            f"{IDEMPOTENCY_HEADER_NAME} must not contain whitespace or control characters.",
        )
    return key


def compute_request_hash(payload: BaseModel | dict[str, Any] | Any) -> str:
    """Compute a deterministic SHA-256 fingerprint for the request payload."""
    if isinstance(payload, BaseModel):
        data = payload.model_dump(mode="json", exclude={"idempotency_key"})
    elif isinstance(payload, dict):
        data = {k: v for k, v in payload.items() if k != "idempotency_key"}
    else:
        data = jsonable_encoder(payload)

    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_storage_key(scope: str, user_id: str, key: str) -> str:
    key_digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"{IDEMPOTENCY_REDIS_PREFIX}:{scope}:{user_id}:{key_digest}"


# ── Backend Primitives ───────────────────────────────────────────────────────


def _try_acquire_redis(
    client: Any,
    storage_key: str,
    record: dict[str, Any],
    lock_ttl_s: int,
) -> tuple[bool, Optional[dict[str, Any]]]:
    payload = json.dumps(record, separators=(",", ":"))
    acquired = bool(client.set(storage_key, payload, nx=True, ex=lock_ttl_s))
    if acquired:
        return True, None
    raw = client.get(storage_key)
    if not raw:
        return False, None
    return False, json.loads(raw)


def _try_acquire_memory(
    storage_key: str,
    record: dict[str, Any],
    lock_ttl_s: int,
) -> tuple[bool, Optional[dict[str, Any]]]:
    now = time.monotonic()
    with _memory_lock:
        _purge_expired_memory_locked(now)
        existing = _memory_store.get(storage_key)
        if existing is not None and existing[0] > now:
            return False, dict(existing[1])
        _memory_store[storage_key] = (now + lock_ttl_s, dict(record))
        return True, None


def _complete_redis(client: Any, lease: IdempotencyLease, record: dict[str, Any]) -> None:
    raw = client.get(lease.storage_key)
    if raw:
        existing = json.loads(raw)
        if existing.get("owner") != lease.owner:
            return
    client.set(lease.storage_key, json.dumps(record, separators=(",", ":")), ex=lease.result_ttl_s)


def _complete_memory(lease: IdempotencyLease, record: dict[str, Any]) -> None:
    now = time.monotonic()
    with _memory_lock:
        existing = _memory_store.get(lease.storage_key)
        if existing is not None and existing[0] > now and existing[1].get("owner") != lease.owner:
            return
        _memory_store[lease.storage_key] = (now + lease.result_ttl_s, dict(record))


def _release_redis(client: Any, lease: IdempotencyLease) -> None:
    raw = client.get(lease.storage_key)
    if not raw:
        return
    existing = json.loads(raw)
    if existing.get("owner") == lease.owner and existing.get("status") == "in_progress":
        client.delete(lease.storage_key)


def _release_memory(lease: IdempotencyLease) -> None:
    with _memory_lock:
        existing = _memory_store.get(lease.storage_key)
        if existing is None:
            return
        _, data = existing
        if data.get("owner") == lease.owner and data.get("status") == "in_progress":
            _memory_store.pop(lease.storage_key, None)


# ── Public Async Lifecycle API ───────────────────────────────────────────────


async def acquire_idempotency(
    *,
    scope: str,
    user_id: str,
    key: Optional[str],
    request_hash: str,
    lock_ttl_s: int = IDEMPOTENCY_DEFAULT_LOCK_TTL_S,
    result_ttl_s: int = IDEMPOTENCY_DEFAULT_TTL_S,
    wait_s: float = IDEMPOTENCY_IN_FLIGHT_WAIT_S,
    poll_interval_s: float = IDEMPOTENCY_POLL_INTERVAL_S,
) -> Optional[IdempotencyLease]:
    """
    Acquire an idempotency lock or return a replay lease for a completed request.

    Returns None when `key` is None (idempotency not requested).
    Raises:
      - HTTP 422 if the same key is reused with a different request payload.
      - HTTP 409 if an identical request is still in flight after `wait_s`.
    """
    if key is None:
        return None

    storage_key = _build_storage_key(scope, user_id, key)
    owner = str(uuid.uuid4())
    in_progress_record = {
        "status": "in_progress",
        "owner": owner,
        "request_hash": request_hash,
        "response": None,
        "created_at": time.time(),
    }

    deadline = time.monotonic() + max(0.0, wait_s)

    while True:
        redis_client = get_redis()
        backend: Literal["redis", "memory"] = "memory"
        acquired = False
        existing: Optional[dict[str, Any]] = None

        if redis_client is not None:
            try:
                acquired, existing = await asyncio.to_thread(
                    _try_acquire_redis,
                    redis_client,
                    storage_key,
                    in_progress_record,
                    lock_ttl_s,
                )
                backend = "redis"
            except Exception as e:
                logger.warning(f"Redis idempotency acquire failed ({e}); falling back to memory.")
                redis_client = None

        if redis_client is None:
            acquired, existing = _try_acquire_memory(storage_key, in_progress_record, lock_ttl_s)
            backend = "memory"

        if acquired:
            return IdempotencyLease(
                key=key,
                storage_key=storage_key,
                owner=owner,
                request_hash=request_hash,
                lock_ttl_s=lock_ttl_s,
                result_ttl_s=result_ttl_s,
                backend=backend,
                replay_response=None,
            )

        if existing is None:
            # Key vanished between SET NX and GET (expired or released) — retry immediately.
            if time.monotonic() >= deadline:
                raise HTTPException(
                    409,
                    "A request with this Idempotency-Key is currently in progress. Please retry shortly.",
                    headers={"Retry-After": "2"},
                )
            continue

        if existing.get("request_hash") != request_hash:
            raise HTTPException(
                422,
                "Idempotency-Key cannot be reused with a different request payload.",
            )

        if existing.get("status") == "completed":
            return IdempotencyLease(
                key=key,
                storage_key=storage_key,
                owner=owner,
                request_hash=request_hash,
                lock_ttl_s=lock_ttl_s,
                result_ttl_s=result_ttl_s,
                backend=backend,
                replay_response=existing.get("response"),
            )

        # Status is "in_progress" — wait briefly for the concurrent request to finish
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(
                409,
                "A request with this Idempotency-Key is currently in progress. Please retry shortly.",
                headers={"Retry-After": "2"},
            )
        await asyncio.sleep(min(poll_interval_s, remaining))


async def complete_idempotency(
    lease: Optional[IdempotencyLease],
    response_payload: BaseModel | dict[str, Any],
) -> None:
    """Persist the completed response so subsequent retries replay it."""
    if lease is None or lease.is_replay:
        return

    encoded = (
        response_payload.model_dump(mode="json")
        if isinstance(response_payload, BaseModel)
        else jsonable_encoder(response_payload)
    )
    record = {
        "status": "completed",
        "owner": lease.owner,
        "request_hash": lease.request_hash,
        "response": encoded,
        "created_at": time.time(),
    }

    if lease.backend == "redis":
        redis_client = get_redis()
        if redis_client is not None:
            try:
                await asyncio.to_thread(_complete_redis, redis_client, lease, record)
                return
            except Exception as e:
                logger.warning(f"Redis idempotency complete failed ({e}); storing in memory.")

    _complete_memory(lease, record)


async def release_idempotency(lease: Optional[IdempotencyLease]) -> None:
    """Release an in-progress lock after an error so the caller can safely retry."""
    if lease is None or lease.is_replay:
        return

    if lease.backend == "redis":
        redis_client = get_redis()
        if redis_client is not None:
            try:
                await asyncio.to_thread(_release_redis, redis_client, lease)
                return
            except Exception as e:
                logger.warning(f"Redis idempotency release failed ({e}); releasing memory.")

    _release_memory(lease)


def apply_idempotency_headers(
    response: Optional[Response],
    lease: Optional[IdempotencyLease],
) -> None:
    """Attach Idempotency-Key and X-Idempotent-Replay headers to the HTTP response."""
    if response is None or lease is None:
        return
    response.headers[IDEMPOTENCY_HEADER_NAME] = lease.key
    if lease.is_replay:
        response.headers[IDEMPOTENCY_REPLAY_HEADER] = "true"


async def begin_idempotency(
    *,
    scope: str,
    user_id: str,
    header_key: Optional[str],
    payload: BaseModel | dict[str, Any],
    lock_ttl_s: int = IDEMPOTENCY_DEFAULT_LOCK_TTL_S,
    result_ttl_s: int = IDEMPOTENCY_DEFAULT_TTL_S,
) -> Optional[IdempotencyLease]:
    """Resolve key, hash payload, and acquire an idempotency lock or replay lease."""

    body_key = getattr(payload, "idempotency_key", None) if isinstance(payload, BaseModel) else (
        payload.get("idempotency_key") if isinstance(payload, dict) else None
    )
    key = resolve_idempotency_key(header_key=header_key, body_key=body_key)

    if key is None:
        return None
    
    request_hash = compute_request_hash(payload)
    return await acquire_idempotency(
        scope=scope,
        user_id=user_id,
        key=key,
        request_hash=request_hash,
        lock_ttl_s=lock_ttl_s,
        result_ttl_s=result_ttl_s,
    )
