"""
LLM protocol and implementations for CRAG inside src/rag.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import os
import random
import re
import time
from datetime import timezone
from typing import Any, Protocol, TypeVar, runtime_checkable
from loguru import logger
from pydantic import BaseModel, ValidationError
from src.rag.constants import (
    GROQ_DEFAULT_MODEL,
    GROQ_RATE_LIMIT_FALLBACK_MODEL,
    GEMINI_RATE_LIMIT_FALLBACK_MODELS,
    API_BACKOFF_SECONDS,
    API_MAX_RETRIES,
    API_RETRY_JITTER_FACTOR,
    API_RETRY_JITTER_MAX_SECONDS,
    TRANSIENT_HTTP_STATUSES,
    _LOCAL_RETRY_LOCK,
    _RETRY_LOCK_NAME,
    _RETRY_LOCK_POLL_SECONDS,
    _RETRY_LOCK_TIMEOUT_SECONDS,
)

T = TypeVar("T", bound=BaseModel)


def api_error_status(exc: BaseException) -> int | None:
    """Return an HTTP status from common SDK/LangChain exception shapes."""
    for candidate in (exc, getattr(exc, "response", None)):
        if candidate is None:
            continue
        for attr in ("status_code", "status", "code"):
            value = getattr(candidate, attr, None)
            if callable(value):
                try:
                    value = value()
                except Exception:
                    value = None
            if hasattr(value, "value"):
                value = value.value
            try:
                if value is not None:
                    return int(value)
            except (TypeError, ValueError):
                pass
    # Some SDK versions expose rate limits by exception type without status.
    error_type = type(exc).__name__.lower()
    if any(marker in error_type for marker in ("ratelimit", "rate_limit", "resourceexhausted")):
        return 429
    return None


def _retry_after_seconds(exc: BaseException, *, now: float | None = None) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if not headers:
        return None
    value = headers.get("Retry-After") or headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = email.utils.parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, retry_at.timestamp() - (time.time() if now is None else now))
        except (TypeError, ValueError, OverflowError):
            return None


def is_retryable_api_error(exc: BaseException) -> bool:
    """Retry rate limits, selected transient HTTP statuses, and transport errors."""
    status = api_error_status(exc)
    if status is not None:
        return status in TRANSIENT_HTTP_STATUSES

    # Keep this explicit: arbitrary SDK/application errors must not be retried.
    try:
        import httpx

        if isinstance(
            exc,
            (httpx.TimeoutException, httpx.NetworkError, httpx.RequestError, httpx.StreamError),
        ):
            return True
    except ImportError:
        pass
    return isinstance(exc, (TimeoutError, ConnectionError))


def is_provider_api_error(exc: BaseException) -> bool:
    """Identify provider/transport errors that must not trigger parser fallbacks."""
    if api_error_status(exc) is not None:
        return True
    try:
        import httpx

        return isinstance(exc, (httpx.HTTPError, TimeoutError, ConnectionError))
    except ImportError:
        return isinstance(exc, (TimeoutError, ConnectionError))


def api_error_summary(exc: BaseException) -> str:
    """Safe error summary for logs; never includes request content or credentials."""
    status = api_error_status(exc)
    suffix = f", HTTP {status}" if status is not None else ""
    return f"{type(exc).__name__}{suffix}"


def _backoff_delay(retry_number: int) -> float:
    base = API_BACKOFF_SECONDS[min(retry_number - 1, len(API_BACKOFF_SECONDS) - 1)]
    # Positive jitter preserves the configured backoff delays as minimums.
    return base + random.uniform(
        0.0, min(API_RETRY_JITTER_MAX_SECONDS, base * API_RETRY_JITTER_FACTOR)
    )


def _acquire_retry_slot():
    """Serialize retry attempts across workers through Redis when available."""
    try:
        lock = _make_redis_retry_lock()
        if lock is not None:
            lock.acquire(blocking=True)
            return lock
    except Exception:
        # Redis is optional; use a process-local lock when it is unavailable.
        pass
    _LOCAL_RETRY_LOCK.acquire()
    return _LOCAL_RETRY_LOCK


def _make_redis_retry_lock():
    from src.redis_client import get_redis

    redis_client = get_redis()
    if redis_client is None:
        return None
    return redis_client.lock(
        _RETRY_LOCK_NAME,
        timeout=_RETRY_LOCK_TIMEOUT_SECONDS,
        blocking_timeout=None,
        thread_local=False,
    )


async def _acquire_async_retry_slot():
    """Async Redis lock acquisition that yields while another worker retries."""
    try:
        lock = await asyncio.to_thread(_make_redis_retry_lock)
        if lock is not None:
            while not await asyncio.to_thread(lock.acquire, blocking=False):
                await asyncio.sleep(_RETRY_LOCK_POLL_SECONDS)
            return lock
    except Exception:
        pass
    while not _LOCAL_RETRY_LOCK.acquire(blocking=False):
        await asyncio.sleep(_RETRY_LOCK_POLL_SECONDS)
    return _LOCAL_RETRY_LOCK


async def _release_async_retry_slot(lock: Any) -> None:
    await asyncio.to_thread(_release_retry_slot, lock)


def _release_retry_slot(lock: Any) -> None:
    try:
        lock.release()
    except Exception:
        # An expired Redis lease is safe: another worker has already taken over.
        pass


def invoke_with_api_retries(
    call, *, operation: str = "request", rate_limit_fallback=None
):
    """Invoke a synchronous LLM call with up to three API retries."""
    for attempt in range(API_MAX_RETRIES + 1):
        slot = _acquire_retry_slot() if attempt else None
        delay = None
        use_fallback = False
        try:
            return call()
        except Exception as exc:
            if not is_retryable_api_error(exc):
                raise
            if api_error_status(exc) == 429 and rate_limit_fallback is not None:
                logger.warning(
                    f"LLM {operation} received HTTP 429; switching immediately "
                    "to the next model in the fallback chain."
                )
                use_fallback = True
            elif attempt >= API_MAX_RETRIES:
                logger.warning(
                    f"LLM {operation} exhausted {API_MAX_RETRIES} retries "
                    f"({api_error_summary(exc)}); propagating error."
                )
                raise
            else:
                delay = _retry_after_seconds(exc)
                if delay is None:
                    delay = _backoff_delay(attempt + 1)
                logger.warning(
                    f"LLM {operation} transient failure ({api_error_summary(exc)}); "
                    f"retry {attempt + 1}/{API_MAX_RETRIES} in {delay:.2f}s."
                )
        finally:
            if slot is not None:
                _release_retry_slot(slot)
        if use_fallback:
            return invoke_with_api_retries(
                rate_limit_fallback,
                operation=f"{operation} secondary model",
            )
        if delay is not None:
            time.sleep(delay)
    raise RuntimeError("LLM retry loop ended unexpectedly")


async def ainvoke_with_api_retries(
    call, *, operation: str = "request", rate_limit_fallback=None
):
    """Invoke an asynchronous LLM call with up to three API retries."""
    for attempt in range(API_MAX_RETRIES + 1):
        slot = await _acquire_async_retry_slot() if attempt else None
        delay = None
        use_fallback = False
        try:
            return await call()
        except Exception as exc:
            if not is_retryable_api_error(exc):
                raise
            if api_error_status(exc) == 429 and rate_limit_fallback is not None:
                logger.warning(
                    f"LLM {operation} received HTTP 429; switching immediately "
                    "to the next model in the fallback chain."
                )
                use_fallback = True
            elif attempt >= API_MAX_RETRIES:
                logger.warning(
                    f"LLM {operation} exhausted {API_MAX_RETRIES} retries "
                    f"({api_error_summary(exc)}); propagating error."
                )
                raise
            else:
                delay = _retry_after_seconds(exc)
                if delay is None:
                    delay = _backoff_delay(attempt + 1)
                logger.warning(
                    f"LLM {operation} transient failure ({api_error_summary(exc)}); "
                    f"retry {attempt + 1}/{API_MAX_RETRIES} in {delay:.2f}s."
                )
        finally:
            if slot is not None:
                await _release_async_retry_slot(slot)
        if use_fallback:
            return await ainvoke_with_api_retries(
                rate_limit_fallback,
                operation=f"{operation} secondary model",
            )
        if delay is not None:
            await asyncio.sleep(delay)
    raise RuntimeError("LLM retry loop ended unexpectedly")


async def astream_with_api_retries(
    stream_factory, *, operation: str = "stream", rate_limit_fallback=None
):
    """Retry stream setup failures before yielding any content to the caller."""
    for attempt in range(API_MAX_RETRIES + 1):
        slot = await _acquire_async_retry_slot() if attempt else None
        delay = None
        use_fallback = False
        try:
            stream = stream_factory()
            first = await anext(stream)
        except StopAsyncIteration:
            return
        except Exception as exc:
            if not is_retryable_api_error(exc):
                raise
            if api_error_status(exc) == 429 and rate_limit_fallback is not None:
                logger.warning(
                    f"LLM {operation} received HTTP 429; switching immediately "
                    "to the next model in the fallback chain."
                )
                use_fallback = True
            elif attempt >= API_MAX_RETRIES:
                logger.warning(
                    f"LLM {operation} exhausted {API_MAX_RETRIES} retries "
                    f"({api_error_summary(exc)}); propagating error."
                )
                raise
            else:
                delay = _retry_after_seconds(exc)
                if delay is None:
                    delay = _backoff_delay(attempt + 1)
                logger.warning(
                    f"LLM {operation} transient failure ({api_error_summary(exc)}); "
                    f"retry {attempt + 1}/{API_MAX_RETRIES} in {delay:.2f}s."
                )
        finally:
            if slot is not None:
                await _release_async_retry_slot(slot)
        if use_fallback:
            async for chunk in astream_with_api_retries(
                rate_limit_fallback,
                operation=f"{operation} secondary model",
            ):
                yield chunk
            return
        if delay is not None:
            await asyncio.sleep(delay)
            continue
        yield first
        async for chunk in stream:
            yield chunk
        return


@runtime_checkable
class LLM(Protocol):
    """Protocol defining the LLM interface for text generation and structured outputs."""

    async def ainvoke(self, prompt: str) -> str:
        """Generate unstructured text from a prompt."""
        ...

    async def ainvoke_structured(self, prompt: str, schema: type[T]) -> T:
        """Generate structured output validated against a Pydantic schema."""
        ...


class LangChainLLM:
    """
    LLM wrapper delegating to a LangChain ChatModel with bounded LLM API retries.
    """

    def __init__(self, chat_model: Any = None, model_name: str | None = None):
        self._chat_model = chat_model
        self._rate_limit_fallback_models: dict[int, Any] = {}
        self.model_name = (
            model_name
            or getattr(chat_model, "model_name", None)
            or getattr(chat_model, "model", None)
            or GROQ_DEFAULT_MODEL
        )
        self.last_usage: dict[str, int] | None = None

    def _extract_usage(self, res: Any) -> None:
        usage = getattr(res, "usage_metadata", None)
        if not usage and hasattr(res, "response_metadata") and isinstance(res.response_metadata, dict):
            usage = res.response_metadata.get("token_usage") or res.response_metadata.get("usage")
        if isinstance(usage, dict):
            self.last_usage = {
                "input_tokens": usage.get("input_tokens") or usage.get("prompt_tokens") or 0,
                "output_tokens": usage.get("output_tokens") or usage.get("completion_tokens") or 0,
            }

    def _get_chat_model(self) -> Any:
        if self._chat_model is not None:
            return self._chat_model
        try:
            from src.rag.rag import get_llm
            self._chat_model = get_llm(model=self.model_name)
            if hasattr(self._chat_model, "model_name"):
                self.model_name = self._chat_model.model_name
            elif hasattr(self._chat_model, "model"):
                self.model_name = self._chat_model.model
            return self._chat_model
        except Exception:
            raise RuntimeError("No chat model provided and could not import default from src.rag.rag")

    def _get_rate_limit_fallback_model(self, index: int) -> Any:
        if index in self._rate_limit_fallback_models:
            return self._rate_limit_fallback_models[index]
        if index == 0:
            from src.rag.rag import get_chat_model

            model = get_chat_model(
                model=GROQ_RATE_LIMIT_FALLBACK_MODEL,
                temperature=0.3,
            )
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI

            model_id = GEMINI_RATE_LIMIT_FALLBACK_MODELS[index - 1]
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY is not configured in config.env.")
            model = ChatGoogleGenerativeAI(
                model=model_id,
                api_key=api_key,
                temperature=0.3,
                max_output_tokens=3500,
                timeout=120,
                max_retries=0,
            )
        self._rate_limit_fallback_models[index] = model
        return model

    def _invoke_rate_limit_fallback(self, call_factory, index: int = 0):
        model = self._get_rate_limit_fallback_model(index)
        return invoke_with_api_retries(
            lambda: call_factory(model),
            operation=f"{self.model_name} fallback {index + 1}",
            rate_limit_fallback=(
                (lambda: self._invoke_rate_limit_fallback(call_factory, index + 1))
                if index + 1 < 1 + len(GEMINI_RATE_LIMIT_FALLBACK_MODELS)
                else None
            ),
        )

    async def _ainvoke_rate_limit_fallback(self, call_factory, index: int = 0):
        model = self._get_rate_limit_fallback_model(index)
        next_fallback = (
            (lambda: self._ainvoke_rate_limit_fallback(call_factory, index + 1))
            if index + 1 < 1 + len(GEMINI_RATE_LIMIT_FALLBACK_MODELS) 
            else None
        )
        return await ainvoke_with_api_retries(
            lambda: call_factory(model),
            operation=f"{self.model_name} fallback {index + 1}",
            rate_limit_fallback=next_fallback,
        )

    async def _astream_rate_limit_fallback(self, stream_factory, index: int = 0):
        model = self._get_rate_limit_fallback_model(index)
        next_fallback = (
            (lambda: self._astream_rate_limit_fallback(stream_factory, index + 1))
            if index + 1 < 1 + len(GEMINI_RATE_LIMIT_FALLBACK_MODELS)
            else None
        )
        async for chunk in astream_with_api_retries(
            lambda: stream_factory(model),
            operation=f"{self.model_name} fallback {index + 1} stream",
            rate_limit_fallback=next_fallback,
        ):
            yield chunk

    async def ainvoke(self, prompt: str, max_tokens: int | None = None) -> str:
        model = self._get_chat_model()
        # Apply a per-call max_tokens cap if requested (e.g. to constrain generator verbosity)
        if max_tokens is not None and hasattr(model, "bind"):
            model = model.bind(max_tokens=max_tokens)
        def bind_fallback_model(fallback_model):
            if max_tokens is not None and hasattr(fallback_model, "bind"):
                return fallback_model.bind(max_tokens=max_tokens)
            return fallback_model

        if hasattr(model, "ainvoke"):
            res = await ainvoke_with_api_retries(
                lambda: model.ainvoke(prompt),
                operation=f"{self.model_name} invoke",
                rate_limit_fallback=lambda: self._ainvoke_rate_limit_fallback(
                    lambda fallback_model: bind_fallback_model(fallback_model).ainvoke(prompt)
                ),
            )
        elif hasattr(model, "invoke"):
            res = await asyncio.to_thread(
                invoke_with_api_retries,
                lambda: model.invoke(prompt),
                operation=f"{self.model_name} invoke",
                rate_limit_fallback=lambda: self._invoke_rate_limit_fallback(
                    lambda fallback_model: bind_fallback_model(fallback_model).invoke(prompt)
                ),
            )
        else:
            raise TypeError("Model must support ainvoke or invoke")
        self._extract_usage(res)
        if hasattr(res, "content"):
            return str(res.content)
        return str(res)

    def invoke(self, prompt: str, max_tokens: int | None = None) -> str:
        """Synchronous counterpart used by LLM call sites that need blocking I/O."""
        model = self._get_chat_model()
        if max_tokens is not None and hasattr(model, "bind"):
            model = model.bind(max_tokens=max_tokens)
        def fallback_call(fallback_model):
            if max_tokens is not None and hasattr(fallback_model, "bind"):
                fallback_model = fallback_model.bind(max_tokens=max_tokens)
            return fallback_model.invoke(prompt)

        if not hasattr(model, "invoke"):
            raise TypeError("Model must support invoke")
        res = invoke_with_api_retries(
            lambda: model.invoke(prompt),
            operation=f"{self.model_name} invoke",
            rate_limit_fallback=lambda: self._invoke_rate_limit_fallback(fallback_call),
        )
        self._extract_usage(res)
        return str(res.content) if hasattr(res, "content") else str(res)

    async def astream(self, prompt: str, max_tokens: int | None = None):
        model = self._get_chat_model()
        if max_tokens is not None and hasattr(model, "bind"):
            model = model.bind(max_tokens=max_tokens)
        def fallback_stream(fallback_model):
            if max_tokens is not None and hasattr(fallback_model, "bind"):
                fallback_model = fallback_model.bind(max_tokens=max_tokens)
            return fallback_model.astream(prompt)

        if hasattr(model, "astream"):
            async for chunk in astream_with_api_retries(
                lambda: model.astream(prompt),
                operation=f"{self.model_name} stream",
                rate_limit_fallback=lambda: self._astream_rate_limit_fallback(
                    fallback_stream
                ),
            ):
                self._extract_usage(chunk)
                content = getattr(chunk, "content", "")
                if content:
                    yield str(content)
        else:
            ans = await self.ainvoke(prompt, max_tokens=max_tokens)
            yield ans

    async def ainvoke_structured(self, prompt: str, schema: type[T]) -> T:
        """
        Generate structured output with API retries only.
        Uses key-value line parsing for EvaluatorOutput and with_structured_output with
        single-pass JSON fallback for RouterOutput.
        """
        # Fast path for EvaluatorOutput
        if hasattr(schema, "__name__") and schema.__name__ == "EvaluatorOutput":
            try:
                raw_text = await self.ainvoke(prompt)
                parsed_lines = self._parse_evaluator_lines(raw_text)
                if parsed_lines is not None:
                    return schema.model_validate(parsed_lines)
                # Fallback to JSON if the model formatted as JSON
                parsed_json = self._extract_json(raw_text)
                return schema.model_validate(parsed_json)
            except Exception as exc:
                logger.warning(
                    f"Evaluator structured extraction failed ({api_error_summary(exc)})"
                )
                raise exc

        # Fast path for TriageOutput using line parsing (like EvaluatorOutput)
        if hasattr(schema, "__name__") and schema.__name__ == "TriageOutput":
            try:
                raw_text = await self.ainvoke(prompt)
                parsed_lines = self._parse_triage_lines(raw_text)
                if parsed_lines is not None:
                    return schema.model_validate(parsed_lines)
                # Fallback to JSON if the model formatted as JSON
                parsed_json = self._extract_json(raw_text)
                return schema.model_validate(parsed_json)
            except Exception as exc:
                logger.warning(
                    f"Triage structured extraction failed ({api_error_summary(exc)})"
                )
                raise exc

        # Fast path for RouterOutput using line parsing (like EvaluatorOutput and TriageOutput)
        if hasattr(schema, "__name__") and schema.__name__ == "RouterOutput":
            try:
                raw_text = await self.ainvoke(prompt)
                parsed_lines = self._parse_router_lines(raw_text)
                if parsed_lines is not None:
                    return schema.model_validate(parsed_lines)
                # Fallback to JSON if the model formatted as JSON
                parsed_json = self._extract_json(raw_text)
                if isinstance(parsed_json, dict):
                    if "properties" in parsed_json and isinstance(parsed_json["properties"], dict):
                        parsed_json = parsed_json["properties"]
                    if not parsed_json.get("sources"):
                        parsed_json["sources"] = ["supabase", "arxiv", "wikipedia", "web"]
                    if "search_query" in parsed_json and isinstance(parsed_json["search_query"], str):
                        parsed_json["search_query"] = parsed_json["search_query"][:300].rstrip()
                return schema.model_validate(parsed_json)
            except Exception as exc:
                logger.warning(
                    f"Router structured extraction failed ({api_error_summary(exc)})"
                )
                raise exc

        model = self._get_chat_model()

        # Try with_structured_output if supported
        if hasattr(model, "with_structured_output"):
            try:
                runnable = model.with_structured_output(schema, include_raw=True)
                async def fallback_async_structured(fallback_model):
                    return await fallback_model.with_structured_output(
                        schema, include_raw=True
                    ).ainvoke(prompt)

                def fallback_sync_structured(fallback_model):
                    return fallback_model.with_structured_output(
                        schema, include_raw=True
                    ).invoke(prompt)

                if hasattr(runnable, "ainvoke"):
                    res_dict = await ainvoke_with_api_retries(
                        lambda: runnable.ainvoke(prompt),
                        operation=f"{self.model_name} structured output",
                        rate_limit_fallback=lambda: self._ainvoke_rate_limit_fallback(
                            lambda fallback_model: fallback_async_structured(fallback_model)
                        ),
                    )
                else:
                    res_dict = await asyncio.to_thread(
                        invoke_with_api_retries,
                        lambda: runnable.invoke(prompt),
                        operation=f"{self.model_name} structured output",
                        rate_limit_fallback=lambda: self._invoke_rate_limit_fallback(
                            fallback_sync_structured
                        ),
                    )
                if isinstance(res_dict, dict):
                    raw = res_dict.get("raw")
                    if raw:
                        self._extract_usage(raw)
                    parsed_val = res_dict.get("parsed")
                    if parsed_val is not None:
                        return parsed_val
                    # If LangChain parser failed, inspect raw tool_calls args directly
                    if raw and hasattr(raw, "tool_calls") and raw.tool_calls:
                        args = raw.tool_calls[0].get("args", {})
                        if isinstance(args, dict):
                            if hasattr(schema, "__name__") and schema.__name__ == "RouterOutput" and "search_query" in args and isinstance(args["search_query"], str):
                                args["search_query"] = args["search_query"][:300].rstrip()
                            return schema.model_validate(args)
                    parsing_err = res_dict.get("parsing_error")
                    raise ValueError(f"Output parser returned parsed=None (error: {parsing_err})")
            except Exception as exc:
                if is_provider_api_error(exc):
                    raise
                logger.warning(
                    f"Structured output parsing failed ({api_error_summary(exc)}). "
                    "Trying single-pass JSON extraction..."
                )

        # Single-pass fallback: No retry loop
        try:
            current_prompt = (
                f"{prompt}\n\n"
                f"You MUST output strictly a single valid JSON object matching this schema:\n"
                f"{json.dumps(schema.model_json_schema())}\n"
                f"Output ONLY valid JSON."
            )
            raw_text = await self.ainvoke(current_prompt)
            parsed = self._extract_json(raw_text)
            if isinstance(parsed, dict) and hasattr(schema, "__name__") and schema.__name__ == "RouterOutput":
                if "search_query" in parsed and isinstance(parsed["search_query"], str):
                    parsed["search_query"] = parsed["search_query"][:300].rstrip()
            return schema.model_validate(parsed)
        except Exception as err:
            logger.error(f"Structured output failed: {api_error_summary(err)}")
            raise err

    @staticmethod
    def _parse_evaluator_lines(text: str) -> dict[str, Any] | None:
        """Parse key-value lines for EvaluatorOutput: CHUNK grades, RELEVANT_CHUNKS, VERDICT, CAUSE, MISSING."""
        verdict = None
        cause = None
        missing = ""
        chunk_grades: dict[int, str] = {}
        relevant_chunks: list[int] = []
        in_missing = False

        for raw_line in text.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cleaned = re.sub(r"[*#`]", "", line).strip()
            lower = cleaned.lower()

            # 1. Parse CHUNK <n>: <grade>
            chunk_match = re.match(r"^chunk\s*(\d+)\s*:\s*(\w+)", cleaned, re.IGNORECASE)
            if chunk_match:
                in_missing = False
                c_num = int(chunk_match.group(1))
                c_grade = chunk_match.group(2).lower()
                if c_grade in ("relevant", "partial", "irrelevant"):
                    chunk_grades[c_num] = c_grade
                continue

            # 2. Parse RELEVANT_CHUNKS: [i, j, ...]
            if lower.startswith("relevant_chunks:"):
                in_missing = False
                val = cleaned.split(":", 1)[1].strip()
                nums = re.findall(r"\d+", val)
                relevant_chunks = [int(n) for n in nums]
            elif lower.startswith("verdict:"):
                in_missing = False
                val = cleaned.split(":", 1)[1].strip().lower()
                words = set(re.findall(r"\w+", val))
                if "incorrect" in words:
                    verdict = "incorrect"
                elif "ambiguous" in words:
                    verdict = "ambiguous"
                elif "correct" in words:
                    verdict = "correct"
            elif lower.startswith("cause:") or lower.startswith("likely_cause:"):
                in_missing = False
                val = cleaned.split(":", 1)[1].strip().lower()
                words = set(re.findall(r"\w+", val))
                if "not_in_source" in val or ("not" in words and "source" in words):
                    cause = "not_in_source"
                elif "bad_query" in val or ("bad" in words and "query" in words):
                    cause = "bad_query"
                elif "none" in words:
                    cause = "none"
            elif lower.startswith("missing:") or lower.startswith("missing_field:"):
                missing = cleaned.split(":", 1)[1].strip()
                in_missing = True
            elif in_missing:
                if not (lower.startswith("verdict:") or lower.startswith("cause:") or lower.startswith("likely_cause:") or lower.startswith("chunk") or lower.startswith("relevant_chunks:")):
                    missing += " " + cleaned

        # Fallback for relevant_chunks if not explicitly parsed from a RELEVANT_CHUNKS line
        if not relevant_chunks and chunk_grades:
            relevant_chunks = [num for num, grade in sorted(chunk_grades.items()) if grade in ("relevant", "partial")]

        if verdict:
            if verdict == "correct":
                cause = "none"
                missing = ""
            else:
                cause = "bad_query"
                if not missing or missing.lower() in ("none", "n/a", "null", "unknown", "nothing"):
                    missing = "additional context needed"
            return {
                "verdict": verdict,
                "likely_cause": cause,
                "missing": missing.strip(),
                "chunk_grades": chunk_grades,
                "relevant_chunks": relevant_chunks,
            }
        return None

    @staticmethod
    def _parse_triage_lines(text: str) -> dict[str, Any] | None:
        """Parse key-value lines for TriageOutput: INTENT, UNSAFE_TYPE, SUB_QUESTIONS."""
        intent = None
        unsafe_type = None
        sub_questions: list[str] = []
        in_sub_questions = False

        for raw_line in text.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cleaned = re.sub(r"[*#`]", "", line).strip()
            lower = cleaned.lower()

            if lower.startswith("intent:"):
                in_sub_questions = False
                val = cleaned.split(":", 1)[1].strip().lower()
                words = set(re.findall(r"\w+", val))
                if "chitchat" in words:
                    intent = "chitchat"
                elif "unsafe" in words:
                    intent = "unsafe"
                elif "complex" in words:
                    intent = "complex"
                elif "simple" in words:
                    intent = "simple"

            elif lower.startswith("unsafe_type:") or lower.startswith("unsafetype:") or lower.startswith("unsafe:"):
                in_sub_questions = False
                val = cleaned.split(":", 1)[1].strip().lower()
                words = set(re.findall(r"\w+", val))
                if "gibberish" in words:
                    unsafe_type = "gibberish"
                elif "nsfw" in words:
                    unsafe_type = "nsfw"
                elif "political" in words:
                    unsafe_type = "political"
                elif "religious" in words:
                    unsafe_type = "religious"
                elif "none" in words:
                    unsafe_type = "none"

            elif lower.startswith("sub_questions:") or lower.startswith("sub_queries:") or lower.startswith("subquestions:"):
                in_sub_questions = True
                val = cleaned.split(":", 1)[1].strip()
                val_lower = val.lower()
                if val_lower in ("none", "n/a", "null", "[]", "", "<none>"):
                    pass
                else:
                    if ";" in val:
                        for q in val.split(";"):
                            q_clean = q.strip().lstrip("-*123456789. ")
                            if q_clean and q_clean.lower() not in ("none", "n/a", "null"):
                                sub_questions.append(q_clean)
                    else:
                        q_clean = val.lstrip("-*123456789. ").strip()
                        if q_clean and q_clean.lower() not in ("none", "n/a", "null"):
                            sub_questions.append(q_clean)

            elif in_sub_questions:
                if any(lower.startswith(prefix) for prefix in ("intent:", "unsafe_type:", "unsafetype:", "unsafe:")):
                    in_sub_questions = False
                else:
                    q_clean = cleaned.lstrip("-*123456789. ").strip()
                    if q_clean and q_clean.lower() not in ("none", "n/a", "null"):
                        sub_questions.append(q_clean)

        if intent:
            if intent == "unsafe":
                if not unsafe_type or unsafe_type == "none":
                    unsafe_type = "gibberish"
                sub_questions = []
            else:
                unsafe_type = "none"

            if intent == "complex":
                valid_subs = [q[:200] for q in sub_questions if len(q.strip()) >= 3]
                sub_questions = valid_subs[:3]
                if not sub_questions:
                    sub_questions = ["complex study query"]
            else:
                sub_questions = []

            return {
                "intent": intent,
                "unsafe_type": unsafe_type,
                "sub_questions": sub_questions,
            }
        return None

    @staticmethod
    def _parse_router_lines(text: str) -> dict[str, Any] | None:
        """Parse key-value lines for RouterOutput: SEARCH_QUERY, SOURCES."""
        search_query = None
        sources = None
        in_query = False
        for raw_line in text.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cleaned = re.sub(r"[*#`]", "", line).strip()
            lower = cleaned.lower()
            if lower.startswith("search_query:") or lower.startswith("searchquery:") or lower.startswith("query:"):
                in_query = True
                search_query = cleaned.split(":", 1)[1].strip()
            elif lower.startswith("sources:") or lower.startswith("source:"):
                in_query = False
                val = cleaned.split(":", 1)[1].strip().lower()
                raw_srcs = re.findall(r"\b(supabase|wikipedia|arxiv|web)\b", val)
                if raw_srcs:
                    sources = list(dict.fromkeys(raw_srcs))
            elif in_query:
                if any(lower.startswith(prefix) for prefix in ("sources:", "source:", "note:", "explanation:")):
                    in_query = False
                else:
                    search_query += " " + cleaned

        if not search_query and text.strip():
            stripped = text.strip()
            if not (stripped.startswith("{") or stripped.startswith("[")):
                for raw_line in stripped.splitlines():
                    cleaned_line = re.sub(r"[*#`]", "", raw_line).strip()
                    if cleaned_line and not cleaned_line.startswith("<") and len(cleaned_line) >= 2:
                        lower_line = cleaned_line.lower()
                        if not any(lower_line.startswith(p) for p in ("here is", "sure", "response:", "output:", "note:")):
                            search_query = cleaned_line
                            break

        if search_query:
            search_query = search_query.strip("\"' ")
            if len(search_query) > 300:
                search_query = search_query[:300].rstrip()
            if len(search_query) >= 2:
                res: dict[str, Any] = {"search_query": search_query}
                res["sources"] = sources if sources else ["supabase", "arxiv", "wikipedia", "web"]
                return res
        return None

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            data = json.loads(match.group(1))
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                data = json.loads(text[start : end + 1])
            else:
                data = json.loads(text)

        # If model echoed the JSON schema definition containing "properties"
        if isinstance(data, dict) and "properties" in data and isinstance(data["properties"], dict) and "title" in data:
            data = data["properties"]

        return data


class MockLLM:
    """Mock LLM for testing."""

    def __init__(
        self,
        text_response: str = "Mock generated answer.",
        structured_responses: list[BaseModel] | None = None,
        fail_times: int = 0,
    ):
        self.text_response = text_response
        self.structured_responses = list(structured_responses) if structured_responses else []
        self.fail_times = fail_times
        self._fails_count = 0
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.text_response

    async def astream(self, prompt: str):
        self.prompts.append(prompt)
        yield self.text_response

    async def ainvoke_structured(self, prompt: str, schema: type[T]) -> T:
        self.prompts.append(prompt)
        if self._fails_count < self.fail_times:
            self._fails_count += 1
            raise ValidationError.from_exception_data(
                title=schema.__name__,
                line_errors=[{"type": "value_error", "loc": ("mock",), "input": {}, "ctx": {"error": "Simulated ValidationError"}}],
            )
        for idx, resp in enumerate(self.structured_responses):
            if isinstance(resp, schema):
                return self.structured_responses.pop(idx)
            if isinstance(resp, dict):
                try:
                    val = schema.model_validate(resp)
                    self.structured_responses.pop(idx)
                    return val
                except Exception:
                    pass

        if hasattr(schema, "__name__") and schema.__name__ == "TriageOutput":
            from src.rag.schemas import TriageOutput
            return TriageOutput(intent="complex", unsafe_type="none", sub_questions=["mock query"])  # type: ignore
        if hasattr(schema, "__name__") and schema.__name__ == "RouterOutput":
            from src.rag.schemas import RouterOutput
            return RouterOutput(sources=["supabase"], search_query="mock search query")  # type: ignore
        if hasattr(schema, "__name__") and schema.__name__ == "EvaluatorOutput":
            from src.rag.schemas import EvaluatorOutput
            return EvaluatorOutput(verdict="correct", missing="", likely_cause="none")  # type: ignore

        raise RuntimeError(f"No mock response configured for schema {schema}")


def create_crag_llm(
    model_name: str = GROQ_DEFAULT_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 3500,
    timeout: int = 120,
) -> LangChainLLM:
    """Create a LangChainLLM instance backed by the requested provider model."""
    from src.rag.rag import get_chat_model
    chat_model = get_chat_model(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return LangChainLLM(chat_model=chat_model, model_name=model_name)
