import time
import json
import asyncio
import jwt as pyjwt
from loguru import logger
from fastapi import APIRouter, HTTPException, Depends, Header, Response, WebSocket, WebSocketDisconnect, status
from typing import Optional, Any

from src.config import settings
from src.database import get_supabase, get_auth_supabase
from src.idempotency import (
    IDEMPOTENCY_HEADER_NAME,
    begin_idempotency,
    complete_idempotency,
    release_idempotency,
    apply_idempotency_headers,
)
from src.rag.rag import rag_answer, extract_chat_title, rag_answer_stream
from src.rag.crag import run_crag, run_crag_stream
from src.rag.tracing import ChatTracer, post_user_feedback
from src.rag.constants import (
    REFUSAL_PREFIXES,
    TUTOR_ASK_IDEMPOTENCY_SCOPE,
    TUTOR_ASK_IDEMPOTENCY_TTL_S,
    TUTOR_ASK_LOCK_TTL_S,
    TUTOR_SESSION_IDEMPOTENCY_SCOPE,
    TUTOR_SESSION_IDEMPOTENCY_TTL_S,
    TUTOR_SESSION_LOCK_TTL_S,
    TUTOR_CHAT_SAVE_IDEMPOTENCY_SCOPE,
    TUTOR_CHAT_SAVE_IDEMPOTENCY_TTL_S,
    TUTOR_CHAT_SAVE_LOCK_TTL_S,
)
from src.dependencies import get_current_user, get_current_user_id, DEV_USER_ID, _verify_token_cached
from src.store import (
    get_material, get_chunks, get_summary, get_or_create_memory, append_memory_message,
    # Session-based chat
    create_chat_session, list_chat_sessions, get_chat_session,
    rename_chat_session, delete_chat_session,
    append_session_message, get_session_messages,
    check_and_increment_daily_limit,
    # Legacy
    save_chat_messages, get_chat_messages,
)
from src.summary_generator.summary import clean_summary
from .schemas import TutorQuery, TutorResponse, SessionRequest, RenameSessionRequest, ExtractTitleRequest, SaveChatRequest, FeedbackRequest

router = APIRouter(prefix="/api/tutor", tags=["Tutor"])
ws_router = APIRouter(tags=["WebSocket Chat"])


def _authenticate_ws_token(token: Optional[str]) -> Optional[str]:
    """
    Authenticate a JWT token passed during WebSocket auth handshake.
    Returns user_id string if valid, None otherwise.
    """
    client = get_auth_supabase() or get_supabase()

    # Dev mode — no Supabase configured
    if client is None:
        return DEV_USER_ID

    if not token:
        return None

    # 1. Stateless custom JWT
    try:
        from src.auth.jwt_utils import decode_access_token
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if user_id:
            return str(user_id)
    except Exception:
        pass

    # 2. Supabase JWT secret verification
    if settings.supabase_jwt_secret:
        try:
            payload = pyjwt.decode(
                token,
                settings.supabase_jwt_secret,
                algorithms=["HS256", "HS384", "HS512"],
                options={"verify_aud": False},
            )
            user_id = payload.get("sub")
            if user_id:
                return str(user_id)
        except Exception:
            pass

    # 3. Cached Supabase user lookup
    try:
        user = _verify_token_cached(client, token)
        if user and getattr(user, "id", None):
            return str(user.id)
    except Exception as e:
        logger.debug(f"WS token validation error: {e}")

    return None


@ws_router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """
    WebSocket endpoint for real-time streaming LLM chat responses.
    
    Handshake Protocol:
    1. Client connects to ws(s)://<host>/ws/chat (No tokens in URL).
    2. Client MUST send an initial JSON message: {"type": "auth", "token": "<JWT>"}
    3. Server verifies token. Sends {"type": "auth_ok"} on success or closes with 1008 on failure.
    4. Client sends chat JSON messages: {"query": "...", "material_id": "...", "session_id": "...", "source_type": "..."}
    5. Server streams token strings one by one, followed by "[DONE]".
    """
    await websocket.accept()

    # Step 1: Two-step Auth Handshake
    try:
        raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
        auth_data = json.loads(raw_msg)
    except Exception as e:
        logger.warning(f"WS auth handshake timeout or invalid message: {e}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Auth timeout or invalid payload")
        return

    if not isinstance(auth_data, dict) or auth_data.get("type") != "auth":
        logger.warning("WS auth handshake failed: first message was not of type 'auth'")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="First message must be type 'auth'")
        return

    token = auth_data.get("token")
    user_id = await asyncio.to_thread(_authenticate_ws_token, token)

    if not user_id:
        logger.warning("WS auth handshake failed: invalid or expired token")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid authentication token")
        return

    # Send auth confirmation
    await websocket.send_json({"type": "auth_ok"})
    logger.info(f"WebSocket client authenticated successfully for user_id={user_id}")

    # Step 2: Message Loop
    while True:
        try:
            msg_text = await websocket.receive_text()
        except WebSocketDisconnect:
            logger.info(f"WebSocket client disconnected gracefully (user: {user_id}).")
            break
        except Exception as e:
            logger.error(f"WebSocket connection error: {e}")
            break

        try:
            data = json.loads(msg_text)
        except json.JSONDecodeError:
            await websocket.send_json({"type": "error", "message": "Invalid JSON payload"})
            continue

        query = data.get("query", "").strip()
        if len(query) < 2:
            await websocket.send_json({"type": "error", "message": "Query must be at least 2 characters"})
            continue

        material_id = data.get("material_id")
        session_id = data.get("session_id")
        source_type = data.get("source_type", "topic")

        # Material ownership check for pdf/url sources
        if source_type in ("pdf", "url") and material_id:
            mat = await asyncio.to_thread(get_material, material_id)
            if not mat:
                await websocket.send_json({"type": "error", "message": f"No {source_type} material found."})
                continue
            if mat.get("user_id") != user_id:
                await websocket.send_json({"type": "error", "message": "Access denied"})
                continue

        # Load / seed memory
        mem_key = session_id or material_id
        seed_msgs = None
        if session_id:
            try:
                seed_msgs = await asyncio.to_thread(get_session_messages, session_id)
            except Exception:
                seed_msgs = None

        memory, memory_id = await asyncio.to_thread(get_or_create_memory, mem_key, seed_msgs)

        # Persist user message to session DB immediately
        if session_id:
            try:
                await asyncio.to_thread(append_session_message, session_id, "user", query)
            except Exception as e:
                logger.warning(f"Failed to append user session message: {e}")

        # ── Create per-turn tracer ─────────────────────────────────
        tracer = ChatTracer(
            user_id     = user_id,
            session_id  = session_id,
            material_id = material_id,
            feature     = "ws_chat",
        )
        tracer.start(query, source_type=source_type)

        # Summary fallback
        summary_text = ""
        if material_id:
            mat_summary = await asyncio.to_thread(get_summary, material_id)
            summary_text = mat_summary.get("summary", "") if mat_summary else ""

        async def send_intent(intent_val: str):
            try:
                await websocket.send_json({"type": "intent", "intent": intent_val, "session_id": session_id})
            except Exception:
                pass

        # Extract topic context if available
        topic = data.get("topic") or data.get("topic_name")
        if not topic and material_id:
            try:
                mat_obj = await asyncio.to_thread(get_material, material_id)
                if mat_obj:
                    topic = mat_obj.get("title") or mat_obj.get("topic")
            except Exception:
                pass

        history_msgs = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in (seed_msgs or [])][-8:]

        # Stream response using CRAG
        full_answer_parts = []
        is_material = bool(source_type in ("pdf", "url") and material_id)
        try:
            async for token_chunk in run_crag_stream(
                question=query,
                material_id=material_id if is_material else None,
                tracer=tracer,
                on_intent=send_intent,
                topic=topic,
                chat_history=history_msgs,
            ):
                full_answer_parts.append(token_chunk)
                await websocket.send_text(token_chunk)

            # Signal stream completion to frontend IMMEDIATELY so the UI unlocks with zero delay
            await websocket.send_text("[DONE]")
            await websocket.send_json({"type": "done", "run_id": tracer.run_id if tracer else None, "session_id": session_id})

            full_answer = "".join(full_answer_parts)
            cleaned_answer = clean_summary(full_answer)
            is_refusal = any(cleaned_answer.strip().startswith(p) for p in REFUSAL_PREFIXES)

            # Persist assistant response if not a refusal (safely in background thread)
            if session_id and not is_refusal:
                try:
                    await asyncio.to_thread(append_session_message, session_id, "assistant", cleaned_answer)
                except Exception as e:
                    logger.warning(f"Failed to append assistant session message: {e}")

                try:
                    await asyncio.to_thread(append_memory_message, memory_id, "user", query)
                    await asyncio.to_thread(append_memory_message, memory_id, "assistant", cleaned_answer)
                except Exception as e:
                    logger.warning(f"Failed to append memory message: {e}")

            if memory and not is_refusal:
                try:
                    memory.save_context({"input": query}, {"output": cleaned_answer})
                except Exception:
                    pass

            # Finish parent trace in a separate thread so LangSmith synchronous network calls do not block the event loop
            if tracer:
                try:
                    await asyncio.to_thread(tracer.finish, cleaned_answer)
                except Exception as e:
                    logger.warning(f"Failed to finish tracer: {e}")

        except WebSocketDisconnect:
            logger.info(f"WebSocket client disconnected during streaming for user {user_id}")
            if tracer:
                tracer.finish_error(Exception("Client disconnected"))
            break
        except (RuntimeError, Exception) as e:
            err_str = str(e).lower()
            if "cannot call \"send\" once a close message has been sent" in err_str or "close message has been sent" in err_str:
                logger.info(f"WebSocket closed during streaming for user {user_id}")
                if tracer:
                    tracer.finish_error(e)
                break

            logger.error(f"Error during WS chat streaming for user {user_id}: {e}", exc_info=True)
            if tracer:
                tracer.finish_error(e)
            try:
                await websocket.send_json({"type": "error", "message": f"Error generating answer: {str(e)}", "session_id": session_id})
            except Exception:
                pass


@router.post("/ask", response_model=TutorResponse)
async def ask_tutor(
    body: TutorQuery,
    response: Response,
    idempotency_key: Optional[str] = Header(default=None, alias=IDEMPOTENCY_HEADER_NAME),
    user_id: str = Depends(get_current_user_id),
    current_user=Depends(get_current_user),
):
    if len(body.query.strip()) < 2:
        raise HTTPException(400, "Query must be at least 2 characters")

    # Check idempotency BEFORE seeding/mutating DB chat_messages, Redis memory, or running CRAG.
    lease = await begin_idempotency(
        scope=TUTOR_ASK_IDEMPOTENCY_SCOPE,
        user_id=user_id,
        header_key=idempotency_key,
        payload=body,
        lock_ttl_s=TUTOR_ASK_LOCK_TTL_S,
        result_ttl_s=TUTOR_ASK_IDEMPOTENCY_TTL_S,
    )
    if lease is not None and lease.is_replay:
        apply_idempotency_headers(response, lease)
        return TutorResponse(**lease.replay_response)

    # Determine memory key (prefer session_id for persistence)
    mem_key = body.session_id or body.memory_id

    # If session_id is provided, seed memory from DB history so context survives restarts
    seed_msgs: list[dict] | None = None
    start = time.time()
    tracer: Optional[ChatTracer] = None

    try:
        if body.session_id:
            try:
                seed_msgs = await asyncio.to_thread(get_session_messages, body.session_id)
            except Exception:
                seed_msgs = None

        memory, memory_id = await asyncio.to_thread(get_or_create_memory, mem_key, seed_msgs)
        # Persist user message immediately so it's not lost if generation takes time
        if body.session_id:
            try:
                await asyncio.to_thread(append_session_message, body.session_id, "user", body.query.strip())
            except Exception:
                pass

        tracer = ChatTracer(
            user_id     = user_id,
            session_id  = body.session_id,
            material_id = body.material_id,
            feature     = "crag_chat",
        )
        tracer.start(body.query, source_type=body.source_type)

        is_material = bool(body.source_type in ("pdf", "url") and body.material_id)
        if body.source_type in ("pdf", "url"):
            mat = await asyncio.to_thread(get_material, body.material_id) if body.material_id else None
            if not mat:
                raise HTTPException(400, f"No {body.source_type} material found. Upload one first.")
            if mat.get("user_id") != user_id:
                raise HTTPException(403, "Access denied")

        topic = getattr(body, "topic", None)
        if not topic and body.material_id:
            try:
                mat_obj = await asyncio.to_thread(get_material, body.material_id)
                if mat_obj:
                    topic = mat_obj.get("title") or mat_obj.get("topic")
            except Exception:
                pass

        history_msgs = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in (seed_msgs or [])][-8:]

        final_ans = await run_crag(
            question=body.query,
            material_id=body.material_id if is_material else None,
            tracer=tracer,
            topic=topic,
            chat_history=history_msgs,
        )
        answer = final_ans.answer
        source = f"{body.source_type.upper()} (CRAG)" if is_material else "CRAG"

    except HTTPException:
        await release_idempotency(lease)
        raise
    except Exception as e:
        logger.error(f"Error in ask_tutor: {str(e)}", exc_info=True)
        await release_idempotency(lease)
        if tracer is not None:
            tracer.finish_error(e)
        raise HTTPException(500, f"Error generating answer: {e}")

    cleaned_answer = clean_summary(answer)
    elapsed = time.time() - start

    # Safety/refusal responses must not be saved to DB history either.
    is_refusal = any(cleaned_answer.strip().startswith(p) for p in REFUSAL_PREFIXES)

    # Persist assistant response (only if not a refusal)
    if body.session_id and not is_refusal:
        try:
            await asyncio.to_thread(append_session_message, body.session_id, "assistant", cleaned_answer)
        except Exception:
            pass  # don't fail the response if saving fails

    # Keep Redis memory cache in sync (append user + assistant messages)
    if body.session_id and not is_refusal:
        await asyncio.to_thread(append_memory_message, memory_id, "user", body.query.strip())
        await asyncio.to_thread(append_memory_message, memory_id, "assistant", cleaned_answer)

    if memory and not is_refusal:
        try:
            memory.save_context({"input": body.query.strip()}, {"output": cleaned_answer})
        except Exception:
            pass

    # Close parent trace
    tracer.finish(cleaned_answer, used_fallback=final_ans.low_confidence)

    tutor_resp = TutorResponse(
        answer=cleaned_answer,
        source=source,
        time_taken=elapsed,
        memory_id=memory_id,
        run_id=tracer.run_id,
        intent=final_ans.intent,
    )
    await complete_idempotency(lease, tutor_resp)
    apply_idempotency_headers(response, lease)
    return tutor_resp


# ── Feedback endpoint ──────────────────────────────────────────────────────────


@router.post("/feedback")
async def submit_feedback(
    body: FeedbackRequest,
    user_id: str = Depends(get_current_user_id),
):
    """
    Store a user thumbs-up / thumbs-down signal on a LangSmith trace.

    Frontend TODO
    ─────────────
    1. After each assistant message is displayed, render 👍 / 👎 buttons.
    2. Read `run_id` from:
       - HTTP: TutorResponse.run_id
       - WebSocket: the `run_id` field in the {"type":"done"} JSON event
    3. On click POST { "run_id": "...", "score": 1 | -1, "comment": "..." }
       to /api/tutor/feedback.  Disable both buttons after the first submission.
    4. Show a brief "Thanks for your feedback!" toast on 200 OK.
    """
    if body.score not in (1, -1):
        raise HTTPException(400, "score must be +1 (like) or -1 (dislike)")

    ok = post_user_feedback(
        run_id  = body.run_id,
        score   = body.score,
        comment = body.comment,
        user_id = user_id,
    )
    return {"status": "ok" if ok else "tracing_disabled"}


# ── Chat Session Routes ──────────────────────────────────


@router.get("/sessions")
async def list_sessions(
    material_id: str,
    user_id: str = Depends(get_current_user_id)
):
    import uuid
    try:
        uuid.UUID(material_id)
    except ValueError:
        return []
    return list_chat_sessions(material_id, user_id)


@router.post("/sessions")
async def create_session(
    body: SessionRequest,
    response: Response,
    idempotency_key: Optional[str] = Header(default=None, alias=IDEMPOTENCY_HEADER_NAME),
    user_id: str = Depends(get_current_user_id)
):
    import uuid
    try:
        uuid.UUID(body.material_id)
    except ValueError:
        raise HTTPException(400, "Legacy topic format detected. Please delete this topic from your dashboard and recreate it to enable persistent chat.")

    lease = await begin_idempotency(
        scope=TUTOR_SESSION_IDEMPOTENCY_SCOPE,
        user_id=user_id,
        header_key=idempotency_key,
        payload=body,
        lock_ttl_s=TUTOR_SESSION_LOCK_TTL_S,
        result_ttl_s=TUTOR_SESSION_IDEMPOTENCY_TTL_S,
    )
    if lease is not None and lease.is_replay:
        apply_idempotency_headers(response, lease)
        return lease.replay_response

    try:
        session = create_chat_session(user_id, body.material_id, body.title or "Chat Session")
        await complete_idempotency(lease, session)
        apply_idempotency_headers(response, lease)
        return session
    except Exception:
        await release_idempotency(lease)
        raise


@router.get("/sessions/{session_id}/messages")
async def get_messages(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
):
    session = get_chat_session(session_id)
    if not session or session.get("user_id") != user_id:
        raise HTTPException(403, "Access denied")
    messages = get_session_messages(session_id)
    return messages


@router.patch("/sessions/{session_id}")
async def rename_session(
    session_id: str,
    body: RenameSessionRequest,
    user_id: str = Depends(get_current_user_id),
):
    session = get_chat_session(session_id)
    if not session or session.get("user_id") != user_id:
        raise HTTPException(403, "Access denied")
    rename_chat_session(session_id, body.title)
    return {"status": "ok"}


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
):
    session = get_chat_session(session_id)
    if not session or session.get("user_id") != user_id:
        raise HTTPException(403, "Access denied")
    delete_chat_session(session_id)
    return {"status": "ok"}

@router.post("/sessions/{session_id}/extract-title")
async def extract_title(
    session_id: str,
    body: ExtractTitleRequest,
    user_id: str = Depends(get_current_user_id),
):
    try:
        session = get_chat_session(session_id)
        if not session or session.get("user_id") != user_id:
            raise HTTPException(403, "Access denied")
        
        material_title = None
        if session and session.get("material_id"):
            mat = get_material(session["material_id"])
            if mat:
                material_title = mat.get("title")

        loop = asyncio.get_event_loop()
        title = await loop.run_in_executor(None, lambda: extract_chat_title(body.query, material_title))
        rename_chat_session(session_id, title)
        return {"status": "ok", "title": title}
    except Exception as e:
        logger.error(f"Failed to extract title for session {session_id}: {str(e)}", exc_info=True)
        raise HTTPException(500, f"Failed to extract title: {e}")


# ── Legacy save/load chat (kept for backward compat) ────


@router.post("/chat/save")
async def save_chat(
    body: SaveChatRequest,
    response: Response,
    idempotency_key: Optional[str] = Header(default=None, alias=IDEMPOTENCY_HEADER_NAME),
    user_id: str = Depends(get_current_user_id),
    current_user=Depends(get_current_user),
):
    lease = await begin_idempotency(
        scope=TUTOR_CHAT_SAVE_IDEMPOTENCY_SCOPE,
        user_id=user_id,
        header_key=idempotency_key,
        payload=body,
        lock_ttl_s=TUTOR_CHAT_SAVE_LOCK_TTL_S,
        result_ttl_s=TUTOR_CHAT_SAVE_IDEMPOTENCY_TTL_S,
    )
    if lease is not None and lease.is_replay:
        apply_idempotency_headers(response, lease)
        return lease.replay_response

    try:
        save_chat_messages(body.material_id, user_id, body.messages)
        result = {"status": "ok"}
        await complete_idempotency(lease, result)
        apply_idempotency_headers(response, lease)
        return result
    except Exception:
        await release_idempotency(lease)
        raise


@router.get("/chat/{material_id}")
async def load_chat(
    material_id: str,
    current_user=Depends(get_current_user),
):
    messages = get_chat_messages(material_id)
    return {"messages": messages}
