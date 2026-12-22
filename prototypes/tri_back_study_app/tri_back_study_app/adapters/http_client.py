"""HTTP client for bot/ FastAPI chat endpoint."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import httpx

from tri_back_study_app.adapters.base import ChatTurnResult
from tri_back_study_app.config import BOT_API_KEY, CHATBOT_BASE_URL
from tri_back_study_app.models.chat_types import normalize_reasoning_steps

_log = logging.getLogger(__name__)

_METADATA_IDENTITY = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/identity"
)
_IDENTITY_TOKEN_TTL_SEC = 50.0 * 60.0
_REAL_ASYNC_CLIENT_CLS = httpx.AsyncClient

_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE: dict[str, tuple[str, float]] = {}

_SHARED_CLIENT_LOCK = threading.Lock()
_SHARED_ASYNC_CLIENT: httpx.AsyncClient | None = None
_SHARED_CLIENT_LOOP: asyncio.AbstractEventLoop | None = None


def clear_identity_token_cache() -> None:
    """Clear in-memory Cloud Run identity tokens (primarily for tests)."""
    with _TOKEN_CACHE_LOCK:
        _TOKEN_CACHE.clear()


def _normalize_audience(audience: str) -> str:
    return (audience or "").strip().rstrip("/")


def _get_cached_identity_token(audience: str) -> str | None:
    now = time.monotonic()
    with _TOKEN_CACHE_LOCK:
        entry = _TOKEN_CACHE.get(audience)
        if entry is None:
            return None
        token, expires_at = entry
        if now < expires_at:
            return token
        _TOKEN_CACHE.pop(audience, None)
        return None


def _store_cached_identity_token(audience: str, token: str) -> None:
    with _TOKEN_CACHE_LOCK:
        _TOKEN_CACHE[audience] = (token, time.monotonic() + _IDENTITY_TOKEN_TTL_SEC)


def _get_async_client(*, timeout: float = 120.0) -> httpx.AsyncClient:
    """Return a shared module-level ``httpx.AsyncClient`` pool for the active loop."""
    global _SHARED_ASYNC_CLIENT, _SHARED_CLIENT_LOOP
    # Respect unit tests that monkeypatch ``http_client.httpx.AsyncClient``.
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT_CLS:
        return httpx.AsyncClient(timeout=timeout)
    try:
        running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    with _SHARED_CLIENT_LOCK:
        loop_dead = _SHARED_CLIENT_LOOP is not None and _SHARED_CLIENT_LOOP.is_closed()
        loop_changed = running_loop is not None and _SHARED_CLIENT_LOOP is not running_loop
        if (
            _SHARED_ASYNC_CLIENT is None
            or _SHARED_ASYNC_CLIENT.is_closed
            or loop_dead
            or loop_changed
        ):
            _SHARED_ASYNC_CLIENT = httpx.AsyncClient(timeout=timeout)
            _SHARED_CLIENT_LOOP = running_loop
        return _SHARED_ASYNC_CLIENT


def fetch_cloud_run_identity_token(audience: str, *, timeout: float = 2.0) -> str | None:
    """ID token for private Cloud Run (50-min TTL cache). None on localhost/absent metadata."""
    normalized = _normalize_audience(audience)
    if not normalized.startswith("https://"):
        return None
    cached = _get_cached_identity_token(normalized)
    if cached is not None:
        return cached
    try:
        resp = httpx.get(
            _METADATA_IDENTITY,
            params={"audience": normalized},
            headers={"Metadata-Flavor": "Google"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            token = (resp.text or "").strip()
            if token:
                _store_cached_identity_token(normalized, token)
                return token
    except Exception as exc:  # noqa: BLE001 — local/dev has no metadata server
        _log.debug("Cloud Run identity token unavailable: %s", exc)
    return None


async def async_fetch_cloud_run_identity_token(
    audience: str, *, timeout: float = 2.0
) -> str | None:
    """Async Cloud Run ID token fetch with 50-minute in-memory TTL cache."""
    normalized = _normalize_audience(audience)
    if not normalized.startswith("https://"):
        return None
    cached = _get_cached_identity_token(normalized)
    if cached is not None:
        return cached
    try:
        client = _get_async_client()
        resp = await client.get(
            _METADATA_IDENTITY,
            params={"audience": normalized},
            headers={"Metadata-Flavor": "Google"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            token = (resp.text or "").strip()
            if token:
                _store_cached_identity_token(normalized, token)
                return token
    except Exception as exc:  # noqa: BLE001 — local/dev has no metadata server
        _log.debug("Cloud Run identity token unavailable: %s", exc)
    return None


def _compose_bot_headers(key: str, id_token: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        if id_token:
            headers["X-Serverless-Authorization"] = f"Bearer {id_token}"
    elif id_token:
        headers["Authorization"] = f"Bearer {id_token}"
    return headers


def bot_headers(*, api_key: str | None = None, base_url: str | None = None) -> dict[str, str]:
    """App Bearer key plus Cloud Run ``X-Serverless-Authorization`` when hosted.

    Private Cloud Run treats ``Authorization`` as a Google ID token. Sending only
    ``TRI_BACK_BOT_API_KEY`` yields 401 before FastAPI sees the request.
    """
    key = ((BOT_API_KEY if api_key is None else api_key) or "").strip()
    url = (CHATBOT_BASE_URL if base_url is None else base_url) or ""
    id_token = fetch_cloud_run_identity_token(url)
    return _compose_bot_headers(key, id_token)


async def async_bot_headers(
    *, api_key: str | None = None, base_url: str | None = None
) -> dict[str, str]:
    """Async counterpart to ``bot_headers`` so async handlers never block on metadata."""
    key = ((BOT_API_KEY if api_key is None else api_key) or "").strip()
    url = (CHATBOT_BASE_URL if base_url is None else base_url) or ""
    id_token = await async_fetch_cloud_run_identity_token(url)
    return _compose_bot_headers(key, id_token)


async def ping_bot_ready(*, timeout: float = 120.0) -> bool:
    """Wake the bot Cloud Run instance / confirm readiness (best-effort).

    Hits ``GET /ready`` so a cold start pays graph/Vertex lifespan warmup
    before the user's first real chat turn. Failures are logged, not raised.
    """
    url = f"{CHATBOT_BASE_URL}/ready"
    started = time.perf_counter()
    try:
        headers = await async_bot_headers()
        client = _get_async_client(timeout=timeout)
        resp = await client.get(url, headers=headers, timeout=timeout)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        ok = resp.status_code == 200
        _log.info(
            "bot ready ping status=%s elapsed_ms=%.0f body=%s",
            resp.status_code,
            elapsed_ms,
            (resp.text or "")[:200],
        )
        return ok
    except Exception as exc:  # noqa: BLE001 — warmup must not block login/chat
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _log.warning("bot ready ping failed after %.0fms: %s", elapsed_ms, exc)
        return False


def chat_turn_from_payload(
    data: dict[str, Any],
    *,
    session_id: str = "",
    round_trip_ms: float = 0.0,
) -> ChatTurnResult:
    """Build a chat turn from a ``POST /api/v1/chat`` JSON body."""
    citations = [
        {
            "source": c.get("source", ""),
            "snippet": c.get("snippet", ""),
            "score": float(c.get("score") or 0.0),
            "chunk_id": c.get("chunk_id") or "",
        }
        for c in data.get("citations") or []
    ]
    return ChatTurnResult(
        session_id=data.get("session_id", session_id),
        response=data.get("response", ""),
        citations=citations,
        escalated=bool(data.get("escalated")),
        safety_reason=data.get("safety_reason"),
        question_mode=bool(data.get("question_mode")),
        questions_asked=int(data.get("questions_asked") or 0),
        coverage_ready=bool(data.get("coverage_ready")),
        disposition_turn=bool(data.get("disposition_turn")),
        closing_prompt=bool(data.get("closing_prompt")),
        graph_traversal=data.get("graph_traversal"),
        matched_factors=list(data.get("matched_factors") or []),
        candidate_conditions=list(data.get("candidate_conditions") or []),
        traversed_chunk_ids=list(data.get("traversed_chunk_ids") or []),
        clinical_checklist=list(data.get("clinical_checklist") or []),
        extraction_history=list(data.get("extraction_history") or []),
        turn_extraction=data.get("turn_extraction"),
        reasoning_steps=[
            dict(step)
            for step in normalize_reasoning_steps(data.get("reasoning_steps"))
        ],
        round_trip_ms=round_trip_ms,
    )


async def call_chat_api(
    session_id: str,
    message: str,
    *,
    triage_profile_id: str | None = None,
) -> ChatTurnResult:
    url = f"{CHATBOT_BASE_URL}/api/v1/chat"
    headers = await async_bot_headers()
    started = time.perf_counter()
    payload: dict[str, Any] = {"session_id": session_id, "message": message}
    if triage_profile_id is not None and triage_profile_id.strip():
        payload["triage_profile_id"] = triage_profile_id.strip()
    client = _get_async_client(timeout=120.0)
    resp = await client.post(
        url,
        json=payload,
        headers=headers,
        timeout=120.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(rephrase_error_message(resp))
    data: dict[str, Any] = resp.json()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return chat_turn_from_payload(data, session_id=session_id, round_trip_ms=elapsed_ms)


def rephrase_error_message(response: httpx.Response) -> str:
    """API ``detail`` for a failed chat or rephrase call, or the status code."""
    detail: Any = None
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 — non-JSON bodies fall back to the status
        body = None
    if isinstance(body, dict):
        detail = body.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return str(response.status_code)


async def call_rephrase_api(session_id: str, message_id: str) -> ChatTurnResult:
    url = f"{CHATBOT_BASE_URL}/api/v1/rephrase"
    headers = await async_bot_headers()
    started = time.perf_counter()
    client = _get_async_client(timeout=120.0)
    resp = await client.post(
        url,
        json={"session_id": session_id, "message_id": message_id},
        headers=headers,
        timeout=120.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(rephrase_error_message(resp))
    data: dict[str, Any] = resp.json()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return ChatTurnResult(
        session_id=data.get("session_id", session_id),
        response=data.get("response", ""),
        question_mode=bool(data.get("question_mode", True)),
        questions_asked=int(data.get("questions_asked") or 0),
        round_trip_ms=elapsed_ms,
        rephrased=bool(data.get("rephrased", True)),
    )
