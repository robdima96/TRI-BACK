"""Study overlay on bot-owned session JSON under ``bot/data/sessions``.

Clinical / disposition logging is written by the chatbot API. This module only
adds study metadata, engagement timing, and feedback onto the same files.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tri_back_study_app.config import MAX_STORED_MESSAGES, SESSIONS_DIR

_log = logging.getLogger(__name__)
_READ_ATTEMPTS = 3
_REPLACE_ATTEMPTS = 5
_SAVE_LOAD_ATTEMPTS = 3

_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_LOCKS: dict[str, threading.RLock] = {}

_TURN_ID_SEQ_RE = re.compile(r"^msg_(\d+)(?:_u)?$")


def _session_lock(session_id: str) -> threading.RLock:
    key = (session_id or "").strip()
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SESSION_LOCKS[key] = lock
        return lock


def _backoff_delay_sec(attempt: int) -> float:
    """Bounded exponential backoff with jitter in [10ms, 80ms]."""
    ceiling_ms = min(80.0, 10.0 * (2**attempt))
    floor_ms = min(ceiling_ms, max(10.0, ceiling_ms * 0.75))
    return random.uniform(floor_ms, ceiling_ms) / 1000.0


def _is_stale_handle(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in {2, 11, 116}:
        return True
    msg = str(exc).casefold()
    return "stale file handle" in msg or "errno 116" in msg


def _is_transient_fs_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in {5, 32}:
        return True
    return _is_stale_handle(exc)


def _next_seq_from_rows(rows: list[Any] | None) -> int:
    highest = -1
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        match = _TURN_ID_SEQ_RE.fullmatch(str(row.get("message_id") or "").strip())
        if match:
            seq = int(match.group(1))
            if seq > highest:
                highest = seq
    return highest + 1


def _read_json_file(path: Path) -> dict[str, Any] | None:
    for attempt in range(_READ_ATTEMPTS):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError as exc:
            if attempt == _READ_ATTEMPTS - 1:
                _log.warning("session load failed %s: %s", path, exc)
                return None
            time.sleep(_backoff_delay_sec(attempt))
        except OSError as exc:
            if not _is_transient_fs_error(exc) or attempt == _READ_ATTEMPTS - 1:
                _log.warning("session load failed %s: %s", path, exc)
                return None
            time.sleep(_backoff_delay_sec(attempt))
    return None


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    last_exc: OSError | None = None
    try:
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                tmp.write_text(data, encoding="utf-8")
                os.replace(tmp, path)
                return
            except OSError as exc:
                last_exc = exc
                if not _is_transient_fs_error(exc) or attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_backoff_delay_sec(attempt))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    if last_exc is not None:
        raise last_exc

_STUDY_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9]+_[0-9]+$")
_RESERVED_BASENAMES = frozenset({"test_log.json"})

# Fields owned by the bot pipeline — never clobber when patching study overlays.
_BOT_OWNED_KEYS = frozenset(
    {
        "clinical_checklist",
        "extraction_history",
        "orchestrator",
        "orchestrator_history",
        "disposition",
        "disposition_history",
        "matched_factors",
        "candidate_conditions",
        "traversed_chunk_ids",
        "factor_matching_audit",
        "agent_trace",
        "graph_traversal",
        "intake_history",
        "factor_states",
        "session_phase",
        "consultation_phase",
        "opened_neighborhoods",
        "triage_profile_id",
        "kg_board",
        "escalated",
        "safety_reason",
        "generator_backend",
        "generator_model",
        "next_turn_id_seq",
        "api_usage",
    }
)

# List snapshots that must not shrink when a GCS FUSE read is stale.
_BOT_LIST_GUARD_KEYS = (
    "extraction_history",
    "orchestrator_history",
    "intake_history",
    "clinical_checklist",
)


def _list_len(data: dict[str, Any] | None, key: str) -> int:
    raw = (data or {}).get(key)
    return len(raw) if isinstance(raw, list) else 0


def _user_message_count(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    return sum(1 for msg in messages if isinstance(msg, dict) and msg.get("role") == "user")


def _bot_audit_behind(
    loaded: dict[str, Any] | None,
    overlay_messages: Any,
    turn_count: Any,
) -> bool:
    """True when loaded bot histories are shorter than the study transcript."""
    if not loaded:
        return False
    try:
        overlay_turns = int(turn_count or 0)
    except (TypeError, ValueError):
        overlay_turns = 0
    user_turns = max(
        _user_message_count(overlay_messages),
        overlay_turns,
        _user_message_count(loaded.get("messages")),
    )
    if user_turns <= 1:
        return False
    hist = max(_list_len(loaded, key) for key in _BOT_LIST_GUARD_KEYS[:3])
    return hist < user_turns


def _bot_snapshot_rank(data: dict[str, Any] | None) -> tuple[int, int]:
    return (
        max(_list_len(data, key) for key in _BOT_LIST_GUARD_KEYS[:3]),
        _list_len(data, "clinical_checklist"),
    )


def _restore_longer_bot_lists(
    merged: dict[str, Any], candidate: dict[str, Any] | None
) -> None:
    if not candidate:
        return
    if _bot_snapshot_rank(candidate) > _bot_snapshot_rank(merged):
        for key in _BOT_OWNED_KEYS:
            if key == "next_turn_id_seq":
                continue
            if key in candidate:
                merged[key] = candidate[key]
        return
    for key in _BOT_LIST_GUARD_KEYS:
        cand_list = candidate.get(key) if isinstance(candidate.get(key), list) else []
        current = merged.get(key) if isinstance(merged.get(key), list) else []
        if len(cand_list) > len(current):
            merged[key] = cand_list


def session_file_path(session_id: str) -> Path:
    """Same on-disk path login, intro, chat turns, feedback, and logout use."""
    sid = session_id.strip()
    if _STUDY_SESSION_ID_RE.match(sid):
        return SESSIONS_DIR / f"{sid}.json"
    import hashlib

    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()
    return SESSIONS_DIR / f"sess_{digest}.json"


def _session_file_path(session_id: str) -> Path:
    return session_file_path(session_id)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _default_session(
    session_id: str,
    *,
    study_id: str,
    role: str,
    group_id: int,
    login_count: int,
    login_at: str,
) -> dict[str, Any]:
    now = _now_iso()
    return {
        "session_id": session_id,
        "study_id": study_id,
        "role": role,
        "group_id": group_id,
        "login_count": login_count,
        "login_at": login_at,
        "started_at": now,
        "last_active_at": now,
        "time_on_task_sec": 0.0,
        "turn_count": 0,
        "next_turn_id_seq": 0,
        "messages": [],
        "engagement": {
            "turns": [],
            "total_user_words": 0,
            "total_user_chars": 0,
            "mean_round_trip_ms": 0.0,
            "median_round_trip_ms": 0.0,
            "session_duration_sec": 0.0,
            "feedback_up_count": 0,
            "feedback_down_count": 0,
        },
    }


def load_session(session_id: str) -> dict[str, Any] | None:
    if not session_id or not session_id.strip():
        return None
    sid = session_id.strip()
    with _session_lock(sid):
        path = _session_file_path(sid)
        if not path.is_file():
            return None
        return _read_json_file(path)


def init_session(
    session_id: str,
    *,
    study_id: str,
    role: str,
    group_id: int,
    login_count: int,
    login_at: str,
) -> dict[str, Any]:
    payload = _default_session(
        session_id,
        study_id=study_id,
        role=role,
        group_id=group_id,
        login_count=login_count,
        login_at=login_at,
    )
    fields = dict(payload)
    fields.pop("session_id", None)
    save_session(session_id, **fields)
    return payload


def save_session(session_id: str, /, **fields: Any) -> None:
    """Patch study overlay fields onto the bot session file (no bot-field wipes).

    ``session_id`` is positional-only so callers may safely ``save_session(sid, **loaded)``
    when ``loaded`` still contains a ``session_id`` key.
    """
    if not session_id or not session_id.strip():
        return
    sid = session_id.strip()
    fields.pop("session_id", None)
    incoming_seq = int(fields.pop("next_turn_id_seq", 0) or 0)
    # Drop any accidental bot-owned keys from study callers.
    for key in list(fields):
        if key in _BOT_OWNED_KEYS:
            fields.pop(key)
    with _session_lock(sid):
        path = _session_file_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = None
        best_bot: dict[str, Any] | None = None
        for attempt in range(_SAVE_LOAD_ATTEMPTS):
            loaded = load_session(sid)
            if loaded is not None:
                existing = loaded
                if best_bot is None:
                    best_bot = dict(loaded)
                else:
                    _restore_longer_bot_lists(best_bot, loaded)
                if not _bot_audit_behind(
                    loaded, fields.get("messages"), fields.get("turn_count")
                ):
                    break
            # Bot atomic replace briefly looks like a locked/stale file.
            if path.is_file() and attempt < _SAVE_LOAD_ATTEMPTS - 1:
                time.sleep(_backoff_delay_sec(attempt))
                continue
            break
        if existing is None:
            if path.is_file():
                raise OSError(f"session load failed; refusing to overwrite {path}")
            existing = {"session_id": sid, "next_turn_id_seq": 0}
        prior_seq = max(
            int(existing.get("next_turn_id_seq") or 0),
            incoming_seq,
            _next_seq_from_rows(
                existing.get("messages") if isinstance(existing.get("messages"), list) else None
            ),
        )
        existing.update(fields)
        _restore_longer_bot_lists(existing, best_bot)
        existing["session_id"] = sid
        existing["last_active_at"] = _now_iso()
        trimmed = existing.get("messages") or []
        if isinstance(trimmed, list):
            prior_seq = max(prior_seq, _next_seq_from_rows(trimmed))
            existing["messages"] = trimmed[-MAX_STORED_MESSAGES:]
        existing["next_turn_id_seq"] = prior_seq
        _write_json_file(path, existing)


def list_session_files() -> list[dict[str, Any]]:
    root = SESSIONS_DIR
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        if path.name in _RESERVED_BASENAMES:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("session_id"):
                out.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return out


def sessions_for_current_admin(current_session_id: str) -> list[dict[str, Any]]:
    """Only the session created by this admin login, never historical files."""
    wanted = (current_session_id or "").strip()
    if not wanted:
        return []
    loaded = load_session(wanted)
    if not isinstance(loaded, dict):
        return []
    if str(loaded.get("session_id") or "").strip() != wanted:
        return []
    return [loaded]


def session_detail_for_current_admin(
    current_session_id: str, requested_id: str
) -> dict[str, Any] | None:
    """Full session JSON only when the requested id is this admin's own session."""
    wanted = (current_session_id or "").strip()
    asked = (requested_id or "").strip()
    if not wanted or wanted != asked:
        return None
    for session in sessions_for_current_admin(wanted):
        return session
    return None
