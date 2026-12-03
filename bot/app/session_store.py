"""Durable per-session JSON snapshots shared by the bot and Reflex study app.

Storage and concurrency invariants:
- One JSON file per session under ``settings.session_store_dir`` (``{session_id}.json``
  for study/admin IDs like ``admin_15``, ``user_55``, ``425_1``; SHA-256 ``sess_*.json``
  otherwise).
- In-process ``threading.RLock`` per session ID plus per-thread temporary files and
  bounded jittered ``os.replace`` retries (:func:`_write_session_file`) prevent partial
  reads or non-atomic ``write_text`` clobbering across concurrent FastAPI / study-app
  writers on Windows and GCS FUSE.
- ``next_turn_id_seq`` persists monotonically at the session root so ``msg_{seq:03d}_u``
  and ``msg_{seq:03d}`` IDs never shift or re-bind ``msg_000`` after ``messages[-40:]``
  window trimming.
- Study UI overlays (``feedback``, ``rephrased``, ``message_id``) and prior disposition
  graph snapshots (:data:`PRESERVE_IF_EMPTY_KEYS`) survive subsequent turn saves.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.config import settings
from app.session_enrichment import (
    DISPOSITION_SNAPSHOT_KEYS,
    PRESERVE_IF_EMPTY_KEYS,
    default_session_fields,
    engagement_from_messages,
)

_log = logging.getLogger(__name__)

_MAX_STORED_MESSAGES = 40  # cap transcript size (user + assistant turns)
_READ_ATTEMPTS = 3
_REPLACE_ATTEMPTS = 5
_SAVE_LOAD_ATTEMPTS = 3

_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_LOCKS: dict[str, threading.RLock] = {}

_TURN_ID_SEQ_RE = re.compile(r"^msg_(\d+)(?:_u)?$")
_USER_TURN_ID_SEQ_RE = re.compile(r"^msg_(\d+)_u$")

# Study / admin login ids: roleOrStudyId_loginCount (e.g. admin_15, user_55, 425_1).
_STUDY_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9]+_[0-9]+$")

# Reference / non-session files that must not be treated as live sessions.
_RESERVED_BASENAMES = frozenset({"test_log.json"})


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


def is_study_session_id(session_id: str) -> bool:
    """True when the id should be stored as ``{session_id}.json`` (not hashed)."""
    return bool(_STUDY_SESSION_ID_RE.match((session_id or "").strip()))


def session_file_path(session_id: str, *, root: Path | None = None) -> Path:
    """Resolve the on-disk path for a session id."""
    sid = (session_id or "").strip()
    base = root if root is not None else Path(settings.session_store_dir)
    if is_study_session_id(sid):
        return base / f"{sid}.json"
    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()
    return base / f"sess_{digest}.json"


def _session_file_path(session_id: str) -> Path:
    return session_file_path(session_id)


def _is_stale_handle(exc: BaseException) -> bool:
    """True for GCS FUSE errors that clear if the read or write is repeated."""
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in {2, 11, 116}:
        return True
    msg = str(exc).casefold()
    return "stale file handle" in msg or "errno 116" in msg


def _is_transient_fs_error(exc: BaseException) -> bool:
    """True for transient Windows lock/sharing errors or GCS FUSE stale handles."""
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in {5, 32}:
        return True
    return _is_stale_handle(exc)


def load_session(session_id: str) -> dict[str, Any] | None:
    if not session_id or not session_id.strip():
        return None
    sid = session_id.strip()
    with _session_lock(sid):
        path = _session_file_path(sid)
        if not path.is_file():
            # Migration: study ids previously stored as hashed sess_*.json
            if is_study_session_id(sid):
                legacy = Path(settings.session_store_dir) / (
                    f"sess_{hashlib.sha256(sid.encode('utf-8')).hexdigest()}.json"
                )
                if legacy.is_file():
                    path = legacy
                else:
                    return None
            else:
                return None
        for attempt in range(_READ_ATTEMPTS):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return None
                from app.services.disposition_brief import canonicalize_saved_session_briefs

                return canonicalize_saved_session_briefs(data)
            except json.JSONDecodeError as e:
                if attempt == _READ_ATTEMPTS - 1:
                    _log.warning("session load failed %s: %s", path, e)
                    return None
                time.sleep(_backoff_delay_sec(attempt))
            except OSError as e:
                if not _is_transient_fs_error(e) or attempt == _READ_ATTEMPTS - 1:
                    _log.warning("session load failed %s: %s", path, e)
                    return None
                time.sleep(_backoff_delay_sec(attempt))
        return None


def _append_by_turn_index(
    history: list[dict[str, Any]] | None,
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append ``record``, or replace the last entry when turn_index matches."""
    out = list(history or [])
    turn_index = record.get("turn_index")
    if out and turn_index is not None and out[-1].get("turn_index") == turn_index:
        out[-1] = record
    else:
        out.append(record)
    return out


def merge_messages_preserving_study(
    existing_messages: list[Any] | None,
    incoming_messages: list[Any] | None,
) -> list[dict[str, Any]]:
    """Keep study overlay fields (feedback, message_id, …) when the bot rewrites messages.

    Aligns by index when ``role``+``content`` match, otherwise by the same pair
    anywhere in the prior transcript.

    Also keeps leading study-only assistant rows (e.g. canned ``msg_intro``) that
    never appear in the bot LangGraph transcript.
    """
    old = [m for m in (existing_messages or []) if isinstance(m, dict)]
    new = [dict(m) for m in (incoming_messages or []) if isinstance(m, dict)]
    if not old:
        return new
    if not new:
        return old

    preserve_keys = (
        "message_id",
        "feedback",
        "reasoning_text",
        "graph_json",
        "has_graph",
        "timestamp",
        "citations",
        "rephrased",
        "question_mode",
    )

    def _feedback_has_rating(fb: Any) -> bool:
        return isinstance(fb, dict) and bool(fb.get("rating"))

    def _same_turn(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return a.get("role") == b.get("role") and a.get("content") == b.get("content")

    def _in_new(cand: dict[str, Any]) -> bool:
        return any(_same_turn(cand, msg) for msg in new)

    # Study-only prefix (canned intro): leading assistants absent from bot transcript.
    prefix: list[dict[str, Any]] = []
    prefix_len = 0
    for cand in old:
        if cand.get("role") != "assistant":
            break
        if _in_new(cand):
            break
        prefix.append(dict(cand))
        prefix_len += 1

    old_body = old[prefix_len:]
    if not old_body:
        return prefix + new

    # Align old_body against new so trimmed windows (messages[-40:]) do not shift
    # indices when LangGraph sends the full untrimmed checkpoint transcript.
    candidate_offsets: list[int] = list(range(0, max(1, len(new) - len(old_body) + 1)))
    if len(new) < len(old_body):
        candidate_offsets.extend(range(len(new) - len(old_body), 0))
    preferred_offset = (
        max(0, len(new) - len(old_body) - 2)
        if len(old_body) >= _MAX_STORED_MESSAGES and len(new) > len(old_body)
        else 0
    )

    def _offset_score(offset: int) -> tuple[int, int]:
        hits = 0
        for old_i, cand in enumerate(old_body):
            new_i = old_i + offset
            if not (0 <= new_i < len(new)):
                continue
            target = new[new_i]
            if _same_turn(cand, target) or (
                cand.get("role") == target.get("role") and cand.get("rephrased")
            ):
                hits += 1
        return (hits, -abs(offset - preferred_offset))

    best_offset = max(candidate_offsets, key=_offset_score)

    # When incoming includes historical turns already trimmed off the front of
    # existing["messages"], drop that pre-window prefix before allocating IDs.
    if best_offset > 0 and (len(prefix) + len(new)) > _MAX_STORED_MESSAGES:
        new = new[best_offset:]
        best_offset = 0

    used_old: set[int] = set()

    def _find_prior(msg: dict[str, Any], index: int) -> dict[str, Any] | None:
        aligned_idx = index - best_offset
        if 0 <= aligned_idx < len(old_body) and aligned_idx not in used_old:
            cand = old_body[aligned_idx]
            if _same_turn(cand, msg) or (
                cand.get("role") == msg.get("role") and cand.get("rephrased")
            ):
                used_old.add(aligned_idx)
                return cand
        for old_i, cand in enumerate(old_body):
            if old_i in used_old:
                continue
            if _same_turn(cand, msg):
                used_old.add(old_i)
                return cand
        return None

    for i, msg in enumerate(new):
        prev = _find_prior(msg, i)
        if not prev:
            continue
        if prev.get("rephrased") and prev.get("content"):
            msg["content"] = prev["content"]
            msg["rephrased"] = True
        for key in preserve_keys:
            if key == "feedback":
                if not _feedback_has_rating(msg.get("feedback")) and _feedback_has_rating(
                    prev.get("feedback")
                ):
                    msg["feedback"] = prev["feedback"]
                continue
            incoming_val = msg.get(key)
            prior_val = prev.get(key)
            if incoming_val in (None, "", []) and prior_val not in (None, "", []):
                msg[key] = prior_val
    return prefix + new


def _message_id_empty(msg: dict[str, Any]) -> bool:
    return not str(msg.get("message_id") or "").strip()


def _extract_turn_seq(message_id: Any) -> int | None:
    match = _TURN_ID_SEQ_RE.fullmatch(str(message_id or "").strip())
    if not match:
        return None
    return int(match.group(1))


def _next_seq_from_rows(rows: list[Any] | None) -> int:
    highest = -1
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        seq = _extract_turn_seq(row.get("message_id"))
        if seq is not None and seq > highest:
            highest = seq
    return highest + 1


def _allocate_missing_turn_ids(
    messages: list[dict[str, Any]] | None,
    *,
    question_mode: bool | None = None,
    start_seq: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Assign ``msg_{seq:03d}_u`` / ``msg_{seq:03d}`` IDs monotonically from ``start_seq``.

    Invariant: ``start_seq`` seeds from persisted ``next_turn_id_seq`` and ``intake_history``
    so trimming ``messages`` to ``_MAX_STORED_MESSAGES`` (40) never renumbers later turns
    from ``msg_000`` or breaks ``/api/v1/rephrase`` bubble-to-intake-row lookups.
    """
    rows = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    next_seq = max(0, int(start_seq), _next_seq_from_rows(rows))
    awaiting_assistant = False
    active_pair_seq: int | None = None
    newest_assistant: int | None = None

    for idx, msg in enumerate(rows):
        existing_id = str(msg.get("message_id") or "").strip()
        existing_seq = _extract_turn_seq(existing_id)
        if existing_seq is not None:
            next_seq = max(next_seq, existing_seq + 1)

        role = msg.get("role")
        if role == "user":
            awaiting_assistant = True
            if not existing_id:
                pair_seq = next_seq
                next_seq += 1
                msg["message_id"] = f"msg_{pair_seq:03d}_u"
                active_pair_seq = pair_seq
            else:
                user_match = _USER_TURN_ID_SEQ_RE.fullmatch(existing_id)
                active_pair_seq = int(user_match.group(1)) if user_match else None
            continue

        if role != "assistant" or not awaiting_assistant:
            continue

        awaiting_assistant = False
        newest_assistant = idx
        if not existing_id:
            if active_pair_seq is not None:
                msg["message_id"] = f"msg_{active_pair_seq:03d}"
            else:
                pair_seq = next_seq
                next_seq += 1
                msg["message_id"] = f"msg_{pair_seq:03d}"
        active_pair_seq = None

    if question_mode is not None and newest_assistant is not None:
        latest = rows[newest_assistant]
        if latest.get("question_mode") in (None, ""):
            latest["question_mode"] = bool(question_mode)
    return rows, next_seq


def fill_missing_turn_ids(
    messages: list[dict[str, Any]] | None,
    *,
    question_mode: bool | None = None,
    start_seq: int = 0,
) -> list[dict[str, Any]]:
    """Assign monotonic study-style ids on rows that still have none.

    User turn ``seq`` (intro excluded) is ``msg_{seq:03d}_u``. The assistant
    that follows that user is ``msg_{seq:03d}``. A leading assistant with no
    preceding user is the canned intro and is left unlabeled. Existing ids,
    including ``msg_intro``, are kept and never shifted or re-bound.

    When ``question_mode`` is provided, the newest paired assistant with an
    empty ``question_mode`` receives it.
    """
    rows, _ = _allocate_missing_turn_ids(
        messages,
        question_mode=question_mode,
        start_seq=start_seq,
    )
    return rows


def newest_paired_assistant_id(messages: list[dict[str, Any]] | None) -> str | None:
    """Id of the assistant that follows the latest user turn, intro excluded."""
    user_i = -1
    awaiting_assistant = False
    newest: str | None = None
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            user_i += 1
            awaiting_assistant = True
            continue
        if role != "assistant" or user_i < 0 or not awaiting_assistant:
            continue
        awaiting_assistant = False
        mid = str(msg.get("message_id") or "").strip()
        newest = mid or None
    return newest


def _merge_turn_histories(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Keep earlier turns when a reset checkpoint would send a shorter history.

    Same ``turn_index`` is replaced. If incoming looks like a restarted thread
    (max index behind existing), append the latest incoming row as the next turn.
    """
    prior = [row for row in (existing or []) if isinstance(row, dict)]
    new = [row for row in (incoming or []) if isinstance(row, dict)]
    if not new:
        return prior
    if not prior:
        return new
    exist_max = max(int(row.get("turn_index") or 0) for row in prior)
    inc_max = max(int(row.get("turn_index") or 0) for row in new)
    if inc_max >= exist_max and len(new) >= len(prior):
        by_index: dict[int, dict[str, Any]] = {}
        for row in prior:
            idx = row.get("turn_index")
            if idx is not None:
                by_index[int(idx)] = row
        for row in new:
            idx = row.get("turn_index")
            if idx is not None:
                by_index[int(idx)] = row
        return [by_index[k] for k in sorted(by_index)]
    last = dict(new[-1])
    last["turn_index"] = exist_max + 1
    return prior + [last]


def merge_session_fields(existing: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    """Merge a turn update into the session snapshot without wiping disposition.

    - ``disposition`` / ``orchestrator`` records append to history lists.
    - Empty/None disposition snapshot fields from a question turn do not clear
      previously stored graph / factor / agent audits.
    - Incoming ``messages`` keep prior study feedback / message_id overlays.
    """
    merged = dict(existing)
    incoming = dict(fields)

    disposition = incoming.pop("disposition", None)
    orchestrator = incoming.pop("orchestrator", None)
    intake = incoming.pop("intake", None)

    prior_seq = max(
        int(merged.get("next_turn_id_seq") or 0),
        _next_seq_from_rows(merged.get("messages") if isinstance(merged.get("messages"), list) else None),
        _next_seq_from_rows(
            merged.get("intake_history") if isinstance(merged.get("intake_history"), list) else None
        ),
    )
    if "next_turn_id_seq" in incoming:
        prior_seq = max(prior_seq, int(incoming.pop("next_turn_id_seq") or 0))

    if "messages" in incoming:
        question_mode = None
        if isinstance(orchestrator, dict) and "question_mode" in orchestrator:
            question_mode = bool(orchestrator.get("question_mode"))
        allocated_messages, prior_seq = _allocate_missing_turn_ids(
            merge_messages_preserving_study(
                merged.get("messages"),
                incoming.get("messages"),
            ),
            question_mode=question_mode,
            start_seq=prior_seq,
        )
        incoming["messages"] = allocated_messages

    merged["next_turn_id_seq"] = prior_seq

    if "factor_states" in incoming and isinstance(incoming.get("factor_states"), dict):
        prior_states = merged.get("factor_states")
        prior = prior_states if isinstance(prior_states, dict) else {}
        incoming["factor_states"] = {**prior, **incoming["factor_states"]}

    if "extraction_history" in incoming:
        incoming["extraction_history"] = _merge_turn_histories(
            merged.get("extraction_history")
            if isinstance(merged.get("extraction_history"), list)
            else None,
            incoming.get("extraction_history")
            if isinstance(incoming.get("extraction_history"), list)
            else None,
        )

    # Never let callers null-out durable graph snapshots.
    for key in PRESERVE_IF_EMPTY_KEYS:
        if key not in incoming:
            continue
        value = incoming[key]
        if value is None or value == []:
            if merged.get(key) not in (None, [], {}):
                incoming.pop(key)

    merged.update(incoming)

    if orchestrator and isinstance(orchestrator, dict):
        merged["orchestrator"] = orchestrator
        merged["orchestrator_history"] = _append_by_turn_index(
            merged.get("orchestrator_history"),
            orchestrator,
        )

    if disposition and isinstance(disposition, dict):
        merged["disposition_history"] = _append_by_turn_index(
            merged.get("disposition_history"),
            disposition,
        )
        # Latest disposition convenience mirrors (single source in history + tip).
        for key in DISPOSITION_SNAPSHOT_KEYS:
            if key in disposition:
                merged[key] = disposition[key]
        if disposition.get("intake_traversal") not in (None, {}, []):
            merged["intake_traversal"] = disposition["intake_traversal"]

    # Stamp the newly allocated assistant message_id (0-based msg_{seq:03d}, intro
    # skipped) onto this turn's 1-based intake_history record so /api/v1/rephrase can
    # bind any historical question bubble back to its exact asked slot/factor topic.
    if intake and isinstance(intake, dict):
        intake_row = dict(intake)
        if "messages" in incoming and not str(intake_row.get("message_id") or "").strip():
            message_id = newest_paired_assistant_id(
                merged.get("messages") if isinstance(merged.get("messages"), list) else None
            )
            if message_id:
                intake_row["message_id"] = message_id
        merged["intake_history"] = _append_by_turn_index(
            merged.get("intake_history"),
            intake_row,
        )
        if intake.get("intake_traversal") not in (None, {}, []):
            merged["intake_traversal"] = intake["intake_traversal"]
        if isinstance(intake.get("factor_states"), dict) and intake["factor_states"]:
            prior_states = merged.get("factor_states")
            prior = prior_states if isinstance(prior_states, dict) else {}
            merged["factor_states"] = {**prior, **intake["factor_states"]}

    return merged


def save_session(session_id: str, **fields: Any) -> None:
    """Persist harmonized session snapshot (checklist, histories, disposition)."""
    if not session_id or not session_id.strip():
        return
    sid = session_id.strip()
    fields.pop("session_id", None)
    with _session_lock(sid):
        path = _session_file_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_existing_for_save(sid, path)
        existing = merge_session_fields(existing, fields)
        existing["session_id"] = sid

        trimmed = existing.get("messages") or []
        if isinstance(trimmed, list):
            existing["next_turn_id_seq"] = max(
                int(existing.get("next_turn_id_seq") or 0),
                _next_seq_from_rows(trimmed),
            )
            existing["messages"] = trimmed[-_MAX_STORED_MESSAGES:]
        if "engagement" not in fields and existing.get("messages"):
            existing["engagement"] = engagement_from_messages(
                existing["messages"],
                existing=existing.get("engagement"),
            )

        data = json.dumps(existing, ensure_ascii=False, indent=2)
        _write_session_file(path, data)


def _load_existing_for_save(session_id: str, path: Path) -> dict[str, Any]:
    """Read the current snapshot, retrying transient lock / stale-handle errors.

    A file that exists but cannot be read is left untouched. Replacing it with
    defaults would wipe the study overlay the other service just wrote.
    """
    existing: dict[str, Any] | None = None
    for attempt in range(_SAVE_LOAD_ATTEMPTS):
        existing = load_session(session_id)
        if existing is not None:
            return existing
        if path.is_file() and attempt < _SAVE_LOAD_ATTEMPTS - 1:
            time.sleep(_backoff_delay_sec(attempt))
            continue
        break
    if path.is_file():
        raise OSError(f"session load failed; refusing to overwrite {path.name}")
    return default_session_fields(session_id)


def _write_session_file(path: Path, data: str) -> None:
    """Atomically replace session JSON via unique per-thread temp file and backoff."""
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


def list_session_files(*, root: Path | None = None) -> list[dict[str, Any]]:
    """Load all session JSON payloads under the store directory."""
    base = root if root is not None else Path(settings.session_store_dir)
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")):
        if path.name in _RESERVED_BASENAMES:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("session_id"):
                out.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return out
