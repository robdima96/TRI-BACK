"""Load and summarize TRI-BACK bot session JSON files for the Evaluation browser."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_metrics import extract_turn_interventions

# Repo root = TRI-BACK clone (Evaluation/ is one level down).
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSIONS_DIR = REPO_ROOT / "bot" / "data" / "sessions"

_STUDY_ID_RE = re.compile(r"^[A-Za-z0-9]+_[0-9]+$")


def sessions_dir() -> Path:
    return DEFAULT_SESSIONS_DIR


def _parse_iso(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return "—"
    local = dt.astimezone() if dt.tzinfo else dt.replace(tzinfo=timezone.utc).astimezone()
    return local.strftime("%Y-%m-%d %H:%M:%S")


def parse_timestamp(value: Any) -> datetime | None:
    """ISO string, epoch seconds, or datetime. Empty values stay empty."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return _parse_iso(value)


def format_timestamp(value: Any) -> str:
    """Local ``YYYY-MM-DD HH:MM:SS``, or an empty string when ``value`` is blank."""
    parsed = parse_timestamp(value)
    if parsed is None:
        return ""
    return _fmt_dt(parsed)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _all_timestamps(data: dict[str, Any]) -> list[datetime]:
    candidates: list[datetime] = []
    for rec in data.get("extraction_history") or []:
        if isinstance(rec, dict):
            parsed = _parse_iso(rec.get("timestamp"))
            if parsed:
                candidates.append(_as_utc(parsed))
    for rec in data.get("orchestrator_history") or []:
        if isinstance(rec, dict):
            parsed = _parse_iso(rec.get("timestamp"))
            if parsed:
                candidates.append(_as_utc(parsed))
    for rec in data.get("disposition_history") or []:
        if isinstance(rec, dict):
            parsed = _parse_iso(rec.get("timestamp"))
            if parsed:
                candidates.append(_as_utc(parsed))
    for msg in data.get("messages") or []:
        if isinstance(msg, dict):
            parsed = _parse_iso(msg.get("timestamp"))
            if parsed:
                candidates.append(_as_utc(parsed))
    for turn in (data.get("engagement") or {}).get("turns") or []:
        if isinstance(turn, dict):
            parsed = _parse_iso(turn.get("timestamp"))
            if parsed:
                candidates.append(_as_utc(parsed))
    return candidates


def _session_activity_time(data: dict[str, Any], path: Path) -> datetime:
    """Best-effort last activity: histories / engagement / messages / file mtime (UTC)."""
    candidates = _all_timestamps(data)
    if candidates:
        return max(candidates)
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def derive_session_duration_sec(data: dict[str, Any]) -> float | None:
    """Session duration in seconds. Falls back to history timestamps when engagement is 0."""
    eng = data.get("engagement") or {}
    eng_dur = eng.get("session_duration_sec")
    try:
        if eng_dur is not None and float(eng_dur) > 0:
            return round(float(eng_dur), 1)
    except (TypeError, ValueError):
        pass
    # Prefer history timestamps (engagement turns on eval runs often share one final timestamp).
    hist_ts: list[datetime] = []
    for key in ("extraction_history", "orchestrator_history", "disposition_history", "messages"):
        for rec in data.get(key) or []:
            if isinstance(rec, dict):
                parsed = _parse_iso(rec.get("timestamp"))
                if parsed:
                    hist_ts.append(_as_utc(parsed))
    if len(hist_ts) >= 2:
        span = (max(hist_ts) - min(hist_ts)).total_seconds()
        if span >= 0:
            return round(span, 1)
    all_ts = _all_timestamps(data)
    if len(all_ts) >= 2:
        span = (max(all_ts) - min(all_ts)).total_seconds()
        if span >= 0:
            return round(span, 1)
    return None


def resolve_session_path(key_or_session_id: str, root: Path | None = None) -> Path | None:
    """Resolve either a file stem (``sess_<sha256>`` or ``admin_15``) or a raw session_id.

    Mirrors ``bot/app/session_store.py`` without importing ``bot/``:
    direct ``{safe}.json`` first, then ``sess_{sha256(safe)}.json``.
    """
    raw = str(key_or_session_id or "").strip()
    if not raw:
        return None
    base = root or sessions_dir()
    safe = Path(raw).name
    if safe.endswith(".json"):
        safe = safe[:-5]
    if not safe:
        return None
    direct = base / f"{safe}.json"
    if direct.is_file():
        return direct
    digest = hashlib.sha256(safe.encode("utf-8")).hexdigest()
    hashed = base / f"sess_{digest}.json"
    if hashed.is_file():
        return hashed
    return None


def session_file_key(key_or_session_id: str, root: Path | None = None) -> str | None:
    """Return the resolved on-disk stem (usable in ``/session/{file_key}``) if it exists."""
    path = resolve_session_path(key_or_session_id, root=root)
    return path.stem if path is not None else None


def _source_type(sid: str, *, is_ref: bool) -> str:
    if is_ref:
        return "reference"
    if sid.startswith("pa_"):
        return "eval"
    if sid.startswith("lab_"):
        return "manual"
    if _STUDY_ID_RE.match(sid):
        return "study"
    return "other"


def extract_session_metadata(data: dict[str, Any]) -> dict[str, Any]:
    """Extract clean developer metadata from a session JSON dict."""
    orch = data.get("orchestrator") if isinstance(data.get("orchestrator"), dict) else {}
    disp_hist = data.get("disposition_history") or []
    latest_disp = disp_hist[-1] if disp_hist and isinstance(disp_hist[-1], dict) else {}
    brief = (
        latest_disp.get("disposition_brief")
        if isinstance(latest_disp.get("disposition_brief"), dict)
        else {}
    )
    trace = data.get("agent_trace") if isinstance(data.get("agent_trace"), dict) else {}
    api_usage = data.get("api_usage") if isinstance(data.get("api_usage"), dict) else {}

    primary_condition = str(
        brief.get("primary_condition") or trace.get("concluded_condition") or ""
    ).strip()
    brief_disposition = str(
        brief.get("minimum_triage_level") or brief.get("triage_level") or ""
    ).strip()
    final_disposition = str(
        brief_disposition or trace.get("final_triage_level") or ""
    ).strip()
    graph_floor = str(
        brief.get("graph_minimum_triage_level") or trace.get("graph_minimum_triage_level") or ""
    ).strip()
    agent_choice = str(
        brief.get("agent_triage_level") or trace.get("agent_triage_level") or ""
    ).strip()
    disposition_mode = str(
        orch.get("disposition_mode") or trace.get("disposition_mode") or ""
    ).strip()
    generator_backend = str(data.get("generator_backend") or "").strip()
    generator_model = str(data.get("generator_model") or "").strip()
    consultation_phase = str(
        orch.get("consultation_phase") or data.get("consultation_phase") or ""
    ).strip()
    stop_reason = str(
        latest_disp.get("question_reason")
        or orch.get("question_reason")
        or trace.get("stop_reason")
        or ""
    ).strip()
    escalated = bool(data.get("escalated"))
    safety_reason = str(data.get("safety_reason") or "").strip()
    if (
        escalated
        and not brief_disposition
        and not safety_reason.startswith("system_failure:")
    ):
        primary_condition = ""
        final_disposition = "emergency_care"
        graph_floor = ""
        agent_choice = ""
        stop_reason = "policy override"
    questions_asked = orch.get("questions_asked")

    prompt_tokens = api_usage.get("prompt_tokens")
    output_tokens = api_usage.get("output_tokens")
    total_tokens = api_usage.get("total_tokens")
    if total_tokens is None:
        ext_prompt = 0
        ext_output = 0
        ext_total = 0
        found_usage = False
        for rec in data.get("extraction_history") or []:
            if not isinstance(rec, dict):
                continue
            usage = rec.get("usage")
            if isinstance(usage, dict) and usage.get("total_tokens") is not None:
                found_usage = True
                ext_prompt += int(usage.get("prompt_tokens") or 0)
                ext_output += int(usage.get("output_tokens") or 0)
                ext_total += int(usage.get("total_tokens") or 0)
        if found_usage:
            prompt_tokens = ext_prompt
            output_tokens = ext_output
            total_tokens = ext_total

    return {
        "primary_condition": primary_condition,
        "final_disposition": final_disposition,
        "graph_floor": graph_floor,
        "agent_choice": agent_choice,
        "disposition_mode": disposition_mode,
        "generator_backend": generator_backend,
        "generator_model": generator_model,
        "consultation_phase": consultation_phase,
        "stop_reason": stop_reason,
        "escalated": escalated,
        "safety_reason": safety_reason,
        "questions_asked": int(questions_asked) if questions_asked is not None else None,
        "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
        "output_tokens": int(output_tokens) if output_tokens is not None else None,
        "total_tokens": int(total_tokens) if total_tokens is not None else None,
    }


def list_session_summaries(
    root: Path | None = None,
    *,
    include_reference: bool = True,
) -> list[dict[str, Any]]:
    """Return session cards newest-first (by last activity)."""
    base = root or sessions_dir()
    if not base.is_dir():
        return []

    out: list[dict[str, Any]] = []
    for path in base.glob("*.json"):
        is_ref = path.name == "test_log.json"
        if is_ref and not include_reference:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        sid = str(data.get("session_id") or path.stem).strip() or path.stem
        activity = _session_activity_time(data, path)
        messages = data.get("messages") or []
        user_turns = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user")
        eng = data.get("engagement") or {}
        meta = extract_session_metadata(data)
        out.append(
            {
                "file_key": path.stem,
                "filename": path.name,
                "session_id": sid,
                "source_type": _source_type(sid, is_ref=is_ref),
                "is_study_id": bool(_STUDY_ID_RE.match(sid)),
                "is_reference": is_ref,
                "activity_iso": _as_utc(activity).isoformat(),
                "activity_ts": _as_utc(activity).timestamp(),
                "activity_display": _fmt_dt(activity),
                "mtime": path.stat().st_mtime,
                "message_count": len(messages),
                "user_turns": user_turns,
                "checklist_count": len(data.get("clinical_checklist") or []),
                "has_disposition": bool(
                    data.get("disposition_history")
                    or data.get("matched_factors")
                    or data.get("graph_traversal")
                    or (
                        data.get("escalated")
                        and not str(data.get("safety_reason") or "").startswith("system_failure:")
                    )
                ),
                "has_orchestrator": bool(
                    data.get("orchestrator") or data.get("orchestrator_history")
                ),
                "primary_condition": meta["primary_condition"],
                "final_disposition": meta["final_disposition"],
                "disposition_mode": meta["disposition_mode"],
                "generator_model": meta["generator_model"],
                "total_tokens": meta["total_tokens"],
                "duration_sec": derive_session_duration_sec(data),
                "mean_round_trip_ms": eng.get("mean_round_trip_ms"),
            }
        )

    out.sort(key=lambda row: row["activity_ts"], reverse=True)
    return out


def load_session_by_key(file_key: str, root: Path | None = None) -> dict[str, Any] | None:
    path = resolve_session_path(file_key, root=root)
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    data = dict(data)
    data["_file_key"] = path.stem
    data["_filename"] = path.name
    data["_activity_display"] = _fmt_dt(_session_activity_time(data, path))
    return data


def index_by_turn(records: list[dict[str, Any]] | None) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        try:
            idx = int(rec.get("turn_index"))
        except (TypeError, ValueError):
            continue
        out[idx] = rec
    return out


def _record_timestamp(record: dict[str, Any] | None) -> Any:
    if not isinstance(record, dict):
        return None
    return record.get("timestamp") or None


def build_chat_turns(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair transcript messages with per-turn extraction / coverage / engagement."""
    extractions = index_by_turn(data.get("extraction_history"))
    orchestrators = index_by_turn(data.get("orchestrator_history"))
    if not orchestrators and isinstance(data.get("orchestrator"), dict):
        orch = data["orchestrator"]
        try:
            orchestrators[int(orch.get("turn_index"))] = orch
        except (TypeError, ValueError):
            pass
    engagements = index_by_turn((data.get("engagement") or {}).get("turns"))
    dispositions = index_by_turn(data.get("disposition_history"))

    turns: list[dict[str, Any]] = []
    turn_index = 0
    pending_user: dict[str, Any] | None = None

    for msg in data.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "user":
            if pending_user is not None:
                turns.append(pending_user)
            turn_index += 1
            extraction = extractions.get(turn_index)
            orchestrator = orchestrators.get(turn_index)
            disposition = dispositions.get(turn_index)
            pending_user = {
                "turn_index": turn_index,
                "user": content,
                "assistant": None,
                "user_timestamp": msg.get("timestamp") or _record_timestamp(extraction),
                "assistant_timestamp": None,
                "extraction": extraction,
                "orchestrator": orchestrator,
                "engagement": engagements.get(turn_index),
                "disposition": disposition,
            }
        elif role == "assistant":
            if pending_user is None:
                turn_index += 1
                extraction = extractions.get(turn_index)
                orchestrator = orchestrators.get(turn_index)
                disposition = dispositions.get(turn_index)
                pending_user = {
                    "turn_index": turn_index,
                    "user": None,
                    "assistant": content,
                    "user_timestamp": None,
                    "assistant_timestamp": (
                        msg.get("timestamp")
                        or _record_timestamp(orchestrator)
                        or _record_timestamp(disposition)
                    ),
                    "extraction": extraction,
                    "orchestrator": orchestrator,
                    "engagement": engagements.get(turn_index),
                    "disposition": disposition,
                }
            else:
                pending_user["assistant"] = content
                pending_user["assistant_timestamp"] = (
                    msg.get("timestamp")
                    or _record_timestamp(pending_user.get("orchestrator"))
                    or _record_timestamp(pending_user.get("disposition"))
                )
            turns.append(pending_user)
            pending_user = None

    if pending_user is not None:
        turns.append(pending_user)
    return turns


def rail_pill_label_for_interventions(events: list[dict[str, Any]]) -> str:
    """Concise orange pill label when a safety rail, clamp, or fail-closed event fired."""
    rail_events = [
        ev for ev in (events or []) if isinstance(ev, dict) and ev.get("is_rail_or_clamp")
    ]
    if not rail_events:
        return ""
    keys = [str(ev.get("key") or "") for ev in rail_events]
    extra = len(rail_events) - 1
    if "policy_override" in keys:
        return f"Policy override +{extra}" if extra else "Policy override"
    if "triage_floor_clamped" in keys:
        return f"Triage clamped +{extra}" if extra else "Triage clamped"
    if "system_failure" in keys:
        return f"System failure +{extra}" if extra else "System failure"
    return f"Safety rail ({len(rail_events)})" if len(rail_events) > 1 else "Safety rail"


def _decide_thought_from_trace(trace: Any) -> str:
    if not isinstance(trace, dict):
        return ""
    direct = str(trace.get("decide_thought") or "").strip()
    if direct:
        return direct
    for step in trace.get("steps") or ():
        if isinstance(step, dict) and str(step.get("status") or "") == "decide":
            thought = str(step.get("thought") or "").strip()
            if thought:
                return thought
    return ""


def _extract_decide_thought(
    orch: Any,
    disp: Any,
    raw_turn: Any,
) -> str:
    raw_payload = raw_turn.get("raw") if isinstance(raw_turn, dict) else None
    for record in (orch, disp, raw_payload, raw_turn):
        if not isinstance(record, dict):
            continue
        direct = str(record.get("decide_thought") or "").strip()
        if direct:
            return direct
        from_trace = _decide_thought_from_trace(record.get("agent_trace"))
        if from_trace:
            return from_trace
    return ""


_RAW_ORCH_KEYS = (
    "consultation_phase",
    "disposition_mode",
    "question_mode",
    "question_reason",
    "asked_factors",
    "asked_bundle_condition",
    "slots_being_asked",
    "questions_asked",
    "escalated",
    "safety_reason",
)


def _extraction_from_raw_turn(
    raw_payload: dict[str, Any] | None,
    turn_index: Any,
) -> dict[str, Any] | None:
    if not isinstance(raw_payload, dict):
        return None
    direct = raw_payload.get("turn_extraction")
    if isinstance(direct, dict) and direct:
        return direct
    history = raw_payload.get("extraction_history")
    if isinstance(history, list) and history:
        if isinstance(turn_index, int):
            for entry in history:
                if isinstance(entry, dict) and entry.get("turn_index") == turn_index:
                    return entry
            if 1 <= turn_index <= len(history) and isinstance(history[turn_index - 1], dict):
                return history[turn_index - 1]
        last = history[-1]
        if isinstance(last, dict):
            return last
    return None


def _orchestrator_from_raw_turn(raw_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw_payload, dict):
        return None
    if not any(key in raw_payload for key in _RAW_ORCH_KEYS):
        return None
    return {
        "consultation_phase": raw_payload.get("consultation_phase"),
        "disposition_mode": raw_payload.get("disposition_mode"),
        "question_mode": raw_payload.get("question_mode"),
        "question_reason": raw_payload.get("question_reason"),
        "asked_factors": raw_payload.get("asked_factors") or [],
        "asked_bundle_condition": raw_payload.get("asked_bundle_condition"),
        "slots_being_asked": raw_payload.get("slots_being_asked") or [],
        "questions_asked": raw_payload.get("questions_asked"),
        "escalated": raw_payload.get("escalated"),
        "safety_reason": raw_payload.get("safety_reason"),
    }


def _disposition_from_raw_turn(
    raw_turn: dict[str, Any] | None,
    raw_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(raw_payload, dict):
        return None
    nested_brief = (
        raw_payload.get("disposition_brief")
        if isinstance(raw_payload.get("disposition_brief"), dict)
        else {}
    )
    has_disp_signal = bool(
        raw_payload.get("disposition_turn")
        or (isinstance(raw_turn, dict) and raw_turn.get("kind") == "disposition")
        or nested_brief
        or any(
            raw_payload.get(k)
            for k in (
                "primary_condition",
                "triage_level",
                "graph_minimum_triage_level",
                "agent_triage_level",
                "agent_triage_reason",
            )
        )
    )
    if not has_disp_signal:
        return None

    brief: dict[str, Any] = dict(nested_brief)
    field_map = (
        ("primary_condition", "primary_condition"),
        ("graph_minimum_triage_level", "graph_minimum_triage_level"),
        ("agent_triage_level", "agent_triage_level"),
        ("triage_level", "minimum_triage_level"),
        ("triage_escalated_by_agent", "triage_escalated_by_agent"),
        ("agent_below_floor_clamped", "agent_below_floor_clamped"),
        ("agent_triage_reason", "agent_triage_reason"),
    )
    for src_key, dst_key in field_map:
        if dst_key in brief and brief[dst_key] not in (None, ""):
            continue
        if src_key in raw_payload and raw_payload[src_key] not in (None, ""):
            brief[dst_key] = raw_payload[src_key]
    if (
        "agent_below_floor_clamped" not in brief
        and isinstance(raw_turn, dict)
        and "agent_below_floor_clamped" in raw_turn
    ):
        brief["agent_below_floor_clamped"] = bool(raw_turn["agent_below_floor_clamped"])

    return {
        "question_reason": raw_payload.get("question_reason"),
        "disposition_brief": brief,
    }


def compact_turn_for_popup(
    turn: dict[str, Any],
    *,
    raw_turn: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a slim dict safe to embed in a chat bubble's ``data-turn`` attribute.

    Omits bulky nested fields (``graph_traversal``, ``agent_trace``, full
    ``evidence_factors``, ``factor_states`` maps) so HTML responses stay small.
    When no local ``bot_session.json`` is available (for example remote Cloud
    Run evaluation runs), falls back to the ``ChatResponse`` payload stored on
    ``raw_turn["raw"]`` so Turn audit still populates.
    """
    raw_payload = (
        raw_turn.get("raw")
        if isinstance(raw_turn, dict) and isinstance(raw_turn.get("raw"), dict)
        else None
    )

    ext = turn.get("extraction")
    if not isinstance(ext, dict):
        ext = _extraction_from_raw_turn(raw_payload, turn.get("turn_index"))
    slim_ext: dict[str, Any] | None = None
    if isinstance(ext, dict):
        slim_ext = {
            key: ext[key]
            for key in (
                "source",
                "thought",
                "chart_updates",
                "accepted_factors",
                "rejected_factors",
                "new_items",
                "usage",
            )
            if key in ext and ext[key] not in (None, "", [], {})
        }

    orch = turn.get("orchestrator")
    if not isinstance(orch, dict):
        orch = _orchestrator_from_raw_turn(raw_payload)
    slim_orch: dict[str, Any] | None = None
    if isinstance(orch, dict):
        slim_orch = {
            "consultation_phase": orch.get("consultation_phase"),
            "disposition_mode": orch.get("disposition_mode"),
            "question_mode": orch.get("question_mode"),
            "question_reason": orch.get("question_reason"),
            "asked_factors": orch.get("asked_factors") or [],
            "asked_bundle_condition": orch.get("asked_bundle_condition"),
            "slots_being_asked": orch.get("slots_being_asked") or [],
            "questions_asked": orch.get("questions_asked"),
            "escalated": orch.get("escalated"),
            "safety_reason": orch.get("safety_reason"),
        }

    disp = turn.get("disposition")
    if not isinstance(disp, dict):
        disp = _disposition_from_raw_turn(raw_turn, raw_payload)
    slim_disp: dict[str, Any] | None = None
    if isinstance(disp, dict):
        brief = disp.get("disposition_brief")
        slim_brief: dict[str, Any] = {}
        if isinstance(brief, dict):
            for key in (
                "primary_condition",
                "graph_minimum_triage_level",
                "agent_triage_level",
                "minimum_triage_level",
                "triage_escalated_by_agent",
                "agent_below_floor_clamped",
                "agent_triage_reason",
                "decline_to_advise",
                "posteriors",
                "bayesian_drivers",
            ):
                if key in brief:
                    slim_brief[key] = brief[key]
        slim_disp = {
            "question_reason": disp.get("question_reason"),
            "disposition_brief": slim_brief,
        }

    events = extract_turn_interventions(
        extraction=ext if isinstance(ext, dict) else None,
        orchestrator=orch if isinstance(orch, dict) else None,
        disposition=disp if isinstance(disp, dict) else None,
        raw_turn=raw_turn if isinstance(raw_turn, dict) else None,
    )
    has_rail_or_clamp = any(bool(ev.get("is_rail_or_clamp")) for ev in events)
    decide_thought = _extract_decide_thought(orch, disp, raw_turn)

    assistant_ts = turn.get("assistant_timestamp")
    if not assistant_ts and isinstance(ext, dict):
        assistant_ts = ext.get("timestamp")

    result: dict[str, Any] = {
        "turn_index": turn.get("turn_index"),
        "user_timestamp": turn.get("user_timestamp"),
        "assistant_timestamp": assistant_ts,
        "extraction": slim_ext,
        "orchestrator": slim_orch,
        "disposition": slim_disp,
        "engagement": turn.get("engagement"),
        "interventions": events,
        "has_rail_or_clamp": has_rail_or_clamp,
        "rail_pill_label": rail_pill_label_for_interventions(events),
    }
    if decide_thought:
        result["decide_thought"] = decide_thought
    return result


def _word_count(text: Any) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def session_telemetry_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build developer telemetry series for session charts.

    Derives per-turn latency from history timestamps whenever client-side
    ``engagement.round_trip_ms`` is absent or all zero, and extracts per-turn
    analyzer token usage plus cumulative affirmed/denied KG factor counts.
    """
    eng = data.get("engagement") if isinstance(data.get("engagement"), dict) else {}
    eng_turns = index_by_turn(eng.get("turns"))
    extractions = index_by_turn(data.get("extraction_history"))
    orchestrators = index_by_turn(data.get("orchestrator_history"))
    dispositions = index_by_turn(data.get("disposition_history"))
    chat_turns = build_chat_turns(data)

    turn_indices = sorted(
        {
            *(t["turn_index"] for t in chat_turns if t.get("turn_index") is not None),
            *eng_turns.keys(),
            *extractions.keys(),
            *orchestrators.keys(),
        }
    )
    chat_by_idx = {t["turn_index"]: t for t in chat_turns if t.get("turn_index") is not None}

    has_client_rtt = any(
        float((eng_turns.get(idx) or {}).get("round_trip_ms") or 0) > 0 for idx in turn_indices
    )
    has_idle = any(
        float((eng_turns.get(idx) or {}).get("idle_before_turn_sec") or 0) > 0
        for idx in turn_indices
    )

    labels: list[str] = []
    latency_sec: list[float] = []
    round_trip_ms: list[float] = []
    user_words: list[int] = []
    idle_sec: list[float] = []
    prompt_tokens: list[int] = []
    output_tokens: list[int] = []
    total_tokens: list[int] = []
    affirmed_factors: list[int] = []
    denied_factors: list[int] = []

    prev_orch_ts: datetime | None = None
    has_ts_latency = False
    has_turn_tokens = False
    has_factor_series = False
    last_aff = 0
    last_den = 0

    for idx in turn_indices:
        labels.append(f"T{idx}")
        et = eng_turns.get(idx) or {}
        ext = extractions.get(idx) or {}
        orch = orchestrators.get(idx) or {}
        disp = dispositions.get(idx) or {}
        ct = chat_by_idx.get(idx) or {}

        # User words: prefer engagement count, fall back to message text.
        uw = et.get("user_word_count")
        if uw is None:
            uw = _word_count(ct.get("user"))
        user_words.append(int(uw or 0))
        idle_sec.append(round(float(et.get("idle_before_turn_sec") or 0.0), 2))

        # Per-turn latency.
        rtt_ms = float(et.get("round_trip_ms") or 0.0)
        ext_ts = _parse_iso(ext.get("timestamp"))
        orch_ts = _parse_iso(orch.get("timestamp")) or _parse_iso(disp.get("timestamp"))
        if has_client_rtt:
            lat = round(rtt_ms / 1000.0, 2)
            round_trip_ms.append(round(rtt_ms, 1))
        else:
            lat = 0.0
            if orch_ts is not None and prev_orch_ts is not None:
                delta = (_as_utc(orch_ts) - _as_utc(prev_orch_ts)).total_seconds()
                if delta >= 0:
                    lat = round(delta, 2)
                    has_ts_latency = True
            elif orch_ts is not None and ext_ts is not None:
                delta = (_as_utc(orch_ts) - _as_utc(ext_ts)).total_seconds()
                if delta >= 0:
                    lat = round(delta, 2)
                    has_ts_latency = True
            round_trip_ms.append(round(lat * 1000.0, 1))
        if orch_ts is not None:
            prev_orch_ts = orch_ts
        elif ext_ts is not None:
            prev_orch_ts = ext_ts
        latency_sec.append(lat)

        # Per-turn analyzer tokens.
        usage = ext.get("usage") if isinstance(ext.get("usage"), dict) else {}
        pt = int(usage.get("prompt_tokens") or 0)
        ot = int(usage.get("output_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ot))
        if tt > 0:
            has_turn_tokens = True
        prompt_tokens.append(pt)
        output_tokens.append(ot)
        total_tokens.append(tt)

        # Cumulative KG factor states.
        fstates = orch.get("factor_states")
        if isinstance(fstates, dict) and fstates:
            has_factor_series = True
            last_aff = sum(1 for v in fstates.values() if v == "affirmed")
            last_den = sum(1 for v in fstates.values() if v == "denied")
        affirmed_factors.append(last_aff)
        denied_factors.append(last_den)

    meta = extract_session_metadata(data)
    duration = derive_session_duration_sec(data)
    non_zero_lat = [v for v in latency_sec if v > 0]
    mean_latency = round(sum(non_zero_lat) / len(non_zero_lat), 2) if non_zero_lat else None
    fb_up = int(eng.get("feedback_up_count") or 0)
    fb_down = int(eng.get("feedback_down_count") or 0)
    latency_source = (
        "client_rtt" if has_client_rtt else "turn_timestamps" if has_ts_latency else "none"
    )

    return {
        "labels": labels,
        "latency_sec": latency_sec,
        "latency_source": latency_source,
        "round_trip_ms": round_trip_ms,
        "user_words": user_words,
        "idle_before_turn_sec": idle_sec,
        "has_idle": has_idle,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "has_turn_tokens": has_turn_tokens,
        "affirmed_factors": affirmed_factors,
        "denied_factors": denied_factors,
        "has_factor_series": has_factor_series,
        "summary": {
            "total_user_words": int(eng.get("total_user_words") or sum(user_words)),
            "total_user_chars": int(eng.get("total_user_chars") or 0),
            "mean_round_trip_ms": round(mean_latency * 1000.0, 1) if mean_latency is not None else 0.0,
            "mean_latency_sec": mean_latency,
            "median_round_trip_ms": float(eng.get("median_round_trip_ms") or 0.0),
            "session_duration_sec": duration if duration is not None else 0.0,
            "has_duration": duration is not None,
            "prompt_tokens": meta["prompt_tokens"],
            "output_tokens": meta["output_tokens"],
            "total_tokens": meta["total_tokens"],
            "feedback_up_count": fb_up,
            "feedback_down_count": fb_down,
            "has_feedback": (fb_up + fb_down) > 0,
        },
    }


def pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)
