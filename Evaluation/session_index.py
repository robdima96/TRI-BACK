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

_MODE_LABELS: dict[str, str] = {
    "amie_kg": "AMIE-KG",
    "amie_llm": "AMIE LLM",
    "free_llm": "Free LLM",
    "bayesian": "Bayesian",
}


def mode_key(value: Any) -> str:
    """Return canonical disposition mode key (mapping legacy 'llm' -> 'amie_kg')."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if text == "llm":
        return "amie_kg"
    return text


def mode_label(value: Any) -> str:
    """Return human-readable label for a disposition mode key."""
    key = mode_key(value)
    if not key:
        return ""
    return _MODE_LABELS.get(key, str(value or "").strip())


def is_non_kg_mode(value: Any) -> bool:
    """Return True for non-KG disposition modes (amie_llm, free_llm)."""
    return mode_key(value) in {"amie_llm", "free_llm"}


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
    orch_hist = data.get("orchestrator_history") or []
    latest_orch = orch_hist[-1] if orch_hist and isinstance(orch_hist[-1], dict) else {}
    latest_orch_trace = (
        latest_orch.get("agent_trace")
        if isinstance(latest_orch.get("agent_trace"), dict)
        else {}
    )
    latest_disp_trace = (
        latest_disp.get("agent_trace")
        if isinstance(latest_disp.get("agent_trace"), dict)
        else {}
    )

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
        orch.get("disposition_mode")
        or trace.get("disposition_mode")
        or trace.get("mode")
        or latest_orch.get("disposition_mode")
        or latest_orch_trace.get("disposition_mode")
        or latest_orch_trace.get("mode")
        or latest_disp_trace.get("disposition_mode")
        or latest_disp_trace.get("mode")
        or brief.get("inference_mode")
        or ""
    ).strip()
    disposition_mode_key = mode_key(disposition_mode)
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

    api_calls = api_usage.get("calls")
    reasoning_tokens = api_usage.get("reasoning_tokens")
    prompt_chars = api_usage.get("prompt_chars")
    output_chars = api_usage.get("output_chars")

    return {
        "primary_condition": primary_condition,
        "final_disposition": final_disposition,
        "graph_floor": graph_floor,
        "agent_choice": agent_choice,
        "disposition_mode": disposition_mode,
        "disposition_mode_key": disposition_mode_key,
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
        "api_calls": int(api_calls) if api_calls is not None else None,
        "reasoning_tokens": int(reasoning_tokens) if reasoning_tokens is not None else None,
        "prompt_chars": int(prompt_chars) if prompt_chars is not None else None,
        "output_chars": int(output_chars) if output_chars is not None else None,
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
                "disposition_mode_key": meta["disposition_mode_key"],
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
        pending = record.get("pending_disposition")
        if isinstance(pending, dict):
            pending_thought = str(pending.get("thought") or "").strip()
            if pending_thought:
                return pending_thought
    return ""


def _critique_thought_from_trace(trace: Any) -> str:
    if not isinstance(trace, dict):
        return ""
    direct = str(trace.get("critique_thought") or "").strip()
    if direct:
        return direct
    for step in trace.get("steps") or ():
        if not isinstance(step, dict):
            continue
        if str(step.get("status") or "").strip().lower() == "critique":
            thought = str(step.get("thought") or "").strip()
            if thought:
                return thought
            parsed = _parse_json_obj(step.get("raw"))
            raw_critique = str(parsed.get("critique") or "").strip()
            if raw_critique:
                return raw_critique
    return ""


def _extract_critique_thought(
    orch: Any,
    disp: Any,
    raw_turn: Any,
) -> str:
    raw_payload = raw_turn.get("raw") if isinstance(raw_turn, dict) else None
    for record in (orch, disp, raw_payload, raw_turn):
        if not isinstance(record, dict):
            continue
        direct = str(record.get("critique_thought") or "").strip()
        if direct:
            return direct
        from_trace = _critique_thought_from_trace(record.get("agent_trace"))
        if from_trace:
            return from_trace
    return ""


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    text = raw.strip()
    if not text.startswith("{"):
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _slim_wording_check(wc: Any) -> dict[str, Any] | None:
    if not isinstance(wc, dict) or not wc:
        return None
    out: dict[str, Any] = {}
    if "status" in wc and wc.get("status") not in (None, ""):
        out["status"] = str(wc.get("status"))
    if "passed" in wc and wc.get("passed") is not None:
        out["passed"] = bool(wc.get("passed"))
    if "repair_attempts" in wc and wc.get("repair_attempts") is not None:
        out["repair_attempts"] = int(wc.get("repair_attempts") or 0)
    init_fail = _str_list(wc.get("initial_failures"))
    if init_fail:
        out["initial_failures"] = init_fail
    final_fail = _str_list(wc.get("final_failures"))
    if final_fail:
        out["final_failures"] = final_fail
    return out or None


def _slim_pending_disposition(pd: Any) -> dict[str, Any] | None:
    if not isinstance(pd, dict) or not pd:
        return None
    out: dict[str, Any] = {}
    for key in (
        "concluded_condition",
        "triage_level",
        "graph_minimum_triage_level",
        "agent_triage_level",
        "thought",
        "rationale",
    ):
        val = str(pd.get(key) or "").strip()
        if val:
            out[key] = val
    for bkey in ("agent_below_floor_clamped", "triage_escalated_by_agent"):
        if bkey in pd and pd.get(bkey) is not None:
            out[bkey] = bool(pd.get(bkey))
    return out or None


def _slim_reasoning_steps(steps: Any) -> list[dict[str, str]]:
    if not isinstance(steps, list):
        return []
    out: list[dict[str, str]] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if title or summary:
            out.append({"title": title, "summary": summary})
    return out


def _extract_reasoning_for_popup(
    orch: Any,
    disp: Any,
    raw_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build a slim, mode-aware reasoning & trace payload for Turn Audit popups."""
    orch_d = orch if isinstance(orch, dict) else {}
    disp_d = disp if isinstance(disp, dict) else {}
    raw_d = raw_payload if isinstance(raw_payload, dict) else {}

    orch_trace = orch_d.get("agent_trace") if isinstance(orch_d.get("agent_trace"), dict) else {}
    disp_trace = disp_d.get("agent_trace") if isinstance(disp_d.get("agent_trace"), dict) else {}
    raw_trace = raw_d.get("agent_trace") if isinstance(raw_d.get("agent_trace"), dict) else {}
    trace = orch_trace or disp_trace or raw_trace

    disp_brief = (
        disp_d.get("disposition_brief")
        if isinstance(disp_d.get("disposition_brief"), dict)
        else {}
    )
    raw_mode = (
        orch_d.get("disposition_mode")
        or trace.get("disposition_mode")
        or trace.get("mode")
        or disp_trace.get("disposition_mode")
        or disp_trace.get("mode")
        or disp_brief.get("inference_mode")
        or raw_d.get("disposition_mode")
        or raw_trace.get("disposition_mode")
        or raw_trace.get("mode")
        or ""
    )
    mode = mode_key(raw_mode)

    wording_check = (
        _slim_wording_check(orch_d.get("wording_check"))
        or _slim_wording_check(disp_d.get("wording_check"))
        or _slim_wording_check(raw_d.get("wording_check"))
    )
    pending_disp = (
        _slim_pending_disposition(orch_d.get("pending_disposition"))
        or _slim_pending_disposition(raw_d.get("pending_disposition"))
    )
    notes = _str_list(trace.get("notes"))
    out_of_ont = [
        ev for ev in (trace.get("out_of_ontology_events") or []) if isinstance(ev, dict)
    ]
    steps_raw = trace.get("steps") if isinstance(trace.get("steps"), list) else []
    steps_taken = trace.get("steps_taken")
    reasoning_steps = (
        _slim_reasoning_steps(disp_d.get("reasoning_steps"))
        or _slim_reasoning_steps(raw_d.get("reasoning_steps"))
    )

    if (
        not mode
        and not trace
        and not wording_check
        and not pending_disp
        and not reasoning_steps
    ):
        return None

    payload: dict[str, Any] = {}
    if mode:
        payload["mode"] = mode
        payload["mode_label"] = mode_label(mode)
    if steps_taken is not None:
        try:
            payload["steps_taken"] = int(steps_taken)
        except (TypeError, ValueError):
            pass
    trace_status = str(trace.get("status") or "").strip()
    if trace_status:
        payload["trace_status"] = trace_status
    trace_stop = str(trace.get("stop_reason") or "").strip()
    if trace_stop:
        payload["trace_stop_reason"] = trace_stop
    if orch_d.get("closing_prompt") or raw_d.get("closing_prompt"):
        payload["closing_prompt"] = True
    if wording_check:
        payload["wording_check"] = wording_check
    if pending_disp:
        payload["pending_disposition"] = pending_disp
    if notes:
        payload["notes"] = notes
    if out_of_ont:
        payload["out_of_ontology_events"] = out_of_ont

    if mode == "amie_llm":
        clinical_summary = ""
        differential: list[str] = []
        missing_info: list[str] = []
        decide_thought = ""
        critique_thought = ""
        decision_action = ""
        concluded_condition = ""
        triage_level = ""
        agent_triage_level = ""
        error_steps: list[dict[str, Any]] = []

        for step in steps_raw:
            if not isinstance(step, dict):
                continue
            st = str(step.get("status") or "").strip().lower()
            action_obj = step.get("action") if isinstance(step.get("action"), dict) else {}
            action_name = str(action_obj.get("name") or "").strip()
            action_args = (
                action_obj.get("arguments")
                if isinstance(action_obj.get("arguments"), dict)
                else {}
            )
            parsed = _parse_json_obj(step.get("raw"))
            thought = str(step.get("thought") or "").strip()

            if st == "analyze":
                parsed_summary = str(parsed.get("clinical_summary") or "").strip()
                if parsed_summary:
                    clinical_summary = parsed_summary
                parsed_ddx = _str_list(parsed.get("differential_diagnosis")) or _str_list(
                    action_args.get("differential_diagnosis")
                )
                if parsed_ddx:
                    differential = parsed_ddx
                parsed_missing = _str_list(parsed.get("missing_information")) or _str_list(
                    action_args.get("missing_information")
                )
                if parsed_missing:
                    missing_info = parsed_missing
                if not clinical_summary and thought:
                    if (differential or missing_info) and " Differential:" in thought:
                        clinical_summary = thought.split(" Differential:", 1)[0].strip()
                    else:
                        clinical_summary = thought
            elif st == "decide":
                if thought:
                    decide_thought = thought
                elif parsed.get("thought"):
                    decide_thought = str(parsed.get("thought") or "").strip()
                if action_name:
                    decision_action = action_name
                elif parsed.get("decision"):
                    decision_action = str(parsed.get("decision") or "").strip()
                cond = str(
                    action_args.get("concluded_condition")
                    or parsed.get("concluded_condition")
                    or ""
                ).strip()
                if cond:
                    concluded_condition = cond
                triage = str(action_args.get("triage_level") or "").strip()
                if triage and triage != "none":
                    triage_level = triage
                raw_triage = str(parsed.get("triage_level") or "").strip()
                if raw_triage and raw_triage != "none":
                    agent_triage_level = raw_triage
            elif st == "critique":
                crit = thought or str(parsed.get("critique") or "").strip()
                if crit:
                    critique_thought = crit
            elif st == "error":
                error_steps.append(
                    {
                        "step": step.get("step"),
                        "thought": thought,
                    }
                )

        # Fallbacks from top-level trace / orchestrator / pending_disposition / reasoning_steps.
        analyze_fallback = str(
            trace.get("analyze_thought") or orch_d.get("analyze_thought") or ""
        ).strip()
        if not clinical_summary and analyze_fallback:
            clinical_summary = analyze_fallback
        if not decide_thought:
            decide_thought = str(
                trace.get("decide_thought")
                or orch_d.get("decide_thought")
                or (pending_disp or {}).get("thought")
                or disp_d.get("decide_thought")
                or ""
            ).strip()
        if not critique_thought:
            critique_thought = str(
                trace.get("critique_thought")
                or orch_d.get("critique_thought")
                or disp_d.get("critique_thought")
                or raw_d.get("critique_thought")
                or ""
            ).strip()
        if not concluded_condition:
            concluded_condition = str(
                trace.get("concluded_condition")
                or (pending_disp or {}).get("concluded_condition")
                or disp_brief.get("primary_condition")
                or raw_d.get("primary_condition")
                or ""
            ).strip()
        if not triage_level:
            triage_level = str(
                trace.get("final_triage_level")
                or (pending_disp or {}).get("triage_level")
                or disp_brief.get("minimum_triage_level")
                or raw_d.get("triage_level")
                or ""
            ).strip()
        if not agent_triage_level:
            agent_triage_level = str(
                trace.get("agent_triage_level")
                or (pending_disp or {}).get("agent_triage_level")
                or disp_brief.get("agent_triage_level")
                or raw_d.get("agent_triage_level")
                or ""
            ).strip()
        if not decision_action:
            if trace_stop in {"ask", "advise"}:
                decision_action = trace_stop
            elif pending_disp:
                decision_action = "advise"

        if reasoning_steps:
            payload["reasoning_steps"] = reasoning_steps
            for rs in reasoning_steps:
                low_title = rs["title"].lower()
                if not clinical_summary and ("analy" in low_title or "summary" in low_title):
                    clinical_summary = rs["summary"]
                elif not decide_thought and "decision" in low_title:
                    decide_thought = rs["summary"]
                elif not critique_thought and "critique" in low_title:
                    critique_thought = rs["summary"]

        if clinical_summary:
            payload["clinical_summary"] = clinical_summary
        if differential:
            payload["differential_diagnosis"] = differential
        if missing_info:
            payload["missing_information"] = missing_info
        if decide_thought:
            payload["decide_thought"] = decide_thought
        if critique_thought:
            payload["critique_thought"] = critique_thought
        if decision_action:
            payload["action"] = decision_action
        if concluded_condition:
            payload["concluded_condition"] = concluded_condition
        if triage_level:
            payload["triage_level"] = triage_level
        if agent_triage_level:
            payload["agent_triage_level"] = agent_triage_level
        if error_steps:
            payload["error_steps"] = error_steps

    elif mode == "free_llm":
        slim_steps: list[dict[str, Any]] = []
        last_action = ""
        decide_thought = ""
        for step in steps_raw:
            if not isinstance(step, dict):
                continue
            action_obj = step.get("action") if isinstance(step.get("action"), dict) else {}
            action_args = (
                action_obj.get("arguments")
                if isinstance(action_obj.get("arguments"), dict)
                else {}
            )
            parsed = _parse_json_obj(step.get("raw"))
            st_status = str(step.get("status") or "").strip()
            st_lower = st_status.lower()
            act = str(action_obj.get("name") or parsed.get("decision") or "").strip()
            cond = str(
                action_args.get("concluded_condition")
                or parsed.get("concluded_condition")
                or ""
            ).strip()
            triage = str(
                action_args.get("triage_level") or parsed.get("triage_level") or ""
            ).strip()
            if triage == "none":
                triage = ""
            thought = str(step.get("thought") or "").strip()
            if not thought and st_lower not in {"error", "invalid"}:
                thought = str(parsed.get("thought") or "").strip()
            if st_lower == "decide" and thought:
                decide_thought = thought
            entry: dict[str, Any] = {
                "step": step.get("step"),
                "status": st_status,
            }
            if act:
                entry["action"] = act
                if st_lower != "error":
                    last_action = act
            if cond:
                entry["concluded_condition"] = cond
            if triage:
                entry["triage_level"] = triage
            if thought:
                entry["thought"] = thought
            slim_steps.append(entry)

        if not decide_thought:
            decide_thought = str(
                trace.get("decide_thought")
                or orch_d.get("decide_thought")
                or (pending_disp or {}).get("thought")
                or disp_d.get("decide_thought")
                or trace.get("agent_triage_reason")
                or disp_brief.get("agent_triage_reason")
                or raw_d.get("agent_triage_reason")
                or ""
            ).strip()
        if reasoning_steps:
            payload["reasoning_steps"] = reasoning_steps
            if not decide_thought:
                for rs in reasoning_steps:
                    if "decision" in rs["title"].lower() and rs["summary"]:
                        decide_thought = rs["summary"]
                        break
                if not decide_thought:
                    for rs in reasoning_steps:
                        if rs["summary"]:
                            decide_thought = rs["summary"]
                            break
        if decide_thought:
            payload["decide_thought"] = decide_thought

        if slim_steps:
            payload["steps"] = slim_steps
        action_val = (
            last_action
            or (trace_stop if trace_stop in {"ask", "advise", "closing_prompt"} else "")
            or ("ask" if orch_d.get("question_mode") else ("advise" if disp_d else ""))
        )
        if action_val:
            payload["action"] = action_val
        concluded_condition = str(
            trace.get("concluded_condition")
            or (pending_disp or {}).get("concluded_condition")
            or disp_brief.get("primary_condition")
            or raw_d.get("primary_condition")
            or ""
        ).strip()
        if concluded_condition:
            payload["concluded_condition"] = concluded_condition
        triage_level = str(
            trace.get("final_triage_level")
            or (pending_disp or {}).get("triage_level")
            or disp_brief.get("minimum_triage_level")
            or raw_d.get("triage_level")
            or ""
        ).strip()
        if triage_level and triage_level != "none":
            payload["triage_level"] = triage_level
        agent_triage = str(
            trace.get("agent_triage_level")
            or (pending_disp or {}).get("agent_triage_level")
            or disp_brief.get("agent_triage_level")
            or raw_d.get("agent_triage_level")
            or ""
        ).strip()
        if agent_triage and agent_triage != "none":
            payload["agent_triage_level"] = agent_triage
        graph_floor = str(
            trace.get("graph_minimum_triage_level")
            or (pending_disp or {}).get("graph_minimum_triage_level")
            or disp_brief.get("graph_minimum_triage_level")
            or raw_d.get("graph_minimum_triage_level")
            or ""
        ).strip()
        if graph_floor and graph_floor != "none":
            payload["graph_minimum_triage_level"] = graph_floor

    else:
        critique_thought = ""
        for step in steps_raw:
            if not isinstance(step, dict):
                continue
            if str(step.get("status") or "").strip().lower() == "critique":
                parsed = _parse_json_obj(step.get("raw"))
                crit = str(step.get("thought") or "").strip() or str(
                    parsed.get("critique") or ""
                ).strip()
                if crit:
                    critique_thought = crit
        if not critique_thought:
            critique_thought = str(
                trace.get("critique_thought")
                or orch_d.get("critique_thought")
                or disp_d.get("critique_thought")
                or raw_d.get("critique_thought")
                or ""
            ).strip()
        if critique_thought:
            payload["critique_thought"] = critique_thought

    return payload or None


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
    critique_thought = _extract_critique_thought(orch, disp, raw_turn)
    reasoning = _extract_reasoning_for_popup(orch, disp, raw_payload)
    if not decide_thought and isinstance(reasoning, dict) and reasoning.get("decide_thought"):
        decide_thought = str(reasoning["decide_thought"]).strip()
    if not critique_thought and isinstance(reasoning, dict) and reasoning.get("critique_thought"):
        critique_thought = str(reasoning["critique_thought"]).strip()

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
    if critique_thought:
        result["critique_thought"] = critique_thought
    if reasoning:
        result["reasoning"] = reasoning
    return result


def _word_count(text: Any) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def session_telemetry_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Build developer telemetry series for session charts.

    Derives per-turn latency from history timestamps whenever client-side
    ``engagement.round_trip_ms`` is absent or all zero, and extracts per-turn
    analyzer token usage (or per-turn LLM calls for non-KG modes) plus
    cumulative affirmed/denied KG factor counts.
    """
    eng = data.get("engagement") if isinstance(data.get("engagement"), dict) else {}
    eng_turns = index_by_turn(eng.get("turns"))
    extractions = index_by_turn(data.get("extraction_history"))
    orchestrators = index_by_turn(data.get("orchestrator_history"))
    if not orchestrators and isinstance(data.get("orchestrator"), dict):
        orch_single = data["orchestrator"]
        try:
            orchestrators[int(orch_single.get("turn_index"))] = orch_single
        except (TypeError, ValueError):
            pass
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
    llm_calls: list[int] = []
    affirmed_factors: list[int] = []
    denied_factors: list[int] = []

    prev_orch_ts: datetime | None = None
    has_ts_latency = False
    has_turn_tokens = False
    has_turn_calls = False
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

        # Per-turn LLM calls (agent_trace.steps_taken).
        turn_trace = (
            orch.get("agent_trace")
            if isinstance(orch.get("agent_trace"), dict)
            else disp.get("agent_trace")
            if isinstance(disp.get("agent_trace"), dict)
            else {}
        )
        steps_taken = turn_trace.get("steps_taken")
        turn_calls = 0
        if steps_taken is not None:
            try:
                turn_calls = max(0, int(steps_taken))
            except (TypeError, ValueError):
                turn_calls = 0
        elif isinstance(turn_trace.get("steps"), list) and turn_trace["steps"]:
            turn_calls = len(turn_trace["steps"])
        if turn_calls > 0:
            has_turn_calls = True
        llm_calls.append(turn_calls)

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
        "llm_calls": llm_calls,
        "has_turn_calls": has_turn_calls,
        "disposition_mode": meta["disposition_mode_key"],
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
            "api_calls": meta["api_calls"],
            "reasoning_tokens": meta["reasoning_tokens"],
            "prompt_chars": meta["prompt_chars"],
            "output_chars": meta["output_chars"],
            "feedback_up_count": fb_up,
            "feedback_down_count": fb_down,
            "has_feedback": (fb_up + fb_down) > 0,
        },
    }


def pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)
