"""Restore LangGraph thread state from durable session JSON when /tmp SQLite is empty."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.domains.registry import DEFAULT_DOMAIN_ID
from app.orchestrator.dormant import DORMANT_PHASE, INTAKE_PHASE
from app.session_store import load_session

_log = logging.getLogger(__name__)

_INTRO_MESSAGE_ID = "msg_intro"


def _latest_disposition_is_generator_failure(
    stored: dict[str, Any], orch: dict[str, Any]
) -> bool:
    """True when the latest saved disposition is a wording-backend stub, not triage."""
    if orch.get("generator_failed"):
        return True
    if str(orch.get("safety_reason") or "").startswith("system_failure"):
        return True
    history = stored.get("disposition_history") or []
    if not isinstance(history, list) or not history:
        return False
    last = history[-1]
    if not isinstance(last, dict):
        return False
    if last.get("generator_failed"):
        return True
    return str(last.get("safety_reason") or "").startswith("system_failure")


def _lc_messages_from_session(raw: list[Any] | None) -> list[HumanMessage | AIMessage]:
    out: list[HumanMessage | AIMessage] = []
    for row in raw or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("message_id") or "") == _INTRO_MESSAGE_ID:
            continue
        role = row.get("role")
        content = row.get("content")
        if not isinstance(content, str) or not content:
            continue
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


def _resume_disposition_mode(orch: dict[str, Any]) -> str:
    """Copy the session stamp, or the env default when the record has none."""
    from app.config import _normalize_disposition_mode, settings

    raw = orch.get("disposition_mode")
    if isinstance(raw, str) and raw.strip():
        try:
            return _normalize_disposition_mode(raw)
        except ValueError:
            return _normalize_disposition_mode(settings.disposition_mode)
    return _normalize_disposition_mode(settings.disposition_mode)


def resume_values_from_session(stored: dict[str, Any]) -> dict[str, Any]:
    """Build a ChatState patch from a session snapshot (no incoming user turn)."""
    orch = stored.get("orchestrator") or {}
    if not isinstance(orch, dict):
        orch = {}
    history = stored.get("orchestrator_history") or []
    if isinstance(history, list) and history:
        last = history[-1]
        if isinstance(last, dict):
            orch = {**orch, **last}

    phase = stored.get("session_phase") or orch.get("session_phase")
    if not phase:
        if _latest_disposition_is_generator_failure(stored, orch):
            phase = INTAKE_PHASE
        elif stored.get("disposition_history") or orch.get("coverage_ready"):
            phase = DORMANT_PHASE
        else:
            phase = INTAKE_PHASE

    last_intake = _latest_intake_row(stored)
    asked_factors = _clean_str_list(orch.get("asked_factors"))
    if not asked_factors and isinstance(last_intake, dict):
        asked_factors = _clean_str_list(last_intake.get("asked_factors"))

    asked_bundle_condition = (
        str(orch.get("asked_bundle_condition") or "").strip() or None
    )
    if not asked_bundle_condition and isinstance(last_intake, dict):
        asked_bundle_condition = (
            str(last_intake.get("asked_bundle_condition") or "").strip() or None
        )
    if not asked_factors:
        asked_bundle_condition = None

    slots_being_asked = [] if asked_factors else _resume_slot_list(stored, orch)

    raw_bundle_flag = orch.get("bundle_red_flag_neighbourhoods")
    from app.config import _normalize_ablation_toggles, settings as _settings

    bundle_flag = (
        raw_bundle_flag
        if isinstance(raw_bundle_flag, bool)
        else bool(_settings.bundle_red_flag_neighbourhoods)
    )
    ablation_toggles = _normalize_ablation_toggles(
        stored.get("ablation_toggles") or orch.get("ablation_toggles")
    )

    factor_states = dict(stored.get("factor_states") or orch.get("factor_states") or {})
    matched_factors = sorted(
        k for k, v in factor_states.items() if str(v).strip().casefold() == "affirmed"
    )
    if not matched_factors and isinstance(stored.get("matched_factors"), list):
        matched_factors = [str(f) for f in stored["matched_factors"] if str(f).strip()]

    values: dict[str, Any] = {
        "session_id": stored.get("session_id") or "",
        "triage_profile_id": stored.get("triage_profile_id")
        or orch.get("triage_profile_id")
        or DEFAULT_DOMAIN_ID,
        "clinical_checklist": list(stored.get("clinical_checklist") or []),
        "extraction_history": list(stored.get("extraction_history") or []),
        "factor_states": factor_states,
        "matched_factors": matched_factors,
        "questions_asked": int(orch.get("questions_asked") or 0),
        "slots_being_asked": list(slots_being_asked),
        "asked_factors": asked_factors,
        "asked_bundle_condition": asked_bundle_condition,
        "bundle_red_flag_neighbourhoods": bundle_flag,
        "ablation_toggles": ablation_toggles,
        "session_phase": phase,
        "awaiting_closing_symptoms": bool(orch.get("awaiting_closing_symptoms")),
        "closing_prompt_offered": bool(
            orch.get("closing_prompt_offered") or orch.get("awaiting_closing_symptoms")
        ),
        "coverage": orch.get("coverage") if isinstance(orch.get("coverage"), dict) else {},
        "disposition_mode": _resume_disposition_mode(orch),
    }
    pending = orch.get("pending_disposition")
    if isinstance(pending, dict) and pending:
        values["pending_disposition"] = dict(pending)

    stored_board = stored.get("kg_board")
    if isinstance(stored_board, dict) and stored_board:
        values["kg_board"] = dict(stored_board)
    opened_neighborhoods = _clean_str_list(
        stored.get("opened_neighborhoods") or orch.get("opened_neighborhoods")
    )
    if not opened_neighborhoods and isinstance(last_intake, dict):
        opened_neighborhoods = _clean_str_list(last_intake.get("opened_neighborhoods"))
    if opened_neighborhoods:
        values["opened_neighborhoods"] = opened_neighborhoods
    consult_phase = stored.get("consultation_phase") or orch.get("consultation_phase")
    if isinstance(consult_phase, str) and consult_phase.strip():
        values["consultation_phase"] = consult_phase.strip()

    messages = _lc_messages_from_session(stored.get("messages"))
    if messages:
        values["messages"] = messages
    return values


def _resume_slot_list(stored: dict[str, Any], orch: dict[str, Any]) -> list[str]:
    """Restore asked HPI slots from orchestrator snapshot or latest intake row."""
    if "slots_being_asked" in orch:
        return _clean_str_list(orch.get("slots_being_asked"))
    row = _latest_intake_row(stored)
    if not isinstance(row, dict):
        return []
    return _clean_str_list(row.get("slots_being_asked"))


def _latest_intake_row(stored: dict[str, Any]) -> dict[str, Any] | None:
    history = stored.get("intake_history") or []
    if not isinstance(history, list) or not history:
        return None
    last = history[-1]
    return last if isinstance(last, dict) else None


def _clean_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item and item not in out:
            out.append(item)
    return out


def checkpoint_missing_checklist(values: dict[str, Any] | None) -> bool:
    if not values:
        return True
    return not bool(values.get("clinical_checklist"))


def checkpoint_is_hydrated(values: dict[str, Any] | None) -> bool:
    """True when the LangGraph thread already holds live turn state.

    Non-KG modes (``amie_llm`` and ``free_llm``) intentionally leave
    ``clinical_checklist`` empty, so ``messages`` + ``session_phase`` must also
    count as a hydrated checkpoint; otherwise ``maybe_resume_from_session``
    would re-inject fresh-UUID messages via ``add_messages`` on every turn.
    """
    if not values or not values.get("session_phase"):
        return False
    return bool(values.get("messages")) or bool(values.get("clinical_checklist"))


def maybe_resume_from_session(graph: Any, config: dict[str, Any], session_id: str) -> None:
    """If the checkpointer is empty, restore durable session JSON into the thread."""
    stored = load_session(session_id)
    if not stored or not (
        stored.get("clinical_checklist")
        or stored.get("session_phase")
        or stored.get("messages")
    ):
        return
    try:
        snapshot = graph.get_state(config)
        values = snapshot.values if snapshot is not None else {}
    except Exception as exc:  # noqa: BLE001 — missing thread is the resume case
        _log.info("checkpoint get_state failed for %s (%s); resuming from session JSON", session_id, exc)
        values = {}
    if checkpoint_is_hydrated(values):
        return
    patch = resume_values_from_session(stored)
    if (
        not patch.get("clinical_checklist")
        and not patch.get("session_phase")
        and not patch.get("messages")
    ):
        return
    # Defense in depth: ``add_messages`` appends messages with fresh UUIDs, so
    # never re-inject ``messages`` onto a checkpoint that already holds them.
    if isinstance(values, dict) and values.get("messages"):
        patch.pop("messages", None)
    graph.update_state(config, patch)
    _log.info("restored session %s from durable JSON into LangGraph checkpoint", session_id)
