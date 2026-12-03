"""Restore LangGraph thread state from durable session JSON when /tmp SQLite is empty."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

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
            return settings.disposition_mode
    return settings.disposition_mode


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

    asked_factor = orch.get("asked_factor")
    if not asked_factor:
        intake_hist = stored.get("intake_history") or []
        if isinstance(intake_hist, list) and intake_hist:
            last_intake = intake_hist[-1]
            if isinstance(last_intake, dict):
                asked_factor = last_intake.get("asked_factor")
    asked_factor = (asked_factor or "").strip() or None
    asked_factors = _clean_slot_list(orch.get("asked_factors"))
    if not asked_factors:
        last_intake = _latest_intake_row(stored)
        if isinstance(last_intake, dict):
            asked_factors = _clean_slot_list(last_intake.get("asked_factors"))
    if asked_factor and not asked_factors:
        asked_factors = [asked_factor]
    elif not asked_factor and asked_factors:
        asked_factor = asked_factors[0]
    asked_bundle_condition = (
        str(orch.get("asked_bundle_condition") or "").strip() or None
    )
    if not asked_bundle_condition:
        last_intake = _latest_intake_row(stored)
        if isinstance(last_intake, dict):
            asked_bundle_condition = (
                str(last_intake.get("asked_bundle_condition") or "").strip() or None
            )
    if not asked_factors:
        asked_bundle_condition = None
    last_asked_slot = None if asked_factor else (
        orch.get("slot_being_asked") or orch.get("last_asked_slot")
    )
    last_asked_slots = [] if asked_factor else _resume_slot_list(stored, orch)
    raw_pending = orch.get("pending_condition_bundles")
    pending_bundles = (
        {
            str(k): str(v)
            for k, v in raw_pending.items()
            if str(k or "").strip() and str(v or "").strip()
        }
        if isinstance(raw_pending, dict)
        else {}
    )
    raw_bundle_flag = orch.get("bundle_red_flag_neighbourhoods")
    from app.config import settings as _settings

    bundle_flag = (
        raw_bundle_flag
        if isinstance(raw_bundle_flag, bool)
        else bool(_settings.bundle_red_flag_neighbourhoods)
    )

    values: dict[str, Any] = {
        "session_id": stored.get("session_id") or "",
        "triage_profile_id": stored.get("triage_profile_id")
        or orch.get("triage_profile_id")
        or "low_back",
        "clinical_checklist": list(stored.get("clinical_checklist") or []),
        "extraction_history": list(stored.get("extraction_history") or []),
        "factor_states": dict(stored.get("factor_states") or orch.get("factor_states") or {}),
        "comorbidities_acknowledged": bool(
            stored.get("comorbidities_acknowledged")
            if stored.get("comorbidities_acknowledged") is not None
            else orch.get("comorbidities_acknowledged")
        ),
        "enricher_ran": bool(
            stored.get("enricher_ran")
            if stored.get("enricher_ran") is not None
            else orch.get("enricher_ran")
        ),
        "questions_asked": int(orch.get("questions_asked") or 0),
        "last_asked_slot": last_asked_slot,
        "last_asked_slots": last_asked_slots,
        "asked_factor": asked_factor,
        "asked_factors": asked_factors if asked_factor else [],
        "asked_bundle_condition": asked_bundle_condition if asked_factor else None,
        "pending_condition_bundles": pending_bundles,
        "bundled_conditions": _clean_slot_list(orch.get("bundled_conditions")),
        "bundle_red_flag_neighbourhoods": bundle_flag,
        "last_rank_topic": orch.get("last_rank_topic"),
        "last_rank_tier": orch.get("last_rank_tier"),
        "session_phase": phase,
        "awaiting_closing_symptoms": bool(orch.get("awaiting_closing_symptoms")),
        "coverage": orch.get("coverage") if isinstance(orch.get("coverage"), dict) else {},
        "disposition_mode": _resume_disposition_mode(orch),
    }
    # Durable chart inputs only. A stored checklist_notes packet is the previous
    # turn's rendering, not the current chart. Symptom ids must be seeded before
    # coverage runs or a checkpoint loss reallocates s1 for the same display name.
    prior_instances = _resume_symptom_instances(stored, orch)
    if prior_instances:
        values["symptom_instances"] = prior_instances
    messages = _lc_messages_from_session(stored.get("messages"))
    if messages:
        values["messages"] = messages
    return values


def _resume_slot_list(stored: dict[str, Any], orch: dict[str, Any]) -> list[str]:
    """Restore a bundle list. A missing list stays empty so credit does not invent one."""
    if "last_asked_slots" in orch or "slots_being_asked" in orch:
        cleaned = _clean_slot_list(orch.get("last_asked_slots"))
        if cleaned:
            return cleaned
        return _clean_slot_list(orch.get("slots_being_asked"))
    row = _latest_intake_row(stored)
    if not isinstance(row, dict):
        return []
    cleaned = _clean_slot_list(row.get("last_asked_slots"))
    if cleaned:
        return cleaned
    return _clean_slot_list(row.get("slots_being_asked"))


def _latest_intake_row(stored: dict[str, Any]) -> dict[str, Any] | None:
    history = stored.get("intake_history") or []
    if not isinstance(history, list) or not history:
        return None
    last = history[-1]
    return last if isinstance(last, dict) else None


def _clean_slot_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item and item not in out:
            out.append(item)
    return out


def _resume_symptom_instances(
    stored: dict[str, Any], orch: dict[str, Any]
) -> list[dict[str, Any]]:
    """Seed prior symptom ids from a dedicated field or slim coverage."""
    dedicated = stored.get("symptom_instances")
    coverage = orch.get("coverage") if isinstance(orch.get("coverage"), dict) else {}
    raw = dedicated if isinstance(dedicated, list) and dedicated else None
    if raw is None and isinstance(coverage, dict):
        nested = coverage.get("symptom_instances")
        raw = nested if isinstance(nested, list) else None
    out: list[dict[str, Any]] = []
    for inst in raw or []:
        if not isinstance(inst, dict):
            continue
        name = str(inst.get("display_name") or "").strip()
        sid = str(inst.get("symptom_id") or "").strip()
        if not name or not sid:
            continue
        keys = inst.get("checklist_keys")
        out.append(
            {
                "symptom_id": sid,
                "display_name": name,
                "checklist_keys": list(keys) if isinstance(keys, list) else [],
            }
        )
    return out


def checkpoint_missing_checklist(values: dict[str, Any] | None) -> bool:
    if not values:
        return True
    return not bool(values.get("clinical_checklist"))


def maybe_resume_from_session(graph: Any, config: dict[str, Any], session_id: str) -> None:
    """If the checkpointer has no checklist, restore durable session JSON into the thread."""
    stored = load_session(session_id)
    if not stored or not (stored.get("clinical_checklist") or stored.get("session_phase")):
        return
    try:
        snapshot = graph.get_state(config)
        values = snapshot.values if snapshot is not None else {}
    except Exception as exc:  # noqa: BLE001 — missing thread is the resume case
        _log.info("checkpoint get_state failed for %s (%s); resuming from session JSON", session_id, exc)
        values = {}
    if not checkpoint_missing_checklist(values) and values.get("session_phase"):
        return
    patch = resume_values_from_session(stored)
    if not patch.get("clinical_checklist") and not patch.get("session_phase"):
        return
    graph.update_state(config, patch)
    _log.info("restored session %s from durable JSON into LangGraph checkpoint", session_id)
