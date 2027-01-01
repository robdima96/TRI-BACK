"""One fixed turn before a clinical close, so the patient can add symptoms."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.config import closing_prompt_enabled
from app.orchestrator.dormant import INTAKE_PHASE

CLOSING_SYMPTOM_PROMPT = "closing_symptom_prompt"
CLOSING_PROMPT_TEXT = (
    "I think I have all the information I need. "
    "Is there anything about your symptoms you haven't mentioned yet? "
    'If so, please let me know, otherwise say "no".'
)


def offer_closing_prompt(state: dict[str, Any]) -> bool:
    """True when a chosen close should be replaced by the canned prompt.

    A hard-risk hit never waits. The prompt is offered at most once. If the
    prompt is already waiting and this message did not add a symptom, the
    close proceeds.
    """
    if not closing_prompt_enabled(state):
        return False
    if state.get("risk_hits"):
        return False
    if state.get("closing_prompt_offered"):
        return False
    if state.get("awaiting_closing_symptoms") and not state.get("symptoms_changed"):
        return False
    return True


def _copy_posteriors(raw: Any) -> dict[str, float] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    out: dict[str, float] = {}
    for key, value in raw.items():
        name = str(key or "").strip()
        if not name:
            continue
        try:
            out[name] = float(value)
        except (TypeError, ValueError):
            continue
    return out or None


def _copy_bayesian_drivers(raw: Any) -> dict[str, list[dict[str, Any]]] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    out: dict[str, list[dict[str, Any]]] = {}
    for cond, rows in raw.items():
        name = str(cond or "").strip()
        if not name or not isinstance(rows, list):
            continue
        copied = [dict(row) for row in rows if isinstance(row, Mapping)]
        if copied:
            out[name] = copied
    return out or None


def snapshot_pending_disposition(outcome: Any) -> dict[str, Any]:
    """Copy the already-railed close so Step 3 (or KG-free arms) can reuse it after the prompt."""
    cited = getattr(outcome, "cited_factors", None) or []
    if not isinstance(cited, list):
        cited = []
    snap: dict[str, Any] = {
        "concluded_condition": str(getattr(outcome, "concluded_condition", "") or ""),
        "triage_level": str(getattr(outcome, "triage_level", "") or ""),
        "graph_minimum_triage_level": str(
            getattr(outcome, "graph_minimum_triage_level", "") or ""
        ),
        "agent_triage_level": str(getattr(outcome, "agent_triage_level", "") or ""),
        "agent_below_floor_clamped": bool(
            getattr(outcome, "agent_below_floor_clamped", False)
        ),
        "triage_escalated_by_agent": bool(
            getattr(outcome, "triage_escalated_by_agent", False)
        ),
        "cited_factors": [str(item) for item in cited if str(item).strip()],
        "rationale": str(getattr(outcome, "rationale", "") or ""),
        "thought": str(getattr(outcome, "thought", "") or ""),
        "draft_response": str(getattr(outcome, "draft_response", "") or ""),
        "rail_override_note": str(getattr(outcome, "rail_override_note", "") or ""),
    }
    posteriors = _copy_posteriors(getattr(outcome, "posteriors", None))
    if posteriors is not None:
        snap["posteriors"] = posteriors
    drivers = _copy_bayesian_drivers(getattr(outcome, "bayesian_drivers", None))
    if drivers is not None:
        snap["bayesian_drivers"] = drivers
    return snap


def pending_disposition_from_state(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return a usable saved close, or None when an old session has none."""
    raw = state.get("pending_disposition")
    if not isinstance(raw, dict):
        return None
    condition = str(raw.get("concluded_condition") or "").strip()
    level = str(raw.get("triage_level") or "").strip()
    if not condition or not level:
        return None
    cited = raw.get("cited_factors") or []
    if not isinstance(cited, list):
        cited = []
    out: dict[str, Any] = {
        "concluded_condition": condition,
        "triage_level": level,
        "graph_minimum_triage_level": str(raw.get("graph_minimum_triage_level") or ""),
        "agent_triage_level": str(raw.get("agent_triage_level") or ""),
        "agent_below_floor_clamped": bool(raw.get("agent_below_floor_clamped", False)),
        "triage_escalated_by_agent": bool(raw.get("triage_escalated_by_agent", False)),
        "cited_factors": [str(item) for item in cited if str(item).strip()],
        "rationale": str(raw.get("rationale") or ""),
        "thought": str(raw.get("thought") or ""),
        "draft_response": str(raw.get("draft_response") or ""),
        "rail_override_note": str(raw.get("rail_override_note") or ""),
    }
    posteriors = _copy_posteriors(raw.get("posteriors"))
    if posteriors is not None:
        out["posteriors"] = posteriors
    drivers = _copy_bayesian_drivers(raw.get("bayesian_drivers"))
    if drivers is not None:
        out["bayesian_drivers"] = drivers
    return out


def apply_closing_prompt(
    state: dict[str, Any],
    *,
    pending: Mapping[str, Any] | None = None,
) -> None:
    """Write the fixed prompt and drop question targets so \"no\" is not scored.

    ``questions_asked`` is left unchanged. When ``pending`` is supplied, it is
    stored as ``pending_disposition`` for the later locked close.
    """
    state["closing_prompt"] = True
    state["awaiting_closing_symptoms"] = True
    state["question_mode"] = False
    state["question_reason"] = CLOSING_SYMPTOM_PROMPT
    state["final_response"] = CLOSING_PROMPT_TEXT
    state["draft_response"] = CLOSING_PROMPT_TEXT
    state["session_phase"] = INTAKE_PHASE
    state["escalated"] = False
    state["safety_reason"] = None
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["canned_dormant"] = False
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["slots_being_asked"] = []
    state["evidence"] = []
    if pending is not None:
        saved = pending_disposition_from_state({"pending_disposition": dict(pending)})
        if saved is not None:
            state["pending_disposition"] = saved


def release_closing_wait(state: dict[str, Any]) -> None:
    """The recommendation is being issued; the prompt has been answered."""
    state["awaiting_closing_symptoms"] = False


def clear_pending_disposition(state: dict[str, Any]) -> None:
    """Drop the saved close after a real advise or a hard-risk escalation."""
    state["pending_disposition"] = None


__all__ = [
    "CLOSING_PROMPT_TEXT",
    "CLOSING_SYMPTOM_PROMPT",
    "apply_closing_prompt",
    "clear_pending_disposition",
    "offer_closing_prompt",
    "pending_disposition_from_state",
    "release_closing_wait",
    "snapshot_pending_disposition",
]
