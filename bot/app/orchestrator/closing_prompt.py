"""One fixed turn before a clinical close, so the patient can add symptoms."""

from __future__ import annotations

from typing import Any

from app.orchestrator.dormant import INTAKE_PHASE

CLOSING_SYMPTOM_PROMPT = "closing_symptom_prompt"
CLOSING_PROMPT_TEXT = (
    "I think I have all the information I need. "
    "Is there anything about your symptoms you haven't mentioned yet? "
    'If so, please let me know, otherwise say "no".'
)
INSUFFICIENT_CLOSING_PROMPT_TEXT = (
    "Before I share next steps, is there anything about your symptoms "
    "you haven't mentioned yet? "
    'If so, please let me know, otherwise say "no".'
)


def offer_closing_prompt(state: dict[str, Any]) -> bool:
    """True when a chosen close should be replaced by the canned prompt.

    A hard-risk hit never waits. If the prompt is already waiting and this
    message did not add a symptom, the close proceeds.
    """
    if state.get("risk_hits"):
        return False
    if state.get("awaiting_closing_symptoms") and not state.get("symptoms_changed"):
        return False
    from app.config import _normalize_disposition_mode, settings
    from app.orchestrator.relevance_ranker import early_convergence_hit
    from app.triage_profiles import profile_from_state

    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )
    if mode != "bayesian":
        hit = early_convergence_hit(
            dict(state.get("factor_states") or {}),
            matched_factors=state.get("matched_factors"),
            profile=profile_from_state(state),
        )
        if hit is not None and hit.force_immediate:
            return False
    return True


def apply_closing_prompt(state: dict[str, Any], *, insufficient: bool = False) -> None:
    """Write the fixed prompt and drop question targets so \"no\" is not scored.

    ``questions_asked`` is left unchanged. The sentence is not passed through
    locked voice.
    """
    prompt = INSUFFICIENT_CLOSING_PROMPT_TEXT if insufficient else CLOSING_PROMPT_TEXT
    state["closing_prompt"] = True
    state["awaiting_closing_symptoms"] = True
    state["question_mode"] = False
    state["question_reason"] = CLOSING_SYMPTOM_PROMPT
    state["final_response"] = prompt
    state["draft_response"] = prompt
    state["session_phase"] = INTAKE_PHASE
    state["escalated"] = False
    state["safety_reason"] = None
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["canned_dormant"] = False
    state["asked_factor"] = None
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["last_asked_slot"] = None
    state["last_asked_slots"] = []
    state["slot_being_asked"] = None
    state["slots_being_asked"] = []
    state["next_question"] = None
    state["evidence"] = []


def release_closing_wait(state: dict[str, Any]) -> None:
    """The recommendation is being issued; the prompt has been answered."""
    state["awaiting_closing_symptoms"] = False
