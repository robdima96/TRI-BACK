"""One fixed turn before a clinical close, so the patient can add symptoms."""

from __future__ import annotations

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

    A hard-risk hit never waits. If the prompt is already waiting and this
    message did not add a symptom, the close proceeds.
    """
    if not closing_prompt_enabled(state):
        return False
    if state.get("risk_hits"):
        return False
    if state.get("awaiting_closing_symptoms") and not state.get("symptoms_changed"):
        return False
    return True


def apply_closing_prompt(state: dict[str, Any]) -> None:
    """Write the fixed prompt and drop question targets so \"no\" is not scored.

    ``questions_asked`` is left unchanged.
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


def release_closing_wait(state: dict[str, Any]) -> None:
    """The recommendation is being issued; the prompt has been answered."""
    state["awaiting_closing_symptoms"] = False
