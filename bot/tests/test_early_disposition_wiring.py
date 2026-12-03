"""Step 3 wiring: early_convergence_hit in supervisor, closing prompt, opening prompt."""

from __future__ import annotations

from app.config import settings
from app.orchestrator.closing_prompt import offer_closing_prompt
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON
from app.services.agentic_graph_rag.route_loop import _opening_prompt
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.rag.factor_polarity import FACTOR_STATE_AFFIRMED


def _coverage(**kwargs) -> CoverageReport:
    base: CoverageReport = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [],
        "active_symptom_id": "s1",
        "symptom_instances": [
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


def _symptom_gaps() -> list[dict]:
    return [
        {"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"},
        {"slot": "symptom_severity", "satisfied": False, "symptom_id": "s1"},
        {"slot": "symptom_duration", "satisfied": False, "symptom_id": "s1"},
    ]


def _intake_state(**kwargs) -> dict:
    state = {
        "coverage": _coverage(missing_slots=_symptom_gaps()),
        "questions_asked": 3,
        "comorbidities_acknowledged": True,
        "factor_states": {},
        "matched_factors": [],
        "disposition_mode": "deterministic",
    }
    state.update(kwargs)
    return state


def test_ces_saddle_forces_advise_even_with_question_mode_true():
    decision = supervise_commit(
        _intake_state(
            factor_states={"Saddle anaesthesia": FACTOR_STATE_AFFIRMED},
        ),
        {"question_mode": True, "asked_factor": "Bladder dysfunction"},
    )
    assert decision.action == "advise"
    assert decision.question_mode is False
    assert decision.question_reason == "specific_factor_converged:CES"
    assert any(note == "early_convergence:CES" for note in decision.notes)


def test_offer_closing_prompt_skips_only_emergency_convergence():
    ces_state = {
        "factor_states": {"Saddle anaesthesia": FACTOR_STATE_AFFIRMED},
        "matched_factors": [],
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    malignancy_state = {
        "factor_states": {"Previous cancer": FACTOR_STATE_AFFIRMED},
        "matched_factors": [],
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    assert offer_closing_prompt(ces_state) is False
    assert offer_closing_prompt(malignancy_state) is True


def test_malignancy_early_advise_on_question_mode_false():
    decision = supervise_commit(
        _intake_state(
            factor_states={"Previous cancer": FACTOR_STATE_AFFIRMED},
        ),
        {"question_mode": False},
    )
    assert decision.action == "advise"
    assert decision.question_reason == "specific_factor_converged:Malignancy"
    assert any(note == "early_convergence:Malignancy" for note in decision.notes)


def test_malignancy_question_mode_true_still_asks():
    decision = supervise_commit(
        _intake_state(
            factor_states={"Previous cancer": FACTOR_STATE_AFFIRMED},
        ),
        {"question_mode": True, "slot_being_asked": "symptom_quality"},
    )
    assert decision.action == "ask"
    assert decision.question_mode is True
    assert decision.question_reason.startswith("route:")


def test_urgent_blocked_while_ces_neighbourhood_open():
    decision = supervise_commit(
        _intake_state(
            factor_states={
                "Neuro sensory deficit": FACTOR_STATE_AFFIRMED,
                "Previous cancer": FACTOR_STATE_AFFIRMED,
            },
        ),
        {"question_mode": False},
    )
    assert decision.action == "ask"
    assert decision.question_mode is True
    assert decision.question_reason != "specific_factor_converged:Malignancy"


def test_cap_insufficient_info_vs_ces_emergency_advise():
    cap_base = {
        "coverage": _coverage(missing_slots=_symptom_gaps()),
        "questions_asked": settings.max_questions,
        "comorbidities_acknowledged": True,
        "disposition_mode": "deterministic",
        "matched_factors": [],
    }
    insufficient = supervise_commit(
        {
            **cap_base,
            "factor_states": {"Neuro sensory deficit": FACTOR_STATE_AFFIRMED},
        },
        {"question_mode": False},
    )
    assert insufficient.action == "insufficient_info"
    assert insufficient.question_reason == INSUFFICIENT_INFO_REASON

    ces_cap = supervise_commit(
        {
            **cap_base,
            "factor_states": {"Saddle anaesthesia": FACTOR_STATE_AFFIRMED},
        },
        {"question_mode": False},
    )
    assert ces_cap.action == "advise"
    assert ces_cap.question_reason == "specific_factor_converged:CES"
    assert ces_cap.question_reason != INSUFFICIENT_INFO_REASON


def test_opening_prompt_convergence_line_and_no_reply_substring():
    suggestions = [
        {"kind": "slot", "name": "symptom_quality"},
        {"kind": "factor", "name": "Bladder dysfunction"},
    ]
    ces_state = {
        "factor_states": {"Saddle anaesthesia": FACTOR_STATE_AFFIRMED},
        "matched_factors": [],
        "disposition_mode": "deterministic",
        "coverage": _coverage(missing_slots=_symptom_gaps()),
        "checklist_notes": "",
    }
    ces_prompt = _opening_prompt(ces_state, suggestions)
    assert "Saddle anaesthesia" in ces_prompt or "CES" in ces_prompt
    assert "question_mode" in ces_prompt
    assert "specific_factor_converged" in ces_prompt or "Confirmed red-flag convergence" in ces_prompt
    assert "reply" not in ces_prompt.casefold()

    plain_state = {
        "factor_states": {},
        "matched_factors": [],
        "disposition_mode": "deterministic",
        "coverage": _coverage(missing_slots=_symptom_gaps()),
        "checklist_notes": "",
    }
    plain_prompt = _opening_prompt(plain_state, suggestions)
    assert "Do not emit question_mode=false while Askable floor slots" in plain_prompt
    assert "reply" not in plain_prompt.casefold()


def test_recent_trauma_still_offers_closing_prompt():
    state = {
        "factor_states": {"Recent trauma": FACTOR_STATE_AFFIRMED},
        "matched_factors": [],
        "disposition_mode": "deterministic",
        "risk_hits": [],
        "awaiting_closing_symptoms": False,
    }
    assert offer_closing_prompt(state) is True