"""Factor-question plumbing: asked_factor credit and forced factor ask via route."""

from __future__ import annotations

from unittest.mock import patch

from app.orchestrator.factor_answers import credit_asked_factor_answer
from app.orchestrator.nodes import enrich_checklist_node
from app.orchestrator.slot_answers import credit_asked_slot_answer
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.intake_enricher import IntakeEnrichmentResult


def test_force_hook_rejects_non_askable():
    cov = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [{"slot": "age", "satisfied": False}],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    for name in ("Endothelial injury", "Hypercoagulability", "not a factor"):
        decision = supervise_commit(
            {"coverage": cov, "force_factor_ask": name, "questions_asked": 0},
            {"question_mode": False},
        )
        assert decision.asked_factor is None
        assert decision.slot == "age"


def test_force_hook_returns_saddle_fallback():
    cov = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [{"slot": "age", "satisfied": False}],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    decision = supervise_commit(
        {"coverage": cov, "force_factor_ask": "Saddle anaesthesia", "questions_asked": 0},
        {"question_mode": False},
    )
    assert decision.asked_factor == "Saddle anaesthesia"
    assert decision.question_reason == "route:force:Saddle anaesthesia"
    assert (
        "saddle" in decision.planned_text.casefold()
        or "groin" in decision.planned_text.casefold()
    )
    assert decision.planned_text.endswith("?")


def test_credit_press_on_it_is_not_a_false_affirm():
    from app.orchestrator.factor_answers import polarity_for_factor_reply
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec

    spec = get_factor_question_spec("Point tenderness")
    assert spec is not None
    assert polarity_for_factor_reply("should I press on it?", spec) == "unknown"


def test_credit_factor_yes_no_unknown():
    yes = credit_asked_factor_answer(
        message="yes",
        asked_factor="Saddle anaesthesia",
        factor_states={},
    )
    assert yes["Saddle anaesthesia"] == "affirmed"

    no = credit_asked_factor_answer(
        message="no",
        asked_factor="Saddle anaesthesia",
        factor_states={},
    )
    assert no["Saddle anaesthesia"] == "denied"

    unsure = credit_asked_factor_answer(
        message="not sure",
        asked_factor="Saddle anaesthesia",
        factor_states={},
    )
    assert unsure["Saddle anaesthesia"] == "unknown"


def test_credit_factor_i_dont_know_with_punctuation_is_unknown():
    states = credit_asked_factor_answer(
        message="I don't know !",
        asked_factor="Saddle anaesthesia",
        factor_states={},
    )
    assert states["Saddle anaesthesia"] == "unknown"


def test_credit_severe_pain_numeric_six_is_denied():
    states = credit_asked_factor_answer(
        message="its like a 6",
        asked_factor="Severe pain",
        factor_states={},
    )
    assert states["Severe pain"] == "denied"
    eight = credit_asked_factor_answer(
        message="8 out of 10",
        asked_factor="Severe pain",
        factor_states={"Severe pain": "denied"},
    )
    assert eight["Severe pain"] == "affirmed"


def test_bare_no_to_factor_is_not_credited_to_slot():
    states = credit_asked_factor_answer(
        message="no",
        asked_factor="Saddle anaesthesia",
        factor_states={},
    )
    assert states["Saddle anaesthesia"] == "denied"
    assert (
        credit_asked_slot_answer(
            message="no",
            last_asked_slot=None,
            checklist=[],
        )
        == []
    )


def _plan_state(**overrides):
    state = {
        "session_id": "sess-factor-ask",
        "coverage": {
            "session_complete": False,
            "symptoms_complete": False,
            "ready_for_disposition": False,
            "missing_slots": [{"slot": "age", "satisfied": False}],
            "active_symptom_id": None,
            "symptom_instances": [],
        },
        "risk_hits": [],
        "questions_asked": 0,
        "comorbidities_acknowledged": False,
        "clinical_checklist": [],
        "messages": [],
        "message_normalized": "",
        "last_asked_slot": "palliative",
        "force_factor_ask": "Saddle anaesthesia",
    }
    state.update(overrides)
    return state


def _run_forced_ask(**overrides):
    import json

    from app.config import settings

    state = _plan_state(**overrides)
    replies = [
        json.dumps({"question_mode": False}),
        json.dumps({"patient_response": "What medications do you take?"}),
    ]
    with (
        patch.object(settings, "rag_load", False),
        patch.object(settings, "graphrag_load", False),
    ):
        out = run_route_turn(state, model=lambda _msgs: replies.pop(0) if replies else "")
    out["force_factor_ask"] = None
    return out


def test_forced_factor_ask_parks_last_asked_slot():
    out = _run_forced_ask()
    assert out["question_mode"] is True
    assert out["slot_being_asked"] is None
    assert out["last_asked_slot"] is None
    assert out["asked_factor"] == "Saddle anaesthesia"
    assert out["force_factor_ask"] is None
    assert out["questions_asked"] == 1
    assert "saddle" in (out["draft_response"] or "").casefold() or "groin" in (
        (out["draft_response"] or "").casefold()
    )


def test_forced_factor_ask_round_trip_no_does_not_fill_slot():
    asked = _run_forced_ask()
    asked["message"] = "no"
    asked["message_normalized"] = "no"
    asked["turn_start_checklist"] = []
    asked["clinical_checklist"] = []
    asked["encoder_turn_items"] = []
    asked["extraction_history"] = []
    asked["messages"] = []

    enrichment = IntakeEnrichmentResult(
        status="unavailable",
        summary_reason="skipped",
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked:
        out = enrich_checklist_node(asked)
        assert mocked.call_count == 1

    assert (out.get("factor_states") or {}).get("Saddle anaesthesia") == "denied"
    assert not any(row.get("kind") == "palliative" for row in out["clinical_checklist"])
    assert out["last_asked_slot"] is None


def test_forced_factor_ask_round_trip_yes_and_not_sure():
    enrichment = IntakeEnrichmentResult(status="unavailable", summary_reason="skipped")

    yes_state = _run_forced_ask()
    yes_state.update(
        {
            "message": "yes",
            "message_normalized": "yes",
            "turn_start_checklist": [],
            "clinical_checklist": [],
            "encoder_turn_items": [],
            "extraction_history": [],
            "messages": [],
        }
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        yes_out = enrich_checklist_node(yes_state)
    assert yes_out["factor_states"]["Saddle anaesthesia"] == "affirmed"

    unsure_state = _run_forced_ask()
    unsure_state.update(
        {
            "message": "not sure",
            "message_normalized": "not sure",
            "turn_start_checklist": [],
            "clinical_checklist": [],
            "encoder_turn_items": [],
            "extraction_history": [],
            "messages": [],
        }
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        unsure_out = enrich_checklist_node(unsure_state)
    assert unsure_out["factor_states"]["Saddle anaesthesia"] == "unknown"


def test_parse_error_fallback_keeps_prior_unknown():
    enrichment = IntakeEnrichmentResult(
        status="parse_error",
        summary_reason="Could not parse LLM enrichment JSON.",
    )
    first = {
        "session_id": "sess-unknown-sticky",
        "message": "i dont know",
        "message_normalized": "i dont know",
        "turn_start_checklist": [],
        "clinical_checklist": [],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": "Saddle anaesthesia",
        "last_asked_slot": None,
        "factor_states": {},
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        first_out = enrich_checklist_node(first)
    assert first_out["factor_states"]["Saddle anaesthesia"] == "unknown"

    second = {
        **first,
        "message": "yes",
        "message_normalized": "yes",
        "asked_factor": "Bladder dysfunction",
        "factor_states": dict(first_out["factor_states"]),
        "clinical_checklist": list(first_out.get("clinical_checklist") or []),
        "extraction_history": [],
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        second_out = enrich_checklist_node(second)
    assert second_out["factor_states"]["Saddle anaesthesia"] == "unknown"
    assert second_out["factor_states"]["Bladder dysfunction"] == "affirmed"
