"""Tests for red-flag condition neighbourhood bundling, toggle, and comorbidity denial credit."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.orchestrator.factor_answers import (
    COMORBIDITY_PROMPT_FACTORS,
    credit_asked_factor_bundle,
    credit_comorbidity_denial,
)
from app.orchestrator.nodes import enrich_checklist_node, evaluate_coverage_node
from app.orchestrator.session_resume import resume_values_from_session
from app.orchestrator.topic_choice import update_pending_condition_bundles
from app.services.agentic_graph_rag.ontology import load_ontology
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.graphrag.intake_traversal import (
    build_intake_gap_trace,
    highlighted_factor_names,
)
from app.services.intake_enricher import IntakeEnrichmentResult
from app.session_enrichment import build_intake_record, build_orchestrator_snapshot
from app.triage_profiles import get_triage_profile


def _ready_coverage():
    return {
        "session_complete": True,
        "symptoms_complete": True,
        "ready_for_disposition": True,
        "missing_slots": [],
        "active_symptom_id": "s1",
        "symptom_instances": [
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
    }


def test_comorbidity_denial_credits_diabetes_and_arthritis_without_overwriting_affirmed():
    states = credit_comorbidity_denial({"Diabetes": "affirmed"})
    assert states["Diabetes"] == "affirmed"
    assert states["Osteoarthritis"] == "denied"
    assert states["Rheumatoid arthritis"] == "denied"
    for name in COMORBIDITY_PROMPT_FACTORS:
        assert name in states


def test_enrich_node_comorbidity_none_marks_chronic_factors_denied(monkeypatch):
    def _fake_enrich(**kwargs):
        return IntakeEnrichmentResult(
            status="applied",
            summary_reason="No comorbidities.",
            comorbidities_acknowledged=True,
            slot_updates=[{"slot": "comorbidities", "status": "empty", "text": "N/A"}],
            slot_reply="empty",
        )

    monkeypatch.setattr("app.orchestrator.nodes.propose_checklist_enrichment", _fake_enrich)
    state = {
        "session_id": "s-comorb",
        "messages": [
            AIMessage(content="Do you have any ongoing health conditions?"),
            HumanMessage(content="None."),
        ],
        "message": "None.",
        "message_normalized": "None.",
        "clinical_checklist": [],
        "turn_start_checklist": [],
        "last_asked_slot": "comorbidities",
        "comorbidities_acknowledged": False,
        "factor_states": {},
    }
    out = enrich_checklist_node(state)
    for factor in COMORBIDITY_PROMPT_FACTORS:
        assert out["factor_states"][factor] == "denied"


def test_newly_opened_red_flag_bundles_neighbourhood_and_mechanical_stays_single():
    profile = get_triage_profile("low_back")
    ont = load_ontology()

    state = {
        "turn_start_factor_states": {},
        "factor_states": {"Recent trauma": "affirmed", "Lumbar stiffness": "affirmed"},
        "coverage": _ready_coverage(),
        "questions_asked": 5,
        "comorbidities_acknowledged": True,
        "bundle_red_flag_neighbourhoods": True,
    }
    pending = update_pending_condition_bundles(state, profile=profile, ontology=ont)
    assert pending == {"Fracture": "Recent trauma"}
    assert "Non-specific Mechanical Cause" not in pending

    decision = supervise_commit(state, {"question_mode": True, "asked_factor": "Bruising"})
    assert decision.action == "ask"
    assert decision.bundle_condition == "Fracture"
    assert decision.bundle_seed_factor == "Recent trauma"
    assert len(decision.asked_factors) >= 2
    assert "Bruising" in decision.asked_factors
    assert "Point tenderness" in decision.asked_factors


def test_toggle_off_restores_one_by_one_factor_questions(monkeypatch):
    profile = get_triage_profile("low_back")
    ont = load_ontology()
    monkeypatch.setattr(settings, "bundle_red_flag_neighbourhoods", False)

    state = {
        "turn_start_factor_states": {},
        "factor_states": {"Recent trauma": "affirmed"},
        "coverage": _ready_coverage(),
        "questions_asked": 5,
        "comorbidities_acknowledged": True,
    }
    pending = update_pending_condition_bundles(state, profile=profile, ontology=ont)
    assert pending == {}

    decision = supervise_commit(state, {"question_mode": True, "asked_factor": "Bruising"})
    assert decision.asked_factor == "Bruising"
    assert decision.asked_factors == ("Bruising",)
    assert decision.bundle_condition is None


def test_bundle_answer_affirms_selected_and_denies_unmentioned_and_cascades_to_ces(monkeypatch):
    fracture_bundle = [
        "Bruising",
        "Point tenderness",
        "Pain weight-bearing",
        "Neuro sensory deficit",
        "Neuro motor deficit",
    ]

    def _fake_enrich(**kwargs):
        assert kwargs.get("last_asked_factors") == fracture_bundle
        return IntakeEnrichmentResult(
            status="applied",
            summary_reason="Patient affirmed bruising and leg numbness only.",
            affirmed_asked_factors=["Bruising", "Neuro sensory deficit"],
            slot_updates=[],
        )

    monkeypatch.setattr("app.orchestrator.nodes.propose_checklist_enrichment", _fake_enrich)
    state = {
        "session_id": "s-bundle",
        "messages": [
            AIMessage(content="You mentioned a fall, so I need to confirm..."),
            HumanMessage(content="Just some bruising and tingling in my left leg."),
        ],
        "message": "Just some bruising and tingling in my left leg.",
        "message_normalized": "Just some bruising and tingling in my left leg.",
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom", "id": "c1"}
        ],
        "turn_start_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom", "id": "c1"}
        ],
        "turn_start_factor_states": {"Recent trauma": "affirmed"},
        "factor_states": {"Recent trauma": "affirmed"},
        "asked_factor": "Bruising",
        "asked_factors": list(fracture_bundle),
        "asked_bundle_condition": "Fracture",
        "pending_condition_bundles": {"Fracture": "Recent trauma"},
        "bundled_conditions": [],
        "comorbidities_acknowledged": True,
        "bundle_red_flag_neighbourhoods": True,
    }
    enrich_checklist_node(state)
    assert state["factor_states"]["Bruising"] == "affirmed"
    assert state["factor_states"]["Neuro sensory deficit"] == "affirmed"
    assert state["factor_states"]["Point tenderness"] == "denied"
    assert state["factor_states"]["Pain weight-bearing"] == "denied"
    assert state["factor_states"]["Neuro motor deficit"] == "denied"
    assert "Fracture" in state["bundled_conditions"]
    assert "Fracture" not in state["pending_condition_bundles"]

    evaluate_coverage_node(state)
    assert state["pending_condition_bundles"].get("CES") == "Neuro sensory deficit"


def test_question_only_turn_preserves_pending_bundle():
    state = {
        "session_id": "s-clarify",
        "messages": [
            AIMessage(content="You mentioned a fall, so I need to confirm..."),
            HumanMessage(content="What do you mean by steroid tablets?"),
        ],
        "message": "What do you mean by steroid tablets?",
        "message_normalized": "What do you mean by steroid tablets?",
        "clinical_checklist": [],
        "turn_start_checklist": [],
        "turn_start_factor_states": {"Recent trauma": "affirmed"},
        "factor_states": {"Recent trauma": "affirmed"},
        "asked_factor": "Bruising",
        "asked_factors": ["Bruising", "Corticosteroids"],
        "asked_bundle_condition": "Fracture",
        "pending_condition_bundles": {"Fracture": "Recent trauma"},
        "bundled_conditions": [],
        "utterance_analysis": {
            "source_text": "What do you mean by steroid tablets?",
            "question_spans": ["What do you mean by steroid tablets?"],
            "statement_spans": [],
            "polarity_spans": [],
        },
    }
    enrich_checklist_node(state)
    assert "Bruising" not in state["factor_states"]
    assert "Corticosteroids" not in state["factor_states"]
    assert state["pending_condition_bundles"] == {"Fracture": "Recent trauma"}


def test_step2_natural_bundle_phrasing_passes_and_highlights_all_bundle_nodes(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", True)
    natural_reply = (
        "You mentioned falling yesterday, so I need to check if you have noticed "
        "any of the following:\n"
        "- bruising over your back\n"
        "- a tender spot on your spine when pressed\n"
        "- pain that gets worse when standing\n"
        "Please let me know which, if any, apply to you, or say 'none'."
    )

    def _model(messages):
        last = messages[-1]["content"]
        if last.startswith("Write the reply JSON now."):
            return json.dumps(
                {
                    "patient_response": natural_reply,
                    "named_factors": [],
                    "named_conditions": [],
                    "cited_chunk_ids": [],
                }
            )
        return json.dumps({"question_mode": True, "asked_factor": "Bruising"})

    state = {
        "session_id": "s-natural",
        "session_phase": "intake",
        "questions_asked": 4,
        "clinical_checklist": [],
        "factor_states": {"Recent trauma": "affirmed"},
        "matched_factors": ["Recent trauma"],
        "pending_condition_bundles": {"Fracture": "Recent trauma"},
        "bundled_conditions": [],
        "bundle_red_flag_neighbourhoods": True,
        "messages": [{"role": "user", "content": "I fell yesterday."}],
        "message": "I fell yesterday.",
        "message_normalized": "I fell yesterday.",
        "coverage": _ready_coverage(),
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    out = run_route_turn(state, model=_model)
    assert out["draft_response"] == natural_reply
    assert out["questions_asked"] == 5
    assert len(out["asked_factors"]) >= 2
    assert out["asked_bundle_condition"] == "Fracture"

    trace = build_intake_gap_trace(
        factor_states=out["factor_states"],
        asked_factor=out["asked_factor"],
        asked_factors=out["asked_factors"],
        question_reason=out["question_reason"],
    )
    highlighted = set(highlighted_factor_names(trace))
    assert set(out["asked_factors"]).issubset(highlighted)

    orch = build_orchestrator_snapshot(out, turn_index=2)
    intake = build_intake_record(out, turn_index=2)
    resumed = resume_values_from_session(
        {
            "session_id": "s-natural",
            "session_phase": "intake",
            "clinical_checklist": [{"text": "pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}],
            "orchestrator": orch,
            "intake_history": [intake] if intake else [],
        }
    )
    assert resumed["asked_factors"] == out["asked_factors"]
    assert resumed["asked_bundle_condition"] == "Fracture"


def test_credit_asked_factor_bundle_offline_fallback():
    res = credit_asked_factor_bundle(
        message="I have a bruise on my back, nothing else.",
        asked_factors=["Bruising", "Point tenderness", "Fever"],
        llm_ran=False,
        factor_states={},
    )
    assert res == {
        "Bruising": "affirmed",
        "Point tenderness": "denied",
        "Fever": "denied",
    }


def test_large_infection_bundle_reply_over_1200_chars_succeeds(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    long_bundle_reply = (
        "You mentioned that your pain is constant, so I need to check if you have noticed "
        "any of the following:\n"
        "- a small spot on the spine that is distinctly sore to press or touch\n"
        "- recent surgery, especially spinal, abdominal, pelvic, or major orthopaedic surgery in the last few weeks\n"
        "- a fever or high temperature since the back pain started\n"
        "- chills or shivering since the back pain started\n"
        "- sweating at night enough to soak clothes or bedding, since the back pain started\n"
        "- current or past injecting of recreational drugs\n"
        "- a recent or previous serious bacterial, mycobacterial, or systemic infection\n"
        "- pain that is severe, for example 7 or more out of 10, or described as unbearable\n"
        "- new weakness in a leg, foot drop, or poorer balance when walking\n"
        "- numbness, tingling, pins and needles, or loss of feeling in a leg\n"
        "- losing weight without trying, dieting, or a known change in activity or medication\n"
        "- back pain that has not improved despite appropriate rest, pain relief, or physiotherapy for several weeks\n"
        "- a condition or treatment that weakens the immune system, such as chemotherapy, transplant medicines, HIV, or repeated infections\n"
        "- back pain that wakes them at night and stops them getting back to sleep\n"
        "Please let me know which, if any, apply, or say 'none'."
    )
    assert len(long_bundle_reply) > settings.route_max_reply_chars

    def _model(messages):
        last = messages[-1]["content"]
        if last.startswith("Write the reply JSON now."):
            return json.dumps(
                {
                    "patient_response": long_bundle_reply,
                    "named_factors": [],
                    "named_conditions": [],
                    "cited_chunk_ids": [],
                }
            )
        return json.dumps({"question_mode": True, "asked_factor": "Fever"})

    state = {
        "session_id": "s-infection-bundle",
        "session_phase": "intake",
        "questions_asked": 6,
        "clinical_checklist": [],
        "factor_states": {
            "Age over 50": "affirmed",
            "Male sex": "affirmed",
            "Constant pain": "affirmed",
        },
        "matched_factors": ["Constant pain"],
        "pending_condition_bundles": {
            "Malignancy": "Constant pain",
            "Infection": "Constant pain",
        },
        "bundled_conditions": [],
        "bundle_red_flag_neighbourhoods": True,
        "messages": [{"role": "user", "content": "The pain is constant."}],
        "message": "The pain is constant.",
        "message_normalized": "The pain is constant.",
        "coverage": _ready_coverage(),
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    out = run_route_turn(state, model=_model)
    assert out["generator_failed"] is False
    assert out["question_mode"] is True
    assert out["asked_bundle_condition"] == "Infection"
    assert len(out["asked_factors"]) >= 12
    assert out["draft_response"] == long_bundle_reply

