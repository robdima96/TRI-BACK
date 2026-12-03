"""Hooks for Bayesian disposition mode: stamp, order, trace, and brief."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import HumanMessage
import pytest

from app.config import _normalize_disposition_mode, bind_disposition_mode, settings
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON
from app.orchestrator.question_policy import ordered_candidates
from app.orchestrator.relevance_ranker import rank_question_candidates
from app.orchestrator.session_resume import resume_values_from_session
from app.services.agentic_graph_rag.route_loop import _build_route_brief, run_route_turn
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.agentic_graph_rag.tools import tool_names
from app.services.bayesian.route import DispositionRecommendation
from app.services.disposition_brief import (
    build_disposition_brief,
    build_disposition_brief_from_state,
    format_brief_for_prompt,
)
from app.services.graphrag.inference import BayesianNotConfiguredError
from app.session_enrichment import build_orchestrator_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
_STUDY_ROOT = REPO_ROOT / "prototypes" / "tri_back_study_app"
if str(_STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDY_ROOT))

from tri_back_study_app.graph.cytoscape_builder import build_cytoscape_elements  # noqa: E402
from tri_back_study_app.graph.schemas import (  # noqa: E402
    GraphTraversalTrace as StudyTrace,
)


def _coverage(**kwargs) -> CoverageReport:
    base: CoverageReport = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


def _floor_open() -> CoverageReport:
    return _coverage(
        missing_slots=[{"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"}],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )


def _floor_done() -> CoverageReport:
    return _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )


class _Route:
    def __init__(self, orderer):
        self.orderer = orderer
        self.evidence_calls = 0
        self.rank_calls = 0

    def update_evidence(self, factor_states):
        self.evidence_calls += 1
        return {"Fracture": 0.4}

    def rank_factors(self, eligible_factors, factor_states):
        self.rank_calls += 1
        return list(self.orderer(list(eligible_factors)))

    def recommend_disposition(self, posteriors):
        return DispositionRecommendation(
            primary_condition="Fracture",
            action="urgent_care",
            posteriors={"Fracture": 0.4},
        )


def _install(monkeypatch, route: _Route) -> None:
    monkeypatch.setattr(
        "app.services.bayesian.route.get_bayesian_route",
        lambda: route,
    )


def test_normalize_accepts_bayesian_aliases_and_maps_legacy_agentic():
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    assert _normalize_disposition_mode("bn") == "bayesian"
    assert _normalize_disposition_mode("probabilistic") == "bayesian"
    assert _normalize_disposition_mode("agent") == "deterministic"
    assert _normalize_disposition_mode("agentic") == "deterministic"
    with pytest.raises(ValueError):
        _normalize_disposition_mode("heuristic")


def test_default_ranker_reasons_and_brief_stay(monkeypatch):
    monkeypatch.setattr(settings, "disposition_mode", "deterministic")
    decision = supervise_commit(
        {
            "coverage": _coverage(missing_slots=[{"slot": "age", "satisfied": False}]),
            "questions_asked": 0,
            "comorbidities_acknowledged": False,
        },
        {"question_mode": False},
    )
    assert decision.question_mode is True
    assert decision.question_reason.startswith("route_fallback:rank:")
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "Fracture", "risk_score": 8.0, "path_count": 1},
            ],
            "condition_traversals": [
                {
                    "condition": "Fracture",
                    "scoring_factors": ["Recent trauma"],
                    "specific_factors": [],
                }
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Recent trauma"],
    )
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"


def test_disposition_mode_stamp_is_sticky(monkeypatch):
    monkeypatch.setattr(settings, "disposition_mode", "deterministic")
    state: dict = {"requested_disposition_mode": "bayesian"}
    bind_disposition_mode(state)
    assert state["disposition_mode"] == "bayesian"
    state["requested_disposition_mode"] = ""
    bind_disposition_mode(state)
    assert state["disposition_mode"] == "bayesian"

    snap = build_orchestrator_snapshot(
        {"disposition_mode": "bayesian", "question_mode": True, "coverage": {}},
        turn_index=1,
    )
    assert snap["disposition_mode"] == "bayesian"
    resumed = resume_values_from_session(
        {
            "session_id": "stamp-1",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": snap,
        }
    )
    assert resumed["disposition_mode"] == "bayesian"

    archived_agentic = resume_values_from_session(
        {
            "session_id": "stamp-2",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": {"questions_asked": 1, "disposition_mode": "agentic"},
        }
    )
    assert archived_agentic["disposition_mode"] == "deterministic"


def test_bayesian_order_reverses_factors_and_keeps_slots(monkeypatch):
    route = _Route(lambda names: list(reversed(names)))
    _install(monkeypatch, route)
    coverage = _floor_done()
    coverage["missing_slots"] = [
        {"slot": "age", "satisfied": False},
        {"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"},
    ]
    coverage["ready_for_disposition"] = False
    states = {"Neuro sensory deficit": "affirmed"}
    ranked = rank_question_candidates(coverage, states, matched_factors=states.keys())
    factor_names = [item.name for item in ranked if item.kind == "factor"]
    slot_names = [item.name for item in ranked if item.kind == "slot"]
    assert factor_names
    assert ranked[0].kind == "factor"

    decision = supervise_commit(
        {
            "coverage": coverage,
            "questions_asked": 1,
            "comorbidities_acknowledged": True,
            "factor_states": states,
            "disposition_mode": "bayesian",
        },
        {"question_mode": False},
    )
    assert decision.question_mode is True
    assert decision.asked_factor == list(reversed(factor_names))[0]
    assert decision.asked_factor in factor_names
    assert "bayesian:" in decision.question_reason

    ordered = ordered_candidates(coverage, states, None, None, "bayesian")
    assert [item.name for item in ordered if item.kind == "slot"] == slot_names


def test_empty_factor_list_cannot_end_an_open_floor(monkeypatch):
    route = _Route(lambda names: [])
    _install(monkeypatch, route)
    decision = supervise_commit(
        {
            "coverage": _floor_open(),
            "questions_asked": 1,
            "comorbidities_acknowledged": True,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "disposition_mode": "bayesian",
        },
        {"question_mode": False},
    )
    assert route.rank_calls == 1
    assert decision.question_mode is True
    assert decision.question_reason != "coverage_complete"


def test_empty_factor_list_can_advise_when_floor_is_done(monkeypatch):
    route = _Route(lambda names: [])
    _install(monkeypatch, route)
    decision = supervise_commit(
        {
            "coverage": _floor_done(),
            "questions_asked": 9,
            "comorbidities_acknowledged": True,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "disposition_mode": "bayesian",
        },
        {"question_mode": False},
    )
    assert decision.question_mode is False
    assert decision.question_reason == "coverage_complete"
    assert decision.question_reason != INSUFFICIENT_INFO_REASON


def test_bayesian_cap_is_advice_not_insufficient_info(monkeypatch):
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    bayesian = supervise_commit(
        {
            "coverage": _floor_done(),
            "questions_asked": settings.max_questions,
            "comorbidities_acknowledged": True,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "disposition_mode": "bayesian",
        },
        {"question_mode": True, "factor": "Saddle anaesthesia"},
    )
    assert bayesian.question_mode is False
    assert bayesian.question_reason == "max_questions_reached"

    deterministic = supervise_commit(
        {
            "coverage": _floor_done(),
            "questions_asked": settings.max_questions,
            "comorbidities_acknowledged": True,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "disposition_mode": "deterministic",
        },
        {"question_mode": True, "factor": "Saddle anaesthesia"},
    )
    assert deterministic.question_reason == INSUFFICIENT_INFO_REASON


def test_unconfigured_bayesian_raises_from_order_and_disposition(monkeypatch):
    monkeypatch.setattr(settings, "bayesian_model", None)
    monkeypatch.setattr(settings, "graphrag_load", False)
    with pytest.raises(BayesianNotConfiguredError):
        supervise_commit(
            {
                "coverage": _floor_open(),
                "questions_asked": 1,
                "comorbidities_acknowledged": True,
                "factor_states": {"Neuro sensory deficit": "affirmed"},
                "disposition_mode": "bayesian",
            },
            {"question_mode": False},
        )

    state = {
        "session_id": "unconfigured",
        "message_normalized": "back pain",
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [],
        "coverage": _floor_done(),
        "disposition_mode": "bayesian",
    }
    with pytest.raises(BayesianNotConfiguredError):
        _build_route_brief(state)
    assert "draft_response" not in state
    assert (state.get("graph_traversal") or {}).get("inference") != "bayesian"


def test_fake_route_copies_urgent_care_and_keeps_structural_ids(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    checklist = [
        {
            "text": "tingling down my leg",
            "kind": "symptom",
            "source": "gliner",
            "label": "symptom",
        }
    ]
    base = {
        "session_id": "bayes-1",
        "clinical_checklist": checklist,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "chunk_matches": [],
        "message_normalized": "tingling down my leg",
        "messages": [],
        "coverage": _floor_done(),
    }
    from app.services.graphrag.inference import get_condition_scorer
    from app.services.graphrag.orchestrator import attach_structural_trace

    heuristic_state = dict(base)
    heuristic = attach_structural_trace(
        heuristic_state,
        scorer=get_condition_scorer("heuristic"),
    )
    assert heuristic is not None
    heuristic_ids = sorted(node.id for node in heuristic.nodes)

    state = dict(base, disposition_mode="bayesian")
    brief = _build_route_brief(state)
    payload = state["graph_traversal"]
    assert payload["inference"] == "bayesian"
    bayes_ids = sorted(node["id"] for node in payload["nodes"])
    assert bayes_ids == heuristic_ids
    assert any(float(row.get("posterior") or 0) == 0.4 for row in payload["condition_risks"])

    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["posterior"] == 0.4
    assert brief["inference_mode"] == "bayesian"
    assert build_disposition_brief_from_state(state)["minimum_triage_level"] == "urgent_care"
    prompt = format_brief_for_prompt(brief)
    assert "0.4" not in prompt
    assert "urgent_care" in prompt

    study = StudyTrace.model_validate(payload)
    elements = build_cytoscape_elements(nodes=study.nodes, edges=study.edges)
    heuristic_elements = build_cytoscape_elements(
        nodes=heuristic.nodes,
        edges=heuristic.edges,
    )
    assert [el["data"]["id"] for el in elements] == [
        el["data"]["id"] for el in heuristic_elements
    ]


def test_modes_do_not_cross(monkeypatch):
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)

    bayes_state = {
        "session_id": "cross-b",
        "message_normalized": "back pain",
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [],
        "coverage": _floor_done(),
        "disposition_mode": "bayesian",
    }
    _build_route_brief(bayes_state)
    assert route.evidence_calls == 1

    evidence_calls = {"n": 0}

    def _spy_route():
        evidence_calls["n"] += 1
        return route

    monkeypatch.setattr("app.services.bayesian.route.get_bayesian_route", _spy_route)
    from app.services.agentic_graph_rag.ontology import load_ontology

    ont = load_ontology()
    det_state = {
        "session_id": "cross-d",
        "message_normalized": "back pain",
        "clinical_checklist": [],
        "factor_states": {
            name: "denied"
            for name in ont.factors_by_condition["Non-specific Mechanical Cause"]
        },
        "messages": [],
        "coverage": _floor_done(),
        "disposition_mode": "deterministic",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
    }
    replies = [
        json.dumps({"question_mode": False}),
        json.dumps(
            {
                "patient_response": (
                    "Self-care at home is reasonable; arrange routine GP follow-up if pain persists."
                )
            }
        ),
    ]
    run_route_turn(det_state, model=lambda _msgs: replies.pop(0) if replies else "")

    assert evidence_calls["n"] == 0
    assert "score_conditions_bayesian" not in tool_names()


def test_risk_catalog_never_calls_bayesian_route(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    graph = build_chat_graph()
    out = graph.invoke(
        {
            "session_id": "risk-bayes",
            "requested_disposition_mode": "bayesian",
            "messages": [HumanMessage(content="I have crushing chest pain")],
        },
        {"configurable": {"thread_id": "risk-bayes"}},
    )
    assert out["escalated"] is True
    assert route.rank_calls == 0
    assert route.evidence_calls == 0


def test_confirm_against_stays_in_trace_and_out_of_score(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    from app.services.graphrag.inference import get_condition_scorer
    from app.services.graphrag.orchestrator import attach_structural_trace

    state = {
        "session_id": "confirm-1",
        "clinical_checklist": [
            {
                "text": "tingling down my leg",
                "kind": "symptom",
                "source": "gliner",
                "label": "symptom",
            }
        ],
        "factor_states": {},
        "chunk_matches": [],
    }
    trace = attach_structural_trace(state, scorer=get_condition_scorer("heuristic"))
    assert trace is not None
    assert any(edge.type == "CONFIRM_AGAINST" for edge in trace.edges)
    assert "CES" not in trace.candidate_conditions


def test_force_factor_does_not_consult_the_network(monkeypatch):
    route = _Route(lambda names: [])
    _install(monkeypatch, route)
    state = {
        "force_factor_ask": "Saddle anaesthesia",
        "disposition_mode": "bayesian",
        "coverage": _floor_open(),
        "risk_hits": [],
        "questions_asked": 0,
        "messages": [],
        "comorbidities_acknowledged": False,
        "clinical_checklist": [],
        "message_normalized": "",
    }
    decision = supervise_commit(state, {"question_mode": False})
    assert decision.asked_factor == "Saddle anaesthesia"
    assert decision.question_reason == "route:force:Saddle anaesthesia"
    assert route.rank_calls == 0
