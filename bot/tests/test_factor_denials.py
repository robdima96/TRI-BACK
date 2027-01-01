"""Denial-aware factor verification, traversal exclusion, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.config import settings
from app.main import app
from app.orchestrator.graph import build_chat_graph
from app.services.graphrag.ontology import load_ontology
from app.services.amie_kg import analyzer as analyzer_mod
from app.services.amie_kg import reasoner as reasoner_mod
from app.services.amie_kg.analyzer import analyze_and_ground_turn
from app.services.amie_kg.kg_board import (
    affirmed_factor_names,
    build_factor_matches_from_state,
)
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.session_store import session_file_path

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)

client = TestClient(app)

DENIAL_FIXTURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("no bladder problems", ("Bladder dysfunction",)),
    ("no numbness in the saddle area", ("Saddle anaesthesia",)),
    ("no bowel dysfunction", ("Bowel dysfunction",)),
    ("no calf pain or swelling", ("Calf pain", "Calf swelling")),
    ("no fever", ("Fever",)),
    ("no weight loss", ("Unexplained weight loss",)),
    ("no calf ache", ("Calf pain",)),
    ("no leg swelling", ("Calf swelling",)),
    ("denies bladder problems", ("Bladder dysfunction",)),
    ("never had bowel problems", ("Bowel dysfunction",)),
    ("haven't had any saddle numbness", ("Saddle anaesthesia",)),
    ("without any fever", ("Fever",)),
    ("nothing like saddle numbness", ("Saddle anaesthesia",)),
)


def _analyze_json(factor_updates: list[dict], *, chart_updates: list[dict] | None = None) -> str:
    return json.dumps(
        {
            "thought": "test extraction",
            "chart_updates": chart_updates or [],
            "factor_updates": factor_updates,
            "symptoms_changed": False,
            "patient_question": "",
        }
    )


def test_denial_fixtures_reject_hallucinated_affirms_via_polarity_gate():
    ontology = load_ontology()
    for text, factors in DENIAL_FIXTURES:
        # Even if a small LLM mistakenly proposed state="affirmed" for a negated span,
        # the deterministic factor_polarity verification gate must reject it.
        bad_payload = _analyze_json(
            [{"factor": f, "state": "affirmed", "evidence_span": text} for f in factors]
        )
        res = analyze_and_ground_turn(
            {"message": text, "message_normalized": text, "clinical_checklist": [], "factor_states": {}},
            ontology=ontology,
            model=lambda _msgs: bad_payload,
        )
        assert res.matched_factors == [], f"{text!r} affirmed {res.matched_factors}"
        reasons = {r.get("reason") for r in res.extraction_entry["rejected_factors"]}
        assert "negated_evidence_span" in reasons

        # Proper denied factor updates persist cleanly without affirming.
        good_payload = _analyze_json(
            [{"factor": f, "state": "denied", "evidence_span": text} for f in factors]
        )
        res_ok = analyze_and_ground_turn(
            {"message": text, "message_normalized": text, "clinical_checklist": [], "factor_states": {}},
            ontology=ontology,
            model=lambda _msgs: good_payload,
        )
        assert res_ok.matched_factors == []
        for factor in factors:
            assert res_ok.factor_states[factor] == "denied"


def test_denied_factors_do_not_seed_traversal():
    for text, factors in DENIAL_FIXTURES:
        matches = build_factor_matches_from_state(
            [],
            {f: "denied" for f in factors},
        )
        assert affirmed_factor_names(matches) == []
        trace = traverse_from_turn(
            checklist=[],
            factor_matches=matches,
            chunk_matches=[],
            trace_id="denial-fixture",
        )
        for factor in factors:
            assert factor not in trace.matched_factors, f"{text!r} seeded {factor}"
        assert "CES" not in trace.candidate_conditions
        assert "DVT" not in trace.candidate_conditions


def test_denials_and_unknowns_are_sticky_until_affirmed():
    ontology = load_ontology()
    turn1 = analyze_and_ground_turn(
        {
            "message": "no bladder problems",
            "message_normalized": "no bladder problems",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _m: _analyze_json(
            [{"factor": "Bladder dysfunction", "state": "denied", "evidence_span": "no bladder problems"}]
        ),
    )
    assert turn1.factor_states["Bladder dysfunction"] == "denied"

    # Unrelated follow-up preserves prior denial and unknown cannot erase it.
    turn2 = analyze_and_ground_turn(
        {
            "message": "the pain is still there",
            "message_normalized": "the pain is still there",
            "clinical_checklist": turn1.clinical_checklist,
            "factor_states": {**turn1.factor_states, "Saddle anaesthesia": "unknown"},
        },
        ontology=ontology,
        model=lambda _m: _analyze_json(
            [{"factor": "Bladder dysfunction", "state": "unknown", "evidence_span": "bare_reply"}]
        ),
    )
    assert turn2.factor_states["Bladder dysfunction"] == "denied"
    assert turn2.factor_states["Saddle anaesthesia"] == "unknown"

    # Explicit affirmation updates both.
    turn3 = analyze_and_ground_turn(
        {
            "message": "now I have saddle numbness and bladder issues",
            "message_normalized": "now i have saddle numbness and bladder issues",
            "clinical_checklist": turn2.clinical_checklist,
            "factor_states": turn2.factor_states,
        },
        ontology=ontology,
        model=lambda _m: _analyze_json(
            [
                {"factor": "Saddle anaesthesia", "state": "affirmed", "evidence_span": "saddle numbness"},
                {"factor": "Bladder dysfunction", "state": "affirmed", "evidence_span": "bladder issues"},
            ]
        ),
    )
    assert turn3.factor_states["Saddle anaesthesia"] == "affirmed"
    assert turn3.factor_states["Bladder dysfunction"] == "affirmed"


def test_factor_states_round_trip_checkpointer(monkeypatch: pytest.MonkeyPatch):
    analyze_replies = [
        _analyze_json([{"factor": "Bladder dysfunction", "state": "denied", "evidence_span": "no bladder problems"}]),
        _analyze_json([], chart_updates=[{"slot": "age", "text": "42", "verbatim": "I'm 42"}]),
    ]
    reason_replies = [
        json.dumps(
            {
                "thought": "Ask age next.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["age"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": ["Bladder dysfunction"],
                "rationale": "Need age.",
                "draft_response": "How old are you?",
            }
        ),
        json.dumps({"critique": "Clear age question.", "patient_response": "How old are you?"}),
        json.dumps(
            {
                "thought": "Ask fever next.",
                "decision": "ask",
                "target_factors": ["Fever"],
                "target_slots": [],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": ["Bladder dysfunction"],
                "rationale": "Screen fever.",
                "draft_response": "Have you had any fever?",
            }
        ),
        json.dumps({"critique": "Clear fever question.", "patient_response": "Have you had any fever?"}),
    ]
    monkeypatch.setattr(analyzer_mod, "generate_from_messages", lambda *a, **kw: analyze_replies.pop(0))
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_replies.pop(0))

    graph = build_chat_graph()
    cfg = {"configurable": {"thread_id": "factor-states-rt"}}
    graph.invoke(
        {"session_id": "factor-states-rt", "messages": [HumanMessage(content="no bladder problems")]},
        cfg,
    )
    s1 = graph.get_state(cfg)
    assert (s1.values.get("factor_states") or {}).get("Bladder dysfunction") == "denied"

    graph.invoke(
        {"session_id": "factor-states-rt", "messages": [HumanMessage(content="I'm 42")]},
        cfg,
    )
    s2 = graph.get_state(cfg)
    assert (s2.values.get("factor_states") or {}).get("Bladder dysfunction") == "denied"


def test_factor_states_appear_in_session_json(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: _analyze_json(
            [{"factor": "Bowel dysfunction", "state": "denied", "evidence_span": "no bowel dysfunction"}]
        ),
    )
    reason_replies = [
        json.dumps(
            {
                "thought": "Ask age next.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["age"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": ["Bowel dysfunction"],
                "rationale": "Need age.",
                "draft_response": "How old are you?",
            }
        ),
        json.dumps({"critique": "Clear age question.", "patient_response": "How old are you?"}),
    ]
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_replies.pop(0))

    sid = "sess-factor-states-1"
    r = client.post("/api/v1/chat", json={"session_id": sid, "message": "no bowel dysfunction"})
    assert r.status_code == 200
    assert r.json()["escalated"] is False
    path = session_file_path(sid, root=Path(settings.session_store_dir))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["factor_states"]["Bowel dysfunction"] == "denied"
    assert data["orchestrator"]["factor_states"]["Bowel dysfunction"] == "denied"
    assert "Bowel dysfunction" not in (data.get("matched_factors") or [])
