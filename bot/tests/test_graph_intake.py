"""Graph intake path: question turn vs disposition turn."""

import json

import pytest
from langchain_core.messages import HumanMessage

from app.orchestrator.graph import build_chat_graph
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_first_turn_asks_intake_question(monkeypatch: pytest.MonkeyPatch):
    from app.services.amie_kg import analyzer as analyzer_mod
    from app.services.amie_kg import reasoner as reasoner_mod

    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: json.dumps(
            {
                "thought": "Patient reports low back pain.",
                "chart_updates": [
                    {"slot": "symptom", "text": "low back pain", "verbatim": "low back pain"}
                ],
                "factor_updates": [],
                "symptoms_changed": True,
                "patient_question": "",
            }
        ),
    )

    reason_replies = [
        json.dumps(
            {
                "thought": "Start by asking age.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["age"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": [],
                "rationale": "Age is an open HPI slot.",
                "draft_response": "How old are you?",
            }
        ),
        json.dumps(
            {
                "critique": "Direct plain-language age question.",
                "patient_response": "How old are you?",
            }
        ),
    ]
    monkeypatch.setattr(
        reasoner_mod,
        "generate_from_messages",
        lambda *a, **kw: reason_replies.pop(0) if reason_replies else "",
    )

    graph = build_chat_graph()
    state = graph.invoke(
        {
            "session_id": "intake-001",
            "messages": [HumanMessage(content="I have low back pain.")],
        },
        {"configurable": {"thread_id": "intake-001"}},
    )
    assert state.get("question_mode") is True
    assert state.get("questions_asked", 0) >= 1
    assert state["final_response"] == "How old are you?"
    assert not state.get("coverage", {}).get("ready_for_disposition")
    assert state["evidence"] == []
