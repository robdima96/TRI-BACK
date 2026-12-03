"""Graph intake path: question turn vs disposition turn."""

import json

import pytest
from langchain_core.messages import HumanMessage

from app.orchestrator.graph import build_chat_graph


def test_first_turn_asks_intake_question(monkeypatch: pytest.MonkeyPatch):
    import app.services.agentic_graph_rag.route_loop as route_loop

    replies = [
        json.dumps({"question_mode": True, "slot_being_asked": "age"}),
        json.dumps({"patient_response": "How old are you?"}),
    ]
    monkeypatch.setattr(
        route_loop,
        "_default_model",
        lambda _messages: replies.pop(0) if replies else "",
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
    assert state["final_response"]
    assert not state.get("coverage", {}).get("ready_for_disposition")
    assert state["evidence"] == []
