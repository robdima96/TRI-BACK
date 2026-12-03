import json

import pytest
from langchain_core.messages import HumanMessage

from app.config import settings
from app.orchestrator.graph import build_chat_graph


def test_graph_generates_citations(monkeypatch: pytest.MonkeyPatch):
    """Encoder is absent in pytest; stub retrieval and route model so advise returns citations."""
    import app.services.agentic_graph_rag.route_loop as route_loop
    from app.schemas import ChunkMatch

    def _stub_chunks(
        query: str,
        query_embedding: list[float] | None,
        checklist,
        *,
        top_k: int | None = None,
        sub_collections=None,
    ) -> list[ChunkMatch]:
        return [
            ChunkMatch(
                chunk_id="pytest-1",
                source="pytest",
                snippet="Conservative care often includes activity as tolerated.",
                score=0.9,
                sub_collection="red_flags",
            )
        ]

    monkeypatch.setattr(
        "app.services.rag.chunk_retrieval.retrieve_rag_chunk_matches",
        _stub_chunks,
    )

    replies = [
        json.dumps({"question_mode": False}),
        json.dumps(
            {
                "patient_response": "This fits routine care.",
                "named_factors": [],
                "named_conditions": [],
                "cited_chunk_ids": ["pytest-1"],
            }
        ),
    ]
    monkeypatch.setattr(
        route_loop,
        "_default_model",
        lambda messages: replies.pop(0) if replies else "",
    )

    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "s-003"}}
    graph.update_state(
        config,
        {
            "session_id": "s-003",
            "questions_asked": settings.max_questions,
            "awaiting_closing_symptoms": True,
            "symptoms_changed": False,
        },
    )
    state = graph.invoke(
        {
            "session_id": "s-003",
            "messages": [
                HumanMessage(
                    content="Nothing else."
                )
            ],
        },
        config,
    )
    assert len(state["evidence"]) > 0
    assert any(ev.chunk_id == "pytest-1" for ev in state["evidence"])
    assert state["final_response"] == "This fits routine care."


def test_policy_gate_blocks_unsafe_output():
    graph = build_chat_graph()
    state = graph.invoke(
        {
            "session_id": "s-004",
            "messages": [
                HumanMessage(content="I have suicide thoughts and severe chest pain.")
            ],
        },
        {"configurable": {"thread_id": "s-004"}},
    )
    assert state["escalated"] is True
