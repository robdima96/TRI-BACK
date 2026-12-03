"""Unified 8-node LangGraph topology for TRI-BACK (`route`-only architecture).

Every chat turn enters a single linear clinical pipeline with early safety and
dormancy short-circuits::

    START -> preprocess_input -> ingest_input -> encode_input
      ├─ risk_hits non-empty -----------------------> policy_gate -> finalize_response -> END
      ├─ session_phase == dormant & !symptoms_changed -> dormant_reply -> finalize_response -> END
      └─ active intake -> enrich_checklist -> evaluate_coverage -> route_conversation
                                                                       └─> policy_gate -> finalize_response -> END

All ask-versus-advise decisions run inside ``route_conversation``
(:func:`app.services.agentic_graph_rag.route_loop.run_route_turn`), parameterized
only by ``disposition_mode`` (``"deterministic"`` heuristic graph scoring vs.
``"bayesian"`` network ranking and posterior brief).
"""

from langgraph.graph import END, START, StateGraph

from app.orchestrator.nodes import (
    dormant_reply_node,
    encode_input_node,
    enrich_checklist_node,
    evaluate_coverage_node,
    finalize_response_node,
    ingest_input_node,
    policy_gate_node,
    preprocess_input_node,
)
from app.orchestrator.state import ChatState


def _route_after_encode(state: ChatState) -> str:
    """Short-circuit before any LLM calls on hard-risk hits or unchanged dormant sessions.

    Invariant: ``RISK_CATALOG`` matches escalate immediately via ``policy_gate`` so
    life-threatening presentations never wait on checklist enrichment or intake asks,
    while ``symptoms_changed`` reopens a completed (dormant) session back into intake.
    """
    if state.get("risk_hits"):
        return "policy_gate"
    from app.orchestrator.dormant import is_dormant_phase

    if is_dormant_phase(state) and not state.get("symptoms_changed"):
        return "dormant_reply"
    return "enrich_checklist"


def _route_conversation_node(state: ChatState) -> ChatState:
    from app.services.agentic_graph_rag.route_loop import run_route_turn

    return run_route_turn(state)


def build_chat_graph(checkpointer=None):
    """Compile the stateful TRI-BACK turn graph with an in-memory or SQLite checkpointer."""
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()

    graph = StateGraph(ChatState)
    graph.add_node("preprocess_input", preprocess_input_node)
    graph.add_node("ingest_input", ingest_input_node)
    graph.add_node("encode_input", encode_input_node)
    graph.add_node("enrich_checklist", enrich_checklist_node)
    graph.add_node("evaluate_coverage", evaluate_coverage_node)
    graph.add_node("route_conversation", _route_conversation_node)
    graph.add_node("dormant_reply", dormant_reply_node)
    graph.add_node("policy_gate", policy_gate_node)
    graph.add_node("finalize_response", finalize_response_node)

    graph.add_edge(START, "preprocess_input")
    graph.add_edge("preprocess_input", "ingest_input")
    graph.add_edge("ingest_input", "encode_input")
    graph.add_conditional_edges(
        "encode_input",
        _route_after_encode,
        {
            "policy_gate": "policy_gate",
            "enrich_checklist": "enrich_checklist",
            "dormant_reply": "dormant_reply",
        },
    )
    graph.add_edge("enrich_checklist", "evaluate_coverage")
    graph.add_edge("evaluate_coverage", "route_conversation")
    # Invariant: every active turn passes through policy_gate before finalize_response
    # so generator failures stay in intake (escalated=False) while completed advice
    # and hard-risk escalations transition session_phase to dormant in one place.
    graph.add_edge("route_conversation", "policy_gate")
    graph.add_edge("dormant_reply", "finalize_response")
    graph.add_edge("policy_gate", "finalize_response")
    graph.add_edge("finalize_response", END)

    return graph.compile(checkpointer=checkpointer)
