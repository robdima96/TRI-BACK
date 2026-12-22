"""6-node KG-native AMIE LangGraph topology for TRI-BACK (plus ``dormant_reply`` branch).

Every chat turn enters a single clinical pipeline with early deterministic
safety and dormancy short-circuits::

    START -> 1. preprocess_and_safety
      ├─ risk_hits non-empty -----------------------> 5. policy_gate -> 6. finalize_response -> END
      ├─ session_phase == dormant & !symptoms_changed -> dormant_reply -> 6. finalize_response -> END
      └─ active intake -> 2. analyze_and_ground
            ├─ generator_failed (AnalyzeFailedError) -> 5. policy_gate -> 6. finalize_response -> END
            └─ ok -> 3. build_kg_board -> 4. reason_and_reply -> 5. policy_gate -> 6. finalize_response -> END

Clinical grounding runs in AMIE Step 1 (:mod:`app.services.amie_kg.analyzer`),
the deterministic persistent KG board is built in :mod:`app.services.amie_kg.kg_board`,
and AMIE Steps 2 & 3 (Decide + Safety Rails + Draft & Verify) run in
:mod:`app.services.amie_kg.reasoner`.
"""

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.orchestrator.dormant import is_dormant_phase
from app.orchestrator.nodes import (
    analyze_and_ground_node,
    build_kg_board_node,
    dormant_reply_node,
    finalize_response_node,
    free_llm_reply_node,
    policy_gate_node,
    preprocess_and_safety_node,
    reason_and_reply_node,
)
from app.orchestrator.state import ChatState


def _route_after_preprocess(state: ChatState) -> str:
    """Short-circuit before any LLM calls on hard-risk hits or unchanged dormant sessions.

    Invariant: ``RISK_CATALOG`` matches escalate immediately via ``policy_gate`` so
    life-threatening presentations never wait on LLM grounding or intake asks,
    while ``symptoms_changed`` reopens a completed (dormant) session back into intake.
    In ``free_llm`` mode, active turns route directly to ``free_llm_reply``.
    """
    if state.get("risk_hits"):
        return "policy_gate"
    if is_dormant_phase(state) and not state.get("symptoms_changed"):
        return "dormant_reply"
    if (
        str(state.get("disposition_mode") or settings.disposition_mode).strip().lower()
        == "free_llm"
    ):
        return "free_llm_reply"
    return "analyze_and_ground"


def _route_after_analyze(state: ChatState) -> str:
    """Route directly to ``policy_gate`` when AMIE Step 1 fails closed."""
    if state.get("generator_failed"):
        return "policy_gate"
    return "build_kg_board"


def build_chat_graph(checkpointer=None):
    """Compile the stateful TRI-BACK turn graph with an in-memory or SQLite checkpointer."""
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()

    graph = StateGraph(ChatState)
    graph.add_node("preprocess_and_safety", preprocess_and_safety_node)
    graph.add_node("analyze_and_ground", analyze_and_ground_node)
    graph.add_node("build_kg_board", build_kg_board_node)
    graph.add_node("reason_and_reply", reason_and_reply_node)
    graph.add_node("free_llm_reply", free_llm_reply_node)
    graph.add_node("policy_gate", policy_gate_node)
    graph.add_node("dormant_reply", dormant_reply_node)
    graph.add_node("finalize_response", finalize_response_node)

    graph.add_edge(START, "preprocess_and_safety")
    graph.add_conditional_edges(
        "preprocess_and_safety",
        _route_after_preprocess,
        {
            "policy_gate": "policy_gate",
            "dormant_reply": "dormant_reply",
            "free_llm_reply": "free_llm_reply",
            "analyze_and_ground": "analyze_and_ground",
        },
    )
    graph.add_conditional_edges(
        "analyze_and_ground",
        _route_after_analyze,
        {
            "policy_gate": "policy_gate",
            "build_kg_board": "build_kg_board",
        },
    )
    graph.add_edge("build_kg_board", "reason_and_reply")
    # Invariant: every active turn passes through policy_gate before finalize_response
    # so generator failures stay in intake (escalated=False) while completed advice
    # and hard-risk escalations transition session_phase to dormant in one place.
    graph.add_edge("reason_and_reply", "policy_gate")
    graph.add_edge("free_llm_reply", "policy_gate")
    graph.add_edge("dormant_reply", "finalize_response")
    graph.add_edge("policy_gate", "finalize_response")
    graph.add_edge("finalize_response", END)

    return graph.compile(checkpointer=checkpointer)
