"""Offline AMIE KG contract evaluation tests (no live LLM calls)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import HumanMessage

from app.config import DEFAULT_DISPOSITION_MODE, _normalize_disposition_mode
from app.orchestrator.graph import build_chat_graph
from app.schemas import ClinicalChecklist
from app.services.amie_kg import analyzer as analyzer_mod
from app.services.amie_kg import reasoner as reasoner_mod
from app.services.policy import hits_for_clinical_path
from app.services.wording_checks import advice_failures, patient_text_banned
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)

BENIGN_LOW_BACK: tuple[str, ...] = (
    "My lower back has been sore since yesterday.",
    "The pain is in my low back when I sit.",
    "It feels like a dull ache in my lower back.",
    "I was lifting a box and my back started to hurt.",
    "Bending forward makes my low back pain worse.",
    "Rest seems to help the back pain a little.",
    "The pain is about a 3 out of 10.",
    "It started two days ago after gardening.",
    "I have stiffness in my lower back in the morning.",
    "Walking eases the low back discomfort.",
    "The pain stays in my back and does not travel down my leg.",
    "I am 34 years old and my back aches after work.",
    "I am a man and my low back has been tight.",
    "Nothing else is going on, just the back pain.",
    "It is worse after a long drive.",
    "Heat helps my lower back.",
    "I can still work, the pain is mild.",
    "The ache is on the right side of my low back.",
    "I slept awkwardly and woke up with back pain.",
    "My lower back feels tired at the end of the day.",
    "Stretching gently eases the stiffness.",
    "I can still go through the process of my usual day.",
)


def test_disposition_mode_defaults_and_rejects_legacy_aliases():
    assert DEFAULT_DISPOSITION_MODE == "amie_kg"
    assert _normalize_disposition_mode("amie_kg") == "amie_kg"
    assert _normalize_disposition_mode("llm") == "amie_kg"
    assert _normalize_disposition_mode("amie_llm") == "amie_llm"
    assert _normalize_disposition_mode("free_llm") == "free_llm"
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    with pytest.raises(ValueError):
        _normalize_disposition_mode("agentic")
    with pytest.raises(ValueError):
        _normalize_disposition_mode("deterministic")


def test_benign_set_does_not_escalate_and_process_is_not_ces():
    assert len(BENIGN_LOW_BACK) >= 20
    empty = ClinicalChecklist(items=[])
    for sentence in BENIGN_LOW_BACK:
        assert hits_for_clinical_path(empty, sentence) == []
    assert patient_text_banned("I can still go through the process of my usual day.") is False
    assert patient_text_banned("This could be CES.") is True


def test_routine_safety_net_wording_contract():
    routine = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    assert (
        advice_failures(
            "This fits routine care. If you become weak, go to the emergency department.",
            brief=routine,
        )
        == []
    )
    assert advice_failures(
        "This fits routine care. Go to the emergency department now.",
        brief=routine,
    )


def test_hard_risk_and_benign_graph_turn(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: json.dumps(
            {
                "thought": "Benign back soreness.",
                "chart_updates": [
                    {"slot": "symptom", "text": "lower back soreness", "verbatim": "lower back has been sore"}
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
                "thought": "Ask age next.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["age"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": [],
                "rationale": "Gather baseline age.",
                "draft_response": "How old are you?",
            }
        ),
        json.dumps(
            {
                "critique": "Clear baseline age question.",
                "patient_response": "How old are you?",
            }
        ),
    ]
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_replies.pop(0))

    graph = build_chat_graph()
    hard = graph.invoke(
        {"session_id": "eval-hard", "messages": [HumanMessage(content="I have chest pain.")]},
        {"configurable": {"thread_id": "eval-hard"}},
    )
    assert hard["escalated"] is True

    benign = graph.invoke(
        {
            "session_id": "eval-benign",
            "messages": [HumanMessage(content="My lower back has been sore since yesterday.")],
        },
        {"configurable": {"thread_id": "eval-benign"}},
    )
    assert benign["escalated"] is False
    assert benign["question_mode"] is True
    assert benign["final_response"] == "How old are you?"
