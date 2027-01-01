"""Post-disposition dormant phase and durable session resume."""

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.domains import get_domain_pack, load_ontology_for_pack
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.orchestrator.dormant import (
    DORMANT_PHASE,
    DORMANT_REPLY,
    INTAKE_PHASE,
    detect_grounded_change,
    detect_symptom_change,
    is_closing_confirmation_reply,
    red_flag_scoring_factors,
)
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.messages import transcript_from_messages, user_message_count
from app.orchestrator.session_resume import resume_values_from_session
from app.session_enrichment import (
    build_disposition_record,
    build_orchestrator_snapshot,
    exposed_chat_graph,
)
from app.session_store import load_session, merge_session_fields, save_session


def test_detect_change_ignores_question_mark():
    assert (
        detect_symptom_change(
            message="?",
            prior_checklist=[{"text": "back", "kind": "ner_entity", "source": "gliner", "label": "body part"}],
            merged_checklist=[{"text": "back", "kind": "ner_entity", "source": "gliner", "label": "body part"}],
        )
        is False
    )


def test_detect_change_yes_and_new_symptom_row():
    assert detect_symptom_change(
        message="yes",
        prior_checklist=[],
        merged_checklist=[],
    )
    prior = [{"text": "back pain", "kind": "ner_entity", "source": "gliner", "label": "symptom"}]
    merged = prior + [
        {"text": "leg pain", "kind": "ner_entity", "source": "gliner", "label": "symptom"}
    ]
    assert detect_symptom_change(
        message="Pain is now going down my leg",
        prior_checklist=prior,
        merged_checklist=merged,
    )


def _low_back_red_flag_factors() -> frozenset[str]:
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    return red_flag_scoring_factors(ontology, default_condition=pack.default_condition)


def test_grounded_change_counts_new_other_chart_row():
    prior = [{"text": "low back pain", "kind": "symptom", "source": "profile", "label": "symptom"}]
    merged = prior + [
        {
            "text": "noticed a decrease in height",
            "kind": "other",
            "source": "llm",
            "label": "other",
            "confirmed": True,
            "verbatim": "i noticed a decrease in height",
        }
    ]
    assert detect_grounded_change(
        prior_checklist=prior,
        merged_checklist=merged,
        prior_factor_states={},
        merged_factor_states={},
        red_flag_factors=_low_back_red_flag_factors(),
    )


def test_grounded_change_counts_newly_affirmed_previous_fracture():
    red_flags = _low_back_red_flag_factors()
    assert "Previous fracture" in red_flags
    assert detect_grounded_change(
        prior_checklist=[],
        merged_checklist=[],
        prior_factor_states={"Age over 50": "affirmed"},
        merged_factor_states={
            "Age over 50": "affirmed",
            "Previous fracture": "affirmed",
        },
        red_flag_factors=red_flags,
    )


def test_grounded_change_ignores_denied_factor_and_negated_chart_row():
    red_flags = _low_back_red_flag_factors()
    prior = [{"text": "low back pain", "kind": "symptom", "source": "profile", "label": "symptom"}]
    merged = prior + [
        {
            "text": "no fever",
            "kind": "other",
            "source": "llm",
            "label": "other",
            "confirmed": True,
            "verbatim": "i haven't had any fever",
        }
    ]
    assert (
        detect_grounded_change(
            prior_checklist=prior,
            merged_checklist=merged,
            prior_factor_states={},
            merged_factor_states={"Fever": "denied"},
            red_flag_factors=red_flags,
        )
        is False
    )


def test_grounded_change_ignores_mechanical_only_factor():
    red_flags = _low_back_red_flag_factors()
    assert "Fluctuating pain" not in red_flags
    assert (
        detect_grounded_change(
            prior_checklist=[],
            merged_checklist=[],
            prior_factor_states={},
            merged_factor_states={"Fluctuating pain": "affirmed"},
            red_flag_factors=red_flags,
        )
        is False
    )


def test_dormant_question_mark_is_canned_and_keeps_checklist():
    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "dorm-1"}}
    checklist = [
        {"text": "60", "kind": "age", "source": "llm", "label": "age"},
        {"text": "male", "kind": "sex", "source": "llm", "label": "sex"},
        {"text": "back pain", "kind": "symptom", "source": "llm", "label": "symptom"},
    ]
    graph.update_state(
        config,
        {
            "session_id": "dorm-1",
            "session_phase": DORMANT_PHASE,
            "clinical_checklist": checklist,
            "messages": [
                HumanMessage(content="My back is killing me"),
                AIMessage(content="Please go to the emergency department."),
            ],
        },
    )
    out = graph.invoke(
        {"session_id": "dorm-1", "messages": [HumanMessage(content="?")]},
        config,
    )
    assert out["final_response"] == DORMANT_REPLY
    assert out["session_phase"] == DORMANT_PHASE
    labels = {row["label"] for row in out["clinical_checklist"]}
    assert "age" in labels
    assert "sex" in labels


def test_dormant_yes_reenters_reasoning():
    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "dorm-2"}}
    checklist = [
        {"text": "60", "kind": "age", "source": "llm", "label": "age"},
        {"text": "male", "kind": "sex", "source": "llm", "label": "sex"},
        {"text": "back pain", "kind": "symptom", "source": "llm", "label": "symptom"},
    ]
    graph.update_state(
        config,
        {
            "session_id": "dorm-2",
            "session_phase": DORMANT_PHASE,
            "clinical_checklist": checklist,
            "messages": [
                HumanMessage(content="My back is killing me"),
                AIMessage(content=DORMANT_REPLY),
            ],
        },
    )
    out = graph.invoke(
        {"session_id": "dorm-2", "messages": [HumanMessage(content="yes")]},
        config,
    )
    assert out["final_response"] != DORMANT_REPLY
    labels = {row["label"] for row in out["clinical_checklist"]}
    assert "age" in labels
    assert "sex" in labels


def test_merge_does_not_wipe_checklist_or_extraction_history():
    existing = {
        "session_id": "s1",
        "clinical_checklist": [
            {"text": "60", "kind": "age", "source": "llm", "label": "age"},
        ],
        "extraction_history": [
            {"turn_index": 1, "user_message": "back pain"},
            {"turn_index": 8, "user_message": "ice"},
        ],
    }
    merged = merge_session_fields(
        existing,
        {
            "clinical_checklist": [],
            "extraction_history": [{"turn_index": 1, "user_message": "?"}],
        },
    )
    assert merged["clinical_checklist"][0]["text"] == "60"
    assert len(merged["extraction_history"]) == 3
    assert merged["extraction_history"][-1]["user_message"] == "?"
    assert merged["extraction_history"][1]["user_message"] == "ice"


def test_merge_does_not_replace_turn1_with_different_user_message():
    existing = {
        "session_id": "s1",
        "extraction_history": [{"turn_index": 1, "user_message": "65"}],
    }
    merged = merge_session_fields(
        existing,
        {"extraction_history": [{"turn_index": 1, "user_message": "burning"}]},
    )
    assert len(merged["extraction_history"]) == 2
    assert merged["extraction_history"][0]["user_message"] == "65"
    assert merged["extraction_history"][1]["user_message"] == "burning"
    assert merged["extraction_history"][1]["turn_index"] == 2


def test_merge_replaces_same_turn1_user_message():
    existing = {
        "session_id": "s1",
        "extraction_history": [
            {"turn_index": 1, "user_message": "65", "status": "old"}
        ],
    }
    merged = merge_session_fields(
        existing,
        {
            "extraction_history": [
                {"turn_index": 1, "user_message": "65", "status": "new"}
            ]
        },
    )
    assert len(merged["extraction_history"]) == 1
    assert merged["extraction_history"][0]["status"] == "new"


def test_append_orchestrator_does_not_replace_different_slot_on_turn1():
    existing = {
        "session_id": "s1",
        "orchestrator_history": [
            {"turn_index": 1, "slots_being_asked": ["sex"], "question_mode": True}
        ],
    }
    merged = merge_session_fields(
        existing,
        {
            "orchestrator": {
                "turn_index": 1,
                "slots_being_asked": ["symptom_quality"],
                "question_mode": True,
            }
        },
    )
    assert len(merged["orchestrator_history"]) == 2
    assert merged["orchestrator_history"][0]["slots_being_asked"] == ["sex"]
    assert merged["orchestrator_history"][1]["slots_being_asked"] == ["symptom_quality"]
    assert merged["orchestrator_history"][1]["turn_index"] == 2


def test_empty_checkpointer_resumes_dormant_from_session_json():
    from fastapi.testclient import TestClient

    from app.main import app
    from app.orchestrator.dormant import DORMANT_REPLY as REPLY

    sid = "admin_resume"
    save_session(
        sid,
        clinical_checklist=[
            {"text": "60", "kind": "age", "source": "llm", "label": "age"},
            {"text": "male", "kind": "sex", "source": "llm", "label": "sex"},
        ],
        session_phase=DORMANT_PHASE,
        messages=[
            {"role": "user", "content": "My back is killing me"},
            {"role": "assistant", "content": "Please go to the emergency department."},
        ],
        extraction_history=[{"turn_index": 8, "user_message": "ice"}],
        orchestrator={
            "turn_index": 8,
            "question_mode": False,
            "questions_asked": 7,
            "coverage_ready": True,
            "session_phase": DORMANT_PHASE,
        },
    )
    client = TestClient(app)
    resp = client.post("/api/v1/chat", json={"session_id": sid, "message": "?"})
    assert resp.status_code == 200
    assert resp.json()["response"] == REPLY
    stored = load_session(sid)
    assert stored is not None
    assert any(row.get("text") == "60" for row in stored["clinical_checklist"])
    assert stored["session_phase"] == DORMANT_PHASE


_CHECKLIST = [
    {"text": "60", "kind": "age", "source": "llm", "label": "age"},
    {"text": "male", "kind": "sex", "source": "llm", "label": "sex"},
    {"text": "back pain", "kind": "symptom", "source": "llm", "label": "symptom"},
]


def test_canned_dormant_hides_seeded_graph_and_skips_disposition_append():
    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "dorm-graph-1"}}
    graph.update_state(
        config,
        {
            "session_id": "dorm-graph-1",
            "session_phase": DORMANT_PHASE,
            "clinical_checklist": _CHECKLIST,
            "graph_traversal": {"trace_id": "keep-disp"},
            "matched_factors": ["Recent trauma"],
            "candidate_conditions": ["Fracture"],
            "traversed_chunk_ids": ["c1"],
            "factor_matching_audit": {"summary": {}},
            "messages": [
                HumanMessage(content="My back is killing me"),
                AIMessage(content="Please go to the emergency department."),
            ],
        },
    )
    out = graph.invoke(
        {"session_id": "dorm-graph-1", "messages": [HumanMessage(content="?")]},
        config,
    )
    assert out["final_response"] == DORMANT_REPLY
    assert out.get("canned_dormant") is True
    assert exposed_chat_graph(out) is None
    assert build_disposition_record(out, turn_index=2) is None

    existing = {
        "session_id": "dorm-graph-1",
        "orchestrator_history": [
            {
                "turn_index": 1,
                "question_mode": False,
                "session_phase": DORMANT_PHASE,
                "coverage_ready": True,
            }
        ],
        "disposition_history": [
            {"turn_index": 1, "final_response": "Please go to the emergency department."}
        ],
    }
    turn_index = user_message_count(transcript_from_messages(out["messages"]))
    assert turn_index == 2
    merged = merge_session_fields(
        existing,
        {
            "orchestrator": build_orchestrator_snapshot(out, turn_index=turn_index),
            "disposition": build_disposition_record(out, turn_index=turn_index),
        },
    )
    assert len(merged["disposition_history"]) == 1
    assert len(merged["orchestrator_history"]) == 2
    assert merged["orchestrator_history"][0]["coverage_ready"] is True


def test_generator_failure_stays_in_intake_and_retries(monkeypatch):
    from app.services.amie_kg import analyzer as analyzer_mod
    from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT

    monkeypatch.setattr(analyzer_mod, "generate_from_messages", lambda *a, **kw: "")

    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "gen-fail-1"}}
    first = graph.invoke(
        {
            "session_id": "gen-fail-1",
            "messages": [HumanMessage(content="low back pain for a week")],
        },
        config,
    )
    assert (first.get("session_phase") or INTAKE_PHASE) == INTAKE_PHASE
    assert first["escalated"] is False
    assert first["generator_failed"] is True
    assert first["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT

    second = graph.invoke(
        {
            "session_id": "gen-fail-1",
            "messages": [HumanMessage(content="ok try again")],
        },
        config,
    )
    assert second["final_response"] != DORMANT_REPLY
    assert (second.get("session_phase") or INTAKE_PHASE) == INTAKE_PHASE


def test_risk_turn_after_question_keeps_prior_orchestrator_row():
    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "risk-idx-1"}}
    graph.update_state(
        config,
        {
            "session_id": "risk-idx-1",
            "session_phase": INTAKE_PHASE,
            "clinical_checklist": _CHECKLIST,
            "extraction_history": [{"turn_index": 1, "user_message": "back pain"}],
            "messages": [
                HumanMessage(content="back pain"),
                AIMessage(content="How old are you?"),
            ],
            "questions_asked": 1,
        },
    )
    out = graph.invoke(
        {
            "session_id": "risk-idx-1",
            "messages": [HumanMessage(content="I have chest pain and cannot breathe.")],
        },
        config,
    )
    assert out["escalated"] is True
    turn_index = user_message_count(transcript_from_messages(out["messages"]))
    assert turn_index == 2
    existing = {
        "session_id": "risk-idx-1",
        "orchestrator_history": [
            {"turn_index": 1, "question_mode": True, "question_reason": "template_fallback:age"}
        ],
        "disposition_history": [],
    }
    merged = merge_session_fields(
        existing,
        {
            "orchestrator": build_orchestrator_snapshot(out, turn_index=turn_index),
            "disposition": build_disposition_record(out, turn_index=turn_index),
        },
    )
    assert len(merged["orchestrator_history"]) == 2
    assert merged["orchestrator_history"][0]["question_mode"] is True
    assert merged["orchestrator_history"][1]["escalated"] is True


def test_resume_values_restore_asked_factor_and_park_slot():
    patch = resume_values_from_session(
        {
            "session_id": "s-resume-factor",
            "clinical_checklist": _CHECKLIST,
            "session_phase": INTAKE_PHASE,
            "orchestrator": {
                "asked_factors": ["Saddle anaesthesia"],
                "slots_being_asked": ["palliative"],
                "questions_asked": 3,
            },
            "messages": [
                {"role": "user", "content": "back pain"},
                {"role": "assistant", "content": "Any numbness in the saddle area?"},
            ],
        }
    )
    assert patch["asked_factors"] == ["Saddle anaesthesia"]
    assert patch["slots_being_asked"] == []


def test_resume_asked_factor_credits_bare_no(monkeypatch):
    import json
    from app.services.amie_kg import analyzer as analyzer_mod
    from app.services.amie_kg import reasoner as reasoner_mod

    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: json.dumps(
            {
                "thought": "bare no",
                "chart_updates": [],
                "factor_updates": [],
                "symptoms_changed": False,
                "patient_question": "",
            }
        ),
    )
    reason_replies = [
        json.dumps(
            {
                "thought": "Ask bladder next.",
                "decision": "ask",
                "target_factors": ["Bladder dysfunction"],
                "target_slots": [],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": ["Saddle anaesthesia"],
                "rationale": "Check bladder.",
                "draft_response": "Have you noticed any changes in bladder control?",
            }
        ),
        json.dumps(
            {
                "critique": "Focused follow-up question.",
                "patient_response": "Have you noticed any changes in bladder control?",
            }
        ),
    ]
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_replies.pop(0))

    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "resume-factor-1"}}
    patch_vals = resume_values_from_session(
        {
            "session_id": "s-resume-factor",
            "clinical_checklist": _CHECKLIST,
            "session_phase": INTAKE_PHASE,
            "orchestrator": {
                "asked_factors": ["Saddle anaesthesia"],
                "slots_being_asked": [],
                "questions_asked": 3,
            },
            "factor_states": {},
            "messages": [
                {"role": "user", "content": "back pain"},
                {"role": "assistant", "content": "Any numbness in the saddle area?"},
            ],
        }
    )
    graph.update_state(config, patch_vals)
    out = graph.invoke(
        {"session_id": "s-resume-factor", "messages": [HumanMessage(content="no")]},
        config,
    )
    assert (out.get("factor_states") or {}).get("Saddle anaesthesia") == "denied"


def test_resume_does_not_infer_dormant_from_generator_failure_stub():
    patch = resume_values_from_session(
        {
            "session_id": "s-fail-resume",
            "clinical_checklist": _CHECKLIST,
            "disposition_history": [
                {
                    "turn_index": 3,
                    "safety_reason": "system_failure:generator_unavailable",
                    "final_response": "I'm temporarily unable to generate a recommendation",
                    "escalated": False,
                }
            ],
        }
    )
    assert patch["session_phase"] == INTAKE_PHASE


def test_dormant_reply_node_returns_static_canned_copy_without_llm():
    from app.orchestrator.nodes import dormant_reply_node

    out = dormant_reply_node({})
    assert out["final_response"] == DORMANT_REPLY
    assert out["draft_response"] == DORMANT_REPLY
    assert out["canned_dormant"] is True
    assert out["session_phase"] == DORMANT_PHASE
    assert out["question_mode"] is False
    assert out["escalated"] is False


def test_is_closing_confirmation_reply_accepts_explicit_denials_and_rejects_substantive():
    accepted = [
        "no",
        "No.",
        "nothing else",
        "No, nothing else.",
        "No, I don't have anything else.",
        "No, I don't have anything else to add.",
        "No, I haven't noticed anything else.",
        "No, I haven't noticed any other symptoms.",
        "No, that's everything, thank you.",
        "I can't think of anything else.",
        "Not that I can think of.",
        "No, I think I've mentioned everything.",
        "That's all.",
    ]
    for text in accepted:
        assert is_closing_confirmation_reply(text) is True, f"Expected True for {text!r}"

    rejected = [
        "",
        "   ",
        "yes",
        "it's worse",
        "I've also been feeling nauseous, vomiting, and light-headed when I stand up suddenly.",
        "I also noticed a decrease in height and smoke 1.5 packs a day.",
        "No, actually I've been feeling dizzy.",
        "No, I don't have anything else except I fainted yesterday.",
        "No, I don't have a fever, diarrhea, or any urinary symptoms.",
    ]
    for text in rejected:
        assert is_closing_confirmation_reply(text) is False, f"Expected False for {text!r}"


def test_detect_symptom_change_and_dormant_reopen_on_vascular_systemic_cues():
    msg = "I've also been feeling nauseous, vomiting, and light-headed when I stand up suddenly."
    assert detect_symptom_change(message=msg) is True
    assert detect_symptom_change(message="I have a pulsating feeling in my abdomen.") is True
    assert detect_symptom_change(message="No nausea, no vomiting, and no dizziness.") is False

    graph = build_chat_graph()
    config = {"configurable": {"thread_id": "dorm-vascular-reopen"}}
    graph.update_state(
        config,
        {
            "session_id": "dorm-vascular-reopen",
            "session_phase": DORMANT_PHASE,
            "clinical_checklist": _CHECKLIST,
            "messages": [
                HumanMessage(content="My back has been aching."),
                AIMessage(content=DORMANT_REPLY),
            ],
        },
    )
    out = graph.invoke(
        {"session_id": "dorm-vascular-reopen", "messages": [HumanMessage(content=msg)]},
        config,
    )
    assert out["final_response"] != DORMANT_REPLY
    assert out["symptoms_changed"] is True
