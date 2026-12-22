"""Unit and integration tests for Workstream 3: clean KG-free ``free_llm`` baseline."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings, settings, validate_retrieval_paths
from app.domains import get_domain_pack, load_ontology_for_pack
from app.orchestrator.dormant import DORMANT_PHASE, DORMANT_REPLY, INTAKE_PHASE
from app.orchestrator.graph import _route_after_preprocess, build_chat_graph
from app.orchestrator.session_resume import resume_values_from_session
from app.services.amie_kg.trace_schemas import AgentTrace
from app.services.free_llm import (
    FREE_LLM_MAX_NEW_TOKENS,
    build_free_llm_messages,
    build_free_llm_schema,
    run_free_llm_turn,
)
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
)
from app.services.generator_backends import (
    GenerationEmptyError,
    GenerationTruncatedError,
)
from app.session_enrichment import build_orchestrator_snapshot
from app.session_store import load_session, save_session


def test_free_llm_schema_with_and_without_conditions():
    assert FREE_LLM_MAX_NEW_TOKENS == DISPOSITION_MAX_NEW_TOKENS

    schema = build_free_llm_schema(["CES", "Fracture", "CES", " "])
    assert schema["type"] == "object"
    assert schema["required"] == [
        "decision",
        "patient_response",
        "concluded_condition",
        "triage_level",
    ]
    assert schema["properties"]["decision"]["enum"] == ["ask", "advise"]
    assert schema["properties"]["concluded_condition"]["enum"] == ["CES", "Fracture", ""]
    assert schema["properties"]["triage_level"]["enum"] == [
        "routine_care",
        "urgent_care",
        "emergency_care",
        "none",
    ]

    empty_schema = build_free_llm_schema([])
    assert empty_schema["properties"]["concluded_condition"] == {"type": "string"}


def test_free_llm_messages_contain_only_system_instruction_contract_and_raw_history():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    state = {
        "messages": [
            HumanMessage(content="My lower back has been aching for two days."),
            AIMessage(content="Does the pain travel into your legs?"),
            HumanMessage(content="No, it stays in my lower back."),
        ],
        "questions_asked": 1,
        # Even if stale KG/RAG keys exist on state, free_llm must ignore them completely.
        "kg_board": {"confirmed_factors": ["Saddle anaesthesia"], "kg_gaps": [{"factor": "Fever"}]},
        "clinical_checklist": [{"text": "Saddle anaesthesia"}],
        "evidence": [{"source": "doc1", "snippet": "secret rag snippet"}],
    }
    msgs = build_free_llm_messages(
        state,
        pack=pack,
        conditions=ontology.conditions,
        max_questions=5,
    )
    assert msgs[0]["role"] == "system"
    sys_text = msgs[0]["content"]
    assert pack.load_system_instruction().strip() in sys_text
    assert "asked=1, max=5, remaining=4" in sys_text
    assert "Saddle anaesthesia" not in sys_text
    assert "secret rag snippet" not in sys_text
    assert "KG BOARD" not in sys_text.upper()
    assert "CLINICAL REASONING FRAMEWORK" not in sys_text.upper()
    for cond in ontology.conditions:
        assert cond in sys_text

    assert msgs[1:] == [
        {"role": "user", "content": "My lower back has been aching for two days."},
        {"role": "assistant", "content": "Does the pain travel into your legs?"},
        {"role": "user", "content": "No, it stays in my lower back."},
    ]

    # Budget exhaustion injects force-advise instruction and trailing user turn is guaranteed.
    exhausted_state = {
        "messages": [
            HumanMessage(content="Back pain"),
            AIMessage(content="Any fever?"),
        ],
        "message": "No fever.",
        "questions_asked": 5,
    }
    exhausted_msgs = build_free_llm_messages(
        exhausted_state,
        pack=pack,
        conditions=ontology.conditions,
        max_questions=5,
    )
    assert 'MUST choose decision="advise"' in exhausted_msgs[0]["content"]
    assert exhausted_msgs[-1] == {"role": "user", "content": "No fever."}


def test_run_free_llm_turn_ask_and_advise_without_postprocessing():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    ask_payload = json.dumps(
        {
            "decision": "ask",
            "patient_response": "When did your back pain first start?",
            "concluded_condition": "",
            "triage_level": "none",
        }
    )
    ask_state: dict[str, Any] = {
        "session_id": "free-ask-1",
        "messages": [HumanMessage(content="My back hurts.")],
        "message": "My back hurts.",
        "questions_asked": 0,
        "risk_hits": [],
    }
    out_ask = run_free_llm_turn(
        ask_state,
        pack=pack,
        ontology=ontology,
        model=lambda _m: ask_payload,
    )
    assert out_ask["question_mode"] is True
    assert out_ask["questions_asked"] == 1
    assert out_ask["question_reason"] == "free_llm:ask"
    assert out_ask["session_phase"] == INTAKE_PHASE
    assert out_ask["draft_response"] == "When did your back pain first start?"
    assert out_ask["final_response"] == "When did your back pain first start?"
    assert out_ask["generator_failed"] is False
    trace_ask = AgentTrace.model_validate(out_ask["agent_trace"])
    assert trace_ask.mode == "free_llm"
    assert trace_ask.disposition_mode == "free_llm"
    assert trace_ask.stop_reason == "ask"
    assert trace_ask.steps_taken == 1

    # Advise turn: case-insensitive condition canonicalization, NO triage floor clamp
    # (CES + routine_care stays routine_care), NO closing prompt, NO wording repair.
    advise_payload = json.dumps(
        {
            "decision": "advise",
            "patient_response": "Please follow up with your doctor routinely.",
            "concluded_condition": "ces",
            "triage_level": "routine_care",
        }
    )
    advise_state: dict[str, Any] = {
        "session_id": "free-advise-1",
        "messages": [HumanMessage(content="It started yesterday.")],
        "message": "It started yesterday.",
        "questions_asked": 1,
        "risk_hits": [],
    }
    out_adv = run_free_llm_turn(
        advise_state,
        pack=pack,
        ontology=ontology,
        model=lambda _m: advise_payload,
    )
    assert out_adv["question_mode"] is False
    assert out_adv["question_reason"] == "free_llm:advise"
    assert out_adv["session_phase"] == DORMANT_PHASE
    assert out_adv["closing_prompt"] is False
    assert out_adv["final_response"] == "Please follow up with your doctor routinely."
    assert out_adv["disposition_brief"] == {
        "inference_mode": "free_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "routine_care",
        "triage_level": "routine_care",
        "graph_minimum_triage_level": "",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
    }
    trace_adv = AgentTrace.model_validate(out_adv["agent_trace"])
    assert trace_adv.mode == "free_llm"
    assert trace_adv.concluded_condition == "CES"
    assert trace_adv.final_triage_level == "routine_care"
    assert trace_adv.agent_triage_level == "routine_care"
    assert trace_adv.graph_minimum_triage_level == ""
    assert trace_adv.triage_escalated_by_agent is False


@pytest.mark.parametrize(
    "first_reply",
    [
        "not json at all",
        json.dumps(
            {
                "decision": "ask",
                "patient_response": "   ",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "decision": "bogus",
                "patient_response": "Hi",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "decision": "advise",
                "patient_response": "See a doctor.",
                "concluded_condition": "Made Up Condition",
                "triage_level": "routine_care",
            }
        ),
        json.dumps(
            {
                "decision": "advise",
                "patient_response": "See a doctor.",
                "concluded_condition": "Fracture",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "decision": "ask",
                "patient_response": "One more question?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
    ],
)
def test_run_free_llm_turn_retries_once_on_invalid_output_or_budget_violation(first_reply: str):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    good_reply = json.dumps(
        {
            "decision": "advise",
            "patient_response": "Please schedule a routine appointment.",
            "concluded_condition": "Fracture",
            "triage_level": "urgent_care",
        }
    )
    replies = [first_reply, good_reply]
    calls: list[list[dict[str, str]]] = []

    def fake_model(msgs):
        calls.append(msgs)
        return replies[len(calls) - 1]

    state: dict[str, Any] = {
        "session_id": "free-retry",
        "messages": [HumanMessage(content="Back hurts")],
        "message": "Back hurts",
        "questions_asked": 10,
        "max_questions": 10,
        "risk_hits": [],
    }
    out = run_free_llm_turn(state, pack=pack, ontology=ontology, model=fake_model)
    assert len(calls) == 2
    assert out["generator_failed"] is False
    assert out["disposition_brief"]["primary_condition"] == "Fracture"
    assert out["disposition_brief"]["triage_level"] == "urgent_care"
    assert "free_llm_retry" in out["agent_trace"]["notes"]


def test_run_free_llm_turn_retries_on_truncated_and_fails_closed_after_retry():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # First attempt truncated -> second succeeds
    calls = 0

    def truncated_then_ok(_msgs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise GenerationTruncatedError("truncated", finish_reason="MAX_TOKENS")
        return json.dumps(
            {
                "decision": "ask",
                "patient_response": "How severe is your pain?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        )

    out_ok = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back pain")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=truncated_then_ok,
    )
    assert calls == 2
    assert out_ok["generator_failed"] is False
    assert "free_llm_retry" in out_ok["agent_trace"]["notes"]

    # Both attempts fail -> fail closed identically to AMIE
    def always_empty(_msgs):
        raise GenerationEmptyError("empty")

    out_fail = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back pain")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=always_empty,
    )
    assert out_fail["generator_failed"] is True
    assert out_fail["generator_failure_kind"] == "free_llm_failed"
    assert out_fail["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert out_fail["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out_fail["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out_fail["session_phase"] == INTAKE_PHASE
    assert out_fail["question_mode"] is False
    trace = AgentTrace.model_validate(out_fail["agent_trace"])
    assert trace.mode == "free_llm"
    assert trace.status == "error"
    assert trace.stop_reason == "free_llm_failed"
    assert "free_llm_retry" in trace.notes

    # Generic LLM exception -> fail closed immediately
    def boom(_msgs):
        raise RuntimeError("upstream_500")

    out_exc = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back pain")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=None,
        model=boom,
    )
    assert out_exc["generator_failed"] is True
    assert out_exc["generator_failure_kind"] == "free_llm_failed"
    assert out_exc["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT

    # Persistent malformed JSON on both attempts -> fail closed cleanly
    bad_calls = 0

    def always_malformed(_msgs):
        nonlocal bad_calls
        bad_calls += 1
        return "not valid json {{"

    out_malformed = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back pain")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=always_malformed,
    )
    assert bad_calls == 2
    assert out_malformed["generator_failed"] is True
    assert out_malformed["generator_failure_kind"] == "free_llm_failed"
    assert out_malformed["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert out_malformed["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out_malformed["session_phase"] == INTAKE_PHASE
    trace_bad = AgentTrace.model_validate(out_malformed["agent_trace"])
    assert trace_bad.status == "error"
    assert trace_bad.steps_taken == 2
    assert "free_llm_retry" in trace_bad.notes
    assert any("malformed_json" in n for n in trace_bad.notes)

    # Persistent ask after max_questions exhausted -> fail closed cleanly
    ask_calls = 0

    def always_ask(_msgs):
        nonlocal ask_calls
        ask_calls += 1
        return json.dumps(
            {
                "decision": "ask",
                "patient_response": "Another question?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        )

    out_budget_fail = run_free_llm_turn(
        {
            "messages": [HumanMessage(content="Back pain")],
            "questions_asked": 3,
            "max_questions": 3,
            "risk_hits": [],
        },
        pack=pack,
        ontology=ontology,
        model=always_ask,
    )
    assert ask_calls == 2
    assert out_budget_fail["generator_failed"] is True
    assert out_budget_fail["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert any("force_advise_violation" in n for n in out_budget_fail["agent_trace"]["notes"])


def test_run_free_llm_turn_works_with_ontology_none():
    pack = get_domain_pack()
    reply = json.dumps(
        {
            "decision": "advise",
            "patient_response": "Please see your primary care doctor.",
            "concluded_condition": "Mechanical low back pain",
            "triage_level": "routine_care",
        }
    )
    out = run_free_llm_turn(
        {"messages": [HumanMessage(content="Mild back ache")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=None,
        model=lambda _m: reply,
    )
    assert out["generator_failed"] is False
    assert out["disposition_brief"]["primary_condition"] == "Mechanical low back pain"
    assert out["disposition_brief"]["triage_level"] == "routine_care"


def test_graph_routing_free_llm_e2e_hard_risk_and_zero_kg_calls(monkeypatch: pytest.MonkeyPatch):
    assert _route_after_preprocess({"disposition_mode": "free_llm", "risk_hits": []}) == "free_llm_reply"
    assert _route_after_preprocess({"disposition_mode": "free_llm", "risk_hits": ["cauda_equina"]}) == "policy_gate"
    assert (
        _route_after_preprocess(
            {"disposition_mode": "free_llm", "session_phase": DORMANT_PHASE, "symptoms_changed": False, "risk_hits": []}
        )
        == "dormant_reply"
    )

    # Ensure AMIE / KG / RAG nodes are never touched in free_llm mode.
    import app.orchestrator.nodes as nodes_mod
    import app.services.free_llm as free_llm_mod

    def forbidden(*_a, **_k):
        raise AssertionError("KG/AMIE node should never execute in free_llm mode")

    monkeypatch.setattr(nodes_mod, "analyze_and_ground_turn", forbidden)
    monkeypatch.setattr(nodes_mod, "build_kg_board", forbidden)
    monkeypatch.setattr(nodes_mod, "reason_and_reply", forbidden)

    scripted = [
        json.dumps(
            {
                "decision": "ask",
                "patient_response": "How long have you had this pain?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "decision": "advise",
                "patient_response": "Please see your doctor for routine evaluation.",
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "routine_care",
            }
        ),
    ]
    call_count = 0

    def fake_gen(messages, **_kwargs):
        nonlocal call_count
        call_count += 1
        assert messages[0]["role"] == "system"
        return scripted[call_count - 1]

    monkeypatch.setattr(free_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    cfg = {"configurable": {"thread_id": "free-e2e-1"}}

    # Turn 1: ask
    s1 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="My lower back hurts.")],
            "requested_disposition_mode": "free_llm",
        },
        cfg,
    )
    assert s1["disposition_mode"] == "free_llm"
    assert s1["question_mode"] is True
    assert s1["questions_asked"] == 1
    assert s1["final_response"] == "How long have you had this pain?"
    assert s1["session_phase"] == INTAKE_PHASE

    # Turn 2: advise
    s2 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="About three days after gardening.")],
        },
        cfg,
    )
    assert s2["disposition_mode"] == "free_llm"
    assert s2["question_mode"] is False
    assert s2["session_phase"] == DORMANT_PHASE
    assert s2["disposition_brief"]["inference_mode"] == "free_llm"
    assert s2["disposition_brief"]["primary_condition"] == "Non-specific Mechanical Cause"
    assert s2["disposition_brief"]["triage_level"] == "routine_care"
    assert call_count == 2

    # Turn 3: dormant canned reply (0 extra LLM calls)
    s3 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="Thanks!")],
        },
        cfg,
    )
    assert s3["canned_dormant"] is True
    assert s3["final_response"] == DORMANT_REPLY
    assert call_count == 2

    # Hard-risk short-circuit in free_llm mode (0 LLM calls)
    cfg_risk = {"configurable": {"thread_id": "free-risk-1"}}
    s_risk = graph.invoke(
        {
            "session_id": "free-risk-1",
            "messages": [HumanMessage(content="I have severe chest pain and can't breathe.")],
            "requested_disposition_mode": "free_llm",
        },
        cfg_risk,
    )
    assert s_risk["escalated"] is True
    assert s_risk["risk_hits"]
    assert call_count == 2


def test_validate_retrieval_paths_allows_free_llm_with_both_disabled(monkeypatch: pytest.MonkeyPatch):
    from app import config as config_mod

    monkeypatch.setattr(
        config_mod,
        "settings",
        Settings(rag_load=False, graphrag_load=False, disposition_mode="free_llm"),
    )
    validate_retrieval_paths()  # Must not raise

    monkeypatch.setattr(
        config_mod,
        "settings",
        Settings(rag_load=False, graphrag_load=False, disposition_mode="llm"),
    )
    with pytest.raises(ValueError, match="TRI_BACK_RAG"):
        validate_retrieval_paths()


def test_session_save_and_resume_preserves_free_llm(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "disposition_mode", "llm")

    state = {
        "session_id": "free-resume-1",
        "disposition_mode": "free_llm",
        "question_mode": True,
        "questions_asked": 2,
        "session_phase": INTAKE_PHASE,
        "clinical_checklist": [{"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}],
        "coverage": {},
    }
    snap = build_orchestrator_snapshot(state, turn_index=2)
    assert snap["disposition_mode"] == "free_llm"

    save_session(
        "free-resume-1",
        clinical_checklist=state["clinical_checklist"],
        orchestrator=snap,
        session_phase=INTAKE_PHASE,
    )
    loaded = load_session("free-resume-1")
    assert loaded is not None
    resumed = resume_values_from_session(loaded)
    assert resumed["disposition_mode"] == "free_llm"
    assert resumed["questions_asked"] == 2


def test_chat_endpoint_skips_graph_gate_for_free_llm_when_graphrag_off(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "allow_open_api", True)
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "disposition_mode", "free_llm")
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (False, "graph missing"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    monkeypatch.setattr(
        free_llm_mod,
        "generate_from_messages",
        lambda _msgs, **_kw: json.dumps(
            {
                "decision": "advise",
                "patient_response": "Please go to urgent care today.",
                "concluded_condition": "Infection",
                "triage_level": "urgent_care",
            }
        ),
    )

    client = TestClient(main_mod.app)
    resp = client.post(
        "/api/v1/chat",
        json={
            "session_id": "api-free-1",
            "message": "I have back pain and a fever.",
            "disposition_mode": "free_llm",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["disposition_mode"] == "free_llm"
    assert body["disposition_turn"] is True
    assert body["primary_condition"] == "Infection"
    assert body["triage_level"] == "urgent_care"
    assert body["graph_minimum_triage_level"] == ""
    assert body["agent_triage_level"] == "urgent_care"
    assert body["question_reason"] == "free_llm:advise"
