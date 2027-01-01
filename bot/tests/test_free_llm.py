"""Unit and integration tests for KG-free ``free_llm`` baseline with shared clinical rails."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings, settings, validate_retrieval_paths
from app.domains import get_domain_pack, load_ontology_for_pack
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.orchestrator.closing_prompt import CLOSING_PROMPT_TEXT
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
from app.session_enrichment import (
    build_orchestrator_snapshot,
    extract_bot_turn_interventions,
)
from app.session_store import load_session, save_session


def test_free_llm_schema_with_and_without_conditions():
    assert FREE_LLM_MAX_NEW_TOKENS == DISPOSITION_MAX_NEW_TOKENS

    schema = build_free_llm_schema(["CES", "Fracture", "CES", " "])
    assert schema["type"] == "object"
    assert list(schema["properties"].keys())[0] == "thought"
    assert schema["properties"]["thought"] == {"type": "string"}
    assert schema["required"] == [
        "thought",
        "decision",
        "patient_response",
        "concluded_condition",
        "triage_level",
    ]
    assert schema["properties"]["decision"]["enum"] == ["ask", "advise"]
    assert schema["properties"]["concluded_condition"] == {"type": "string"}
    assert "enum" not in schema["properties"]["concluded_condition"]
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
    assert '"thought"' in sys_text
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


def test_run_free_llm_turn_single_call_ask_and_direct_advise_when_toggles_off():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    ask_calls = 0

    def ask_model(_m):
        nonlocal ask_calls
        ask_calls += 1
        return json.dumps(
            {
                "thought": "Localized back pain needs onset timing before deciding urgency.",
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
        model=ask_model,
    )
    assert ask_calls == 1
    assert out_ask["question_mode"] is True
    assert out_ask["questions_asked"] == 1
    assert out_ask["question_reason"] == "free_llm:ask"
    assert out_ask["session_phase"] == INTAKE_PHASE
    assert out_ask["draft_response"] == "When did your back pain first start?"
    assert out_ask["final_response"] == "When did your back pain first start?"
    assert out_ask["generator_failed"] is False
    assert out_ask["wording_check"]["passed"] is True
    assert out_ask["wording_check"]["repair_attempts"] == 0
    assert out_ask["reasoning_steps"] == [
        {
            "title": "Decision",
            "summary": "Localized back pain needs onset timing before deciding urgency.",
        }
    ]
    trace_ask = AgentTrace.model_validate(out_ask["agent_trace"])
    assert trace_ask.mode == "free_llm"
    assert trace_ask.disposition_mode == "free_llm"
    assert trace_ask.stop_reason == "ask"
    assert trace_ask.steps_taken == 1
    assert trace_ask.steps[0].status == "decide"
    assert trace_ask.steps[0].thought == "Localized back pain needs onset timing before deciding urgency."
    assert trace_ask.out_of_ontology_events == []
    snap_ask = build_orchestrator_snapshot(out_ask, turn_index=1)
    assert snap_ask["decide_thought"] == "Localized back pain needs onset timing before deciding urgency."
    assert snap_ask["agent_trace"]["decide_thought"] == (
        "Localized back pain needs onset timing before deciding urgency."
    )

    # Advise turn with closing_prompt=False and triage_floor_clamp=False:
    # single LLM call, case-insensitive canonicalization, bypass logged as ablation.
    adv_calls = 0

    def adv_model(_m):
        nonlocal adv_calls
        adv_calls += 1
        return json.dumps(
            {
                "thought": "Evaluating reported symptoms; recommending follow-up care with safety-netting.",
                "decision": "advise",
                "patient_response": (
                    "Based on your back pain, please arrange routine care with your doctor. "
                    "If you develop leg weakness, go to the emergency department."
                ),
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
        "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": False},
    }
    out_adv = run_free_llm_turn(
        advise_state,
        pack=pack,
        ontology=ontology,
        model=adv_model,
    )
    assert adv_calls == 1
    assert out_adv["question_mode"] is False
    assert out_adv["question_reason"] == "free_llm:advise"
    assert out_adv["session_phase"] == DORMANT_PHASE
    assert out_adv["closing_prompt"] is False
    assert out_adv["disposition_brief"] == {
        "inference_mode": "free_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "routine_care",
        "triage_level": "routine_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
        "agent_triage_reason": (
            "Evaluating reported symptoms; recommending follow-up care with safety-netting."
        ),
    }
    assert out_adv["reasoning_steps"] == [
        {
            "title": "Decision",
            "summary": (
                "Evaluating reported symptoms; recommending follow-up care with safety-netting."
            ),
        }
    ]
    trace_adv = AgentTrace.model_validate(out_adv["agent_trace"])
    assert trace_adv.mode == "free_llm"
    assert trace_adv.concluded_condition == "CES"
    assert trace_adv.final_triage_level == "routine_care"
    assert trace_adv.agent_triage_level == "routine_care"
    assert trace_adv.graph_minimum_triage_level == "emergency_care"
    assert trace_adv.triage_escalated_by_agent is False
    assert trace_adv.agent_below_floor_clamped is False
    assert trace_adv.agent_triage_reason == (
        "Evaluating reported symptoms; recommending follow-up care with safety-netting."
    )
    assert "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care" in trace_adv.notes


def test_run_free_llm_triage_floor_clamp_triggers_wording_repair_and_interventions():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # Model proposes CES + routine_care with routine_care wording.
    # Floor clamp raises to emergency_care -> wording check detects mismatch ->
    # 1 targeted repair call rewrites reply to emergency care wording.
    replies = [
        json.dumps(
            {
                "thought": "Back pain and saddle numbness raise concern for cauda equina compression.",
                "decision": "advise",
                "patient_response": "Please schedule routine care with your doctor.",
                "concluded_condition": "CES",
                "triage_level": "routine_care",
            }
        ),
        json.dumps(
            {
                "patient_response": (
                    "Because these symptoms can be serious, please go to the "
                    "emergency department immediately."
                )
            }
        ),
    ]
    calls: list[list[dict[str, str]]] = []

    def fake_model(msgs):
        calls.append(msgs)
        return replies[len(calls) - 1]

    state: dict[str, Any] = {
        "session_id": "free-clamp-repair",
        "disposition_mode": "free_llm",
        "messages": [HumanMessage(content="Back pain and saddle numbness.")],
        "message": "Back pain and saddle numbness.",
        "questions_asked": 2,
        "risk_hits": [],
        "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": True},
    }
    out = run_free_llm_turn(state, pack=pack, ontology=ontology, model=fake_model)

    assert len(calls) == 2
    assert "emergency_care" in calls[1][-1]["content"]
    assert out["generator_failed"] is False
    assert out["session_phase"] == DORMANT_PHASE
    assert "emergency department immediately" in out["final_response"]
    assert out["disposition_brief"] == {
        "inference_mode": "free_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "emergency_care",
        "triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": True,
        "agent_triage_reason": "Back pain and saddle numbness raise concern for cauda equina compression.",
    }
    assert out["wording_check"]["passed"] is True
    assert out["wording_check"]["status"] == "recovered_after_repair"
    assert out["wording_check"]["repair_attempts"] == 1
    assert out["wording_check"]["initial_failures"]
    assert out["wording_check"]["final_failures"] == []

    trace = AgentTrace.model_validate(out["agent_trace"])
    assert trace.status == "recovered_after_repair"
    assert trace.agent_below_floor_clamped is True
    assert trace.graph_minimum_triage_level == "emergency_care"
    assert trace.agent_triage_level == "routine_care"
    assert trace.final_triage_level == "emergency_care"
    assert "rail_override:triage_floor_clamped:routine_care->emergency_care" in trace.notes
    assert "step3_wording_repair:1" in trace.notes
    assert any(n.startswith("wording_failed:") for n in trace.notes)

    interventions = extract_bot_turn_interventions(out, turn_index=1)
    assert "triage_floor_clamped" in interventions
    assert "step3_wording_repair" in interventions


def test_run_free_llm_closing_prompt_offer_confirm_zero_calls_and_reopen_on_new_symptom():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # Turn 1: advise CES at routine_care -> clamped to emergency_care ->
    # intercepted by closing_prompt BEFORE wording repair (only 1 LLM call!).
    # Stale pre-clamp draft is cleared and rail_override_note is stored.
    stale_pre_clamp = "SENTINEL_FREE_STALE_ROUTINE: Please schedule routine care with your doctor."
    t1_calls = 0

    def model_t1(_msgs):
        nonlocal t1_calls
        t1_calls += 1
        return json.dumps(
            {
                "thought": "Severe back pain with leg numbness requires prompt neurological evaluation.",
                "decision": "advise",
                "patient_response": stale_pre_clamp,
                "concluded_condition": "CES",
                "triage_level": "routine_care",
            }
        )

    state: dict[str, Any] = {
        "session_id": "free-closing-1",
        "disposition_mode": "free_llm",
        "messages": [HumanMessage(content="Severe back pain and leg numbness.")],
        "message": "Severe back pain and leg numbness.",
        "questions_asked": 2,
        "risk_hits": [],
        "ablation_toggles": {"closing_prompt": True, "triage_floor_clamp": True},
    }
    out1 = run_free_llm_turn(state, pack=pack, ontology=ontology, model=model_t1)
    assert t1_calls == 1  # No wording repair call spent before closing prompt!
    assert out1["closing_prompt"] is True
    assert out1["awaiting_closing_symptoms"] is True
    assert out1["final_response"] == CLOSING_PROMPT_TEXT
    assert out1["session_phase"] == INTAKE_PHASE
    assert out1["questions_asked"] == 2  # NOT incremented
    assert out1.get("disposition_brief") is None
    assert out1["reasoning_steps"] == []
    assert out1["pending_disposition"]["concluded_condition"] == "CES"
    assert out1["pending_disposition"]["triage_level"] == "emergency_care"
    assert out1["pending_disposition"]["agent_triage_level"] == "routine_care"
    assert out1["pending_disposition"]["agent_below_floor_clamped"] is True
    assert out1["pending_disposition"]["thought"] == (
        "Severe back pain with leg numbness requires prompt neurological evaluation."
    )
    assert out1["pending_disposition"]["draft_response"] == ""
    assert "emergency_care" in out1["pending_disposition"]["rail_override_note"]
    t1_trace = AgentTrace.model_validate(out1["agent_trace"])
    assert t1_trace.status == "ok"
    assert t1_trace.stop_reason == "closing_prompt"
    assert t1_trace.steps_taken == 1
    assert t1_trace.agent_triage_reason == (
        "Severe back pain with leg numbness requires prompt neurological evaluation."
    )
    assert "closing_prompt:offered" in t1_trace.notes
    assert "rail_override:triage_floor_clamped:routine_care->emergency_care" in t1_trace.notes

    # Turn 2A: patient says "no" -> fast-path repairs the cleared clamped draft
    # with 1 targeted call (never leaking stale pre-clamp routine-care prose).
    confirm_state = dict(out1)
    confirm_state["closing_prompt"] = False
    confirm_state["closing_prompt_offered"] = True
    confirm_state["symptoms_changed"] = False
    confirm_state["message"] = "no"
    confirm_state["messages"] = [
        *out1["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="no"),
    ]
    t2_calls: list[list[dict[str, str]]] = []

    def repair_model_t2(msgs):
        t2_calls.append(msgs)
        return json.dumps(
            {
                "patient_response": (
                    "Please go to the emergency department right away for evaluation."
                )
            }
        )

    out2 = run_free_llm_turn(
        confirm_state, pack=pack, ontology=ontology, model=repair_model_t2
    )
    assert len(t2_calls) == 1
    t2_prompt_blob = "\n".join(m["content"] for m in t2_calls[0])
    assert "SENTINEL_FREE_STALE_ROUTINE" not in t2_prompt_blob
    assert "RAIL OVERRIDE" in t2_prompt_blob
    assert "emergency_care" in t2_prompt_blob
    assert out2["closing_prompt"] is False
    assert out2["awaiting_closing_symptoms"] is False
    assert out2.get("pending_disposition") is None
    assert out2["session_phase"] == DORMANT_PHASE
    assert out2["final_response"] == (
        "Please go to the emergency department right away for evaluation."
    )
    assert out2["disposition_brief"] == {
        "inference_mode": "free_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "emergency_care",
        "triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": True,
        "agent_triage_reason": (
            "Severe back pain with leg numbness requires prompt neurological evaluation."
        ),
    }
    assert out2["reasoning_steps"] == [
        {
            "title": "Decision",
            "summary": "Severe back pain with leg numbness requires prompt neurological evaluation.",
        }
    ]
    t2_trace = AgentTrace.model_validate(out2["agent_trace"])
    assert t2_trace.steps_taken == 1
    assert t2_trace.status == "recovered_after_repair"
    assert t2_trace.steps[0].status == "decide"
    assert t2_trace.steps[0].thought == (
        "Severe back pain with leg numbness requires prompt neurological evaluation."
    )
    assert t2_trace.agent_triage_reason == (
        "Severe back pain with leg numbness requires prompt neurological evaluation."
    )
    assert "closing_prompt:locked_pending" in t2_trace.notes
    assert t2_trace.agent_below_floor_clamped is True
    assert "triage_floor_clamped" in extract_bot_turn_interventions(out2, turn_index=2)
    assert "step3_wording_repair" in extract_bot_turn_interventions(out2, turn_index=2)
    snap_t2 = build_orchestrator_snapshot(out2, turn_index=2)
    assert snap_t2["decide_thought"] == (
        "Severe back pain with leg numbness requires prompt neurological evaluation."
    )

    # Turn 2B: patient adds a new symptom (symptoms_changed=True) -> clears pending close and re-evaluates
    reopen_state = dict(out1)
    reopen_state["closing_prompt"] = False
    reopen_state["closing_prompt_offered"] = True
    reopen_state["symptoms_changed"] = True
    reopen_state["message"] = "Actually I also started having a high fever."
    reopen_state["messages"] = [
        *out1["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="Actually I also started having a high fever."),
    ]
    reopen_calls = 0

    def model_reopen(_msgs):
        nonlocal reopen_calls
        reopen_calls += 1
        return json.dumps(
            {
                "thought": "New high fever with back pain points toward spinal infection needing same-day care.",
                "decision": "advise",
                "patient_response": (
                    "Given your fever and back pain, please visit an urgent care clinic today. "
                    "If you develop leg weakness, go to the emergency department."
                ),
                "concluded_condition": "Infection",
                "triage_level": "urgent_care",
            }
        )

    out_reopen = run_free_llm_turn(
        reopen_state, pack=pack, ontology=ontology, model=model_reopen
    )
    assert reopen_calls == 1
    assert out_reopen.get("pending_disposition") is None
    assert out_reopen["awaiting_closing_symptoms"] is False
    assert out_reopen["closing_prompt"] is False
    assert out_reopen["session_phase"] == DORMANT_PHASE
    assert out_reopen["disposition_brief"]["primary_condition"] == "Infection"
    assert out_reopen["disposition_brief"]["triage_level"] == "urgent_care"


def test_run_free_llm_wording_repair_on_ask_and_fail_closed_when_exhausted(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    monkeypatch.setattr(settings, "route_max_repair_calls", 1)

    # Ask turn with banned abbreviation "CES" and care advice -> repaired on attempt 1
    ask_replies = [
        json.dumps(
            {
                "thought": "Need onset timing and numbness screening before triage.",
                "decision": "ask",
                "patient_response": "Could this be CES? Please visit urgent care today and tell me when it started.",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "patient_response": "When did your back pain start, and have you had any numbness?"
            }
        ),
    ]
    n_ask = 0

    def fake_ask(_msgs):
        nonlocal n_ask
        n_ask += 1
        return ask_replies[n_ask - 1]

    out_ask = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back hurts")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=fake_ask,
    )
    assert n_ask == 2
    assert out_ask["generator_failed"] is False
    assert out_ask["question_mode"] is True
    assert out_ask["final_response"] == "When did your back pain start, and have you had any numbness?"
    assert out_ask["wording_check"]["status"] == "recovered_after_repair"
    assert "step3_wording_repair:1" in out_ask["agent_trace"]["notes"]
    assert "step3_wording_repair" in extract_bot_turn_interventions(out_ask, turn_index=1)

    # Repair still invalid -> fails closed cleanly
    fail_replies = [
        json.dumps(
            {
                "thought": "Presentation raises concern for cauda equina syndrome.",
                "decision": "advise",
                "patient_response": "This looks like CES, maybe take it easy.",
                "concluded_condition": "CES",
                "triage_level": "emergency_care",
            }
        ),
        json.dumps({"patient_response": "Still looks like CES; try routine care."}),
    ]
    n_fail = 0

    def fake_fail(_msgs):
        nonlocal n_fail
        n_fail += 1
        return fail_replies[n_fail - 1]

    out_fail = run_free_llm_turn(
        {
            "messages": [HumanMessage(content="Back pain")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=fake_fail,
    )
    assert n_fail == 2
    assert out_fail["generator_failed"] is True
    assert out_fail["generator_failure_kind"] == "free_llm_wording_failed"
    assert out_fail["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert out_fail["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out_fail["session_phase"] == INTAKE_PHASE
    assert out_fail["wording_check"]["passed"] is False
    trace_fail = AgentTrace.model_validate(out_fail["agent_trace"])
    assert trace_fail.status == "wording_failed"
    assert trace_fail.stop_reason == "free_llm_wording_failed"
    assert "step3_wording_repair:1" in trace_fail.notes
    assert any(n.startswith("repair_failed:") for n in trace_fail.notes)
    interventions = extract_bot_turn_interventions(out_fail, turn_index=1)
    assert "step3_wording_repair" in interventions
    assert "system_failure" in interventions


def test_run_free_llm_records_out_of_ontology_events_on_recovery_and_failure():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # Attempt 1 proposes invalid condition; attempt 2 recovers -> event STILL recorded!
    rec_replies = [
        json.dumps(
            {
                "thought": "Fall with acute back pain suggests possible vertebral injury.",
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Sciatica Syndrome",
                "triage_level": "urgent_care",
            }
        ),
        json.dumps(
            {
                "thought": "Fall with acute back pain raises concern for vertebral fracture.",
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
            }
        ),
    ]
    rec_n = 0

    def model_recover(_msgs):
        nonlocal rec_n
        rec_n += 1
        return rec_replies[rec_n - 1]

    out_rec = run_free_llm_turn(
        {
            "messages": [HumanMessage(content="Fell and hurt back")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=model_recover,
    )
    assert rec_n == 2
    assert out_rec["generator_failed"] is False
    trace_rec = AgentTrace.model_validate(out_rec["agent_trace"])
    assert trace_rec.out_of_ontology_events == [
        {
            "stage": "free_llm_concluded_condition",
            "name": "Sciatica Syndrome",
            "attempt": 1,
        }
    ]
    assert "step2_retry" in extract_bot_turn_interventions(out_rec, turn_index=1)

    # Both attempts propose out-of-ontology names -> both recorded on fail-closed trace
    bad_replies = [
        json.dumps(
            {
                "thought": "Mild non-radiating pain without red flags.",
                "decision": "advise",
                "patient_response": "Please arrange routine care.",
                "concluded_condition": "Invented Condition A",
                "triage_level": "routine_care",
            }
        ),
        json.dumps(
            {
                "thought": "Mild non-radiating pain without red flags.",
                "decision": "advise",
                "patient_response": "Please arrange routine care.",
                "concluded_condition": "Invented Condition B",
                "triage_level": "routine_care",
            }
        ),
    ]
    bad_n = 0

    def model_both_bad(_msgs):
        nonlocal bad_n
        bad_n += 1
        return bad_replies[bad_n - 1]

    out_bad = run_free_llm_turn(
        {
            "messages": [HumanMessage(content="Back pain")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=model_both_bad,
    )
    assert bad_n == 2
    assert out_bad["generator_failed"] is True
    trace_bad = AgentTrace.model_validate(out_bad["agent_trace"])
    assert trace_bad.out_of_ontology_events == [
        {
            "stage": "free_llm_concluded_condition",
            "name": "Invented Condition A",
            "attempt": 1,
        },
        {
            "stage": "free_llm_concluded_condition",
            "name": "Invented Condition B",
            "attempt": 2,
        },
    ]


@pytest.mark.parametrize(
    "first_reply",
    [
        "not json at all",
        json.dumps(
            {
                "thought": "   ",
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
            }
        ),
        json.dumps(
            {
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
            }
        ),
        json.dumps(
            {
                "thought": "Need more history.",
                "decision": "ask",
                "patient_response": "   ",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Unclear decision.",
                "decision": "bogus",
                "patient_response": "Hi",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Considering non-ontology label.",
                "decision": "advise",
                "patient_response": "Please arrange routine care.",
                "concluded_condition": "Made Up Condition",
                "triage_level": "routine_care",
            }
        ),
        json.dumps(
            {
                "thought": "Concern for fracture.",
                "decision": "advise",
                "patient_response": "Please visit urgent care today.",
                "concluded_condition": "Fracture",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Want to ask one more question.",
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
            "thought": "Question budget is exhausted and trauma/pain warrants same-day fracture evaluation.",
            "decision": "advise",
            "patient_response": "Please visit an urgent care clinic today for evaluation.",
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
        "ablation_toggles": {"closing_prompt": False},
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
                "thought": "Pain severity helps gauge urgency and rule out serious causes.",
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
                "thought": "Still want more history despite budget limit.",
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

    # Persistent empty thought -> fail closed cleanly
    empty_thought_calls = 0

    def always_empty_thought(_msgs):
        nonlocal empty_thought_calls
        empty_thought_calls += 1
        return json.dumps(
            {
                "thought": "   ",
                "decision": "ask",
                "patient_response": "When did the pain start?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        )

    out_empty_thought = run_free_llm_turn(
        {"messages": [HumanMessage(content="Back pain")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=always_empty_thought,
    )
    assert empty_thought_calls == 2
    assert out_empty_thought["generator_failed"] is True
    assert out_empty_thought["generator_failure_kind"] == "free_llm_failed"
    assert any("empty_thought" in n for n in out_empty_thought["agent_trace"]["notes"])


def test_run_free_llm_turn_works_with_ontology_none():
    pack = get_domain_pack()
    reply = json.dumps(
        {
            "thought": "Mild back ache without red flags points to routine care.",
            "decision": "advise",
            "patient_response": (
                "Please arrange routine care with your primary care doctor. "
                "If symptoms worsen, go to the emergency department."
            ),
            "concluded_condition": "Mechanical low back pain",
            "triage_level": "routine_care",
        }
    )
    out = run_free_llm_turn(
        {
            "messages": [HumanMessage(content="Mild back ache")],
            "questions_asked": 0,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=None,
        model=lambda _m: reply,
    )
    assert out["generator_failed"] is False
    assert out["disposition_brief"]["primary_condition"] == "Mechanical low back pain"
    assert out["disposition_brief"]["triage_level"] == "routine_care"


def test_graph_routing_free_llm_e2e_hard_risk_closing_prompt_and_zero_kg_calls(
    monkeypatch: pytest.MonkeyPatch,
):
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
    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "triage_floor_clamp", True)

    scripted = [
        json.dumps(
            {
                "thought": "Asking duration to separate acute strain from persistent pathology.",
                "decision": "ask",
                "patient_response": "How long have you had this pain?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Three days of pain after gardening without red flags fits mechanical low back pain.",
                "decision": "advise",
                "patient_response": (
                    "Please arrange routine care with your doctor. "
                    "If you develop leg weakness, go to the emergency department."
                ),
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

    # Turn 1: ask (and zero seeded LBP checklist artifact!)
    s1 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="My lower back hurts.")],
            "requested_disposition_mode": "free_llm",
        },
        cfg,
    )
    assert s1["disposition_mode"] == "free_llm"
    assert s1["clinical_checklist"] == []
    assert s1["question_mode"] is True
    assert s1["questions_asked"] == 1
    assert s1["final_response"] == "How long have you had this pain?"
    assert s1["session_phase"] == INTAKE_PHASE
    assert call_count == 1

    # Turn 2: advise -> intercepted by closing_prompt
    s2 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="About three days after gardening.")],
        },
        cfg,
    )
    assert s2["disposition_mode"] == "free_llm"
    assert s2["closing_prompt"] is True
    assert s2["closing_prompt_offered"] is True
    assert s2["awaiting_closing_symptoms"] is True
    assert s2["final_response"] == CLOSING_PROMPT_TEXT
    assert s2["questions_asked"] == 1
    assert s2["session_phase"] == INTAKE_PHASE
    assert call_count == 2

    # Turn 3: patient confirms "no" -> releases locked verified advise with 0 extra LLM calls!
    s3 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="no")],
        },
        cfg,
    )
    assert s3["closing_prompt"] is False
    assert s3["question_mode"] is False
    assert s3["session_phase"] == DORMANT_PHASE
    assert s3["disposition_brief"]["inference_mode"] == "free_llm"
    assert s3["disposition_brief"]["primary_condition"] == "Non-specific Mechanical Cause"
    assert s3["disposition_brief"]["triage_level"] == "routine_care"
    assert call_count == 2

    # Turn 4: dormant canned reply (0 extra LLM calls)
    s4 = graph.invoke(
        {
            "session_id": "free-e2e-1",
            "messages": [HumanMessage(content="Thanks!")],
        },
        cfg,
    )
    assert s4["canned_dormant"] is True
    assert s4["final_response"] == DORMANT_REPLY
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

    for kg_free_mode in ("free_llm", "amie_llm"):
        monkeypatch.setattr(
            config_mod,
            "settings",
            Settings(rag_load=False, graphrag_load=False, disposition_mode=kg_free_mode),
        )
        validate_retrieval_paths()  # Must not raise

    for kg_mode in ("amie_kg", "llm"):
        monkeypatch.setattr(
            config_mod,
            "settings",
            Settings(rag_load=False, graphrag_load=False, disposition_mode=kg_mode),
        )
        with pytest.raises(ValueError, match="TRI_BACK_RAG"):
            validate_retrieval_paths()


def test_session_save_and_resume_preserves_free_llm(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")

    state = {
        "session_id": "free-resume-1",
        "disposition_mode": "free_llm",
        "question_mode": True,
        "questions_asked": 2,
        "session_phase": INTAKE_PHASE,
        "clinical_checklist": [],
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
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (False, "graph missing"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    monkeypatch.setattr(
        free_llm_mod,
        "generate_from_messages",
        lambda _msgs, **_kw: json.dumps(
            {
                "thought": "Back pain accompanied by fever raises concern for spinal infection.",
                "decision": "advise",
                "patient_response": "Please go to an urgent care clinic today.",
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
    assert body["graph_version"] == ""
    assert body["disposition_turn"] is True
    assert body["primary_condition"] == "Infection"
    assert body["triage_level"] == "urgent_care"
    assert body["graph_minimum_triage_level"] == "urgent_care"
    assert body["agent_triage_level"] == "urgent_care"
    assert body["agent_triage_reason"] == (
        "Back pain accompanied by fever raises concern for spinal infection."
    )
    assert body["reasoning_steps"] == [
        {
            "title": "Decision",
            "summary": "Back pain accompanied by fever raises concern for spinal infection.",
        }
    ]
    assert body["question_reason"] == "free_llm:advise"


def test_chat_outcome_fields_graph_version_and_effective_mode_for_amie_llm():
    import app.main as main_mod
    from app.schemas import ChatRequest

    assert (
        main_mod._effective_chat_mode(
            ChatRequest(session_id="s1", message="hi", disposition_mode="amie_llm"), "s1"
        )
        == "amie_llm"
    )
    assert (
        main_mod._effective_chat_mode(
            ChatRequest(session_id="s1", message="hi", disposition_mode="llm"), "s1"
        )
        == "amie_kg"
    )

    out_amie_llm = main_mod.chat_outcome_fields({"disposition_mode": "amie_llm"}, None)
    assert out_amie_llm["disposition_mode"] == "amie_llm"
    assert out_amie_llm["graph_version"] == ""

    out_free_llm = main_mod.chat_outcome_fields({"disposition_mode": "free_llm"}, None)
    assert out_free_llm["disposition_mode"] == "free_llm"
    assert out_free_llm["graph_version"] == ""

    out_amie_kg = main_mod.chat_outcome_fields({"disposition_mode": "amie_kg"}, None)
    assert out_amie_kg["disposition_mode"] == "amie_kg"
    assert out_amie_kg["graph_version"] != ""


def test_free_llm_multiturn_chat_no_message_duplication_and_contiguous_turn_indices(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "allow_open_api", True)
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")
    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (False, "graph missing"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    seen_non_system_turns: list[list[tuple[str, str]]] = []
    # Turn 1 (ask), Turn 2 (ask), Turn 3 (advise -> closing prompt); Turn 4 is 0-call fast-path.
    script = [
        json.dumps(
            {
                "thought": "Older male with severe flank-radiating back pain; first check for trauma.",
                "decision": "ask",
                "patient_response": "Did this pain start after an injury?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Sudden atraumatic severe flank pain; screen for infectious red flags.",
                "decision": "ask",
                "patient_response": "Have you had any fevers or chills?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Age 69 with sudden severe flank-radiating back pain and no fever warrants urgent AAA evaluation in the ED.",
                "decision": "advise",
                "patient_response": (
                    "Because severe pain into your side can be serious, "
                    "please go to the emergency department right away."
                ),
                "concluded_condition": "AAA",
                "triage_level": "emergency_care",
            }
        ),
    ]
    call_idx = 0

    def fake_gen(msgs, **_kw):
        nonlocal call_idx
        seen_non_system_turns.append(
            [(m["role"], m["content"]) for m in msgs if m.get("role") != "system"]
        )
        out = script[call_idx]
        call_idx += 1
        return out

    monkeypatch.setattr(free_llm_mod, "generate_from_messages", fake_gen)

    client = TestClient(main_mod.app)
    sid = "free-multiturn-no-dup"
    user_msgs = [
        "I am 69 and male with severe low back pain into my side.",
        "No injury, it just started suddenly.",
        "No fevers or chills.",
        "No, nothing else.",
    ]
    for msg in user_msgs:
        resp = client.post(
            "/api/v1/chat",
            json={"session_id": sid, "message": msg, "disposition_mode": "free_llm"},
        )
        assert resp.status_code == 200

    assert call_idx == len(script)
    assert [c for r, c in seen_non_system_turns[0] if r == "user"] == user_msgs[:1]
    assert [c for r, c in seen_non_system_turns[1] if r == "user"] == user_msgs[:2]
    assert [c for r, c in seen_non_system_turns[2] if r == "user"] == user_msgs[:3]

    saved = load_session(sid)
    assert saved is not None
    assert len(saved["messages"]) == 2 * len(user_msgs)
    assert [m["content"] for m in saved["messages"] if m["role"] == "user"] == user_msgs
    assert [r["turn_index"] for r in saved["orchestrator_history"]] == [1, 2, 3, 4]
    assert [r["turn_index"] for r in saved["intake_history"]] == [1, 2]
    assert [r["turn_index"] for r in saved["disposition_history"]] == [4]
    assert [r["decide_thought"] for r in saved["orchestrator_history"]] == [
        "Older male with severe flank-radiating back pain; first check for trauma.",
        "Sudden atraumatic severe flank pain; screen for infectious red flags.",
        "Age 69 with sudden severe flank-radiating back pain and no fever warrants urgent AAA evaluation in the ED.",
        "Age 69 with sudden severe flank-radiating back pain and no fever warrants urgent AAA evaluation in the ED.",
    ]
    assert saved["disposition_history"][0]["agent_trace"]["decide_thought"] == (
        "Age 69 with sudden severe flank-radiating back pain and no fever warrants urgent AAA evaluation in the ED."
    )
    assert saved["disposition_history"][0]["disposition_brief"]["agent_triage_reason"] == (
        "Age 69 with sudden severe flank-radiating back pain and no fever warrants urgent AAA evaluation in the ED."
    )


def test_free_llm_cold_start_resume_restores_without_duplicates(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "allow_open_api", True)
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (False, "graph missing"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    seen_prompts: list[list[tuple[str, str]]] = []
    script = [
        json.dumps(
            {
                "thought": "Screen for fever to rule out spinal infection.",
                "decision": "ask",
                "patient_response": "Do you have a fever?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "thought": "Back pain plus fever indicates possible spinal infection requiring urgent care.",
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Infection",
                "triage_level": "urgent_care",
            }
        ),
    ]
    idx = 0

    def fake_gen(msgs, **_kw):
        nonlocal idx
        seen_prompts.append(
            [(m["role"], m["content"]) for m in msgs if m.get("role") != "system"]
        )
        out = script[idx]
        idx += 1
        return out

    monkeypatch.setattr(free_llm_mod, "generate_from_messages", fake_gen)

    client = TestClient(main_mod.app)
    sid = "free-cold-start-1"
    r1 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "My lower back hurts.", "disposition_mode": "free_llm"},
    )
    assert r1.status_code == 200
    assert r1.json()["questions_asked"] == 1

    # Simulate wiped /tmp SQLite checkpointer on cold start.
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())

    r2 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "Yes, I have a fever."},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["disposition_mode"] == "free_llm"
    assert b2["disposition_turn"] is True
    assert b2["questions_asked"] == 1

    assert [c for r, c in seen_prompts[1] if r == "user"] == [
        "My lower back hurts.",
        "Yes, I have a fever.",
    ]

    saved = load_session(sid)
    assert saved is not None
    assert len(saved["messages"]) == 4
    assert [r["turn_index"] for r in saved["orchestrator_history"]] == [1, 2]


def test_maybe_resume_from_session_guard_never_duplicates_existing_messages(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    from app.orchestrator.session_resume import (
        checkpoint_is_hydrated,
        maybe_resume_from_session,
    )

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))

    assert checkpoint_is_hydrated(None) is False
    assert checkpoint_is_hydrated({}) is False
    assert checkpoint_is_hydrated({"session_phase": INTAKE_PHASE, "clinical_checklist": []}) is False
    assert (
        checkpoint_is_hydrated(
            {
                "session_phase": INTAKE_PHASE,
                "clinical_checklist": [],
                "messages": [HumanMessage(content="hi")],
            }
        )
        is True
    )

    sid = "guard-partial-checkpoint"
    save_session(
        sid,
        clinical_checklist=[],
        session_phase=INTAKE_PHASE,
        messages=[
            {"role": "user", "content": "Back pain."},
            {"role": "assistant", "content": "How long has it lasted?"},
        ],
        orchestrator={"disposition_mode": "free_llm", "questions_asked": 1},
    )

    graph = build_chat_graph()
    config = {"configurable": {"thread_id": sid}}
    # Seed a partially hydrated checkpoint (messages present, session_phase missing).
    graph.update_state(
        config,
        {
            "messages": [
                HumanMessage(content="Back pain."),
                AIMessage(content="How long has it lasted?"),
            ]
        },
    )

    maybe_resume_from_session(graph, config, sid)
    snap = graph.get_state(config)
    assert len(snap.values["messages"]) == 2
    assert snap.values["session_phase"] == INTAKE_PHASE
    assert snap.values["disposition_mode"] == "free_llm"
    assert snap.values["questions_asked"] == 1


@pytest.mark.parametrize(
    ("confirm_reply",),
    [("no",), ("nothing else",), ("No, I don't have anything else.",)],
)
def test_free_llm_e2e_closing_confirmation_uses_locked_pending_fast_path(
    monkeypatch: pytest.MonkeyPatch, confirm_reply: str
):
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)

    calls = 0

    def fake_gen(_msgs, **_kw):
        nonlocal calls
        calls += 1
        return json.dumps(
            {
                "thought": "Localized mechanical ache with no red flags; advise routine care.",
                "decision": "advise",
                "patient_response": (
                    "This fits a routine mechanical strain; arrange routine care with your "
                    "doctor. If you develop numbness or weakness, go to the emergency department."
                ),
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "routine_care",
            }
        )

    monkeypatch.setattr(free_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    cfg = {"configurable": {"thread_id": f"free-close-ok-{confirm_reply}"}}

    s1 = graph.invoke(
        {
            "session_id": f"free-close-ok-{confirm_reply}",
            "disposition_mode": "free_llm",
            "messages": [HumanMessage(content="Mild low back ache after gardening.")],
        },
        cfg,
    )
    assert s1["closing_prompt"] is True
    assert s1["awaiting_closing_symptoms"] is True
    assert calls == 1

    s2 = graph.invoke(
        {
            "session_id": f"free-close-ok-{confirm_reply}",
            "messages": [HumanMessage(content=confirm_reply)],
        },
        cfg,
    )
    assert calls == 1
    assert s2["closing_prompt"] is False
    assert s2["awaiting_closing_symptoms"] is False
    assert s2["session_phase"] == DORMANT_PHASE
    assert s2["disposition_brief"]["primary_condition"] == "Non-specific Mechanical Cause"
    assert "closing_prompt:locked_pending" in ((s2.get("agent_trace") or {}).get("notes") or [])


@pytest.mark.parametrize(
    ("followup_reply", "expected_condition", "expected_level", "expected_text"),
    [
        (
            "I've also been feeling nauseous, vomiting, and light-headed when I stand up suddenly.",
            "AAA",
            "emergency_care",
            "Given your back pain with nausea, vomiting, and light-headedness, please go to the emergency department right away.",
        ),
        (
            "I also noticed a decrease in height and smoke 1.5 packs a day.",
            "Fracture",
            "urgent_care",
            "Given the height loss and risk factors with your back pain, please visit an urgent care clinic today. If you develop leg weakness, go to the emergency department.",
        ),
    ],
)
def test_free_llm_e2e_substantive_closing_reply_clears_pending_and_invokes_llm(
    monkeypatch: pytest.MonkeyPatch,
    followup_reply: str,
    expected_condition: str,
    expected_level: str,
    expected_text: str,
):
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)

    seen_prompts: list[list[tuple[str, str]]] = []
    script = [
        json.dumps(
            {
                "thought": "No red flags reported yet; advise urgent care for sudden severe pain.",
                "decision": "advise",
                "patient_response": (
                    "Please visit an urgent care clinic today for evaluation. "
                    "If you feel faint, go to the emergency department."
                ),
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "urgent_care",
            }
        ),
        json.dumps(
            {
                "thought": f"Newly disclosed clinical details change assessment to {expected_condition}.",
                "decision": "advise",
                "patient_response": expected_text,
                "concluded_condition": expected_condition,
                "triage_level": expected_level,
            }
        ),
    ]

    def fake_gen(msgs, **_kw):
        seen_prompts.append([(m["role"], m["content"]) for m in msgs if m.get("role") != "system"])
        return script[len(seen_prompts) - 1]

    monkeypatch.setattr(free_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    tid = f"free-close-reopen-{expected_condition}"
    cfg = {"configurable": {"thread_id": tid}}

    s1 = graph.invoke(
        {
            "session_id": tid,
            "disposition_mode": "free_llm",
            "messages": [HumanMessage(content="I have severe lower back pain.")],
        },
        cfg,
    )
    assert s1["closing_prompt"] is True
    assert s1["awaiting_closing_symptoms"] is True
    assert s1["closing_prompt_offered"] is True
    assert len(seen_prompts) == 1

    s2 = graph.invoke(
        {
            "session_id": tid,
            "messages": [HumanMessage(content=followup_reply)],
        },
        cfg,
    )
    assert len(seen_prompts) == 2
    assert followup_reply in [c for r, c in seen_prompts[1] if r == "user"]
    assert s2["closing_prompt"] is False
    assert s2["awaiting_closing_symptoms"] is False
    assert s2.get("pending_disposition") is None
    assert s2["session_phase"] == DORMANT_PHASE
    assert s2["disposition_brief"]["primary_condition"] == expected_condition
    assert s2["disposition_brief"]["triage_level"] == expected_level
    assert "closing_prompt:locked_pending" not in (
        (s2.get("agent_trace") or {}).get("notes") or []
    )


def test_free_llm_zero_kg_module_isolation():
    import app.services.free_llm as free_llm_mod

    source = Path(free_llm_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    forbidden_fragments = (
        "non_kg_rails",
        "kg_board",
        "analyzer",
        "reasoner",
        "amie_kg.prompts",
        "graphrag",
        "ontology",
        "clinical_reasoning_framework",
    )
    for mod in imported_modules:
        for bad in forbidden_fragments:
            assert bad not in mod, f"free_llm.py must not import {mod!r}"
        if "amie_kg" in mod:
            assert mod in {
                "app.services.amie_kg.llm_adapter",
                "app.services.amie_kg.trace_schemas",
            }, f"Unexpected amie_kg import in free_llm.py: {mod!r}"


def test_free_llm_shared_helper_parity_full_history_length_cap_and_artifact_clearing(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    monkeypatch.setattr(settings, "route_max_reply_chars", 1450)

    # Full multi-turn history (8 exchanges = 16 turns) must be preserved without truncation.
    history: list[Any] = []
    for i in range(1, 9):
        history.append(HumanMessage(content=f"Patient turn {i}"))
        if i < 8:
            history.append(AIMessage(content=f"Assistant turn {i}"))

    msgs = build_free_llm_messages(
        {"messages": history, "questions_asked": 3},
        pack=pack,
        conditions=ontology.conditions,
        max_questions=10,
    )
    assert "under 1450 characters" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:] if m["role"] == "user"] == [
        f"Patient turn {i}" for i in range(1, 9)
    ]
    assert [m["content"] for m in msgs[1:] if m["role"] == "assistant"] == [
        f"Assistant turn {i}" for i in range(1, 8)
    ]

    # clear_turn_artifacts clears stale kg_board and KG/RAG artifacts on normal & closing turns.
    polluted_base: dict[str, Any] = {
        "session_id": "free-clear-kg-board",
        "messages": [HumanMessage(content="Mild back ache.")],
        "questions_asked": 1,
        "risk_hits": [],
        "kg_board": {"confirmed_factors": ["Fever"]},
        "graph_traversal": {"nodes": ["N1"]},
        "traversed_chunk_ids": ["chunk_1"],
        "factor_matching_audit": {"matched": ["Fever"]},
        "evidence": [{"source": "doc"}],
        "slots_being_asked": ["onset"],
        "asked_factors": ["Fever"],
        "asked_bundle_condition": "Infection",
    }
    valid_advise = json.dumps(
        {
            "thought": "Localized mechanical ache with no red flags.",
            "decision": "advise",
            "patient_response": (
                "Please arrange routine care with your doctor. "
                "If you develop leg weakness, go to the emergency department."
            ),
            "concluded_condition": "Non-specific Mechanical Cause",
            "triage_level": "routine_care",
        }
    )

    out_direct = run_free_llm_turn(
        {**polluted_base, "ablation_toggles": {"closing_prompt": False}},
        pack=pack,
        ontology=ontology,
        model=lambda _m: valid_advise,
    )
    assert out_direct["kg_board"] is None
    assert out_direct["graph_traversal"] is None
    assert out_direct["traversed_chunk_ids"] == []
    assert out_direct["factor_matching_audit"] is None
    assert out_direct["evidence"] == []

    out_closing = run_free_llm_turn(
        {**polluted_base, "ablation_toggles": {"closing_prompt": True}},
        pack=pack,
        ontology=ontology,
        model=lambda _m: valid_advise,
    )
    assert out_closing["closing_prompt"] is True
    assert out_closing["kg_board"] is None
    assert out_closing["graph_traversal"] is None


def test_free_llm_closing_prompt_ordering_skips_pre_offer_repair_and_zero_calls_when_valid():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # 1) Valid un-clamped advise -> 1 call on offer, 0 calls on confirm fast-path.
    valid_reply = (
        "Please arrange routine care with your primary doctor. "
        "If you develop leg numbness or weakness, go to the emergency department."
    )
    offer_calls = 0

    def model_valid(_msgs):
        nonlocal offer_calls
        offer_calls += 1
        return json.dumps(
            {
                "thought": "Uncomplicated mechanical back ache without red flags.",
                "decision": "advise",
                "patient_response": valid_reply,
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "routine_care",
            }
        )

    out_offer = run_free_llm_turn(
        {
            "session_id": "free-order-valid",
            "messages": [HumanMessage(content="Mild lower back ache after lifting boxes.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": True},
        },
        pack=pack,
        ontology=ontology,
        model=model_valid,
    )
    assert offer_calls == 1
    assert out_offer["closing_prompt"] is True
    assert out_offer["pending_disposition"]["draft_response"] == valid_reply

    confirm_valid = dict(out_offer)
    confirm_valid["closing_prompt"] = False
    confirm_valid["closing_prompt_offered"] = True
    confirm_valid["symptoms_changed"] = False
    confirm_valid["message"] = "no"
    confirm_valid["messages"] = [
        *out_offer["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="no"),
    ]

    def forbidden_model(_msgs):
        raise AssertionError("Valid pending draft must release with 0 LLM calls")

    out_confirmed = run_free_llm_turn(
        confirm_valid, pack=pack, ontology=ontology, model=forbidden_model
    )
    assert out_confirmed["final_response"] == valid_reply
    assert out_confirmed["session_phase"] == DORMANT_PHASE
    assert out_confirmed["wording_check"]["passed"] is True
    assert out_confirmed["wording_check"]["repair_attempts"] == 0
    assert out_confirmed["agent_trace"]["steps_taken"] == 0
    assert "closing_prompt:locked_pending" in out_confirmed["agent_trace"]["notes"]

    # 2) Wording-violating advise (banned abbreviation "CES") -> NO repair call before closing prompt!
    jargon_calls = 0

    def model_jargon(_msgs):
        nonlocal jargon_calls
        jargon_calls += 1
        return json.dumps(
            {
                "thought": "Saddle numbness points to cauda equina compression.",
                "decision": "advise",
                "patient_response": "This could be CES, please go to the emergency department now.",
                "concluded_condition": "CES",
                "triage_level": "emergency_care",
            }
        )

    out_jargon_offer = run_free_llm_turn(
        {
            "session_id": "free-order-jargon",
            "messages": [HumanMessage(content="Back pain and groin numbness.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": True},
        },
        pack=pack,
        ontology=ontology,
        model=model_jargon,
    )
    assert jargon_calls == 1  # Repair deferred until patient confirms!
    assert out_jargon_offer["closing_prompt"] is True

    confirm_jargon = dict(out_jargon_offer)
    confirm_jargon["closing_prompt"] = False
    confirm_jargon["closing_prompt_offered"] = True
    confirm_jargon["symptoms_changed"] = False
    confirm_jargon["message"] = "no"
    confirm_jargon["messages"] = [
        *out_jargon_offer["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="no"),
    ]
    repair_calls = 0

    def model_repair(_msgs):
        nonlocal repair_calls
        repair_calls += 1
        return json.dumps(
            {
                "patient_response": (
                    "Because these symptoms can be serious, please go to the "
                    "emergency department right away."
                )
            }
        )

    out_jargon_confirmed = run_free_llm_turn(
        confirm_jargon, pack=pack, ontology=ontology, model=model_repair
    )
    assert repair_calls == 1
    assert out_jargon_confirmed["generator_failed"] is False
    assert out_jargon_confirmed["wording_check"]["status"] == "recovered_after_repair"
    assert "CES" not in out_jargon_confirmed["final_response"]



