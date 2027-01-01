"""Unit and integration tests for standalone 3-step ``amie_llm`` mode and cross-mode out-of-ontology logging."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.domains import get_domain_pack, load_ontology_for_pack
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.orchestrator.closing_prompt import CLOSING_PROMPT_TEXT
from app.orchestrator.dormant import DORMANT_PHASE, DORMANT_REPLY, INTAKE_PHASE
from app.orchestrator.graph import _route_after_preprocess, build_chat_graph
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.reasoner import (
    decide_next_action,
    enforce_safety_rails,
    reason_and_reply,
)
from app.services.amie_kg.trace_schemas import AgentTrace
from app.services.amie_llm import (
    AMIE_ANALYZE_SCHEMA,
    AMIE_CRITIQUE_SCHEMA,
    AMIE_LLM_MAX_NEW_TOKENS,
    build_amie_analyze_messages,
    build_amie_critique_messages,
    build_amie_decide_messages,
    build_amie_decide_schema,
    run_amie_llm_turn,
)
from app.services.free_llm import run_free_llm_turn
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
)
from app.services.generator_backends import GenerationEmptyError
from app.session_enrichment import (
    build_orchestrator_snapshot,
    extract_bot_turn_interventions,
)


def _step1_json(
    summary: str = "Patient reports 3 days of aching lower back pain.",
    ddx: list[str] | None = None,
    missing: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "clinical_summary": summary,
            "differential_diagnosis": ddx if ddx is not None else ["Mechanical strain", "Disc herniation"],
            "missing_information": missing if missing is not None else ["Radiation to legs", "Neurologic symptoms"],
        }
    )


def _step2_ask_json(
    thought: str = "Need to clarify whether pain radiates or causes numbness.",
    draft: str = "Does the pain travel into your legs, or have you noticed any numbness?",
) -> str:
    return json.dumps(
        {
            "thought": thought,
            "decision": "ask",
            "draft_response": draft,
            "concluded_condition": "",
            "triage_level": "none",
        }
    )


def _step2_advise_json(
    *,
    condition: str = "Non-specific Mechanical Cause",
    triage_level: str = "routine_care",
    thought: str = "Presentation is consistent with uncomplicated mechanical pain.",
    draft: str = (
        "Based on what you shared, please arrange routine care with your primary doctor. "
        "If you develop leg weakness or numbness, go to the emergency department."
    ),
) -> str:
    return json.dumps(
        {
            "thought": thought,
            "decision": "advise",
            "draft_response": draft,
            "concluded_condition": condition,
            "triage_level": triage_level,
        }
    )


def _step3_json(
    patient_response: str,
    critique: str = "Draft is clear, empathetic, and aligned with safety guidelines.",
) -> str:
    return json.dumps(
        {
            "critique": critique,
            "patient_response": patient_response,
        }
    )


def test_amie_llm_schemas():
    assert AMIE_LLM_MAX_NEW_TOKENS == DISPOSITION_MAX_NEW_TOKENS
    assert AMIE_ANALYZE_SCHEMA["required"] == [
        "clinical_summary",
        "differential_diagnosis",
        "missing_information",
    ]
    assert AMIE_CRITIQUE_SCHEMA["required"] == ["critique", "patient_response"]

    decide_schema = build_amie_decide_schema(["CES", "Fracture", "CES", " "])
    assert decide_schema["required"] == [
        "thought",
        "decision",
        "draft_response",
        "concluded_condition",
        "triage_level",
    ]
    assert decide_schema["properties"]["concluded_condition"] == {"type": "string"}
    assert "enum" not in decide_schema["properties"]["concluded_condition"]
    empty_schema = build_amie_decide_schema([])
    assert empty_schema["properties"]["concluded_condition"] == {"type": "string"}


def test_amie_llm_three_step_chain_ask_and_advise():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # 1) Clean ask turn: exactly 3 LLM calls (Analyze -> Decide -> Critique & Refine)
    ask_replies = [
        _step1_json(),
        _step2_ask_json(),
        _step3_json(
            "Have you noticed any pain traveling down your legs or any numbness?",
            critique="Tightened phrasing to one clear question.",
        ),
    ]
    ask_calls: list[list[dict[str, str]]] = []

    def ask_model(msgs):
        ask_calls.append(msgs)
        return ask_replies[len(ask_calls) - 1]

    ask_state: dict[str, Any] = {
        "session_id": "amie-ask-1",
        "disposition_mode": "amie_llm",
        "messages": [HumanMessage(content="My lower back has been aching for three days.")],
        "message": "My lower back has been aching for three days.",
        "questions_asked": 0,
        "risk_hits": [],
    }
    out_ask = run_amie_llm_turn(ask_state, pack=pack, ontology=ontology, model=ask_model)

    assert len(ask_calls) == 3
    assert out_ask["generator_failed"] is False
    assert out_ask["question_mode"] is True
    assert out_ask["questions_asked"] == 1
    assert out_ask["question_reason"] == "amie_llm:ask"
    assert out_ask["session_phase"] == INTAKE_PHASE
    assert out_ask["final_response"] == (
        "Have you noticed any pain traveling down your legs or any numbness?"
    )
    assert out_ask["wording_check"]["passed"] is True
    assert out_ask["wording_check"]["repair_attempts"] == 0
    assert [s["title"] for s in out_ask["reasoning_steps"]] == [
        "Clinical analysis",
        "Decision",
        "Self-critique",
    ]
    trace_ask = AgentTrace.model_validate(out_ask["agent_trace"])
    assert trace_ask.mode == "amie_llm"
    assert trace_ask.disposition_mode == "amie_llm"
    assert trace_ask.status == "ok"
    assert trace_ask.stop_reason == "ask"
    assert trace_ask.steps_taken == 3
    assert [s.status for s in trace_ask.steps] == ["analyze", "decide", "critique"]

    snap = build_orchestrator_snapshot(out_ask, turn_index=1)
    assert "Patient reports 3 days" in snap["analyze_thought"]
    assert "Need to clarify" in snap["decide_thought"]

    # 2) Clean advise turn with closing_prompt=False: exactly 3 LLM calls
    adv_replies = [
        _step1_json(
            summary="Three days of mild localized lower back ache without red flags.",
            ddx=["Mechanical low back strain"],
            missing=[],
        ),
        _step2_advise_json(
            condition="non-specific mechanical cause",
            triage_level="routine_care",
        ),
        _step3_json(
            "Based on your symptoms, please arrange routine care with your primary doctor. "
            "If you develop leg weakness or numbness, go to the emergency department.",
            critique="Clear routine care guidance with safety net.",
        ),
    ]
    adv_calls = 0

    def adv_model(_msgs):
        nonlocal adv_calls
        adv_calls += 1
        return adv_replies[adv_calls - 1]

    adv_state: dict[str, Any] = {
        "session_id": "amie-adv-1",
        "disposition_mode": "amie_llm",
        "messages": [HumanMessage(content="No leg pain or numbness, just a mild ache.")],
        "message": "No leg pain or numbness, just a mild ache.",
        "questions_asked": 2,
        "risk_hits": [],
        "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": True},
    }
    out_adv = run_amie_llm_turn(adv_state, pack=pack, ontology=ontology, model=adv_model)

    assert adv_calls == 3
    assert out_adv["generator_failed"] is False
    assert out_adv["question_mode"] is False
    assert out_adv["question_reason"] == "amie_llm:advise"
    assert out_adv["session_phase"] == DORMANT_PHASE
    assert out_adv["disposition_brief"] == {
        "inference_mode": "amie_llm",
        "primary_condition": "Non-specific Mechanical Cause",
        "minimum_triage_level": "routine_care",
        "triage_level": "routine_care",
        "graph_minimum_triage_level": "routine_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
        "agent_triage_reason": "Presentation is consistent with uncomplicated mechanical pain.",
    }
    trace_adv = AgentTrace.model_validate(out_adv["agent_trace"])
    assert trace_adv.mode == "amie_llm"
    assert trace_adv.stop_reason == "advise"
    assert trace_adv.steps_taken == 3
    assert trace_adv.concluded_condition == "Non-specific Mechanical Cause"
    assert trace_adv.agent_triage_reason == (
        "Presentation is consistent with uncomplicated mechanical pain."
    )


def test_amie_llm_strict_isolation_from_kg_hpi_checklist_and_rag():
    from app.services.amie_kg.prompts import load_clinical_reasoning_framework

    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    framework_text = (load_clinical_reasoning_framework(pack=pack) or "").strip()
    framework_lines = [
        line.strip()
        for line in framework_text.splitlines()
        if len(line.strip()) >= 25 and not line.strip().startswith("#")
    ]
    framework_sentinel = framework_lines[0] if framework_lines else ""
    hpi_slot_names = [slot.name for slot in (pack.hpi_slots or ()) if "_" in slot.name]

    polluted_state: dict[str, Any] = {
        "session_id": "amie-iso-1",
        "disposition_mode": "amie_llm",
        "messages": [
            HumanMessage(content="My lower back has been aching since yesterday."),
            AIMessage(content="Did anything trigger the pain?"),
            HumanMessage(content="I helped move a heavy couch."),
        ],
        "questions_asked": 1,
        "max_questions": 5,
        "risk_hits": [],
        # Stale KG, HPI, checklist, encoder, and RAG artifacts that must NEVER leak.
        "kg_board": {
            "confirmed_factors": ["SENTINEL_KG_FACTOR_SADDLE"],
            "kg_gaps": [{"factor": "SENTINEL_KG_GAP_FEVER"}],
            "open_hpi_slots": ["SENTINEL_HPI_SLOT_ONSET"],
        },
        "clinical_checklist": [{"id": "c1", "text": "SENTINEL_CHECKLIST_ITEM"}],
        "factor_states": {"SENTINEL_FACTOR_STATE_KEY": "affirmed"},
        "evidence": [{"source": "doc1", "snippet": "SENTINEL_RAG_CHUNK"}],
        "suggested_spans": [{"text": "SENTINEL_ENCODER_SPAN"}],
        "utterance_analysis": {"hint": "SENTINEL_UTTERANCE_HINT"},
        "graph_traversal": {"nodes": ["SENTINEL_GRAPH_NODE"]},
        "traversed_chunk_ids": ["SENTINEL_CHUNK_ID"],
        "factor_matching_audit": {"matched": ["SENTINEL_AUDIT"]},
        "slots_being_asked": ["onset_duration"],
        "asked_factors": ["Fever"],
        "asked_bundle_condition": "Infection",
    }

    captured_prompts: list[str] = []
    replies = [
        _step1_json(summary="Acute lower back ache after heavy lifting."),
        _step2_ask_json(),
        _step3_json("Does the pain travel into either leg, or do you have any numbness?"),
    ]

    def spy_model(msgs):
        captured_prompts.append("\n".join(m["content"] for m in msgs))
        return replies[len(captured_prompts) - 1]

    out = run_amie_llm_turn(polluted_state, pack=pack, ontology=ontology, model=spy_model)
    assert len(captured_prompts) == 3

    forbidden_substrings = [
        "SENTINEL_KG_FACTOR_SADDLE",
        "SENTINEL_KG_GAP_FEVER",
        "SENTINEL_HPI_SLOT_ONSET",
        "SENTINEL_CHECKLIST_ITEM",
        "SENTINEL_FACTOR_STATE_KEY",
        "SENTINEL_RAG_CHUNK",
        "SENTINEL_ENCODER_SPAN",
        "SENTINEL_UTTERANCE_HINT",
        "SENTINEL_GRAPH_NODE",
        "SENTINEL_CHUNK_ID",
        "SENTINEL_AUDIT",
        "LOW_BACK_HPI_SLOTS",
        "KG BOARD",
        "CLINICAL REASONING FRAMEWORK",
        "Saddle anaesthesia",
        "Intravenous drug use",
    ]
    if framework_sentinel:
        forbidden_substrings.append(framework_sentinel)
    forbidden_substrings.extend(hpi_slot_names)

    for idx, prompt_text in enumerate(captured_prompts, start=1):
        assert pack.load_system_instruction().strip() in prompt_text
        for forbidden in forbidden_substrings:
            assert forbidden not in prompt_text, f"Step {idx} leaked {forbidden!r}"

    # Direct prompt builders also verify raw conversation preservation.
    step1_msgs = build_amie_analyze_messages(polluted_state, pack=pack)
    assert step1_msgs[1:] == [
        {"role": "user", "content": "My lower back has been aching since yesterday."},
        {"role": "assistant", "content": "Did anything trigger the pain?"},
        {"role": "user", "content": "I helped move a heavy couch."},
    ]
    step2_msgs = build_amie_decide_messages(
        polluted_state,
        pack=pack,
        analysis={"clinical_summary": "Back ache", "differential_diagnosis": ["Strain"], "missing_information": ["Leg pain"]},
        conditions=ontology.conditions,
        max_questions=5,
    )
    assert "asked=1, max=5, remaining=4" in captured_prompts[1]
    assert "asked=2, max=5, remaining=3" in step2_msgs[0]["content"]
    step3_msgs = build_amie_critique_messages(
        polluted_state,
        pack=pack,
        decision="ask",
        draft_response="Any leg pain?",
    )
    assert "EFFECTIVE DECISION: ask" in step3_msgs[0]["content"]

    # Non-KG artifacts must be cleanly cleared on output state.
    assert out["kg_board"] is None
    assert out["graph_traversal"] is None
    assert out["traversed_chunk_ids"] == []
    assert out["factor_matching_audit"] is None
    assert out["evidence"] == []
    assert out["slots_being_asked"] == []
    assert out["asked_factors"] == []
    assert out["asked_bundle_condition"] is None


def test_amie_llm_triage_floor_clamp_on_and_off():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # 1) Clamp ON: CES + routine_care -> clamped to emergency_care before Step 3!
    captured_on: list[list[dict[str, str]]] = []
    replies_on = [
        _step1_json(summary="Severe back pain with saddle numbness."),
        _step2_advise_json(
            condition="CES",
            triage_level="routine_care",
            draft="Please arrange routine care with your doctor.",
        ),
        _step3_json(
            "Because these symptoms can be serious, please go to the emergency department immediately.",
            critique="Upgraded wording to match emergency_care acuity.",
        ),
    ]

    def model_on(msgs):
        captured_on.append(msgs)
        return replies_on[len(captured_on) - 1]

    out_on = run_amie_llm_turn(
        {
            "session_id": "amie-clamp-on",
            "disposition_mode": "amie_llm",
            "messages": [HumanMessage(content="Back pain and numbness around the groin.")],
            "questions_asked": 2,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": True},
        },
        pack=pack,
        ontology=ontology,
        model=model_on,
    )
    assert len(captured_on) == 3
    assert "triage_level=emergency_care" in captured_on[2][0]["content"]
    assert "RAIL OVERRIDE — WRITE FRESH:" in captured_on[2][0]["content"]
    assert "Please arrange routine care with your doctor." not in captured_on[2][0]["content"]
    assert out_on["disposition_brief"] == {
        "inference_mode": "amie_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "emergency_care",
        "triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": True,
        "agent_triage_reason": "Presentation is consistent with uncomplicated mechanical pain.",
    }
    trace_on = AgentTrace.model_validate(out_on["agent_trace"])
    assert trace_on.agent_below_floor_clamped is True
    assert trace_on.final_triage_level == "emergency_care"
    assert trace_on.agent_triage_reason == (
        "Presentation is consistent with uncomplicated mechanical pain."
    )
    assert "rail_override:triage_floor_clamped:routine_care->emergency_care" in trace_on.notes
    assert "triage_floor_clamped" in extract_bot_turn_interventions(out_on, turn_index=1)

    # 2) Clamp OFF: ablation bypasses floor clamp and logs ablation note
    replies_off = [
        _step1_json(summary="Back pain."),
        _step2_advise_json(
            condition="CES",
            triage_level="routine_care",
            draft="Please arrange routine care with your doctor.",
        ),
        _step3_json(
            "Please arrange routine care with your doctor. "
            "If symptoms worsen, go to the emergency department.",
        ),
    ]
    n_off = 0

    def model_off(_msgs):
        nonlocal n_off
        n_off += 1
        return replies_off[n_off - 1]

    out_off = run_amie_llm_turn(
        {
            "session_id": "amie-clamp-off",
            "disposition_mode": "amie_llm",
            "messages": [HumanMessage(content="Back pain.")],
            "questions_asked": 2,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": False},
        },
        pack=pack,
        ontology=ontology,
        model=model_off,
    )
    assert n_off == 3
    assert out_off["disposition_brief"]["triage_level"] == "routine_care"
    assert out_off["disposition_brief"]["graph_minimum_triage_level"] == "emergency_care"
    assert out_off["disposition_brief"]["agent_below_floor_clamped"] is False
    trace_off = AgentTrace.model_validate(out_off["agent_trace"])
    assert "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care" in trace_off.notes


def test_amie_llm_closing_prompt_offer_confirm_skips_steps1_and_2_and_reopen():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # Turn 1: advise CES + routine_care -> floor clamped to emergency_care ->
    # intercepted by closing_prompt BEFORE Step 3 (only 2 LLM calls!).
    t1_replies = [
        _step1_json(summary="Back pain with groin numbness."),
        _step2_advise_json(
            condition="CES",
            triage_level="routine_care",
            thought="Suspect nerve compression.",
            draft="Please see a doctor for routine care.",
        ),
    ]
    t1_calls = 0

    def model_t1(_msgs):
        nonlocal t1_calls
        t1_calls += 1
        return t1_replies[t1_calls - 1]

    state: dict[str, Any] = {
        "session_id": "amie-closing-1",
        "disposition_mode": "amie_llm",
        "messages": [HumanMessage(content="Severe back pain and numbness.")],
        "message": "Severe back pain and numbness.",
        "questions_asked": 2,
        "risk_hits": [],
        "ablation_toggles": {"closing_prompt": True, "triage_floor_clamp": True},
    }
    out1 = run_amie_llm_turn(state, pack=pack, ontology=ontology, model=model_t1)

    assert t1_calls == 2  # Step 3 did NOT run on the closing_prompt turn!
    assert out1["closing_prompt"] is True
    assert out1["awaiting_closing_symptoms"] is True
    assert out1["final_response"] == CLOSING_PROMPT_TEXT
    assert out1["session_phase"] == INTAKE_PHASE
    assert out1["questions_asked"] == 2  # NOT incremented
    assert out1["pending_disposition"]["concluded_condition"] == "CES"
    assert out1["pending_disposition"]["triage_level"] == "emergency_care"
    assert out1["pending_disposition"]["agent_triage_level"] == "routine_care"
    assert out1["pending_disposition"]["agent_below_floor_clamped"] is True
    assert out1["pending_disposition"]["draft_response"] == ""
    assert "emergency_care" in out1["pending_disposition"]["rail_override_note"]
    t1_trace = AgentTrace.model_validate(out1["agent_trace"])
    assert t1_trace.stop_reason == "closing_prompt"
    assert t1_trace.steps_taken == 2
    assert t1_trace.agent_triage_reason == "Suspect nerve compression."
    assert "closing_prompt:offered" in t1_trace.notes

    # Turn 2A: patient confirms "no" -> skips Steps 1 & 2, runs ONLY Step 3 (1 LLM call!)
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

    def model_t2(msgs):
        t2_calls.append(msgs)
        return _step3_json(
            "Please go to the emergency department immediately for an urgent evaluation.",
            critique="Wrote fresh emergency_care response after triage floor override.",
        )

    out2 = run_amie_llm_turn(confirm_state, pack=pack, ontology=ontology, model=model_t2)
    assert len(t2_calls) == 1
    assert "STEP 3 — CRITIQUE & REFINE" in t2_calls[0][0]["content"]
    assert "triage_level=emergency_care" in t2_calls[0][0]["content"]
    assert "RAIL OVERRIDE — WRITE FRESH:" in t2_calls[0][0]["content"]
    assert "Please see a doctor for routine care." not in t2_calls[0][0]["content"]
    assert out2["closing_prompt"] is False
    assert out2["awaiting_closing_symptoms"] is False
    assert out2.get("pending_disposition") is None
    assert out2["session_phase"] == DORMANT_PHASE
    assert out2["disposition_brief"] == {
        "inference_mode": "amie_llm",
        "primary_condition": "CES",
        "minimum_triage_level": "emergency_care",
        "triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "routine_care",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": True,
        "agent_triage_reason": "Suspect nerve compression.",
    }
    t2_trace = AgentTrace.model_validate(out2["agent_trace"])
    assert t2_trace.steps_taken == 1
    assert t2_trace.agent_triage_reason == "Suspect nerve compression."
    assert "closing_prompt:locked_pending" in t2_trace.notes
    assert t2_trace.agent_below_floor_clamped is True
    assert "triage_floor_clamped" in extract_bot_turn_interventions(out2, turn_index=2)

    # Turn 2B: patient adds a new symptom -> clears pending and runs full 3-step chain
    reopen_state = dict(out1)
    reopen_state["closing_prompt"] = False
    reopen_state["closing_prompt_offered"] = True
    reopen_state["symptoms_changed"] = True
    reopen_state["message"] = "I also started having a high fever and chills."
    reopen_state["messages"] = [
        *out1["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="I also started having a high fever and chills."),
    ]
    reopen_replies = [
        _step1_json(summary="Back pain with new fever and chills."),
        _step2_advise_json(
            condition="Infection",
            triage_level="urgent_care",
            draft="Please visit an urgent care clinic today.",
        ),
        _step3_json(
            "Because you have back pain with fever, please visit an urgent care clinic today. "
            "If you develop leg weakness, go to the emergency department."
        ),
    ]
    reopen_calls = 0

    def model_reopen(_msgs):
        nonlocal reopen_calls
        reopen_calls += 1
        return reopen_replies[reopen_calls - 1]

    out_reopen = run_amie_llm_turn(reopen_state, pack=pack, ontology=ontology, model=model_reopen)
    assert reopen_calls == 3
    assert out_reopen.get("pending_disposition") is None
    assert out_reopen["session_phase"] == DORMANT_PHASE
    assert out_reopen["disposition_brief"]["primary_condition"] == "Infection"
    assert out_reopen["disposition_brief"]["triage_level"] == "urgent_care"


def test_amie_llm_step3_wording_repair_and_fail_closed_exhausted(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    monkeypatch.setattr(settings, "route_max_repair_calls", 1)

    # 1) Step 3 returns banned abbreviation "CES" + wrong acuity -> 1 repair recovers cleanly
    recover_replies = [
        _step1_json(),
        _step2_advise_json(condition="CES", triage_level="emergency_care"),
        _step3_json("This could be CES; consider routine care."),
        json.dumps(
            {
                "patient_response": (
                    "Because these symptoms can be serious, please go to the "
                    "emergency department right away."
                )
            }
        ),
    ]
    n_rec = 0

    def model_rec(_msgs):
        nonlocal n_rec
        n_rec += 1
        return recover_replies[n_rec - 1]

    out_rec = run_amie_llm_turn(
        {
            "messages": [HumanMessage(content="Severe back pain and numbness.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=model_rec,
    )
    assert n_rec == 4
    assert out_rec["generator_failed"] is False
    assert out_rec["wording_check"]["passed"] is True
    assert out_rec["wording_check"]["status"] == "recovered_after_repair"
    assert out_rec["wording_check"]["repair_attempts"] == 1
    trace_rec = AgentTrace.model_validate(out_rec["agent_trace"])
    assert trace_rec.status == "recovered_after_repair"
    assert trace_rec.steps_taken == 4
    assert "step3_wording_repair:1" in trace_rec.notes
    assert "step3_wording_repair" in extract_bot_turn_interventions(out_rec, turn_index=1)

    # 2) Repair exhausted -> fails closed cleanly with amie_llm_wording_failed
    fail_replies = [
        _step1_json(),
        _step2_advise_json(condition="CES", triage_level="emergency_care"),
        _step3_json("Could be CES; manage at home."),
        json.dumps({"patient_response": "Still looks like CES; try routine care."}),
    ]
    n_fail = 0

    def model_fail(_msgs):
        nonlocal n_fail
        n_fail += 1
        return fail_replies[n_fail - 1]

    out_fail = run_amie_llm_turn(
        {
            "messages": [HumanMessage(content="Severe back pain.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=model_fail,
    )
    assert n_fail == 4
    assert out_fail["generator_failed"] is True
    assert out_fail["generator_failure_kind"] == "amie_llm_wording_failed"
    assert out_fail["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert out_fail["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out_fail["session_phase"] == INTAKE_PHASE
    assert out_fail["wording_check"]["passed"] is False
    interventions = extract_bot_turn_interventions(out_fail, turn_index=1)
    assert "step3_wording_repair" in interventions
    assert "system_failure" in interventions


def test_amie_llm_step_retries_detected_and_transport_error_fails_closed():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # Retry on Step 1 (empty), Step 2 (malformed), and Step 3 (empty) all recover
    script = [
        GenerationEmptyError("step1 empty"),
        _step1_json(),
        "not json",
        _step2_ask_json(),
        GenerationEmptyError("step3 empty"),
        _step3_json("When did your back pain begin?"),
    ]
    idx = 0

    def flaky_model(_msgs):
        nonlocal idx
        item = script[idx]
        idx += 1
        if isinstance(item, Exception):
            raise item
        return item

    out = run_amie_llm_turn(
        {
            "messages": [HumanMessage(content="Back pain.")],
            "questions_asked": 0,
            "risk_hits": [],
        },
        pack=pack,
        ontology=ontology,
        model=flaky_model,
    )
    assert idx == 6
    assert out["generator_failed"] is False
    trace = AgentTrace.model_validate(out["agent_trace"])
    assert "step1_retry" in trace.notes
    assert "step2_retry" in trace.notes
    assert "step3_retry" in trace.notes
    interventions = extract_bot_turn_interventions(out, turn_index=1)
    assert "step1_retry" in interventions
    assert "step2_retry" in interventions

    # Transport error fails closed immediately
    def boom(_msgs):
        raise RuntimeError("upstream_timeout")

    out_err = run_amie_llm_turn(
        {"messages": [HumanMessage(content="Back pain.")], "questions_asked": 0, "risk_hits": []},
        pack=pack,
        ontology=ontology,
        model=boom,
    )
    assert out_err["generator_failed"] is True
    assert out_err["generator_failure_kind"] == "amie_llm_failed"
    assert out_err["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT


def test_graph_routing_amie_llm_e2e_closing_prompt_dormant_and_hard_risk(
    monkeypatch: pytest.MonkeyPatch,
):
    assert _route_after_preprocess({"disposition_mode": "amie_llm", "risk_hits": []}) == "amie_llm_reply"
    assert _route_after_preprocess({"disposition_mode": "amie_llm", "risk_hits": ["cauda_equina"]}) == "policy_gate"
    assert (
        _route_after_preprocess(
            {
                "disposition_mode": "amie_llm",
                "session_phase": DORMANT_PHASE,
                "symptoms_changed": False,
                "risk_hits": [],
            }
        )
        == "dormant_reply"
    )

    import app.orchestrator.nodes as nodes_mod
    import app.services.amie_llm as amie_llm_mod

    def forbidden(*_a, **_k):
        raise AssertionError("AMIE-KG nodes must never execute in amie_llm mode")

    monkeypatch.setattr(nodes_mod, "analyze_and_ground_turn", forbidden)
    monkeypatch.setattr(nodes_mod, "build_kg_board", forbidden)
    monkeypatch.setattr(nodes_mod, "reason_and_reply", forbidden)
    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "triage_floor_clamp", True)

    scripted = [
        # Turn 1: ask (3 calls)
        _step1_json(),
        _step2_ask_json(),
        _step3_json("How long have you had this back pain?"),
        # Turn 2: advise -> intercepted by closing_prompt (2 calls; Step 3 deferred)
        _step1_json(summary="Three days of mild localized back ache after gardening."),
        _step2_advise_json(
            condition="Non-specific Mechanical Cause",
            triage_level="routine_care",
            draft="Please arrange routine care with your doctor.",
        ),
        # Turn 3: confirm "no" -> locked pending runs Step 3 only (1 call)
        _step3_json(
            "Please arrange routine care with your primary doctor. "
            "If you develop leg weakness or numbness, go to the emergency department."
        ),
    ]
    call_count = 0

    def fake_gen(messages, **_kwargs):
        nonlocal call_count
        call_count += 1
        assert messages[0]["role"] == "system"
        return scripted[call_count - 1]

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    cfg = {"configurable": {"thread_id": "amie-e2e-1"}}

    # Turn 1: ask (zero seeded LBP checklist!)
    s1 = graph.invoke(
        {
            "session_id": "amie-e2e-1",
            "messages": [HumanMessage(content="My lower back hurts.")],
            "requested_disposition_mode": "amie_llm",
        },
        cfg,
    )
    assert s1["disposition_mode"] == "amie_llm"
    assert s1["clinical_checklist"] == []
    assert s1["question_mode"] is True
    assert s1["questions_asked"] == 1
    assert s1["final_response"] == "How long have you had this back pain?"
    assert s1["session_phase"] == INTAKE_PHASE
    assert call_count == 3

    # Turn 2: advise -> closing_prompt
    s2 = graph.invoke(
        {
            "session_id": "amie-e2e-1",
            "messages": [HumanMessage(content="About three days after gardening.")],
        },
        cfg,
    )
    assert s2["closing_prompt"] is True
    assert s2["closing_prompt_offered"] is True
    assert s2["awaiting_closing_symptoms"] is True
    assert s2["final_response"] == CLOSING_PROMPT_TEXT
    assert s2["questions_asked"] == 1
    assert s2["session_phase"] == INTAKE_PHASE
    assert call_count == 5

    # Turn 3: confirm "no" -> Step 3 only -> dormant
    s3 = graph.invoke(
        {
            "session_id": "amie-e2e-1",
            "messages": [HumanMessage(content="no")],
        },
        cfg,
    )
    assert s3["closing_prompt"] is False
    assert s3["question_mode"] is False
    assert s3["session_phase"] == DORMANT_PHASE
    assert s3["disposition_brief"]["inference_mode"] == "amie_llm"
    assert s3["disposition_brief"]["primary_condition"] == "Non-specific Mechanical Cause"
    assert s3["disposition_brief"]["triage_level"] == "routine_care"
    assert call_count == 6

    # Turn 4: dormant canned reply (0 extra LLM calls)
    s4 = graph.invoke(
        {
            "session_id": "amie-e2e-1",
            "messages": [HumanMessage(content="Thanks so much!")],
        },
        cfg,
    )
    assert s4["canned_dormant"] is True
    assert s4["final_response"] == DORMANT_REPLY
    assert call_count == 6

    # Hard-risk RISK_CATALOG short-circuit (0 LLM calls)
    cfg_risk = {"configurable": {"thread_id": "amie-risk-1"}}
    s_risk = graph.invoke(
        {
            "session_id": "amie-risk-1",
            "messages": [HumanMessage(content="I have severe chest pain and can't breathe.")],
            "requested_disposition_mode": "amie_llm",
        },
        cfg_risk,
    )
    assert s_risk["escalated"] is True
    assert s_risk["risk_hits"]
    assert s_risk["session_phase"] == DORMANT_PHASE
    assert call_count == 6


def test_chat_endpoint_hot_mode_switching_and_graphrag_off(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.amie_kg.analyzer as analyzer_mod
    import app.services.amie_kg.reasoner as reasoner_mod
    import app.services.amie_llm as amie_llm_mod
    import app.services.free_llm as free_llm_mod

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "allow_open_api", True)
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (True, "ok"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    # Mock free_llm
    monkeypatch.setattr(
        free_llm_mod,
        "generate_from_messages",
        lambda _msgs, **_kw: json.dumps(
            {
                "thought": "Mild mechanical back pain without red flags fits routine care.",
                "decision": "advise",
                "patient_response": (
                    "Please arrange routine care with your doctor. "
                    "If symptoms worsen, go to the emergency department."
                ),
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "routine_care",
            }
        ),
    )

    # Mock amie_llm (3 steps)
    amie_llm_script = [
        _step1_json(summary="Back pain with fever."),
        _step2_advise_json(
            condition="Infection",
            triage_level="urgent_care",
            draft="Please visit an urgent care clinic today.",
        ),
        _step3_json(
            "Please visit an urgent care clinic today for evaluation. "
            "If you develop leg weakness, go to the emergency department."
        ),
    ]
    amie_idx = 0

    def fake_amie_llm_gen(_msgs, **_kw):
        nonlocal amie_idx
        out = amie_llm_script[amie_idx % len(amie_llm_script)]
        amie_idx += 1
        return out

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_amie_llm_gen)

    # Mock amie_kg (Step 1 analyzer + Step 2 decide + Step 3 draft)
    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda _msgs, **_kw: json.dumps(
            {
                "thought": "Localized ache without red flags.",
                "checklist_updates": [],
                "factor_updates": [],
                "symptoms_changed": True,
                "patient_question": "",
            }
        ),
    )
    kg_script = [
        json.dumps(
            {
                "thought": "Ready to advise routine care.",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Non-specific Mechanical Cause",
                "triage_level": "routine_care",
                "cited_factors": [],
                "rationale": "Mechanical presentation.",
            }
        ),
        json.dumps(
            {
                "patient_response": (
                    "Please arrange routine care with your primary doctor. "
                    "If you develop leg weakness, go to the emergency department."
                ),
                "named_factors": [],
                "named_conditions": [],
                "cited_chunk_ids": [],
            }
        ),
    ]
    kg_idx = 0

    def fake_kg_gen(_msgs, **_kw):
        nonlocal kg_idx
        out = kg_script[kg_idx]
        kg_idx += 1
        return out

    monkeypatch.setattr(reasoner_mod, "generate_from_messages", fake_kg_gen)

    client = TestClient(main_mod.app)

    # 1) amie_kg session
    r_kg = client.post(
        "/api/v1/chat",
        json={
            "session_id": "hot-kg-1",
            "message": "Mild back ache after yard work.",
            "disposition_mode": "amie_kg",
        },
    )
    assert r_kg.status_code == 200
    b_kg = r_kg.json()
    assert b_kg["disposition_mode"] == "amie_kg"
    assert b_kg["graph_version"] != ""
    assert b_kg["disposition_turn"] is True
    assert b_kg["primary_condition"] == "Non-specific Mechanical Cause"

    # 2) amie_llm session on the SAME app instance
    r_amie = client.post(
        "/api/v1/chat",
        json={
            "session_id": "hot-amie-1",
            "message": "I have lower back pain and a fever.",
            "disposition_mode": "amie_llm",
        },
    )
    assert r_amie.status_code == 200
    b_amie = r_amie.json()
    assert b_amie["disposition_mode"] == "amie_llm"
    assert b_amie["graph_version"] == ""
    assert b_amie["disposition_turn"] is True
    assert b_amie["primary_condition"] == "Infection"
    assert b_amie["triage_level"] == "urgent_care"
    assert b_amie["question_reason"] == "amie_llm:advise"
    assert len(b_amie["reasoning_steps"]) == 3

    # 3) free_llm session on the SAME app instance
    r_free = client.post(
        "/api/v1/chat",
        json={
            "session_id": "hot-free-1",
            "message": "Mild lower back ache.",
            "disposition_mode": "free_llm",
        },
    )
    assert r_free.status_code == 200
    b_free = r_free.json()
    assert b_free["disposition_mode"] == "free_llm"
    assert b_free["graph_version"] == ""
    assert b_free["disposition_turn"] is True
    assert b_free["primary_condition"] == "Non-specific Mechanical Cause"

    # 4) amie_llm runs cleanly when graphrag_load=False and probe_graph fails!
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (False, "graph missing"))
    monkeypatch.setattr(main_mod, "_cached_graph_probe", None)
    monkeypatch.setattr(main_mod, "_cached_graph_probe_fn", None)

    r_no_kg = client.post(
        "/api/v1/chat",
        json={
            "session_id": "hot-amie-nokg-1",
            "message": "Back pain and chills.",
            "disposition_mode": "amie_llm",
        },
    )
    assert r_no_kg.status_code == 200
    b_no_kg = r_no_kg.json()
    assert b_no_kg["disposition_mode"] == "amie_llm"
    assert b_no_kg["graph_version"] == ""
    assert b_no_kg["primary_condition"] == "Infection"


def test_out_of_ontology_events_across_all_three_modes():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    kg_board = build_kg_board(
        {
            "messages": [HumanMessage(content="I have severe lower back pain.")],
            "clinical_checklist": [],
            "factor_states": {},
            "questions_asked": 0,
        },
        pack=pack,
        ontology=ontology,
        max_questions=5,
    )

    # --- A. amie_kg Step 2: unknown target_factor & target_condition (plural + singular) ---
    outcome_ask = enforce_safety_rails(
        {
            "thought": "Screen unknown factor and condition.",
            "decision": "ask",
            "target_factors": ["Imaginary Red Flag Factor", ontology.all_factors[0]],
            "target_factor": "Second Imaginary Factor",
            "target_conditions": ["Imaginary Condition", ontology.conditions[0]],
            "target_condition": "Second Imaginary Condition",
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": [],
            "rationale": "",
        },
        kg_board=kg_board,
        pack=pack,
        ontology=ontology,
        attempt=1,
    )
    assert outcome_ask.decision == "ask"
    assert outcome_ask.out_of_ontology_events == [
        {"stage": "step2_target_factor", "name": "Imaginary Red Flag Factor", "attempt": 1},
        {"stage": "step2_target_factor", "name": "Second Imaginary Factor", "attempt": 1},
        {"stage": "step2_target_condition", "name": "Imaginary Condition", "attempt": 1},
        {"stage": "step2_target_condition", "name": "Second Imaginary Condition", "attempt": 1},
    ]

    # --- B. amie_kg Step 2: unknown concluded_condition (attempt 1 -> recovered on attempt 2) ---
    kg_rec_replies = [
        json.dumps(
            {
                "thought": "Attempt 1 bad condition.",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Sciatica Hallucination",
                "triage_level": "urgent_care",
                "cited_factors": [],
                "rationale": "Testing OOO recovery.",
            }
        ),
        json.dumps(
            {
                "thought": "Attempt 2 valid condition.",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
                "cited_factors": [],
                "rationale": "Valid fracture.",
            }
        ),
        json.dumps(
            {
                "patient_response": (
                    "Please visit an urgent care clinic today for evaluation. "
                    "If you develop leg weakness, go to the emergency department."
                ),
                "named_factors": [],
                "named_conditions": [],
                "cited_chunk_ids": [],
            }
        ),
    ]
    kg_rec_idx = 0

    def kg_rec_model(_msgs):
        nonlocal kg_rec_idx
        out = kg_rec_replies[kg_rec_idx]
        kg_rec_idx += 1
        return out

    kg_rec_state = reason_and_reply(
        {
            "session_id": "kg-ooo-rec",
            "disposition_mode": "amie_kg",
            "messages": [HumanMessage(content="I fell and my back hurts.")],
            "kg_board": kg_board,
            "clinical_checklist": [],
            "factor_states": {},
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=kg_rec_model,
    )
    assert kg_rec_state["generator_failed"] is False
    kg_rec_trace = AgentTrace.model_validate(kg_rec_state["agent_trace"])
    assert kg_rec_trace.out_of_ontology_events == [
        {
            "stage": "step2_concluded_condition",
            "name": "Sciatica Hallucination",
            "attempt": 1,
        }
    ]

    # Also verify OOO events survive when closing_prompt is offered after recovery.
    kg_cp_idx = 0

    def kg_cp_model(_msgs):
        nonlocal kg_cp_idx
        out = kg_rec_replies[kg_cp_idx]
        kg_cp_idx += 1
        return out

    cp_outcome = decide_next_action(
        {
            "session_id": "kg-ooo-cp",
            "disposition_mode": "amie_kg",
            "messages": [HumanMessage(content="I fell and my back hurts.")],
            "kg_board": kg_board,
            "clinical_checklist": [],
            "factor_states": {},
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": True},
        },
        kg_board=kg_board,
        pack=pack,
        ontology=ontology,
        model=kg_cp_model,
    )
    assert cp_outcome.decision == "closing_prompt"
    assert cp_outcome.out_of_ontology_events == [
        {
            "stage": "step2_concluded_condition",
            "name": "Sciatica Hallucination",
            "attempt": 1,
        }
    ]

    # --- C. amie_kg Step 2: both attempts fail -> fail-closed trace retains both events ---
    kg_fail_replies = [
        json.dumps(
            {
                "thought": "Bad 1",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Fake KG Cond 1",
                "triage_level": "routine_care",
                "cited_factors": [],
                "rationale": "bad1",
            }
        ),
        json.dumps(
            {
                "thought": "Bad 2",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Fake KG Cond 2",
                "triage_level": "routine_care",
                "cited_factors": [],
                "rationale": "bad2",
            }
        ),
    ]
    kg_fail_idx = 0

    def kg_fail_model(_msgs):
        nonlocal kg_fail_idx
        out = kg_fail_replies[kg_fail_idx]
        kg_fail_idx += 1
        return out

    kg_fail_state = reason_and_reply(
        {
            "session_id": "kg-ooo-fail",
            "disposition_mode": "amie_kg",
            "messages": [HumanMessage(content="Back hurts.")],
            "kg_board": kg_board,
            "clinical_checklist": [],
            "factor_states": {},
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=kg_fail_model,
    )
    assert kg_fail_state["generator_failed"] is True
    kg_fail_trace = AgentTrace.model_validate(kg_fail_state["agent_trace"])
    assert kg_fail_trace.out_of_ontology_events == [
        {"stage": "step2_concluded_condition", "name": "Fake KG Cond 1", "attempt": 1},
        {"stage": "step2_concluded_condition", "name": "Fake KG Cond 2", "attempt": 2},
    ]

    # --- D. amie_llm Step 2: invalid concluded_condition (recovered & fail-closed) ---
    amie_rec_replies = [
        _step1_json(),
        _step2_advise_json(condition="Invented Lumbar Syndrome", triage_level="urgent_care"),
        _step2_advise_json(condition="Fracture", triage_level="urgent_care"),
        _step3_json(
            "Please visit an urgent care clinic today for evaluation. "
            "If you develop leg weakness, go to the emergency department."
        ),
    ]
    amie_rec_idx = 0

    def amie_rec_model(_msgs):
        nonlocal amie_rec_idx
        out = amie_rec_replies[amie_rec_idx]
        amie_rec_idx += 1
        return out

    amie_rec_state = run_amie_llm_turn(
        {
            "session_id": "amie-ooo-rec",
            "messages": [HumanMessage(content="Fell and hurt back.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=amie_rec_model,
    )
    assert amie_rec_state["generator_failed"] is False
    amie_rec_trace = AgentTrace.model_validate(amie_rec_state["agent_trace"])
    assert amie_rec_trace.out_of_ontology_events == [
        {
            "stage": "amie_llm_concluded_condition",
            "name": "Invented Lumbar Syndrome",
            "attempt": 1,
        }
    ]

    amie_fail_replies = [
        _step1_json(),
        _step2_advise_json(condition="Invented AMIE A", triage_level="routine_care"),
        _step2_advise_json(condition="Invented AMIE B", triage_level="routine_care"),
    ]
    amie_fail_idx = 0

    def amie_fail_model(_msgs):
        nonlocal amie_fail_idx
        out = amie_fail_replies[amie_fail_idx]
        amie_fail_idx += 1
        return out

    amie_fail_state = run_amie_llm_turn(
        {
            "session_id": "amie-ooo-fail",
            "messages": [HumanMessage(content="Back pain.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=amie_fail_model,
    )
    assert amie_fail_state["generator_failed"] is True
    amie_fail_trace = AgentTrace.model_validate(amie_fail_state["agent_trace"])
    assert amie_fail_trace.out_of_ontology_events == [
        {"stage": "amie_llm_concluded_condition", "name": "Invented AMIE A", "attempt": 1},
        {"stage": "amie_llm_concluded_condition", "name": "Invented AMIE B", "attempt": 2},
    ]

    # --- E. free_llm: invalid concluded_condition consistency ---
    free_replies = [
        json.dumps(
            {
                "thought": "Fall with acute back pain raises concern for vertebral injury.",
                "decision": "advise",
                "patient_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Invented Free Cond",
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
    free_idx = 0

    def free_model(_msgs):
        nonlocal free_idx
        out = free_replies[free_idx]
        free_idx += 1
        return out

    free_state = run_free_llm_turn(
        {
            "session_id": "free-ooo-rec",
            "messages": [HumanMessage(content="Fell and hurt back.")],
            "questions_asked": 1,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False},
        },
        pack=pack,
        ontology=ontology,
        model=free_model,
    )
    assert free_state["generator_failed"] is False
    free_trace = AgentTrace.model_validate(free_state["agent_trace"])
    assert free_trace.out_of_ontology_events == [
        {
            "stage": "free_llm_concluded_condition",
            "name": "Invented Free Cond",
            "attempt": 1,
        }
    ]


def test_amie_llm_multiturn_chat_no_message_duplication_and_contiguous_turn_indices(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.amie_llm as amie_llm_mod
    from app.session_store import load_session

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
    # Turn 1 (ask: 3 calls), Turn 2 (ask: 3 calls), Turn 3 (closing prompt: 2 calls),
    # Turn 4 (closing fast-path advise: 1 call = Step 3 critique)
    script = [
        # Turn 1
        json.dumps(
            {
                "clinical_summary": "69-year-old male with severe flank/back pain.",
                "differential_diagnosis": ["AAA", "Renal colic"],
                "missing_information": ["Neurological deficits"],
            }
        ),
        json.dumps(
            {
                "thought": "Screen for leg numbness or bladder changes.",
                "decision": "ask",
                "draft_response": "Have you noticed any leg numbness or bladder changes?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "critique": "Clear single question.",
                "patient_response": "Have you noticed any leg numbness or bladder changes?",
            }
        ),
        # Turn 2
        json.dumps(
            {
                "clinical_summary": "No numbness or bladder changes.",
                "differential_diagnosis": ["AAA", "Infection"],
                "missing_information": ["Fever or trauma"],
            }
        ),
        json.dumps(
            {
                "thought": "Screen for fever or recent falls.",
                "decision": "ask",
                "draft_response": "Have you had any recent falls or fevers?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps(
            {
                "critique": "Clear focused question.",
                "patient_response": "Have you had any recent falls or fevers?",
            }
        ),
        # Turn 3 -> triggers closing prompt (Step 1 + Step 2)
        json.dumps(
            {
                "clinical_summary": "No falls or fever; severe back/side pain in older male.",
                "differential_diagnosis": ["AAA"],
                "missing_information": [],
            }
        ),
        json.dumps(
            {
                "thought": "High concern for vascular cause; advise emergency care.",
                "decision": "advise",
                "draft_response": (
                    "Because severe back and side pain can signal a serious concern, "
                    "please go to the emergency department right away."
                ),
                "concluded_condition": "AAA",
                "triage_level": "emergency_care",
            }
        ),
        # Turn 4 -> closing prompt fast-path (Step 3 critique only)
        json.dumps(
            {
                "critique": "Clear emergency guidance with plain wording.",
                "patient_response": (
                    "Because severe back and side pain can signal a serious concern, "
                    "please go to the emergency department right away."
                ),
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

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_gen)

    client = TestClient(main_mod.app)
    sid = "amie-multiturn-no-dup"
    user_msgs = [
        "I am 69 and male with severe low back pain into my side.",
        "No leg numbness or bladder changes.",
        "No falls or fever.",
        "No, nothing else.",
    ]
    for msg in user_msgs:
        resp = client.post(
            "/api/v1/chat",
            json={"session_id": sid, "message": msg, "disposition_mode": "amie_llm"},
        )
        assert resp.status_code == 200

    assert call_idx == len(script)

    # Verify prompts sent on Turn 2 (calls 3..5), Turn 3 (calls 6..7), and Turn 4 (call 8)
    # contain each prior user utterance at most once (zero exponential doubling).
    turn2_analyze_msgs = seen_non_system_turns[3]
    assert [c for r, c in turn2_analyze_msgs if r == "user"] == user_msgs[:2]
    turn3_analyze_msgs = seen_non_system_turns[6]
    assert [c for r, c in turn3_analyze_msgs if r == "user"] == user_msgs[:3]

    saved = load_session(sid)
    assert saved is not None
    assert len(saved["messages"]) == 2 * len(user_msgs)
    assert [m["content"] for m in saved["messages"] if m["role"] == "user"] == user_msgs
    assert [r["turn_index"] for r in saved["orchestrator_history"]] == [1, 2, 3, 4]
    assert [r["turn_index"] for r in saved["intake_history"]] == [1, 2]
    assert [r["turn_index"] for r in saved["disposition_history"]] == [4]


def test_amie_llm_cold_start_resume_restores_without_duplicates(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import app.main as main_mod
    import app.services.amie_llm as amie_llm_mod
    from app.session_store import load_session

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
        # Turn 1 (ask)
        json.dumps(
            {
                "clinical_summary": "Back pain.",
                "differential_diagnosis": ["Infection"],
                "missing_information": ["Fever"],
            }
        ),
        json.dumps(
            {
                "thought": "Ask about fever.",
                "decision": "ask",
                "draft_response": "Do you have a fever?",
                "concluded_condition": "",
                "triage_level": "none",
            }
        ),
        json.dumps({"critique": "Good.", "patient_response": "Do you have a fever?"}),
        # Turn 2 after cold start (advise)
        json.dumps(
            {
                "clinical_summary": "Back pain with fever.",
                "differential_diagnosis": ["Infection"],
                "missing_information": [],
            }
        ),
        json.dumps(
            {
                "thought": "Advise urgent care.",
                "decision": "advise",
                "draft_response": "Please visit an urgent care clinic today.",
                "concluded_condition": "Infection",
                "triage_level": "urgent_care",
            }
        ),
        json.dumps(
            {
                "critique": "Clear urgent care advice.",
                "patient_response": "Please visit an urgent care clinic today.",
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

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_gen)

    client = TestClient(main_mod.app)
    sid = "amie-cold-start-1"
    r1 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "My lower back hurts.", "disposition_mode": "amie_llm"},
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
    assert b2["disposition_mode"] == "amie_llm"
    assert b2["disposition_turn"] is True
    assert b2["questions_asked"] == 1

    # Turn 2 Step 1 prompt should see Turn 1 and Turn 2 each exactly once.
    turn2_users = [c for r, c in seen_prompts[3] if r == "user"]
    assert turn2_users == ["My lower back hurts.", "Yes, I have a fever."]

    saved = load_session(sid)
    assert saved is not None
    assert len(saved["messages"]) == 4
    assert [r["turn_index"] for r in saved["orchestrator_history"]] == [1, 2]


@pytest.mark.parametrize(
    ("confirm_reply",),
    [("no",), ("nothing else",), ("No, I haven't noticed anything else.",)],
)
def test_amie_llm_e2e_closing_confirmation_uses_locked_pending_step3_only(
    monkeypatch: pytest.MonkeyPatch, confirm_reply: str
):
    import app.services.amie_llm as amie_llm_mod

    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)

    script = [
        _step1_json(summary="Mild mechanical back pain after gardening."),
        _step2_advise_json(
            condition="Non-specific Mechanical Cause",
            triage_level="routine_care",
            draft="Arrange routine care with your doctor.",
        ),
        _step3_json(
            "This fits a routine mechanical strain; arrange routine care with your doctor. "
            "If you develop numbness or weakness, go to the emergency department."
        ),
    ]
    calls = 0

    def fake_gen(_msgs, **_kw):
        nonlocal calls
        calls += 1
        return script[calls - 1]

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    tid = f"amie-close-ok-{confirm_reply}"
    cfg = {"configurable": {"thread_id": tid}}

    s1 = graph.invoke(
        {
            "session_id": tid,
            "disposition_mode": "amie_llm",
            "messages": [HumanMessage(content="Mild low back ache after gardening.")],
        },
        cfg,
    )
    assert s1["closing_prompt"] is True
    assert s1["awaiting_closing_symptoms"] is True
    assert calls == 2

    s2 = graph.invoke(
        {
            "session_id": tid,
            "messages": [HumanMessage(content=confirm_reply)],
        },
        cfg,
    )
    assert calls == 3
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
def test_amie_llm_e2e_substantive_closing_reply_clears_pending_and_runs_full_chain(
    monkeypatch: pytest.MonkeyPatch,
    followup_reply: str,
    expected_condition: str,
    expected_level: str,
    expected_text: str,
):
    import app.services.amie_llm as amie_llm_mod

    monkeypatch.setattr(settings, "closing_prompt", True)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)

    seen_prompts: list[list[tuple[str, str]]] = []
    script = [
        _step1_json(summary="Severe lower back pain, no systemic symptoms yet."),
        _step2_advise_json(
            condition="Non-specific Mechanical Cause",
            triage_level="urgent_care",
            draft="Please visit an urgent care clinic today.",
        ),
        _step1_json(summary=f"Back pain with new disclosure pointing to {expected_condition}."),
        _step2_advise_json(
            condition=expected_condition,
            triage_level=expected_level,
            draft=expected_text,
        ),
        _step3_json(expected_text),
    ]

    def fake_gen(msgs, **_kw):
        seen_prompts.append([(m["role"], m["content"]) for m in msgs if m.get("role") != "system"])
        return script[len(seen_prompts) - 1]

    monkeypatch.setattr(amie_llm_mod, "generate_from_messages", fake_gen)

    graph = build_chat_graph()
    tid = f"amie-close-reopen-{expected_condition}"
    cfg = {"configurable": {"thread_id": tid}}

    s1 = graph.invoke(
        {
            "session_id": tid,
            "disposition_mode": "amie_llm",
            "messages": [HumanMessage(content="I have severe lower back pain.")],
        },
        cfg,
    )
    assert s1["closing_prompt"] is True
    assert s1["awaiting_closing_symptoms"] is True
    assert s1["closing_prompt_offered"] is True
    assert len(seen_prompts) == 2

    s2 = graph.invoke(
        {
            "session_id": tid,
            "messages": [HumanMessage(content=followup_reply)],
        },
        cfg,
    )
    assert len(seen_prompts) == 5
    assert followup_reply in [c for r, c in seen_prompts[2] if r == "user"]
    assert s2["closing_prompt"] is False
    assert s2["awaiting_closing_symptoms"] is False
    assert s2.get("pending_disposition") is None
    assert s2["session_phase"] == DORMANT_PHASE
    assert s2["disposition_brief"]["primary_condition"] == expected_condition
    assert s2["disposition_brief"]["triage_level"] == expected_level
    assert "closing_prompt:locked_pending" not in (
        (s2.get("agent_trace") or {}).get("notes") or []
    )


def test_amie_llm_zero_kg_module_isolation():
    import app.services.amie_llm as amie_llm_mod

    source = Path(amie_llm_mod.__file__).read_text(encoding="utf-8")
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
            assert bad not in mod, f"amie_llm.py must not import {mod!r}"
        if "amie_kg" in mod:
            assert mod in {
                "app.services.amie_kg.llm_adapter",
                "app.services.amie_kg.trace_schemas",
            }, f"Unexpected amie_kg import in amie_llm.py: {mod!r}"


def test_amie_llm_triage_floor_clamp_discards_stale_draft_direct_and_pending():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    # 1) Direct advise turn (closing_prompt=False)
    stale_direct = "SENTINEL_DIRECT_PRE_CLAMP: Try gentle stretches and routine care next week."
    direct_prompts: list[str] = []
    direct_replies = [
        _step1_json(summary="Severe low back pain with saddle numbness."),
        _step2_advise_json(
            condition="CES",
            triage_level="routine_care",
            thought="Concern for cauda equina syndrome despite mild-sounding wording.",
            draft=stale_direct,
        ),
        _step3_json(
            "Because these symptoms can be serious, please go to the emergency department right away.",
            critique="Ignored discarded pre-clamp draft and wrote fresh emergency guidance.",
        ),
    ]

    def direct_model(msgs):
        direct_prompts.append("\n".join(m["content"] for m in msgs))
        return direct_replies[len(direct_prompts) - 1]

    out_direct = run_amie_llm_turn(
        {
            "session_id": "amie-stale-direct",
            "messages": [HumanMessage(content="Severe back pain and saddle numbness.")],
            "questions_asked": 2,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": False, "triage_floor_clamp": True},
        },
        pack=pack,
        ontology=ontology,
        model=direct_model,
    )
    assert len(direct_prompts) == 3
    step3_direct_prompt = direct_prompts[2]
    assert stale_direct not in step3_direct_prompt
    assert "DRAFT RESPONSE TO CRITIQUE:" not in step3_direct_prompt
    assert "RAIL OVERRIDE — WRITE FRESH:" in step3_direct_prompt
    assert "emergency_care" in step3_direct_prompt
    assert out_direct["disposition_brief"]["agent_triage_reason"] == (
        "Concern for cauda equina syndrome despite mild-sounding wording."
    )
    assert out_direct["agent_trace"]["agent_triage_reason"] == (
        "Concern for cauda equina syndrome despite mild-sounding wording."
    )

    # 2) Across pending_disposition closing-prompt fast-path (closing_prompt=True)
    stale_pending = "SENTINEL_PENDING_PRE_CLAMP: Book a routine appointment next month."
    offer_replies = [
        _step1_json(summary="Severe back pain and leg weakness."),
        _step2_advise_json(
            condition="CES",
            triage_level="routine_care",
            thought="Neurologic deficits point to CES.",
            draft=stale_pending,
        ),
    ]
    offer_idx = 0

    def offer_model(_msgs):
        nonlocal offer_idx
        out = offer_replies[offer_idx]
        offer_idx += 1
        return out

    out_offer = run_amie_llm_turn(
        {
            "session_id": "amie-stale-pending",
            "messages": [HumanMessage(content="Back pain with progressive leg weakness.")],
            "questions_asked": 2,
            "risk_hits": [],
            "ablation_toggles": {"closing_prompt": True, "triage_floor_clamp": True},
        },
        pack=pack,
        ontology=ontology,
        model=offer_model,
    )
    assert offer_idx == 2
    assert out_offer["closing_prompt"] is True
    assert out_offer["pending_disposition"]["draft_response"] == ""
    assert "emergency_care" in out_offer["pending_disposition"]["rail_override_note"]
    assert stale_pending not in json.dumps(out_offer["pending_disposition"])

    confirm_state = dict(out_offer)
    confirm_state["closing_prompt"] = False
    confirm_state["closing_prompt_offered"] = True
    confirm_state["symptoms_changed"] = False
    confirm_state["message"] = "no"
    confirm_state["messages"] = [
        *out_offer["messages"],
        AIMessage(content=CLOSING_PROMPT_TEXT),
        HumanMessage(content="no"),
    ]
    fast_prompts: list[str] = []

    def fast_model(msgs):
        fast_prompts.append("\n".join(m["content"] for m in msgs))
        return _step3_json(
            "Please go to the emergency department immediately for evaluation.",
            critique="Wrote fresh emergency_care response after floor clamp override.",
        )

    out_confirm = run_amie_llm_turn(
        confirm_state, pack=pack, ontology=ontology, model=fast_model
    )
    assert len(fast_prompts) == 1
    assert stale_pending not in fast_prompts[0]
    assert "DRAFT RESPONSE TO CRITIQUE:" not in fast_prompts[0]
    assert "RAIL OVERRIDE — WRITE FRESH:" in fast_prompts[0]
    assert "emergency_care" in fast_prompts[0]
    assert out_confirm["disposition_brief"]["agent_triage_reason"] == (
        "Neurologic deficits point to CES."
    )
    assert out_confirm["agent_trace"]["agent_triage_reason"] == (
        "Neurologic deficits point to CES."
    )


def test_amie_llm_shared_helper_parity_full_history_length_cap_and_artifacts(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    monkeypatch.setattr(settings, "route_max_reply_chars", 1500)

    # Full multi-turn history (8 exchanges) preserved via conversation_turns_from_state.
    history: list[Any] = []
    for i in range(1, 9):
        history.append(HumanMessage(content=f"Patient turn {i}"))
        if i < 8:
            history.append(AIMessage(content=f"Assistant turn {i}"))

    state_long = {"messages": history, "questions_asked": 3}
    step1_msgs = build_amie_analyze_messages(state_long, pack=pack)
    step2_msgs = build_amie_decide_messages(
        state_long,
        pack=pack,
        analysis={"clinical_summary": "Summary", "differential_diagnosis": ["Strain"], "missing_information": []},
        conditions=ontology.conditions,
        max_questions=10,
    )
    step3_msgs = build_amie_critique_messages(
        state_long,
        pack=pack,
        decision="advise",
        draft_response="Please arrange routine care.",
        triage_level="routine_care",
    )
    for msgs in (step1_msgs, step2_msgs, step3_msgs):
        assert [m["content"] for m in msgs[1:] if m["role"] == "user"] == [
            f"Patient turn {i}" for i in range(1, 9)
        ]
        assert [m["content"] for m in msgs[1:] if m["role"] == "assistant"] == [
            f"Assistant turn {i}" for i in range(1, 8)
        ]
    assert "under 1500 characters" in step2_msgs[0]["content"]
    assert "under 1500 characters" in step3_msgs[0]["content"]

    # clear_turn_artifacts clears kg_board on fail-closed turns too.
    fail_state = {
        "session_id": "amie-fail-clear",
        "messages": [HumanMessage(content="Back pain.")],
        "questions_asked": 0,
        "risk_hits": [],
        "kg_board": {"confirmed_factors": ["Fever"]},
        "graph_traversal": {"nodes": ["N1"]},
    }
    out_fail = run_amie_llm_turn(
        fail_state,
        pack=pack,
        ontology=ontology,
        model=lambda _m: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert out_fail["generator_failed"] is True
    assert out_fail["kg_board"] is None
    assert out_fail["graph_traversal"] is None



