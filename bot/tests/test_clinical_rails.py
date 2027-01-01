"""Unit tests for Phase 1 shared clinical rails, AMIE critique core, message helpers, and structured JSON adapter."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.domains import get_domain_pack
from app.orchestrator.messages import (
    conversation_turns_from_state,
    recent_conversation_turns,
)
from app.services.amie_critique import (
    AMIE_CRITIQUE_SCHEMA,
    CritiquePayload,
    build_critique_review_lines,
    build_critique_schema,
    build_draft_section,
    run_critique_and_verify,
    validate_critique_payload,
)
from app.services.amie_kg.llm_adapter import invoke_structured_json
from app.services.amie_kg.trace_schemas import AgentStep
from app.services.clinical_rails import (
    WORDING_REPAIR_SCHEMA,
    WORDING_REPAIR_WITH_CHUNKS_SCHEMA,
    acuity_wording_rules,
    apply_fail_closed_state,
    apply_triage_floor_rail,
    build_minimal_disposition_brief,
    build_wording_check_dict,
    clean_conditions,
    clear_turn_artifacts,
    condition_minimum_triage_level,
    explain_wording_failures,
    max_reply_chars,
    repair_patient_wording,
    resolve_non_kg_closing_confirmation,
    str_list,
    verify_patient_wording,
)
from app.services.generator_backends import GenerationEmptyError


def test_condition_minimum_triage_level_and_floor_rail_modes():
    pack = get_domain_pack()
    assert condition_minimum_triage_level("CES", pack) == "emergency_care"
    assert condition_minimum_triage_level("AAA", pack) == "emergency_care"
    assert condition_minimum_triage_level("Fracture", pack) == "urgent_care"
    assert condition_minimum_triage_level("Non-specific Mechanical Cause", pack) == "routine_care"

    # Clamp ON via state: below-floor raises to floor and logs rail_override
    clamped = apply_triage_floor_rail(
        {"ablation_toggles": {"triage_floor_clamp": True}},
        concluded_condition="CES",
        raw_triage_level="routine_care",
        pack=pack,
    )
    assert clamped.effective_level == "emergency_care"
    assert clamped.floor_level == "emergency_care"
    assert clamped.agent_level == "routine_care"
    assert clamped.clamped is True
    assert clamped.escalated is False
    assert clamped.note == "rail_override:triage_floor_clamped:routine_care->emergency_care"

    # Clamp OFF via state: bypasses floor and logs ablation note
    bypassed = apply_triage_floor_rail(
        {"ablation_toggles": {"triage_floor_clamp": False}},
        concluded_condition="CES",
        raw_triage_level="routine_care",
        pack=pack,
    )
    assert bypassed.effective_level == "routine_care"
    assert bypassed.floor_level == "emergency_care"
    assert bypassed.agent_level == "routine_care"
    assert bypassed.clamped is False
    assert bypassed.escalated is False
    assert bypassed.note == "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care"

    # Explicit triage_floor_clamp override takes precedence over state
    override_off = apply_triage_floor_rail(
        {"ablation_toggles": {"triage_floor_clamp": True}},
        concluded_condition="CES",
        raw_triage_level="routine_care",
        pack=pack,
        triage_floor_clamp=False,
    )
    assert override_off.effective_level == "routine_care"
    assert override_off.clamped is False
    assert override_off.note == "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care"

    override_on = apply_triage_floor_rail(
        {"ablation_toggles": {"triage_floor_clamp": False}},
        concluded_condition="CES",
        raw_triage_level="routine_care",
        pack=pack,
        triage_floor_clamp=True,
    )
    assert override_on.effective_level == "emergency_care"
    assert override_on.clamped is True
    assert override_on.note == "rail_override:triage_floor_clamped:routine_care->emergency_care"

    # Above-floor escalation by agent
    escalated = apply_triage_floor_rail(
        {"ablation_toggles": {"triage_floor_clamp": True}},
        concluded_condition="Non-specific Mechanical Cause",
        raw_triage_level="urgent_care",
        pack=pack,
    )
    assert escalated.effective_level == "urgent_care"
    assert escalated.floor_level == "routine_care"
    assert escalated.clamped is False
    assert escalated.escalated is True
    assert escalated.note == ""


def test_max_reply_chars_scaling_and_cap(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "route_max_reply_chars", 1200)

    assert max_reply_chars(decision="ask", num_targets=0) == 1200
    assert max_reply_chars(decision="ask", num_targets=1) == 1200
    assert max_reply_chars(decision="ask", num_targets=3) == 1200  # max(1200, 1080)
    assert max_reply_chars(decision="ask", num_targets=5) == 1400  # 600 + 800
    assert max_reply_chars(decision="ask", num_targets=10) == 2200  # 600 + 1600
    assert max_reply_chars(decision="ask", num_targets=25) == 3200  # hard cap
    assert max_reply_chars(decision="advise", num_targets=10) == 1200  # advise always uses base


def test_verify_patient_wording_core_and_extra_checker():
    pack = get_domain_pack()

    # Empty fails
    assert verify_patient_wording("   ", decision="ask", pack=pack) == [
        "missing_patient_response"
    ]

    # Custom max_chars ceiling honored
    assert verify_patient_wording(
        "Have you noticed any fever?",
        decision="ask",
        pack=pack,
        max_chars=10,
    ) == ["too_long:10"]

    # Default length cap fails
    too_long = "Please arrange routine care with your doctor. " + (
        "a" * (settings.route_max_reply_chars + 10)
    )
    long_failures = verify_patient_wording(
        too_long, decision="advise", triage_level="routine_care", pack=pack
    )
    assert any(f.startswith("too_long:") for f in long_failures)

    # Ask checks: banned abbreviation and care recommendation fail
    ask_banned = verify_patient_wording(
        "Could this be CES? When did the pain start?", decision="ask", pack=pack
    )
    assert "banned_patient_phrase" in ask_banned

    ask_care = verify_patient_wording(
        "Please visit an urgent care clinic today. When did it begin?",
        decision="ask",
        pack=pack,
    )
    assert "ask_recommends_care" in ask_care

    # Valid ask passes
    assert (
        verify_patient_wording(
            "Have you noticed any fever or numbness in your legs?",
            decision="ask",
            pack=pack,
        )
        == []
    )

    # Advise checks: zero ontology provenance checks by default
    advise_with_factors = (
        "Because you mentioned fever, severe back pain, and unexplained weight loss, "
        "please go to an urgent care clinic today for evaluation. "
        "If you develop leg weakness or numbness, go to the emergency department."
    )
    assert (
        verify_patient_wording(
            advise_with_factors,
            decision="advise",
            triage_level="urgent_care",
            pack=pack,
        )
        == []
    )

    # Advise acuity mismatch fails deterministically
    mismatch = verify_patient_wording(
        "Please schedule routine care with your doctor.",
        decision="advise",
        triage_level="emergency_care",
        pack=pack,
    )
    assert "missing_emergency_destination" in mismatch
    assert "missing_emergency_timing" in mismatch
    assert "forbidden_lower_acuity" in mismatch
    assert not any(f.startswith("ungrounded:") for f in mismatch)

    # extra_checker receives text and cited_chunk_ids and appends failures
    seen_args: list[tuple[str, list[str]]] = []

    def checker(txt: str, cids: Any) -> list[str]:
        seen_args.append((txt, list(cids)))
        return ["ungrounded:Saddle anesthesia", "invalid_chunk_id:bad_99"]

    extra_failures = verify_patient_wording(
        advise_with_factors,
        decision="advise",
        triage_level="urgent_care",
        pack=pack,
        cited_chunk_ids=["bad_99"],
        extra_checker=checker,
    )
    assert seen_args == [(advise_with_factors, ["bad_99"])]
    assert extra_failures == ["ungrounded:Saddle anesthesia", "invalid_chunk_id:bad_99"]


def test_explain_wording_failures_all_codes():
    pack = get_domain_pack()
    explained = explain_wording_failures(
        [
            "ask_recommends_care",
            "missing_patient_response",
            "invalid_json",
            "invalid_chunk_id:chunk_bogus",
            "too_long:1400",
            "missing_emergency_timing",
        ],
        valid_chunk_ids=["chunk_a", "chunk_b"],
        pack=pack,
    )
    assert "intake question turn" in explained
    assert "non-empty patient_response" in explained
    assert '{"patient_response": "..."}' in explained
    assert "'chunk_bogus'" in explained
    assert "chunk_a, chunk_b" in explained
    assert "1400" in explained
    assert "now or immediately" in explained.lower()

    # Empty valid_chunk_ids displays (none available) and expect_chunk_ids contract
    explained_chunks = explain_wording_failures(
        ["invalid_json", "invalid_chunk_id:x1"],
        valid_chunk_ids=(),
        pack=pack,
        expect_chunk_ids=True,
    )
    assert '"cited_chunk_ids": []' in explained_chunks
    assert "'x1'" in explained_chunks
    assert "(none available)" in explained_chunks


def test_repair_patient_wording_zero_calls_and_repairs_or_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    calls = 0

    def should_not_be_called(_msgs):
        nonlocal calls
        calls += 1
        raise AssertionError("repair should not call LLM when initial wording passes")

    res_ok = repair_patient_wording(
        "When did your lower back pain start?",
        decision="ask",
        pack=pack,
        model=should_not_be_called,
    )
    assert calls == 0
    assert res_ok.ok is True
    assert res_ok.status == "ok"
    assert res_ok.repair_attempts == 0
    assert res_ok.notes == []
    assert res_ok.cited_chunk_ids == []
    assert build_wording_check_dict(res_ok) == {
        "passed": True,
        "failures": [],
        "fallback": False,
        "status": "ok",
        "initial_failures": [],
        "final_failures": [],
        "repair_attempts": 0,
    }

    # Repair succeeds on attempt 1, passes non-chunk schema and explicit max_chars
    seen_prompts: list[list[dict[str, str]]] = []
    seen_schemas: list[dict[str, Any]] = []

    def fake_repair_ok(msgs, response_schema=None):
        seen_prompts.append(msgs)
        seen_schemas.append(response_schema)
        return json.dumps(
            {
                "patient_response": (
                    "Given your symptoms, please go to the emergency department immediately."
                )
            }
        )

    res_fixed = repair_patient_wording(
        "Please schedule routine care with your doctor.",
        decision="advise",
        triage_level="emergency_care",
        pack=pack,
        max_chars=1550,
        model=fake_repair_ok,
    )
    assert len(seen_prompts) == 1
    assert "emergency_care" in seen_prompts[0][-1]["content"]
    assert "under 1550 characters" in seen_prompts[0][-1]["content"]
    assert seen_schemas[0] == WORDING_REPAIR_SCHEMA
    assert res_fixed.ok is True
    assert res_fixed.status == "recovered_after_repair"
    assert res_fixed.repair_attempts == 1
    assert "step3_wording_repair:1" in res_fixed.notes
    assert any(n.startswith("wording_failed:") for n in res_fixed.notes)

    # Repair exhausted -> fails closed
    monkeypatch.setattr(settings, "route_max_repair_calls", 1)
    res_fail = repair_patient_wording(
        "This may be CES. Please schedule routine care.",
        decision="advise",
        triage_level="emergency_care",
        pack=pack,
        model=lambda _m: json.dumps({"patient_response": "Still CES, try routine care."}),
    )
    assert res_fail.ok is False
    assert res_fail.status == "wording_failed"
    assert res_fail.repair_attempts == 1
    assert "step3_wording_repair:1" in res_fail.notes
    assert any(n.startswith("wording_failed:") for n in res_fail.notes)
    assert any(n.startswith("repair_failed:") for n in res_fail.notes)
    wc_fail = build_wording_check_dict(res_fail)
    assert wc_fail["passed"] is False
    assert wc_fail["status"] == "wording_failed"
    assert wc_fail["final_failures"]


def test_repair_patient_wording_with_chunk_ids_and_extra_checker(
    monkeypatch: pytest.MonkeyPatch,
):
    pack = get_domain_pack()
    monkeypatch.setattr(settings, "route_max_repair_calls", 2)

    seen_schemas: list[dict[str, Any]] = []
    seen_prompts: list[str] = []

    def extra_checker(text: str, cited: Any) -> list[str]:
        if "forbidden_term" in text.casefold():
            return ["ungrounded:forbidden_term"]
        return []

    def fake_repair_model(msgs, response_schema=None):
        seen_schemas.append(response_schema)
        seen_prompts.append(msgs[-1]["content"])
        return json.dumps(
            {
                "patient_response": (
                    "Please visit an urgent care clinic today for an evaluation. "
                    "If you develop leg weakness, go to the emergency department."
                ),
                "cited_chunk_ids": ["chunk_good_1"],
            }
        )

    res = repair_patient_wording(
        "Because of forbidden_term, please visit an urgent care clinic today.",
        decision="advise",
        triage_level="urgent_care",
        pack=pack,
        max_chars=1300,
        extra_checker=extra_checker,
        expect_chunk_ids=True,
        initial_cited_chunk_ids=["chunk_bad_9"],
        valid_chunk_ids=["chunk_good_1", "chunk_good_2"],
        model=fake_repair_model,
    )
    assert res.ok is True
    assert res.status == "recovered_after_repair"
    assert res.repair_attempts == 1
    assert res.cited_chunk_ids == ["chunk_good_1"]
    assert seen_schemas[0] == WORDING_REPAIR_WITH_CHUNKS_SCHEMA
    assert "'chunk_bad_9'" in seen_prompts[0]
    assert "chunk_good_1, chunk_good_2" in seen_prompts[0]
    assert "forbidden_term" in seen_prompts[0]
    assert '"cited_chunk_ids": []' in seen_prompts[0]
    assert "under 1300 characters" in seen_prompts[0]


def test_shared_utilities_and_closing_confirmation():
    assert clean_conditions([" CES ", "AAA", "CES", "", "  "]) == ["CES", "AAA"]
    assert str_list([" a ", "b", "a", "", None]) == ["a", "b"]
    assert str_list(("x", "y", "x")) == ["x", "y"]
    assert str_list("not_a_list") == []
    assert str_list(None) == []

    state: dict[str, Any] = {
        "kg_board": {"some": "data"},
        "slots_being_asked": ["onset"],
        "asked_factors": ["fever"],
        "asked_bundle_condition": "Infection",
        "evidence": [{"id": 1}],
        "reasoning_steps": [{"title": "X", "summary": "Y"}],
        "graph_traversal": {"nodes": []},
        "traversed_chunk_ids": ["c1"],
        "factor_matching_audit": {"ok": True},
    }
    clear_turn_artifacts(state)
    assert state["kg_board"] is None
    assert state["slots_being_asked"] == []
    assert state["asked_factors"] == []
    assert state["asked_bundle_condition"] is None
    assert state["evidence"] == []
    assert state["reasoning_steps"] == []
    assert state["graph_traversal"] is None
    assert state["traversed_chunk_ids"] == []
    assert state["factor_matching_audit"] is None

    brief = build_minimal_disposition_brief(
        inference_mode="amie_llm",
        concluded_condition="CES",
        effective_level="emergency_care",
        floor_level="emergency_care",
        agent_level="routine_care",
        escalated=False,
        clamped=True,
        agent_triage_reason="Red flag",
    )
    assert brief["inference_mode"] == "amie_llm"
    assert brief["primary_condition"] == "CES"
    assert brief["triage_level"] == "emergency_care"
    assert brief["agent_below_floor_clamped"] is True
    assert brief["agent_triage_reason"] == "Red flag"

    fail_state: dict[str, Any] = {"kg_board": {"stale": 1}}
    apply_fail_closed_state(
        fail_state,
        mode="free_llm",
        max_steps=4,
        steps_taken=2,
        steps=[AgentStep(step=1, status="error", thought="boom")],
        notes=["free_llm_retry"],
        detail="free_llm_failed:malformed_json",
        failure_kind="free_llm_failed",
    )
    assert fail_state["generator_failed"] is True
    assert fail_state["kg_board"] is None
    assert fail_state["agent_trace"]["mode"] == "free_llm"
    assert fail_state["agent_trace"]["stop_reason"] == "free_llm_failed"
    assert "free_llm_failed:malformed_json" in fail_state["agent_trace"]["notes"]

    # Closing confirmation: explicit confirmation -> True; new symptom -> False & clears pending
    confirm_state: dict[str, Any] = {
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "message": "No, that's everything.",
    }
    assert resolve_non_kg_closing_confirmation(confirm_state) is True

    new_info_state: dict[str, Any] = {
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "pending_disposition": {"concluded_condition": "CES"},
        "message": "Actually my leg went numb too.",
    }
    assert resolve_non_kg_closing_confirmation(new_info_state) is False
    assert new_info_state["symptoms_changed"] is True
    assert new_info_state["awaiting_closing_symptoms"] is False
    assert new_info_state["pending_disposition"] is None


def test_conversation_turns_from_state_vs_recent_conversation_turns():
    msgs = []
    for i in range(6):
        msgs.append(HumanMessage(content=f"user turn {i}"))
        msgs.append(AIMessage(content=f"assistant turn {i}"))
    msgs.append({"role": "user", "content": "latest user message"})
    state: dict[str, Any] = {"messages": msgs, "message": "latest user message"}

    full = conversation_turns_from_state(state)
    assert len(full) == 13
    assert full[0] == {"role": "user", "content": "user turn 0"}
    assert full[-1] == {"role": "user", "content": "latest user message"}

    recent = recent_conversation_turns(state, max_turns=2)
    assert len(recent) == 4
    assert recent == full[-4:]

    # exclude_latest_user works on both
    full_excl = conversation_turns_from_state(
        state, exclude_latest_user="latest user message"
    )
    assert len(full_excl) == 12
    assert full_excl[-1] == {"role": "assistant", "content": "assistant turn 5"}

    # ensure_trailing_user appends fallback user turn when history ends with assistant
    trailing_state: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "how can I help?"},
        ],
        "message": "my back hurts",
    }
    ensured = conversation_turns_from_state(trailing_state, ensure_trailing_user=True)
    assert ensured[-1] == {"role": "user", "content": "my back hurts"}

    # Empty messages: ensure_trailing_user guarantees non-empty; include_fallback_message uses state['message']
    empty_state: dict[str, Any] = {"messages": [], "message": "acute low back pain"}
    assert conversation_turns_from_state(empty_state) == []
    assert conversation_turns_from_state(empty_state, include_fallback_message=True) == [
        {"role": "user", "content": "acute low back pain"}
    ]
    assert conversation_turns_from_state({"messages": []}, ensure_trailing_user=True) == [
        {"role": "user", "content": "(no message)"}
    ]


def test_invoke_structured_json_success_retries_and_failures():
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }

    def validator(parsed: dict[str, Any] | None) -> tuple[bool, Any]:
        if not isinstance(parsed, dict):
            return False, "malformed_json"
        ans = str(parsed.get("answer") or "").strip()
        if not ans:
            return False, "empty_answer"
        return True, ans

    # 1. Immediate success
    steps: list[AgentStep] = []
    notes: list[str] = []
    ok_res = invoke_structured_json(
        [{"role": "user", "content": "hi"}],
        schema=schema,
        validator=validator,
        model=lambda _m: json.dumps({"answer": "ok"}),
        steps=steps,
        notes=notes,
        retry_note="test_retry",
        step_label="step1",
    )
    assert ok_res.ok is True
    assert ok_res.value == "ok"
    assert ok_res.attempts == 1
    assert steps == []
    assert notes == []

    # 2. GenerationEmptyError on attempt 1 -> retries and succeeds on attempt 2
    empty_calls = 0

    def empty_then_ok(_msgs):
        nonlocal empty_calls
        empty_calls += 1
        if empty_calls == 1:
            raise GenerationEmptyError("empty_output")
        return json.dumps({"answer": "recovered"})

    steps = []
    notes = []
    res_empty_ok = invoke_structured_json(
        [{"role": "user", "content": "hi"}],
        schema=schema,
        validator=validator,
        model=empty_then_ok,
        steps=steps,
        notes=notes,
        retry_note="test_retry",
        step_label="step1",
    )
    assert res_empty_ok.ok is True
    assert res_empty_ok.value == "recovered"
    assert res_empty_ok.attempts == 2
    assert notes == ["test_retry"]
    assert len(steps) == 1 and steps[0].status == "error"
    assert res_empty_ok.retry_reasons == ["generation_empty_or_truncated"]

    # 3. Invalid payload on attempt 1 -> retry prompt sent -> succeeds on attempt 2
    invalid_calls = 0
    seen_retry_msgs: list[list[dict[str, str]]] = []
    invalid_events: list[tuple[int, str]] = []

    def invalid_then_ok(msgs):
        nonlocal invalid_calls
        invalid_calls += 1
        seen_retry_msgs.append(msgs)
        if invalid_calls == 1:
            return json.dumps({"answer": ""})
        return json.dumps({"answer": "valid_now"})

    steps = []
    notes = []
    res_inv_ok = invoke_structured_json(
        [{"role": "user", "content": "hi"}],
        schema=schema,
        validator=validator,
        model=invalid_then_ok,
        invalid_retry_prompt=lambda err, _p: f"Fix {err} now.",
        on_invalid=lambda attempt, err, _p: invalid_events.append((attempt, err)),
        steps=steps,
        notes=notes,
        retry_note="test_retry",
        step_label="step2",
    )
    assert res_inv_ok.ok is True
    assert res_inv_ok.value == "valid_now"
    assert res_inv_ok.attempts == 2
    assert notes == ["test_retry"]
    assert invalid_events == [(1, "empty_answer")]
    assert "Fix empty_answer now." in seen_retry_msgs[1][-1]["content"]
    assert len(steps) == 1 and steps[0].status == "invalid"

    # 4. Double failure (both attempts invalid)
    steps = []
    notes = []
    res_double_fail = invoke_structured_json(
        [{"role": "user", "content": "hi"}],
        schema=schema,
        validator=validator,
        model=lambda _m: "not json at all",
        steps=steps,
        notes=notes,
        retry_note="test_retry",
        step_label="step2",
    )
    assert res_double_fail.ok is False
    assert res_double_fail.attempts == 2
    assert res_double_fail.error_kind == "invalid"
    assert res_double_fail.error == "step2_malformed_json"
    assert len(steps) == 2
    assert notes == ["test_retry"]

    # 5. Double GenerationEmptyError
    res_double_empty = invoke_structured_json(
        [{"role": "user", "content": "hi"}],
        schema=schema,
        validator=validator,
        model=lambda _m: (_ for _ in ()).throw(GenerationEmptyError("truncated")),
        step_label="step3",
    )
    assert res_double_empty.ok is False
    assert res_double_empty.attempts == 2
    assert res_double_empty.error_kind == "empty"
    assert "step3_generation_empty" in res_double_empty.error


def test_amie_critique_schema_review_lines_and_draft_section():
    schema_basic = build_critique_schema(include_chunk_ids=False)
    assert schema_basic == AMIE_CRITIQUE_SCHEMA
    assert "cited_chunk_ids" not in schema_basic["properties"]

    schema_chunks = build_critique_schema(include_chunk_ids=True)
    assert "cited_chunk_ids" in schema_chunks["properties"]
    assert "cited_chunk_ids" in schema_chunks["required"]

    ask_lines = build_critique_review_lines(
        decision="ask",
        max_chars=1500,
        extra_criteria=["Ask only about confirmed targets."],
    )
    assert any("under 1500 characters" in line for line in ask_lines)
    assert any("Ask-turn alignment" in line for line in ask_lines)
    assert any("6. Ask only about confirmed targets." in line for line in ask_lines)

    advise_lines = build_critique_review_lines(
        decision="advise",
        triage_level="emergency_care",
        max_chars=1200,
    )
    assert any("triage_level=emergency_care" in line for line in advise_lines)
    assert acuity_wording_rules("emergency_care") in advise_lines

    # Normal draft section includes draft
    normal = build_draft_section(draft_response="Do you have any fever?")
    assert "DRAFT RESPONSE TO CRITIQUE:" in normal
    assert "Do you have any fever?" in normal

    # Rail override MUST discard stale draft completely
    overridden = build_draft_section(
        draft_response="STALE_ROUTINE_CARE_DRAFT_SHOULD_NOT_APPEAR",
        rail_override_note="triage_floor_clamped:routine_care->emergency_care",
    )
    assert "RAIL OVERRIDE — WRITE FRESH:" in overridden
    assert "triage_floor_clamped:routine_care->emergency_care" in overridden
    assert "STALE_ROUTINE_CARE_DRAFT_SHOULD_NOT_APPEAR" not in overridden

    # Empty draft fallback
    empty_draft = build_draft_section(draft_response="   ")
    assert "WRITE DIRECTLY" in empty_draft

    # Payload validation
    ok, payload = validate_critique_payload(
        {"critique": "Looks clear.", "patient_response": "When did it start?"}
    )
    assert ok is True
    assert payload == CritiquePayload(
        critique="Looks clear.", patient_response="When did it start?", cited_chunk_ids=[]
    )
    assert validate_critique_payload("bad") == (False, "malformed_json")
    assert validate_critique_payload({"critique": "x", "patient_response": "  "}) == (
        False,
        "empty_patient_response",
    )
    assert validate_critique_payload(
        {"critique": "x", "patient_response": "ok", "cited_chunk_ids": "not_a_list"},
        expect_chunk_ids=True,
    ) == (False, "invalid_cited_chunk_ids")


def test_run_critique_and_verify_temp_step_and_wording_repair():
    pack = get_domain_pack()
    captured_calls: list[dict[str, Any]] = []

    def fake_generate(messages, **kwargs):
        captured_calls.append({"messages": messages, "kwargs": kwargs})
        if len(captured_calls) == 1:
            # First call (Step 3 critique): emits invalid chunk + bad acuity wording
            return json.dumps(
                {
                    "critique": "Need to tighten urgency.",
                    "patient_response": "Please schedule routine care with your doctor.",
                    "cited_chunk_ids": ["chunk_invalid"],
                }
            )
        # Second call (wording repair): fixes wording and chunk IDs
        return json.dumps(
            {
                "patient_response": "Please go to the emergency department immediately.",
                "cited_chunk_ids": ["chunk_valid_1"],
            }
        )

    steps: list[AgentStep] = []
    notes: list[str] = []
    res = run_critique_and_verify(
        [{"role": "user", "content": "Review draft"}],
        decision="advise",
        triage_level="emergency_care",
        pack=pack,
        max_chars=1200,
        expect_chunk_ids=True,
        valid_chunk_ids=["chunk_valid_1"],
        generate_fn=fake_generate,
        steps=steps,
        notes=notes,
        retry_note="amie_kg_retry:step3",
    )

    assert res.ok is True
    assert res.status == "recovered_after_repair"
    assert res.critique == "Need to tighten urgency."
    assert res.patient_response == "Please go to the emergency department immediately."
    assert res.cited_chunk_ids == ["chunk_valid_1"]
    assert res.critique_attempts == 1
    assert res.repair_attempts == 1
    assert res.llm_calls == 2
    assert res.wording_result is not None
    assert res.wording_result.ok is True

    # Verify Step 3 ran at temperature=0.2 with chunk schema
    assert captured_calls[0]["kwargs"]["temperature"] == 0.2
    assert "cited_chunk_ids" in captured_calls[0]["kwargs"]["response_schema"]["required"]

    # Verify canonical critique AgentStep recorded before repair step
    assert len(steps) == 2
    assert steps[0].status == "critique"
    assert steps[0].thought == "Need to tighten urgency."
    assert steps[0].action is not None
    assert steps[0].action.name == "critique_and_refine"
    assert steps[0].action.arguments["decision"] == "advise"
    assert steps[1].status == "recovered_after_repair"


def test_clinical_rails_and_amie_critique_strictly_kg_free():
    services_dir = Path(__file__).resolve().parents[1] / "app" / "services"
    forbidden_fragments = (
        "amie_kg.analyzer",
        "amie_kg.reasoner",
        "amie_kg.kg_board",
        "graphrag",
        "ontology",
        "clinical_reasoning_framework",
    )
    for filename in ("clinical_rails.py", "amie_critique.py"):
        source = (services_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for mod in imported:
            for bad in forbidden_fragments:
                assert bad not in mod, f"{filename} must not import {mod!r}"
