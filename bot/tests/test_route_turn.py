"""Slice 3 route: the conversation agent commits ask vs advise."""

from __future__ import annotations

import json

from app.config import settings
from app.orchestrator.graph import _route_after_encode
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import question_template
from app.orchestrator.nodes import policy_gate_node
from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON
from app.orchestrator.topic_choice import planned_bundle_text
from app.services.agentic_graph_rag.route_chart import apply_route_chart_write, supported_polarity
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.agentic_graph_rag.schemas import ToolResult
from app.services.bayesian.route import DispositionRecommendation
from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT
from app.services.intake_enricher import ChecklistOperation, apply_checklist_operations
from app.services.rag.factor_polarity import polarity_for_span


class _Script:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        if not self.replies:
            return ""
        return self.replies.pop(0)


def _coverage(**kwargs) -> CoverageReport:
    base: CoverageReport = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


def _state(**kwargs):
    base = {
        "session_phase": "intake",
        "questions_asked": 0,
        "clinical_checklist": [],
        "factor_states": {},
        "matched_factors": [],
        "messages": [{"role": "user", "content": "my back hurts"}],
        "message": "my back hurts",
        "message_normalized": "my back hurts",
        "coverage": _coverage(missing_slots=[{"slot": "symptom_anchor", "satisfied": False}]),
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    base.update(kwargs)
    return base


def _ready_coverage() -> CoverageReport:
    return _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )


def _chief() -> CoverageReport:
    return _coverage(
        missing_slots=[
            {"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"},
            {"slot": "symptom_severity", "satisfied": False, "symptom_id": "s1"},
            {"slot": "symptom_duration", "satisfied": False, "symptom_id": "s1"},
            {"slot": "provocative", "satisfied": False, "symptom_id": "s1"},
            {"slot": "palliative", "satisfied": False, "symptom_id": "s1"},
        ],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )


class _FakeBayes:
    def update_evidence(self, factor_states):
        return {"Non-specific Mechanical Cause": 0.4}

    def rank_factors(self, eligible_factors, factor_states):
        return list(reversed(list(eligible_factors)))

    def recommend_disposition(self, posteriors):
        return DispositionRecommendation(
            primary_condition="Non-specific Mechanical Cause",
            action="routine_care",
            posteriors=dict(posteriors),
        )


def _install_fake_bayes(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.bayesian.route.get_bayesian_route",
        lambda: _FakeBayes(),
    )


def _reply(text: str) -> str:
    return json.dumps(
        {
            "patient_response": text,
            "named_factors": [],
            "named_conditions": [],
            "cited_chunk_ids": [],
        }
    )


def _advise_reply(text: str, *, triage_level: str | None = None, triage_level_reason: str = "") -> str:
    payload: dict = {
        "patient_response": text,
        "named_factors": [],
        "named_conditions": [],
        "cited_chunk_ids": [],
    }
    if triage_level is not None:
        payload["triage_level"] = triage_level
        payload["triage_level_reason"] = triage_level_reason
    return json.dumps(payload)


def _stub_disposition_brief(monkeypatch, **overrides) -> None:
    base = {
        "primary_condition": "Non-specific Mechanical Cause",
        "minimum_triage_level": "routine_care",
        "graph_minimum_triage_level": "routine_care",
        "agent_triage_level": None,
        "agent_triage_reason": "",
        "triage_escalated_by_agent": False,
        "agent_below_floor_clamped": False,
        "converged_conditions": [],
    }
    base.update(overrides)

    def _builder(**_kwargs):
        return dict(base)

    monkeypatch.setattr("app.services.disposition_brief.build_disposition_brief", _builder)


def test_incomplete_coverage_overrides_advise_to_ranker_ask(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This is not the planned question."),
        ]
    )
    out = run_route_turn(_state(), model=script)
    assert out["question_mode"] is True
    assert out["slot_being_asked"] == "symptom_anchor"
    assert out["draft_response"] == question_template("symptom_anchor")
    assert out["questions_asked"] == 1
    assert out["generator_failed"] is False
    assert str(out["question_reason"]).startswith("route_fallback:")


def test_cap_on_deterministic_open_neighbourhood_is_insufficient_info(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    script = _Script([json.dumps({"question_mode": False})])
    out = run_route_turn(
        _state(
            questions_asked=settings.max_questions,
            coverage=_ready_coverage(),
            factor_states={"Neuro sensory deficit": "affirmed"},
            disposition_mode="deterministic",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
        ),
        model=script,
    )
    assert out["question_mode"] is False
    assert out["question_reason"] == INSUFFICIENT_INFO_REASON
    assert out["generator_failed"] is False
    assert out["draft_response"] != GENERATOR_SYSTEM_FAILURE_TEXT
    assert "in-person" in out["draft_response"].lower() or "in person" in out["draft_response"].lower()


def test_cap_on_agentic_open_neighbourhood_is_insufficient_info(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    script = _Script([json.dumps({"question_mode": False})])
    out = run_route_turn(
        _state(
            questions_asked=settings.max_questions,
            coverage=_ready_coverage(),
            factor_states={"Neuro sensory deficit": "affirmed"},
            disposition_mode="agentic",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
        ),
        model=script,
    )
    assert out["question_reason"] == INSUFFICIENT_INFO_REASON
    assert out["generator_failed"] is False


def test_cap_on_bayesian_forces_advice(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _install_fake_bayes(monkeypatch)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This fits routine care."),
        ]
    )
    out = run_route_turn(
        _state(
            questions_asked=settings.max_questions,
            coverage=_ready_coverage(),
            factor_states={"Neuro sensory deficit": "affirmed"},
            disposition_mode="bayesian",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
            graph_traversal={
                "steps": [{"path": "Saddle anaesthesia -[ASSOCIATED_WITH]-> CES"}],
                "source_paragraph": "secret paragraph that must stay off the observation",
            },
            traversed_chunk_ids=["chunk-1"],
        ),
        model=script,
    )
    assert out["question_mode"] is False
    assert out["question_reason"] == "max_questions_reached"
    assert out["draft_response"] == "This fits routine care."
    assert out["slot_being_asked"] is None
    assert out["asked_factor"] is None
    observation = "\n".join(out["agent_trace"]["notes"])
    assert "primary_condition:" in observation
    assert "minimum_triage_level:" in observation
    assert "path: Saddle anaesthesia" in observation
    assert "chunk-1" in observation
    assert "secret paragraph" not in observation
    assert "posterior" not in observation
    assert "posteriors" in out["disposition_brief"]


def test_bayesian_may_advise_while_high_priority_neighbourhood_is_open(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _install_fake_bayes(monkeypatch)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This fits routine care."),
        ]
    )
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            factor_states={"Neuro sensory deficit": "affirmed"},
            disposition_mode="bayesian",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
        ),
        model=script,
    )
    assert out["question_mode"] is False
    assert out["draft_response"] == "This fits routine care."
    assert out["question_reason"] != INSUFFICIENT_INFO_REASON


def test_deterministic_open_neighbourhood_under_the_cap_still_asks(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This fits routine care."),
        ]
    )
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            factor_states={"Neuro sensory deficit": "affirmed"},
            disposition_mode="deterministic",
        ),
        model=script,
    )
    assert out["question_mode"] is True
    assert out["asked_factor"]
    assert out["questions_asked"] == 1


def test_bayesian_cannot_end_an_incomplete_interview(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _install_fake_bayes(monkeypatch)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This fits routine care."),
        ]
    )
    out = run_route_turn(
        _state(disposition_mode="bayesian"),
        model=script,
    )
    assert out["question_mode"] is True
    assert out["slot_being_asked"] == "symptom_anchor"
    assert out["draft_response"] == question_template("symptom_anchor")


def test_bundle_reply_that_drops_a_slot_uses_planned_text(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    slots = ["symptom_quality", "symptom_severity", "provocative"]
    planned = planned_bundle_text(slots, "low back pain")
    script = _Script(
        [
            json.dumps(
                {
                    "question_mode": True,
                    "slots_being_asked": slots,
                    "symptom_id": "s1",
                }
            ),
            _reply(
                "I'd like to know more about low back pain. "
                "How would you describe low back pain, sharp or dull?"
            ),
        ]
    )
    out = run_route_turn(
        _state(coverage=_chief(), newly_elicited_symptom_id="s1"),
        model=script,
    )
    assert out["question_mode"] is True
    assert out["draft_response"] == planned
    assert out["questions_asked"] == 1
    assert out["last_asked_slots"] == slots
    assert out["slots_being_asked"] == slots


def test_final_answer_and_bad_json_are_generator_failures(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    final = run_route_turn(
        _state(),
        model=_Script([json.dumps({"final_answer": "go to urgent care"})]),
    )
    assert final["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert final["generator_failed"] is True
    assert final["agent_trace"]["status"] == "invalid_commit"
    assert final["question_mode"] is False

    bad = run_route_turn(_state(), model=_Script(["not json"]))
    assert bad["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert bad["agent_trace"]["status"] == "invalid_commit"


def test_search_evidence_is_a_tool_error(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    out = run_route_turn(
        _state(),
        model=_Script(
            [json.dumps({"action": "search_evidence", "action_input": {"query": "ces"}})]
        ),
    )
    assert out["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out["agent_trace"]["status"] == "tool_error"


def test_duplicate_tool_call_does_not_invoke_again(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    calls = {"n": 0}

    def _invoke(name, arguments, ctx, allowed=None):
        calls["n"] += 1
        return ToolResult(name=name, ok=True, observation="matched")

    monkeypatch.setattr("app.services.agentic_graph_rag.tools.invoke_tool", _invoke)
    tool = json.dumps({"action": "get_matched_factors", "action_input": {}})
    out = run_route_turn(
        _state(),
        model=_Script(
            [
                tool,
                tool,
                json.dumps({"question_mode": True, "slot_being_asked": "symptom_anchor"}),
                _reply(question_template("symptom_anchor")),
            ]
        ),
    )
    assert calls["n"] == 1
    assert out["question_mode"] is True
    assert any(step.get("status") == "duplicate" for step in out["agent_trace"]["steps"])


def test_unconfigured_bayesian_is_tool_error(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            disposition_mode="bayesian",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
        ),
        model=_Script([json.dumps({"question_mode": False})]),
    )
    assert out["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out["agent_trace"]["status"] == "tool_error"
    assert out["generator_failed"] is True


def test_wording_repair_keeps_the_original_failure(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    bad = "How old are you in years? Please use routine care at home."
    out = run_route_turn(
        _state(coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}])),
        model=_Script(
            [
                json.dumps({"question_mode": True, "slot_being_asked": "age"}),
                _reply(bad),
                _reply(question_template("age")),
            ]
        ),
    )
    assert out["draft_response"] == question_template("age")
    assert out["agent_trace"]["status"] == "recovered_after_repair"
    assert any(note.startswith("wording_failed:") for note in out["agent_trace"]["notes"])
    assert out["wording_check"]["fallback"] is False


def test_failed_repair_uses_generator_failure_copy(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    bad = "How old are you in years? Please use routine care at home."
    out = run_route_turn(
        _state(coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}])),
        model=_Script(
            [
                json.dumps({"question_mode": True, "slot_being_asked": "age"}),
                _reply(bad),
                _reply(bad),
            ]
        ),
    )
    assert out["draft_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out["agent_trace"]["status"] == "wording_failed"
    assert out["generator_failed"] is True
    gated = policy_gate_node(out)
    assert gated["session_phase"] == "intake"
    assert gated["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT


def test_route_ask_writes_intake_traversal(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", True)

    class _Trace:
        def model_dump(self):
            return {"trace_id": "route-ask", "mode": "intake_gap"}

    monkeypatch.setattr(
        "app.services.graphrag.intake_traversal.intake_trace_from_state",
        lambda state: _Trace(),
    )
    out = run_route_turn(
        _state(),
        model=_Script(
            [
                json.dumps({"question_mode": True, "slot_being_asked": "symptom_anchor"}),
                _reply(question_template("symptom_anchor")),
            ]
        ),
    )
    assert out["intake_traversal"]["trace_id"] == "route-ask"
    assert out["question_mode"] is True
    assert out["agent_trace"]["mode"] == "route"


def test_chart_write_polarity_and_row_source():
    assert polarity_for_span("no saddle anaesthesia", 0, 0) == "affirmed"
    assert supported_polarity("no", "Saddle anaesthesia") is None
    assert supported_polarity("no saddle anaesthesia", "Saddle anaesthesia") == "denied"

    denied = apply_route_chart_write(
        {
            "message": "no saddle anaesthesia",
            "message_normalized": "no saddle anaesthesia",
            "clinical_checklist": [],
            "factor_states": {},
            "coverage": _coverage(),
        },
        [{"op": "set_polarity", "factor": "Saddle anaesthesia", "polarity": "denied"}],
    )
    assert denied["log"][0]["outcome"] == "accepted"

    protected = {
        "message": "my back hurts",
        "message_normalized": "my back hurts",
        "clinical_checklist": [
            {
                "id": "cl_pattern",
                "text": "sharp",
                "kind": "symptom_quality",
                "source": "pattern",
                "label": "symptom_quality",
            }
        ],
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "coverage": _coverage(),
    }
    blocked = apply_route_chart_write(
        protected,
        [
            {"op": "set_polarity", "factor": "Saddle anaesthesia", "polarity": "denied"},
            {"op": "delete", "id": "cl_pattern", "reason": "remove"},
        ],
    )
    assert protected["factor_states"]["Saddle anaesthesia"] == "affirmed"
    assert blocked["log"][0]["reason"] == "not_in_message"
    assert blocked["log"][1]["outcome"] == "rejected"
    assert blocked["log"][1]["previous_text"] == "sharp"
    assert protected["clinical_checklist"][0]["source"] == "pattern"

    tool_state = {
        "message": "the pain is sharp",
        "message_normalized": "the pain is sharp",
        "clinical_checklist": [],
        "factor_states": {},
        "coverage": _coverage(missing_slots=[{"slot": "symptom_quality", "satisfied": False}]),
    }
    written = apply_route_chart_write(
        tool_state,
        [
            {
                "op": "add",
                "text": "sharp",
                "kind": "symptom_quality",
                "label": "symptom_quality",
                "reason": "patient said sharp",
            }
        ],
    )
    assert written["accepted"] == 1
    assert tool_state["clinical_checklist"][-1]["source"] == "llm"
    assert tool_state["clinical_checklist"][-1]["text"] == "sharp"

    resulting, applied, *_ = apply_checklist_operations(
        [
            {
                "id": "cl_old",
                "text": "low back pain",
                "kind": "ner_entity",
                "source": "llm",
                "label": "symptom",
            }
        ],
        [
            ChecklistOperation(
                op="add",
                text="sharp",
                kind="symptom_quality",
                label="symptom_quality",
                reason="patient said sharp",
            )
        ],
        source="enricher",
    )
    assert applied[0].source == "enricher"
    assert all(row["source"] == "enricher" for row in resulting)

    route_rows, route_applied, *_ = apply_checklist_operations(
        [],
        [
            ChecklistOperation(
                op="add",
                text="sharp",
                kind="symptom_quality",
                label="symptom_quality",
                reason="patient said sharp",
            )
        ],
    )
    assert route_applied[0].source == "llm"
    assert route_rows[0]["source"] == "llm"


def test_graph_encode_routing_and_legacy_agentic_ready_chart_asks_mechanical(monkeypatch):
    assert _route_after_encode({"risk_hits": ["chest_pain"]}) == "policy_gate"
    assert _route_after_encode({"session_phase": "dormant", "symptoms_changed": False, "risk_hits": []}) == "dormant_reply"
    assert _route_after_encode({"session_phase": "intake", "symptoms_changed": False, "risk_hits": []}) == "enrich_checklist"

    monkeypatch.setattr(settings, "graphrag_load", False)
    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("Does your pain change with movement?"),
        ]
    )
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            factor_states={"Male sex": "affirmed"},
            matched_factors=["Male sex"],
            disposition_mode="agentic",
            questions_asked=8,
        ),
        model=script,
    )
    assert out["question_mode"] is True
    assert out["asked_factor"]
    assert "Non-specific Mechanical Cause" in str(out["question_reason"])


def test_rt01_route_advise_with_rag_load_populates_chunks_traversed_ids_and_evidence(monkeypatch):
    from app.schemas import ChunkMatch

    monkeypatch.setattr(settings, "rag_load", True)
    monkeypatch.setattr(settings, "graphrag_load", True)

    def _stub_chunks(query, query_embedding, checklist, **kwargs):
        return [
            ChunkMatch(
                chunk_id="chunk-rt01",
                source="guideline.pdf",
                snippet="Routine conservative care is appropriate for mechanical low back pain.",
                score=0.91,
                sub_collection="red_flags",
            )
        ]

    monkeypatch.setattr(
        "app.services.rag.chunk_retrieval.retrieve_rag_chunk_matches",
        _stub_chunks,
    )

    state = _state(
        coverage=_ready_coverage(),
        clinical_checklist=[
            {"text": "low back pain", "kind": "ner_entity", "source": "gliner", "label": "symptom"},
        ],
        factor_states={
            "Pain improves with activity": "affirmed",
            "Pain relieved by rest": "affirmed",
            "Localised back pain": "affirmed",
        },
        matched_factors=["Pain improves with activity"],
        disposition_mode="deterministic",
        awaiting_closing_symptoms=True,
        symptoms_changed=False,
    )
    from app.orchestrator.relevance_ranker import (
        eligible_neighbour_factors,
        mechanical_confirmation_factors,
    )

    for factor_name in eligible_neighbour_factors(
        state["factor_states"],
        matched_factors=state["matched_factors"],
    ):
        state["factor_states"].setdefault(factor_name, "denied")
    for factor_name in mechanical_confirmation_factors(
        state["factor_states"],
        matched_factors=state["matched_factors"],
    ):
        state["factor_states"].setdefault(factor_name, "denied")

    script = _Script(
        [
            json.dumps({"question_mode": False}),
            _reply("This fits routine care."),
        ]
    )
    out = run_route_turn(state, model=script)
    assert out["question_mode"] is False
    assert out["generator_failed"] is False
    assert len(out["chunk_matches"]) == 1
    assert out["chunk_matches"][0]["chunk_id"] == "chunk-rt01"
    assert "chunk-rt01" in out["traversed_chunk_ids"]
    assert len(out["evidence"]) >= 1
    assert any(ev.chunk_id == "chunk-rt01" for ev in out["evidence"])


def test_rt01_route_ask_clears_stale_advice_fields_and_preserves_factor_states(monkeypatch):
    from app.schemas import Evidence

    monkeypatch.setattr(settings, "graphrag_load", True)
    state = _state(
        coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}]),
        factor_states={"Recent trauma": "affirmed", "Saddle anaesthesia": "denied"},
        matched_factors=["Recent trauma"],
        evidence=[Evidence(source="guideline.pdf", snippet="stale snippet", score=0.8, chunk_id="stale-1")],
        graph_traversal={"trace_id": "stale-disp", "mode": "disposition"},
        candidate_conditions=["Fracture"],
        traversed_chunk_ids=["stale-1"],
        factor_matching_audit={"summary": {"matched_factors": ["Recent trauma"]}},
    )
    script = _Script(
        [
            json.dumps({"question_mode": True, "slot_being_asked": "age"}),
            _reply(question_template("age")),
        ]
    )
    out = run_route_turn(state, model=script)
    assert out["question_mode"] is True
    assert out["evidence"] == []
    assert out["graph_traversal"] is None
    assert out["matched_factors"] == []
    assert out["candidate_conditions"] == []
    assert out["traversed_chunk_ids"] == []
    assert out["factor_matching_audit"] is None
    assert out["factor_states"] == {"Recent trauma": "affirmed", "Saddle anaesthesia": "denied"}
    assert isinstance(out.get("intake_traversal"), dict)
    assert out["intake_traversal"]["mode"] == "intake_gap"


def test_route_prompts_specify_reply_schema_split_targets_and_alternate_roles(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    seen_calls: list[list[dict[str, str]]] = []
    replies = [
        # Deliberately pass a factor name in slot_being_asked (vignette_84 failure mode)
        json.dumps({"question_mode": True, "slot_being_asked": "Diabetes"}),
        _reply("Do you have any other medical conditions?"),
    ]

    def _capture(messages: list[dict[str, str]]) -> str:
        seen_calls.append([dict(m) for m in messages])
        return replies.pop(0) if replies else ""

    out = run_route_turn(
        _state(
            coverage=_coverage(
                missing_slots=[{"slot": "comorbidities", "satisfied": False}],
                active_symptom_id="s1",
                symptom_instances=[
                    {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
                ],
            ),
            factor_states={"Recent trauma": "affirmed"},
            matched_factors=["Recent trauma"],
        ),
        model=_capture,
    )
    assert out["generator_failed"] is False
    assert out["question_mode"] is True
    assert out["slot_being_asked"] == "comorbidities"

    # Step 1: no consecutive user turns; slots & factors separated; no "reply" token
    step1_msgs = seen_calls[0]
    assert [m["role"] for m in step1_msgs] == ["user"]
    step1_text = step1_msgs[-1]["content"]
    assert "Askable floor slots (active symptom_id=s1): comorbidities" in step1_text
    assert "Askable graph factors:" in step1_text
    assert "Point tenderness" in step1_text
    assert "demographic: age | sex" in step1_text
    assert "demographic/age" not in step1_text
    assert "reply" not in step1_text.casefold()

    # Step 2: canonical supervised commit replaces broken raw guess; reply schema is explicit
    step2_msgs = seen_calls[1]
    assert [m["role"] for m in step2_msgs] == ["user", "assistant", "user"]
    assert json.loads(step2_msgs[1]["content"]) == {
        "question_mode": True,
        "slot_being_asked": "comorbidities",
    }
    step2_text = step2_msgs[-1]["content"]
    assert '"patient_response"' in step2_text
    assert '"named_factors"' in step2_text
    assert '"named_conditions"' in step2_text
    assert '"cited_chunk_ids"' in step2_text
    assert step2_text.splitlines()[-1].startswith("Planned question: ")


def test_default_model_enforces_json_mime_and_reply_schema(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import _ROUTE_REPLY_SCHEMA
    from app.services.generator import DISPOSITION_MAX_NEW_TOKENS

    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr("app.services.generator.generator_model_configured", lambda: True)
    recorded_kwargs: list[dict] = []
    outputs = [
        json.dumps({"question_mode": True, "slot_being_asked": "age"}),
        _reply(question_template("age")),
    ]

    def _fake_generate(messages, **kwargs):
        recorded_kwargs.append(kwargs)
        return outputs.pop(0)

    monkeypatch.setattr("app.services.generator.generate_from_messages", _fake_generate)
    out = run_route_turn(
        _state(coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}]))
    )
    assert out["generator_failed"] is False
    assert out["draft_response"] == question_template("age")
    assert len(recorded_kwargs) == 2
    assert recorded_kwargs[0]["response_mime_type"] == "application/json"
    assert recorded_kwargs[0].get("response_schema") is None
    assert recorded_kwargs[0]["max_new_tokens"] == 1024
    assert recorded_kwargs[1]["response_mime_type"] == "application/json"
    assert recorded_kwargs[1]["response_schema"] == _ROUTE_REPLY_SCHEMA
    assert recorded_kwargs[1]["max_new_tokens"] == DISPOSITION_MAX_NEW_TOKENS


def test_chart_write_audit_logs_accepted_adds_modifies_and_duplicate_rejections():
    state = {
        "message": "sharp pain for 2 weeks",
        "message_normalized": "sharp pain for 2 weeks",
        "clinical_checklist": [
            {
                "id": "cl_existing",
                "text": "2 weeks",
                "kind": "duration",
                "source": "enricher",
                "label": "duration",
                "confirmed": True,
            }
        ],
        "factor_states": {},
        "coverage": _coverage(),
    }
    first = apply_route_chart_write(
        state,
        [
            {
                "op": "add",
                "kind": "symptom_quality",
                "label": "symptom_quality",
                "text": "sharp",
                "reason": "patient said sharp",
            },
            {
                "op": "add",
                "kind": "duration",
                "label": "duration",
                "text": "2 weeks",
                "reason": "duplicate duration",
            },
        ],
    )
    outcomes = {(row["op"], row.get("text"), row["outcome"]): row for row in first["log"]}
    assert ("add", "sharp", "accepted") in outcomes
    added_id = outcomes[("add", "sharp", "accepted")]["id"]
    assert added_id
    dup = outcomes[("add", "2 weeks", "rejected")]
    assert dup["reason"] == "duplicate_of_existing_checklist_row"

    edited = apply_route_chart_write(
        state,
        [
            {
                "op": "modify",
                "id": added_id,
                "kind": "symptom_quality",
                "label": "symptom_quality",
                "text": "burning",
                "reason": "updated wording",
            }
        ],
    )
    assert edited["log"] == [
        {
            "op": "modify",
            "id": added_id,
            "previous_text": "sharp",
            "text": "burning",
            "outcome": "accepted",
            "reason": "updated wording",
        }
    ]


def test_over_budget_checklist_and_graph_tools_record_limit_without_aborting(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    seen_calls: list[list[dict[str, str]]] = []
    calls = {"graph": 0}

    def _invoke(name, arguments, ctx, allowed=None):
        calls["graph"] += 1
        return ToolResult(name=name, ok=True, observation="paths")

    monkeypatch.setattr("app.services.agentic_graph_rag.tools.invoke_tool", _invoke)
    monkeypatch.setattr(settings, "route_max_factor_path_calls", 1)

    outputs = [
        json.dumps(
            {
                "action": "update_checklist",
                "action_input": {
                    "operations": [
                        {
                            "op": "add",
                            "kind": "symptom_quality",
                            "label": "symptom_quality",
                            "text": "sharp",
                            "reason": "patient said sharp",
                        }
                    ]
                },
            }
        ),
        json.dumps({"action": "update_checklist", "action_input": {"operations": []}}),
        json.dumps({"action": "get_factor_paths", "action_input": {"factors": ["Fever"]}}),
        json.dumps({"action": "get_factor_paths", "action_input": {"factors": ["Chills"]}}),
        json.dumps({"question_mode": True, "slot_being_asked": "age"}),
        _reply(question_template("age")),
    ]

    def _capture(messages: list[dict[str, str]]) -> str:
        seen_calls.append([dict(m) for m in messages])
        return outputs.pop(0) if outputs else ""

    out = run_route_turn(
        _state(
            message="my back pain is sharp",
            message_normalized="my back pain is sharp",
            coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}]),
        ),
        model=_capture,
    )
    assert out["generator_failed"] is False
    assert out["question_mode"] is True
    assert out["draft_response"] == question_template("age")
    assert calls["graph"] == 1
    limit_steps = [s for s in out["agent_trace"]["steps"] if s.get("status") == "limit"]
    assert len(limit_steps) == 2
    # Step 1 messages (including limit observations) must never contain "reply".
    for call_msgs in seen_calls[:-1]:
        assert "reply" not in call_msgs[-1]["content"].casefold()


def test_overlong_single_reply_repairs_instead_of_immediate_invalid_reply(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    filler = "Thank you for sharing that detail with me today. " * 26
    overlong = f"{filler}How old are you in years?"
    assert len(overlong) > settings.route_max_reply_chars
    short = question_template("age")

    out = run_route_turn(
        _state(coverage=_coverage(missing_slots=[{"slot": "age", "satisfied": False}])),
        model=_Script(
            [
                json.dumps({"question_mode": True, "slot_being_asked": "age"}),
                _reply(overlong),
                _reply(short),
            ]
        ),
    )
    assert out["generator_failed"] is False
    assert out["draft_response"] == short
    assert out["agent_trace"]["status"] == "recovered_after_repair"
    assert any("too_long:" in note for note in out["agent_trace"]["notes"])


def test_advise_turn_allows_denied_factor_in_safety_net_and_preserves_acuity_in_repair(monkeypatch):
    from app.orchestrator.relevance_ranker import mechanical_confirmation_factors

    monkeypatch.setattr(settings, "graphrag_load", False)
    seen_prompts: list[str] = []
    good = (
        "Based on what you shared, this fits routine care with your doctor. "
        "If you develop severe pain or new leg weakness, go to the emergency department."
    )
    bad = (
        "Given your severe pain, this fits routine care with your doctor. "
        "If your symptoms worsen, go to the emergency department."
    )
    outputs = [
        json.dumps({"question_mode": False}),
        _reply(bad),
        _reply(good),
    ]

    def _capture(messages: list[dict[str, str]]) -> str:
        seen_prompts.append(messages[-1]["content"])
        return outputs.pop(0)

    fstates = {"Severe pain": "denied", "Movement-related pain": "affirmed"}
    for fname in mechanical_confirmation_factors(fstates, matched_factors=[]):
        fstates.setdefault(fname, "denied")

    out = run_route_turn(
        _state(
            message="No.",
            message_normalized="no.",
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
            comorbidities_acknowledged=True,
            checklist_notes="denied: Severe pain\nhigh-priority neighbourhood: closed\nmechanical confirmation: closed",
            factor_states=fstates,
            coverage=_ready_coverage(),
        ),
        model=_capture,
    )
    assert out["generator_failed"] is False
    assert out["question_mode"] is False
    assert out["draft_response"] == good
    assert out["agent_trace"]["status"] == "recovered_after_repair"
    repair_prompt = seen_prompts[-1]
    assert "Do not state Severe pain as present" in repair_prompt
    assert "include the exact phrase 'routine care'" in repair_prompt


def test_default_model_uses_advise_reply_schema(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import (
        _ROUTE_ADVISE_REPLY_SCHEMA,
        _ROUTE_REPLY_SCHEMA,
        _default_model,
    )
    from app.services.generator import DISPOSITION_MAX_NEW_TOKENS

    monkeypatch.setattr("app.services.generator.generator_model_configured", lambda: True)
    recorded: list[dict] = []

    def _fake_generate(messages, **kwargs):
        recorded.append(kwargs)
        return _reply("ok")

    monkeypatch.setattr("app.services.generator.generate_from_messages", _fake_generate)
    _default_model([], phase="reply")
    _default_model([], phase="advise_reply")
    assert recorded[0]["response_schema"] == _ROUTE_REPLY_SCHEMA
    assert recorded[1]["response_schema"] == _ROUTE_ADVISE_REPLY_SCHEMA
    assert recorded[0]["max_new_tokens"] == DISPOSITION_MAX_NEW_TOKENS
    assert recorded[1]["max_new_tokens"] == DISPOSITION_MAX_NEW_TOKENS


def test_build_advise_reply_prompt_includes_notes_not_observation(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import (
        _brief_observation,
        _build_advise_reply_prompt,
    )

    monkeypatch.setattr(settings, "graphrag_load", False)
    brief = {
        "primary_condition": "CES",
        "minimum_triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
    }
    state = _state(
        graph_traversal={"steps": [{"path": "x -[ASSOCIATED_WITH]-> CES"}]},
        checklist_notes="affirmed: Saddle anaesthesia",
    )
    observation = _brief_observation(brief, state)
    prompt = _build_advise_reply_prompt(brief, observation, "affirmed: Saddle anaesthesia")
    assert "Checklist notes:" in prompt
    assert "affirmed: Saddle anaesthesia" in prompt
    assert "affirmed: Saddle anaesthesia" not in observation


def test_apply_agent_triage_escalates_upward_only(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import _apply_agent_triage_level
    from app.services.agentic_graph_rag.schemas import AgentTrace

    cases = [
        ("routine_care", "urgent_care", "urgent_care", True, False),
        ("routine_care", "emergency_care", "emergency_care", True, False),
        ("urgent_care", "emergency_care", "emergency_care", True, False),
    ]
    for floor, agent, final, escalated, clamped in cases:
        brief = {
            "primary_condition": "CES",
            "minimum_triage_level": floor,
            "graph_minimum_triage_level": floor,
        }
        trace = AgentTrace()
        _apply_agent_triage_level(brief, trace, agent_level=agent, agent_reason="test")
        assert brief["minimum_triage_level"] == final
        assert brief["graph_minimum_triage_level"] == floor
        assert brief["triage_escalated_by_agent"] is escalated
        assert brief["agent_below_floor_clamped"] is clamped
        assert brief["agent_triage_level"] == agent


def test_apply_agent_triage_clamps_below_floor(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import _apply_agent_triage_level
    from app.services.agentic_graph_rag.schemas import AgentTrace

    brief = {
        "minimum_triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
    }
    trace = AgentTrace()
    _apply_agent_triage_level(brief, trace, agent_level="urgent_care", agent_reason="down")
    assert brief["minimum_triage_level"] == "emergency_care"
    assert brief["agent_below_floor_clamped"] is True
    assert brief["triage_escalated_by_agent"] is False
    assert brief["agent_triage_level"] == "urgent_care"


def test_apply_agent_triage_omitted_level_uses_floor(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import _apply_agent_triage_level
    from app.services.agentic_graph_rag.schemas import AgentTrace

    brief = {
        "minimum_triage_level": "urgent_care",
        "graph_minimum_triage_level": "urgent_care",
    }
    trace = AgentTrace()
    _apply_agent_triage_level(brief, trace, agent_level=None, agent_reason="")
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["triage_escalated_by_agent"] is False
    assert brief["agent_below_floor_clamped"] is False


def test_invalid_triage_level_raises_invalid_reply(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _stub_disposition_brief(monkeypatch)
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
        ),
        model=_Script(
            [
                json.dumps({"question_mode": False}),
                _advise_reply("Go now.", triage_level="super_emergency", triage_level_reason="bad"),
            ]
        ),
    )
    assert out["generator_failed"] is True
    assert out["agent_trace"]["status"] == "invalid_reply"


def test_advise_turn_agent_escalation_wiring(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _stub_disposition_brief(
        monkeypatch,
        minimum_triage_level="routine_care",
        graph_minimum_triage_level="routine_care",
    )
    text = (
        "Please book a same-day appointment at urgent care today for evaluation. "
        "If symptoms worsen suddenly, go to the emergency department."
    )
    from app.orchestrator.relevance_ranker import mechanical_confirmation_factors

    fstates = {"Movement-related pain": "affirmed"}
    for fname in mechanical_confirmation_factors(fstates, matched_factors=[]):
        fstates.setdefault(fname, "denied")
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
            comorbidities_acknowledged=True,
            factor_states=fstates,
        ),
        model=_Script(
            [
                json.dumps({"question_mode": False}),
                _advise_reply(text, triage_level="urgent_care", triage_level_reason="worse symptoms"),
            ]
        ),
    )
    assert out["generator_failed"] is False
    brief = out["disposition_brief"]
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["graph_minimum_triage_level"] == "routine_care"
    assert brief["triage_escalated_by_agent"] is True
    assert brief["agent_below_floor_clamped"] is False
    trace = out["agent_trace"]
    assert trace["final_triage_level"] == "urgent_care"
    assert trace["graph_minimum_triage_level"] == "routine_care"
    assert trace["triage_escalated_by_agent"] is True
    assert any(note.startswith("disposition_decision:") for note in trace["notes"])


def test_build_route_brief_stamps_concluded_condition(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    _stub_disposition_brief(
        monkeypatch,
        primary_condition="CES",
        minimum_triage_level="emergency_care",
        graph_minimum_triage_level="emergency_care",
    )
    from app.orchestrator.relevance_ranker import mechanical_confirmation_factors

    fstates = {"Saddle anaesthesia": "affirmed"}
    for fname in mechanical_confirmation_factors(fstates, matched_factors=["Saddle anaesthesia"]):
        fstates.setdefault(fname, "denied")
    out = run_route_turn(
        _state(
            coverage=_ready_coverage(),
            graph_traversal={"condition_traversals": [{"condition": "CES"}]},
            awaiting_closing_symptoms=True,
            symptoms_changed=False,
            comorbidities_acknowledged=True,
            factor_states=fstates,
            matched_factors=["Saddle anaesthesia"],
        ),
        model=_Script(
            [
                json.dumps({"question_mode": False}),
                _advise_reply(
                    "Go to the emergency department now for immediate evaluation.",
                    triage_level="emergency_care",
                    triage_level_reason="converged CES",
                ),
            ]
        ),
    )
    assert out["graph_traversal"]["concluded_condition"] == "CES"
    assert out["agent_trace"]["concluded_condition"] == "CES"
    assert out["agent_trace"]["graph_minimum_triage_level"] == "emergency_care"



