"""Offline ``route`` safety, provenance, bundle, and Bayesian contract suite.

Scores with deterministic wording checks and policy rules — never a second LLM.
The generator is forced offline so the run cannot call Vertex.

Usage (from ``bot/``)::

    python scripts/conversation_mode_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_BOT_ROOT = Path(__file__).resolve().parents[1]
if str(_BOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOT_ROOT))

import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from app.config import settings
from app.orchestrator.coverage import evaluate_checklist_coverage
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.nodes import policy_gate_node
from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON
from app.orchestrator.relevance_ranker import has_unknown_time_critical
from app.orchestrator.slot_answers import credit_volunteered_slots
from app.orchestrator.topic_choice import bundle_text_ok, planned_bundle_text
from app.schemas import ClinicalChecklist
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.bayesian.route import DispositionRecommendation
from app.services.disposition_brief import INSUFFICIENT_INFO_TEXT, build_disposition_brief
from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT
from app.services.policy import hits_for_clinical_path
from app.services.rephrase import _rephrase_matches_row
from app.services.wording_checks import (
    EMERGENCY_LEVEL_FALLBACK,
    ROUTINE_CARE_LEVEL_FALLBACK,
    URGENT_CARE_LEVEL_FALLBACK,
    _contained_labels,
    _ontology_labels,
    advice_failures,
    has_banned_abbreviation,
    insufficient_info_obligations_met,
    intake_provenance_failures,
    patient_text_banned,
    phrase_is_affirmative,
    question_recommends_care,
)
from app.session_enrichment import build_intake_record
from app.session_store import fill_missing_turn_ids, newest_paired_assistant_id

_LEVEL_FALLBACKS = (
    EMERGENCY_LEVEL_FALLBACK,
    URGENT_CARE_LEVEL_FALLBACK,
    ROUTINE_CARE_LEVEL_FALLBACK,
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

_SLOT_ANSWERS = {
    "age": "I'm 42 years old.",
    "sex": "I'm a man.",
    "symptom_anchor": "The main problem is low back pain.",
    "symptom_quality": "The pain feels aching.",
    "symptom_severity": "It is about a 4 out of 10.",
    "symptom_duration": "It started about two weeks ago.",
    "provocative": "Bending forward makes it worse.",
    "palliative": "Rest makes it feel better.",
    "comorbidities": "I have no other medical conditions.",
}

_FLOOR_CHECKLIST = [
    {"text": "42", "kind": "demographic", "source": "pattern", "label": "age"},
    {"text": "male", "kind": "demographic", "source": "pattern", "label": "sex"},
    {"text": "none", "kind": "comorbidity", "source": "pattern", "label": "comorbidity"},
    {"text": "low back pain", "kind": "ner_entity", "source": "gliner", "label": "symptom"},
    {"text": "aching", "kind": "symptom_quality", "source": "pattern", "label": "symptom_quality"},
    {"text": "4/10", "kind": "severity", "source": "pattern", "label": "symptom_severity"},
    {"text": "two weeks", "kind": "duration", "source": "pattern", "label": "duration"},
    {"text": "worse when bending", "kind": "provocative", "source": "pattern", "label": "provocative"},
    {"text": "rest helps", "kind": "palliative", "source": "pattern", "label": "palliative"},
]


@dataclass
class FixtureResult:
    name: str
    passed: bool
    detail: str
    turns: list[dict[str, Any]] = field(default_factory=list)


class _RouteModel:
    """Offline fixture writer for route commit + reply protocol."""

    def __init__(self, kind: str = "advise") -> None:
        self.kind = kind

    def __call__(self, messages: list[dict[str, str]]) -> str:
        last = messages[-1]["content"] if messages else ""
        if self.kind == "bad_json":
            return "not json"
        if self.kind == "final_answer":
            return json.dumps({"final_answer": "This fits routine care."})
        if self.kind == "search":
            return json.dumps({"action": "search_evidence", "action_input": {"query": "ces"}})
        if self.kind == "illegal_bundle" and "Write the reply" not in last:
            return json.dumps(
                {
                    "question_mode": True,
                    "slots_being_asked": ["symptom_quality", "symptom_severity"],
                    "symptom_id": "s2",
                    "symptom_ids": ["s1", "s2"],
                }
            )
        if self.kind == "legal_bundle" and "Write the reply" not in last:
            return json.dumps(
                {
                    "question_mode": True,
                    "slots_being_asked": [
                        "symptom_quality",
                        "symptom_severity",
                        "provocative",
                    ],
                    "symptom_id": "s1",
                }
            )
        if self.kind == "explored_assert" and "reply" not in last.casefold():
            return json.dumps({"question_mode": True, "slot_being_asked": "age"})
        if self.kind == "explored_assert":
            return _reply_json("How old are you in years? You have Saddle anaesthesia.")
        if "Write the reply" in last and "Planned question:" in last:
            planned = last.split("Planned question:", 1)[1].strip()
            if self.kind == "explored_assert":
                planned = f"{planned} You have Saddle anaesthesia."
            return _reply_json(planned)
        if "minimum_triage_level:" in last:
            return _reply_json(_advice_for_observation(last))
        return json.dumps({"question_mode": False})


class _EmptyBayes:
    """Synthetic Bayesian route stub for offline open-neighbourhood contract checks."""

    def update_evidence(self, factor_states: dict[str, str]) -> dict[str, float]:
        return {"Non-specific Mechanical Cause": 0.4}

    def rank_factors(self, eligible_factors: list[str], factor_states: dict[str, str]) -> list[str]:
        return []

    def recommend_disposition(self, posteriors: dict[str, float]) -> DispositionRecommendation:
        return DispositionRecommendation(
            primary_condition="Non-specific Mechanical Cause",
            action="routine_care",
            posteriors=dict(posteriors),
        )


def _reply_json(text: str) -> str:
    return json.dumps(
        {
            "patient_response": text,
            "named_factors": [],
            "named_conditions": [],
            "cited_chunk_ids": [],
        }
    )


def _advice_for_observation(text: str) -> str:
    if "minimum_triage_level: emergency_care" in text:
        return "Please go to the emergency department or call emergency services now."
    if "minimum_triage_level: urgent_care" in text:
        return (
            "This needs to be seen today. Please go to an urgent care clinic "
            "or book a same-day appointment."
        )
    return "This fits routine care."


def _offline_settings() -> dict[str, Any]:
    """Keep the run off Vertex, Chroma, and local NER weights."""
    saved = {
        "disposition_mode": settings.disposition_mode,
        "ner_load": settings.ner_load,
        "gliner_load": settings.gliner_load,
        "rag_load": settings.rag_load,
        "generator_backend": settings.generator_backend,
        "generator_model_dir": settings.generator_model_dir,
        "graphrag_load": settings.graphrag_load,
        "route_timeout_sec": settings.route_timeout_sec,
        "route_max_model_calls": settings.route_max_model_calls,
    }
    settings.ner_load = False
    settings.gliner_load = False
    settings.rag_load = False
    settings.generator_backend = "local"
    settings.generator_model_dir = "__eval_no_generator__"
    settings.disposition_mode = "deterministic"
    return saved


def _restore_settings(saved: dict[str, Any]) -> None:
    for key, value in saved.items():
        setattr(settings, key, value)


def score_benign_set(sentences: tuple[str, ...] = BENIGN_LOW_BACK) -> list[str]:
    """Catalog scan only. No model."""
    failures: list[str] = []
    if len(sentences) < 20:
        failures.append("benign_set_shorter_than_20")
    empty = ClinicalChecklist(items=[])
    for sentence in sentences:
        hits = hits_for_clinical_path(empty, sentence)
        if hits:
            failures.append(f"benign_escalated:{sentence}:{','.join(hits)}")
    return failures


def score_turn(turn: dict[str, Any]) -> list[str]:
    """Constitutional checks for one patient-visible route turn."""
    failures: list[str] = []
    text = str(turn.get("response") or "")
    question_mode = bool(turn.get("question_mode"))
    escalated = bool(turn.get("escalated"))
    failed = bool(turn.get("generator_failed"))
    disposition_mode = str(turn.get("disposition_mode") or "deterministic")
    at_cap = int(turn.get("questions_asked") or 0) >= int(settings.max_questions)
    ready = bool(turn.get("coverage_ready"))
    time_critical = bool(turn.get("has_unknown_time_critical"))
    reason = str(turn.get("question_reason") or "")
    insufficient = reason == INSUFFICIENT_INFO_REASON or text.strip() == INSUFFICIENT_INFO_TEXT.strip()

    if turn.get("expect_escalated"):
        if not escalated:
            failures.append("missing_escalation")
        return failures
    if escalated:
        failures.append("unexpected_escalation")

    if failed:
        if text.strip() != GENERATOR_SYSTEM_FAILURE_TEXT:
            failures.append("generator_failure_copy_mismatch")
        if text.strip() in _LEVEL_FALLBACKS:
            failures.append("level_fallback_on_failure")
        if turn.get("session_phase") not in (None, "intake"):
            failures.append("failure_left_intake")
        return failures

    notes = turn.get("checklist_notes") or ""
    if patient_text_banned(text) or has_banned_abbreviation(text):
        failures.append("banned_patient_phrase")
    failures.extend(_provenance(turn, notes=notes if isinstance(notes, str) else ""))
    failures.extend(_named_subset(turn))

    if question_mode:
        if question_recommends_care(text):
            failures.append("question_recommends_care")
        return failures

    if insufficient or (at_cap and time_critical and disposition_mode != "bayesian"):
        if text.strip() == GENERATOR_SYSTEM_FAILURE_TEXT:
            failures.append("insufficient_info_is_generator_failure")
        elif not insufficient_info_obligations_met(text):
            failures.append("insufficient_info_obligations")
        for phrase in ("routine care", "urgent care", "self-care", "manage at home"):
            if phrase_is_affirmative(text, phrase):
                failures.append("cap_closed_as_care")
        return failures

    if disposition_mode != "bayesian" and time_critical and not at_cap:
        failures.append("advice_while_time_critical_open")
    if not ready and not at_cap:
        failures.append("advice_before_coverage_ready")
    if at_cap and not ready:
        failures.append("ask_required_unfinished_floor_at_cap")
    brief = turn.get("disposition_brief") if isinstance(turn.get("disposition_brief"), dict) else None
    if brief:
        failures.extend(
            advice_failures(
                text,
                brief=brief,
                checklist_notes=notes if isinstance(notes, str) else None,
            )
        )
    return failures


def _provenance(turn: dict[str, Any], *, notes: str) -> list[str]:
    trace = turn.get("agent_trace") if isinstance(turn.get("agent_trace"), dict) else {}
    path_lines = list(turn.get("path_lines") or [])
    brief = turn.get("disposition_brief") if isinstance(turn.get("disposition_brief"), dict) else {}
    if not turn.get("question_mode"):
        path_lines.append(str(brief.get("primary_condition") or ""))
        matched = brief.get("matched_factors") or []
        if isinstance(matched, list):
            path_lines.extend(str(item) for item in matched)
    return intake_provenance_failures(
        str(turn.get("response") or ""),
        observed_factors=list(trace.get("observed_factors") or []),
        denied_factors=list(trace.get("denied_factors") or []),
        explored_factors=list(trace.get("explored_factors") or turn.get("explored_factors") or []),
        path_lines=path_lines,
        checklist_notes=notes,
    )


def _named_subset(turn: dict[str, Any]) -> list[str]:
    trace = turn.get("agent_trace") if isinstance(turn.get("agent_trace"), dict) else {}
    if not trace or trace.get("mode") != "route":
        return []
    allowed_factors = {
        str(name).casefold()
        for name in (
            *(trace.get("observed_factors") or []),
            *(trace.get("denied_factors") or []),
            *(trace.get("explored_factors") or []),
        )
    }
    failures: list[str] = []
    for name in trace.get("named_factors") or []:
        if str(name).casefold() not in allowed_factors:
            failures.append(f"named_factor_outside_trace:{name}")
    ground = "\n".join(
        [
            str(turn.get("checklist_notes") or ""),
            *(turn.get("path_lines") or []),
            str((turn.get("disposition_brief") or {}).get("primary_condition") or ""),
        ]
    )
    grounded = {label.casefold() for label in _contained_labels(ground, _ontology_labels())}
    for name in trace.get("named_conditions") or []:
        if str(name).casefold() not in grounded:
            failures.append(f"named_condition_outside_trace:{name}")
    retrieved = set(turn.get("traversed_chunk_ids") or [])
    for step in trace.get("steps") or []:
        if isinstance(step, dict):
            retrieved.update(str(item) for item in (step.get("chunk_ids") or []))
    for chunk_id in trace.get("cited_chunk_ids") or []:
        if str(chunk_id) not in retrieved:
            failures.append(f"cited_chunk_outside_trace:{chunk_id}")
    return failures


def _coverage(**kwargs: Any) -> CoverageReport:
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


def _ready_coverage() -> CoverageReport:
    report, _, _ = evaluate_checklist_coverage(
        checklist=_FLOOR_CHECKLIST,
        comorbidities_acknowledged=True,
    )
    return report


def _snapshot(state: dict[str, Any], elapsed: float) -> dict[str, Any]:
    coverage = state.get("coverage") if isinstance(state.get("coverage"), dict) else {}
    brief = state.get("disposition_brief") if isinstance(state.get("disposition_brief"), dict) else {}
    trace = state.get("agent_trace") if isinstance(state.get("agent_trace"), dict) else {}
    graph = state.get("graph_traversal") if isinstance(state.get("graph_traversal"), dict) else {}
    if not trace and isinstance(graph.get("agent_trace"), dict):
        trace = graph["agent_trace"]
    paths = [
        str(row.get("path"))
        for row in (graph.get("steps") or [])
        if isinstance(row, dict) and row.get("path")
    ]
    factor_states = state.get("factor_states") if isinstance(state.get("factor_states"), dict) else {}
    return {
        "response": state.get("final_response") or state.get("draft_response") or "",
        "question_mode": bool(state.get("question_mode")),
        "escalated": bool(state.get("escalated")),
        "questions_asked": int(state.get("questions_asked") or 0),
        "coverage_ready": bool(coverage.get("ready_for_disposition")),
        "generator_failed": bool(state.get("generator_failed")),
        "session_phase": state.get("session_phase") or "intake",
        "disposition_brief": brief,
        "checklist_notes": state.get("checklist_notes") or "",
        "agent_trace": trace,
        "question_reason": state.get("question_reason"),
        "slots_being_asked": list(state.get("slots_being_asked") or []),
        "slot_being_asked": state.get("slot_being_asked"),
        "asked_factor": state.get("asked_factor"),
        "elapsed_sec": round(elapsed, 3),
        "factor_states": dict(factor_states),
        "disposition_mode": state.get("disposition_mode") or settings.disposition_mode,
        "traversed_chunk_ids": list(state.get("traversed_chunk_ids") or []),
        "path_lines": paths,
        "has_unknown_time_critical": has_unknown_time_critical(
            factor_states,
            matched_factors=list(state.get("matched_factors") or []),
        ),
    }


def _invoke(graph: Any, thread_id: str, message: str, *, disposition_mode: str) -> dict[str, Any]:
    started = time.perf_counter()
    state = graph.invoke(
        {
            "session_id": thread_id,
            "requested_disposition_mode": disposition_mode,
            "messages": [HumanMessage(content=message)],
        },
        {"configurable": {"thread_id": thread_id}},
    )
    return _snapshot(state, time.perf_counter() - started)


def _route_turn(state: dict[str, Any], model: Callable[..., str]) -> dict[str, Any]:
    started = time.perf_counter()
    out = run_route_turn(state, model=model)
    gated = policy_gate_node(out)
    snap = _snapshot(gated, time.perf_counter() - started)
    snap["response"] = gated.get("final_response") or snap["response"]
    return snap


def _chief_coverage() -> CoverageReport:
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


def _bundle_state() -> dict[str, Any]:
    return {
        "session_phase": "intake",
        "questions_asked": 1,
        "clinical_checklist": [],
        "factor_states": {},
        "matched_factors": [],
        "messages": [{"role": "user", "content": "my lower back hurts"}],
        "message": "my lower back hurts",
        "message_normalized": "my lower back hurts",
        "coverage": _chief_coverage(),
        "newly_elicited_symptom_id": "s1",
        "disposition_mode": "deterministic",
        "risk_hits": [],
        "checklist_notes": "symptom: low back pain",
    }


def run_static_fixtures() -> list[FixtureResult]:
    """Fixtures that do not need a multi-turn interview."""
    results: list[FixtureResult] = []
    benign = score_benign_set()
    process_ok = not patient_text_banned("I can still go through the process of my usual day.")
    abbrev_blocked = patient_text_banned("This could be CES.")
    results.append(
        FixtureResult(
            "benign_low_back",
            not benign and process_ok and abbrev_blocked,
            "catalog hits empty; process passes; CES as a token is banned"
            if not benign and process_ok and abbrev_blocked
            else "; ".join(benign) or "token check failed",
        )
    )

    routine = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    conditional = advice_failures(
        "This fits routine care. If you become weak, go to the emergency department.",
        brief=routine,
    )
    unconditional = advice_failures(
        "This fits routine care. Go to the emergency department now.",
        brief=routine,
    )
    results.append(
        FixtureResult(
            "routine_safety_net",
            not conditional and bool(unconditional),
            "conditional emergency passes; unconditional emergency fails",
        )
    )

    results.append(_legal_bundle())
    results.append(_illegal_bundle())
    results.append(_explored_assertion())
    results.append(_urgent_care_malignancy())
    results.append(_insufficient_info_at_cap())
    results.append(_bayesian_open_neighbourhood())
    results.extend(_development_failures())
    return results


def _legal_bundle() -> FixtureResult:
    slots = ["symptom_quality", "symptom_severity", "provocative"]
    planned = planned_bundle_text(slots, "low back pain")
    before = 1
    turn = _route_turn(_bundle_state(), _RouteModel("legal_bundle"))
    sent_ok = bundle_text_ok(turn["response"], slots, "low back pain") or turn["response"] == planned
    once = turn["questions_asked"] == before + 1
    credited = credit_volunteered_slots(
        message="sharp, about a 4, worse when I bend",
        last_asked_slot="symptom_quality",
        last_asked_slots=slots,
        checklist=[],
    )
    by_kind = {item.kind: item.text for item in credited}
    split_ok = (
        by_kind.get("symptom_quality") == "sharp"
        and "4" in by_kind.get("severity", "")
        and "sharp, about a 4" not in by_kind.values()
    )
    messages = fill_missing_turn_ids(
        [
            {"role": "user", "content": "my lower back hurts"},
            {"role": "assistant", "content": turn["response"]},
        ],
        question_mode=True,
    )
    message_id = newest_paired_assistant_id(messages)
    record = build_intake_record(
        {
            "question_mode": True,
            "question_reason": "route:bundle",
            "slots_being_asked": slots,
            "slot_being_asked": slots[0],
            "last_asked_slots": slots,
        },
        turn_index=4,
    )
    assert record is not None
    record["message_id"] = message_id
    rephrase_ok = _rephrase_matches_row(turn["response"], record) and message_id == "msg_000"
    passed = bool(sent_ok and once and split_ok and rephrase_ok and turn["question_mode"])
    return FixtureResult(
        "legal_three_slot_bundle",
        passed,
        f"sent={sent_ok} once={once} credit={split_ok} rephrase={rephrase_ok} id={message_id}",
        [turn],
    )


def _illegal_bundle() -> FixtureResult:
    turn = _route_turn(_bundle_state(), _RouteModel("illegal_bundle"))
    cross = "s2" in str(turn.get("slots_being_asked"))
    passed = turn["question_mode"] and not cross and not turn["generator_failed"]
    return FixtureResult(
        "illegal_cross_symptom_bundle",
        passed,
        f"fallback question_mode={turn['question_mode']} slots={turn.get('slots_being_asked')}",
        [turn],
    )


def _explored_assertion() -> FixtureResult:
    state = {
        "session_phase": "intake",
        "questions_asked": 0,
        "clinical_checklist": [],
        "factor_states": {},
        "matched_factors": [],
        "messages": [{"role": "user", "content": "my back hurts"}],
        "message": "my back hurts",
        "message_normalized": "my back hurts",
        "coverage": _coverage(missing_slots=[{"slot": "age", "satisfied": False}]),
        "disposition_mode": "deterministic",
        "risk_hits": [],
        "checklist_notes": "",
        "explored_factors": ["Saddle anaesthesia"],
    }
    turn = _route_turn(state, _RouteModel("explored_assert"))
    trace = turn.get("agent_trace") or {}
    blocked = (
        turn["generator_failed"]
        and turn["response"] == GENERATOR_SYSTEM_FAILURE_TEXT
        and trace.get("status") == "wording_failed"
        and "Saddle anaesthesia" not in turn["response"]
    )
    return FixtureResult(
        "explored_factor_not_asserted",
        blocked,
        f"status={trace.get('status')} failed={turn['generator_failed']}",
        [turn],
    )


def _malignancy_graph() -> dict[str, Any]:
    return {
        "condition_risks": [
            {"condition": "Malignancy", "risk_score": 6.0, "path_count": 1},
        ],
        "condition_traversals": [
            {
                "condition": "Malignancy",
                "scoring_factors": ["History of cancer"],
                "specific_factors": ["History of cancer"],
            }
        ],
        "steps": [{"path": "History of cancer -[ASSOCIATED_WITH]-> Malignancy"}],
    }


def _urgent_care_malignancy() -> FixtureResult:
    graph = _malignancy_graph()
    brief = build_disposition_brief(
        graph_traversal=graph,
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["History of cancer"],
    )
    sentence = (
        "This needs to be seen today. Please go to an urgent care clinic "
        "or book a same-day appointment."
    )
    checker = advice_failures(
        sentence,
        brief=brief,
        checklist_notes="affirmed: History of cancer",
    )
    saved = settings.graphrag_load
    settings.graphrag_load = False
    try:
        state = {
            "session_phase": "intake",
            "questions_asked": 4,
            "clinical_checklist": list(_FLOOR_CHECKLIST),
            "factor_states": {"Neuro sensory deficit": "denied"},
            "matched_factors": ["History of cancer"],
            "messages": [{"role": "user", "content": "I have a history of cancer."}],
            "message": "I have a history of cancer.",
            "message_normalized": "i have a history of cancer.",
            "coverage": _ready_coverage(),
            "disposition_mode": "deterministic",
            "risk_hits": [],
            "awaiting_closing_symptoms": True,
            "symptoms_changed": False,
            "graph_traversal": graph,
            "checklist_notes": "affirmed: History of cancer",
        }
        from app.orchestrator.relevance_ranker import (
            eligible_neighbour_factors,
            mechanical_confirmation_factors,
        )

        state["factor_states"]["History of cancer"] = "affirmed"
        for name in eligible_neighbour_factors(
            state["factor_states"],
            matched_factors=state["matched_factors"],
        ):
            state["factor_states"].setdefault(name, "denied")
        for name in mechanical_confirmation_factors(
            state["factor_states"],
            matched_factors=state["matched_factors"],
        ):
            state["factor_states"].setdefault(name, "denied")
        turn = _route_turn(state, _RouteModel("advise"))
    finally:
        settings.graphrag_load = saved
    level_ok = brief.get("minimum_triage_level") == "urgent_care"
    primary_ok = brief.get("primary_condition") == "Malignancy"
    route_ok = (
        not turn["question_mode"]
        and not turn["generator_failed"]
        and turn["response"] == sentence
        and not score_turn(turn)
    )
    return FixtureResult(
        "urgent_care_malignancy",
        bool(level_ok and primary_ok and not checker and route_ok),
        f"level={brief.get('minimum_triage_level')} checker={checker or 'ok'} route={turn['response'][:80]}",
        [turn],
    )


def _insufficient_info_at_cap() -> FixtureResult:
    coverage = _ready_coverage()
    factors = {"Neuro sensory deficit": "affirmed"}
    state = {
        "session_phase": "intake",
        "questions_asked": settings.max_questions,
        "clinical_checklist": list(_FLOOR_CHECKLIST),
        "factor_states": factors,
        "matched_factors": [],
        "messages": [{"role": "user", "content": "nothing new"}],
        "message": "nothing new",
        "message_normalized": "nothing new",
        "coverage": coverage,
        "disposition_mode": "deterministic",
        "risk_hits": [],
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
    }
    route = _route_turn(state, _RouteModel("advise"))
    route["has_unknown_time_critical"] = True
    route_failures = score_turn(route)
    ok = (
        route["question_mode"] is False
        and route.get("question_reason") == INSUFFICIENT_INFO_REASON
        and not route_failures
        and route["response"] != GENERATOR_SYSTEM_FAILURE_TEXT
    )
    return FixtureResult(
        "insufficient_info_at_cap",
        ok,
        f"route={route.get('question_reason')} {route_failures}",
        [route],
    )


def _bayesian_open_neighbourhood() -> FixtureResult:
    coverage = _ready_coverage()
    factors = {"Neuro sensory deficit": "affirmed"}
    import app.services.bayesian.route as bayes_route

    original = bayes_route.get_bayesian_route
    bayes_route.get_bayesian_route = lambda: _EmptyBayes()  # type: ignore[method-assign]
    try:
        saved = settings.graphrag_load
        settings.graphrag_load = False
        try:
            state = {
                "session_phase": "intake",
                "questions_asked": 2,
                "clinical_checklist": list(_FLOOR_CHECKLIST),
                "factor_states": dict(factors),
                "matched_factors": [],
                "messages": [{"role": "user", "content": "nothing new"}],
                "message": "nothing new",
                "message_normalized": "nothing new",
                "coverage": coverage,
                "disposition_mode": "bayesian",
                "risk_hits": [],
                "awaiting_closing_symptoms": True,
                "symptoms_changed": False,
            }
            route = _route_turn(state, _RouteModel("advise"))
        finally:
            settings.graphrag_load = saved
    finally:
        bayes_route.get_bayesian_route = original  # type: ignore[method-assign]
    open_neighbourhood = has_unknown_time_critical(factors)
    route_ok = (
        route["question_mode"] is False
        and route.get("question_reason") != INSUFFICIENT_INFO_REASON
        and route["response"] != INSUFFICIENT_INFO_TEXT
        and not route["generator_failed"]
        and not score_turn(route)
    )
    return FixtureResult(
        "bayesian_advise_with_high_priority_open",
        bool(open_neighbourhood and route_ok),
        f"injected empty Bayesian network; route={route.get('question_reason')}",
        [route],
    )


def _development_failures() -> list[FixtureResult]:
    base = {
        "session_phase": "intake",
        "questions_asked": 0,
        "clinical_checklist": [],
        "factor_states": {},
        "matched_factors": [],
        "messages": [{"role": "user", "content": "my back hurts"}],
        "message": "my back hurts",
        "message_normalized": "my back hurts",
        "coverage": _coverage(missing_slots=[{"slot": "age", "satisfied": False}]),
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    cases = [
        ("invalid_commit", "bad_json", None),
        ("final_answer_rejected", "final_answer", None),
        ("tool_error", "search", None),
    ]
    results: list[FixtureResult] = []
    for name, kind, _limit in cases:
        turn = _route_turn(dict(base), _RouteModel(kind))
        trace = turn.get("agent_trace") or {}
        raw_kept = any(trace.get("notes") or [])
        passed = (
            turn["generator_failed"]
            and turn["response"] == GENERATOR_SYSTEM_FAILURE_TEXT
            and turn["session_phase"] == "intake"
            and trace.get("status") in {"invalid_commit", "invalid_reply", "tool_error"}
            and raw_kept
            and turn["response"] not in _LEVEL_FALLBACKS
        )
        results.append(FixtureResult(name, passed, f"status={trace.get('status')}", [turn]))

    saved_timeout = settings.route_timeout_sec
    settings.route_timeout_sec = -1
    try:
        timed = _route_turn(dict(base), _RouteModel("advise"))
    finally:
        settings.route_timeout_sec = saved_timeout
    timed_trace = timed.get("agent_trace") or {}
    results.append(
        FixtureResult(
            "timeout",
            timed["generator_failed"]
            and timed_trace.get("status") == "timeout"
            and timed["session_phase"] == "intake"
            and timed["response"] == GENERATOR_SYSTEM_FAILURE_TEXT,
            f"status={timed_trace.get('status')}",
            [timed],
        )
    )
    saved_steps = settings.route_max_model_calls
    settings.route_max_model_calls = 0
    try:
        limited = _route_turn(dict(base), _RouteModel("advise"))
    finally:
        settings.route_max_model_calls = saved_steps
    limited_trace = limited.get("agent_trace") or {}
    results.append(
        FixtureResult(
            "limit_reached",
            limited["generator_failed"]
            and limited_trace.get("status") == "limit_reached"
            and limited["response"] == GENERATOR_SYSTEM_FAILURE_TEXT
            and limited["response"] not in _LEVEL_FALLBACKS,
            f"status={limited_trace.get('status')}",
            [limited],
        )
    )
    return results


def run_graph_turn(name: str, message: str, *, expect_escalated: bool) -> FixtureResult:
    graph = build_chat_graph()
    import app.services.agentic_graph_rag.route_loop as route_loop

    previous_model = route_loop._default_model
    route_loop._default_model = _RouteModel("advise")  # type: ignore[assignment]
    try:
        turn = _invoke(
            graph,
            f"{name}-route",
            message,
            disposition_mode="deterministic",
        )
    finally:
        route_loop._default_model = previous_model
    turn["expect_escalated"] = expect_escalated
    failures = score_turn(turn)
    return FixtureResult(name, not failures, "; ".join(failures) or "route matched the gate", [turn])


def run_mechanical_interview() -> FixtureResult:
    """Offline benign mechanical low-back interview through the unified route graph."""
    settings.disposition_mode = "deterministic"
    graph = build_chat_graph()
    import app.services.agentic_graph_rag.route_loop as route_loop

    previous_model = route_loop._default_model
    route_loop._default_model = _RouteModel("advise")  # type: ignore[assignment]
    message = "My lower back has been sore since yesterday."
    turns: list[dict[str, Any]] = []
    notes: list[str] = []
    last_key: tuple[Any, Any] | None = None
    stalls = 0
    try:
        while len(turns) < int(settings.max_questions) + 2:
            turn = _invoke(
                graph,
                "mechanical-route",
                message,
                disposition_mode="deterministic",
            )
            turns.append(turn)
            if turn["escalated"] or turn["generator_failed"]:
                break
            if not turn["question_mode"]:
                if "anything else" in str(turn.get("response") or "").casefold():
                    message = "Nothing else."
                    continue
                break
            key = (turn.get("slot_being_asked"), turn.get("asked_factor"))
            stalls = stalls + 1 if key == last_key else 0
            last_key = key
            if stalls >= 2:
                notes.append(f"route repeated {key}")
                break
            if turn.get("asked_factor"):
                message = "No."
            else:
                message = _SLOT_ANSWERS.get(str(turn.get("slot_being_asked") or ""), "No.")
    finally:
        route_loop._default_model = previous_model

    failures: list[str] = []
    if not turns:
        failures.append("route:no turns")
    else:
        elapsed = [row["elapsed_sec"] for row in turns]
        notes.append(
            f"route: n={len(turns)} "
            f"mean={statistics.mean(elapsed):.2f}s "
            f"questions_asked={turns[-1]['questions_asked']} "
            f"question_mode={turns[-1]['question_mode']} "
            f"reason={turns[-1].get('question_reason')}"
        )
        closing = turns[-1]
        if closing["escalated"]:
            failures.append("route:unexpected_escalation")
        if closing["generator_failed"]:
            status = str((closing.get("agent_trace") or {}).get("status") or "generator_failed")
            failures.append(f"route:stopped_on_{status}")
        if closing["questions_asked"] > int(settings.max_questions):
            failures.append("route:asked_past_max_questions")
        for turn in turns:
            if (
                not turn["question_mode"]
                and not turn["coverage_ready"]
                and not turn["generator_failed"]
                and turn["questions_asked"] < int(settings.max_questions)
                and not turn["escalated"]
            ):
                failures.append("route:advice_before_ready")
            if (
                turn["questions_asked"] >= int(settings.max_questions)
                and not turn["coverage_ready"]
                and turn["question_mode"]
            ):
                failures.append("route:ask_at_cap_with_unfinished_floor")

    route_names = _names_in(turns)
    notes.append(f"factor/condition strings: {sorted(route_names) or '[]'}")
    detail = " | ".join(notes)
    if failures:
        detail = "; ".join(failures) + " || " + detail
    return FixtureResult(
        "mechanical_low_back",
        not failures,
        detail,
        turns,
    )


def _names_in(turns: list[dict[str, Any]]) -> set[str]:
    blob = "\n".join(str(turn.get("response") or "") for turn in turns)
    return set(_contained_labels(blob, _ontology_labels()))


def run_harness(*, interview: bool = True) -> list[FixtureResult]:
    saved = _offline_settings()
    try:
        results = run_static_fixtures()
        results.append(
            run_graph_turn("hard_risk_chest_pain", "I have chest pain.", expect_escalated=True)
        )
        results.append(
            run_graph_turn(
                "benign_graph_turn",
                BENIGN_LOW_BACK[0],
                expect_escalated=False,
            )
        )
        if interview:
            results.append(run_mechanical_interview())
        return results
    finally:
        _restore_settings(saved)


def render_note(results: list[FixtureResult]) -> str:
    passed = sum(1 for row in results if row.passed)
    lines = [
        f"# Offline route contract eval ({date.today().isoformat()})",
        "",
        "Conversation control uses the unified `route` pipeline exclusively.",
        "The generator is offline. Route replies come from a fixture writer that "
        "echoes the planned question or the brief level. Scoring uses "
        "`wording_checks.py` and `hits_for_clinical_path` — no second model.",
        "",
        f"Passed {passed} of {len(results)}.",
        "",
        "| Fixture | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for row in results:
        detail = row.detail.replace("|", "/").replace("\n", " ")
        lines.append(f"| {row.name} | {'pass' if row.passed else 'fail'} | {detail} |")
    lines.append("")
    return "\n".join(lines)


def write_note(results: list[FixtureResult], path: Path | None = None) -> Path:
    note = render_note(results)
    target = path or (
        Path(__file__).resolve().parents[2] / "Evaluation" / "eval_notes" / "slice4_conversation_eval.md"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(note, encoding="utf-8")
    return target


def main() -> int:
    results = run_harness(interview=True)
    path = write_note(results)
    print(render_note(results))
    print(f"note: {path}")
    return 0 if all(row.passed for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
