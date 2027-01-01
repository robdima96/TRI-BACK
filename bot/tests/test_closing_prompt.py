"""Fixed prompt immediately before a clinical close."""

import json

import pytest

from app.config import settings
from app.orchestrator.closing_prompt import (
    CLOSING_PROMPT_TEXT,
    CLOSING_SYMPTOM_PROMPT,
    apply_closing_prompt,
    offer_closing_prompt,
    pending_disposition_from_state,
    snapshot_pending_disposition,
)
from app.orchestrator.dormant import DORMANT_REPLY
from app.orchestrator.graph import _route_after_preprocess
from app.orchestrator.nodes import (
    analyze_and_ground_node,
    dormant_reply_node,
    policy_gate_node,
    preprocess_and_safety_node,
)
from app.services.amie_kg.analyzer import AnalyzeResult
from app.orchestrator.session_resume import resume_values_from_session
from app.services.amie_kg.reasoner import DecideOutcome, decide_next_action, reason_and_reply
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.session_enrichment import (
    build_disposition_record,
    hide_participant_graphs,
    is_disposition_turn,
    skip_disposition_record,
)
from app.domains import get_domain_pack, load_ontology_for_pack

_REQUIRES_GRAPH = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def _preprocess(message: str, **extra):
    state = {
        "message": message,
        "message_normalized": message,
        "clinical_checklist": [],
        "session_phase": "intake",
        "awaiting_closing_symptoms": True,
        "closing_prompt": True,
    }
    state.update(extra)
    return preprocess_and_safety_node(state)


def test_finished_interview_applies_prompt_without_using_a_question_slot():
    state = {
        "questions_asked": settings.max_questions,
        "asked_factors": ["Saddle anaesthesia"],
        "slots_being_asked": ["age"],
        "question_mode": False,
        "session_phase": "intake",
    }
    assert offer_closing_prompt(state) is True
    apply_closing_prompt(state)
    out = policy_gate_node(state)
    assert out["final_response"] == CLOSING_PROMPT_TEXT
    assert out["question_reason"] == CLOSING_SYMPTOM_PROMPT
    assert out["question_mode"] is False
    assert out["session_phase"] == "intake"
    assert out["questions_asked"] == settings.max_questions
    assert out["closing_prompt"] is True
    assert out["awaiting_closing_symptoms"] is True
    assert out["asked_factors"] == []
    assert out["slots_being_asked"] == []
    assert skip_disposition_record(out)
    assert hide_participant_graphs(out)
    assert build_disposition_record(out, turn_index=4) is None
    assert not is_disposition_turn(out)


def test_nothing_else_then_recommends_and_clears_the_wait():
    state = {
        "question_mode": False,
        "risk_hits": [],
        "disposition_mode": "llm",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "draft_response": "Please arrange an in-person assessment.",
        "generator_failed": False,
        "closing_prompt": False,
        "session_phase": "intake",
    }
    assert offer_closing_prompt(state) is False
    gated = policy_gate_node(dict(state))
    assert gated["session_phase"] == "dormant"
    assert gated["awaiting_closing_symptoms"] is False
    assert gated["final_response"] == "Please arrange an in-person assessment."
    assert is_disposition_turn(gated)


def test_new_symptom_returns_to_a_question_without_a_second_prompt():
    changed = _preprocess("it's worse", closing_prompt_offered=True)
    assert changed["symptoms_changed"] is True
    assert changed["awaiting_closing_symptoms"] is False
    assert changed["closing_prompt"] is False
    assert offer_closing_prompt(changed) is False


def test_bare_yes_reopens_without_repeating_the_prompt():
    answered = _preprocess("yes", closing_prompt_offered=True)
    assert answered["symptoms_changed"] is True
    assert answered["awaiting_closing_symptoms"] is False
    assert offer_closing_prompt(answered) is False


def test_no_keeps_the_wait_until_the_close():
    answered = _preprocess("no")
    assert answered["symptoms_changed"] is False
    assert answered["awaiting_closing_symptoms"] is True
    assert answered["closing_prompt"] is False
    assert offer_closing_prompt(answered) is False


def test_negated_symptom_reply_after_closing_prompt_does_not_reopen_intake():
    answered = _preprocess(
        "No, I haven't had any trouble with my bowels or any numbness in those areas."
    )
    assert answered["symptoms_changed"] is False
    assert answered["awaiting_closing_symptoms"] is True
    assert offer_closing_prompt(answered) is False


def _closing_wait_state(message: str, **extra):
    state = {
        "message": message,
        "message_normalized": message,
        "clinical_checklist": [
            {
                "text": "low back pain",
                "kind": "symptom",
                "source": "profile",
                "label": "symptom",
                "confirmed": True,
            }
        ],
        "factor_states": {"Age over 50": "affirmed", "Female sex": "affirmed"},
        "session_phase": "intake",
        "awaiting_closing_symptoms": True,
        "closing_prompt": False,
        "closing_prompt_offered": True,
        "symptoms_changed": False,
        "extraction_history": [],
        "messages": [],
    }
    state.update(extra)
    state["turn_start_checklist"] = [dict(row) for row in state["clinical_checklist"]]
    state["turn_start_factor_states"] = dict(state["factor_states"])
    return state


@_REQUIRES_GRAPH
def test_closing_reply_with_new_height_chart_fact_reopens_intake(monkeypatch):
    prior = [
        {
            "text": "low back pain",
            "kind": "symptom",
            "source": "profile",
            "label": "symptom",
            "confirmed": True,
        }
    ]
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

    def _fake_analyze(state, **_kwargs):
        return AnalyzeResult(
            thought="The patient reported a decrease in height.",
            clinical_checklist=merged,
            factor_states=dict(state.get("factor_states") or {}),
            matched_factors=["Age over 50", "Female sex"],
            symptoms_changed=False,
            patient_question="",
            extraction_entry={
                "source": "amie_kg_analyzer",
                "symptoms_changed": False,
                "chart_updates": [
                    {
                        "slot": "other",
                        "text": "noticed a decrease in height",
                        "verbatim": "i noticed a decrease in height",
                    }
                ],
                "accepted_factors": [],
            },
        )

    monkeypatch.setattr(
        "app.orchestrator.nodes.analyze_and_ground_turn",
        _fake_analyze,
    )
    out = analyze_and_ground_node(
        _closing_wait_state("I noticed a decrease in height. I don't have any other pains.")
    )
    assert out["symptoms_changed"] is True
    assert out["awaiting_closing_symptoms"] is False
    assert out["turn_extraction"]["symptoms_changed"] is True
    assert offer_closing_prompt(out) is False


@_REQUIRES_GRAPH
def test_closing_reply_with_newly_affirmed_previous_fracture_reopens_intake(monkeypatch):
    prior_factors = {"Age over 50": "affirmed", "Female sex": "affirmed"}

    def _fake_analyze(state, **_kwargs):
        return AnalyzeResult(
            thought="The patient affirmed a previous fracture.",
            clinical_checklist=list(state.get("clinical_checklist") or []),
            factor_states={**prior_factors, "Previous fracture": "affirmed"},
            matched_factors=["Age over 50", "Female sex", "Previous fracture"],
            symptoms_changed=False,
            patient_question="",
            extraction_entry={
                "source": "amie_kg_analyzer",
                "symptoms_changed": False,
                "accepted_factors": [
                    {
                        "factor": "Previous fracture",
                        "state": "affirmed",
                        "evidence_span": "I broke a vertebra last year",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        "app.orchestrator.nodes.analyze_and_ground_turn",
        _fake_analyze,
    )
    out = analyze_and_ground_node(
        _closing_wait_state(
            "I broke a vertebra last year.",
            factor_states=prior_factors,
        )
    )
    assert out["symptoms_changed"] is True
    assert out["awaiting_closing_symptoms"] is False
    assert out["turn_extraction"]["symptoms_changed"] is True


@_REQUIRES_GRAPH
def test_closing_reply_with_denied_fever_does_not_reopen_intake(monkeypatch):
    prior = [
        {
            "text": "low back pain",
            "kind": "symptom",
            "source": "profile",
            "label": "symptom",
            "confirmed": True,
        }
    ]

    def _fake_analyze(state, **_kwargs):
        return AnalyzeResult(
            thought="The patient denied fever.",
            clinical_checklist=prior,
            factor_states={
                **dict(state.get("factor_states") or {}),
                "Fever": "denied",
            },
            matched_factors=["Age over 50", "Female sex"],
            symptoms_changed=False,
            patient_question="",
            extraction_entry={
                "source": "amie_kg_analyzer",
                "symptoms_changed": False,
                "accepted_factors": [
                    {
                        "factor": "Fever",
                        "state": "denied",
                        "evidence_span": "no fever",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        "app.orchestrator.nodes.analyze_and_ground_turn",
        _fake_analyze,
    )
    out = analyze_and_ground_node(_closing_wait_state("no fever"))
    assert out["symptoms_changed"] is False
    assert out["awaiting_closing_symptoms"] is True
    assert out["turn_extraction"]["symptoms_changed"] is False


@_REQUIRES_GRAPH
def test_closing_no_after_analyze_keeps_wait(monkeypatch):
    def _fake_analyze(state, **_kwargs):
        return AnalyzeResult(
            thought="Nothing else to add.",
            clinical_checklist=list(state.get("clinical_checklist") or []),
            factor_states=dict(state.get("factor_states") or {}),
            matched_factors=["Age over 50", "Female sex"],
            symptoms_changed=False,
            patient_question="",
            extraction_entry={
                "source": "amie_kg_analyzer",
                "symptoms_changed": False,
                "accepted_factors": [],
            },
        )

    monkeypatch.setattr(
        "app.orchestrator.nodes.analyze_and_ground_turn",
        _fake_analyze,
    )
    pre = _preprocess("no")
    pre["turn_start_checklist"] = [dict(row) for row in (pre.get("clinical_checklist") or [])]
    pre["turn_start_factor_states"] = dict(pre.get("factor_states") or {})
    out = analyze_and_ground_node(pre)
    assert out["symptoms_changed"] is False
    assert out["awaiting_closing_symptoms"] is True
    assert out["turn_extraction"]["symptoms_changed"] is False


def test_hard_risk_escalates_without_the_prompt():
    assert _route_after_preprocess({"risk_hits": ["chest_pain"], "symptoms_changed": False}) == (
        "policy_gate"
    )
    out = policy_gate_node(
        {
            "draft_response": CLOSING_PROMPT_TEXT,
            "risk_hits": ["chest_pain"],
            "question_mode": False,
            "closing_prompt": False,
            "awaiting_closing_symptoms": True,
            "pending_disposition": {
                "concluded_condition": "CES",
                "triage_level": "emergency_care",
            },
            "generator_failed": False,
            "session_phase": "intake",
        }
    )
    assert out["escalated"] is True
    assert out["session_phase"] == "dormant"
    assert CLOSING_PROMPT_TEXT not in out["final_response"]
    assert out["awaiting_closing_symptoms"] is False
    assert out.get("pending_disposition") is None


@_REQUIRES_GRAPH
def test_reasoner_hard_cap_with_time_critical_open_uses_llm_force_advise_and_closing_prompt(
    monkeypatch,
):
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    calls = {"n": 0}
    seen_prompts: list[str] = []

    decide_reply = json.dumps(
        {
            "thought": "Budget exhausted with sensory changes; advise emergency evaluation.",
            "decision": "advise",
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "CES",
            "triage_level": "emergency_care",
            "cited_factors": ["Neuro sensory deficit"],
            "rationale": "Neurological sensory changes require immediate emergency assessment.",
            "draft_response": "Please go to the emergency department right away for evaluation.",
        }
    )
    draft_reply = json.dumps(
        {
            "critique": "Clear emergency recommendation with immediate timing.",
            "patient_response": (
                "Given your sensory changes, please go to the emergency department "
                "right away for an immediate evaluation."
            ),
        }
    )
    replies = [decide_reply, draft_reply]

    def _model(messages):
        calls["n"] += 1
        seen_prompts.append(messages[-1]["content"])
        return replies.pop(0)

    out = reason_and_reply(
        {
            "session_phase": "intake",
            "questions_asked": settings.max_questions,
            "clinical_checklist": [],
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "matched_factors": ["Neuro sensory deficit"],
            "messages": [{"role": "user", "content": "nothing else"}],
            "message": "nothing else",
            "message_normalized": "nothing else",
            "disposition_mode": "llm",
            "risk_hits": [],
            "symptoms_changed": False,
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert calls["n"] == 1
    assert "FORCE ADVISE MODE (QUESTION BUDGET EXHAUSTED)" in seen_prompts[0]
    assert out["draft_response"] == CLOSING_PROMPT_TEXT
    assert out["question_reason"] == CLOSING_SYMPTOM_PROMPT
    assert out["questions_asked"] == settings.max_questions
    assert "disposition_brief" not in out
    assert out["pending_disposition"]["concluded_condition"] == "CES"
    assert out["pending_disposition"]["triage_level"] == "emergency_care"
    gated = policy_gate_node(out)
    assert gated["session_phase"] == "intake"
    assert gated["final_response"] == CLOSING_PROMPT_TEXT
    assert gated["awaiting_closing_symptoms"] is True

    follow = dict(out)
    follow["awaiting_closing_symptoms"] = True
    follow["symptoms_changed"] = False
    follow["closing_prompt"] = False
    follow["questions_asked"] = settings.max_questions
    follow["message"] = "no"
    follow["message_normalized"] = "no"
    second = reason_and_reply(follow, pack=pack, ontology=ontology, model=_model)
    assert calls["n"] == 2
    assert second["question_reason"] == "amie_kg:advise"
    assert second["session_phase"] == "dormant"
    assert second["disposition_brief"]["primary_condition"] == "CES"
    assert second["disposition_brief"]["minimum_triage_level"] == "emergency_care"
    assert "emergency department" in second["draft_response"].casefold()
    assert second.get("pending_disposition") is None
    assert "closing_prompt:locked_pending" in (
        (second.get("agent_trace") or {}).get("notes") or []
    )


@_REQUIRES_GRAPH
def test_reasoner_advise_uses_standard_closing_prompt_when_not_insufficient(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)

    def _model(_messages):
        return json.dumps(
            {
                "thought": "Recent trauma with no time-critical gaps open.",
                "decision": "advise",
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
                "cited_factors": ["Recent trauma"],
                "rationale": "Trauma warrants urgent evaluation.",
                "draft_response": "Please visit an urgent care clinic today.",
            }
        )

    out = reason_and_reply(
        {
            "session_phase": "intake",
            "questions_asked": settings.max_questions,
            "clinical_checklist": [],
            "factor_states": {"Recent trauma": "affirmed"},
            "matched_factors": ["Recent trauma"],
            "messages": [{"role": "user", "content": "nothing else"}],
            "message": "nothing else",
            "message_normalized": "nothing else",
            "disposition_mode": "llm",
            "risk_hits": [],
            "symptoms_changed": False,
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert out["draft_response"] == CLOSING_PROMPT_TEXT
    assert out["question_reason"] == CLOSING_SYMPTOM_PROMPT
    assert out["pending_disposition"]["concluded_condition"] == "Fracture"
    assert out["pending_disposition"]["triage_level"] == "urgent_care"


def test_resume_restores_the_waiting_flag():
    restored = resume_values_from_session(
        {
            "session_id": "s-wait",
            "session_phase": "intake",
            "clinical_checklist": [
                {"text": "back pain", "kind": "symptom", "source": "pattern", "label": "symptom"}
            ],
            "orchestrator": {
                "awaiting_closing_symptoms": True,
                "questions_asked": 4,
                "pending_disposition": {
                    "concluded_condition": "Infection",
                    "triage_level": "urgent_care",
                    "cited_factors": ["Fever"],
                    "rationale": "Fever with back pain warrants urgent evaluation.",
                    "thought": "Infection pattern.",
                },
            },
        }
    )
    assert restored["awaiting_closing_symptoms"] is True
    assert restored["session_phase"] == "intake"
    assert restored["pending_disposition"]["concluded_condition"] == "Infection"
    assert restored["pending_disposition"]["triage_level"] == "urgent_care"


def test_dormant_reply_is_unchanged():
    assert _route_after_preprocess(
        {"session_phase": "dormant", "symptoms_changed": False, "risk_hits": []}
    ) == "dormant_reply"
    out = dormant_reply_node(
        {
            "session_phase": "dormant",
            "clinical_checklist": [],
            "factor_states": {},
            "coverage": {},
        }
    )
    assert out["final_response"] == DORMANT_REPLY
    assert out["canned_dormant"] is True
    assert out.get("closing_prompt") is not True
    assert out["session_phase"] == "dormant"


def test_apply_uses_the_fixed_string():
    state: dict = {"questions_asked": 2}
    apply_closing_prompt(state)
    assert state["final_response"] == CLOSING_PROMPT_TEXT
    assert "locked" not in state["final_response"].lower()


def test_offer_closing_prompt_stays_false_after_it_was_offered():
    assert (
        offer_closing_prompt(
            {
                "risk_hits": [],
                "awaiting_closing_symptoms": False,
                "symptoms_changed": True,
                "closing_prompt_offered": True,
            }
        )
        is False
    )


@_REQUIRES_GRAPH
def test_missing_pending_falls_back_to_a_second_decide(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    calls = {"n": 0}
    decide_reply = json.dumps(
        {
            "thought": "Confirmed close after the prompt.",
            "decision": "advise",
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "Fracture",
            "triage_level": "urgent_care",
            "cited_factors": ["Recent trauma"],
            "rationale": "Trauma warrants urgent evaluation.",
            "draft_response": "Please visit an urgent care clinic today.",
        }
    )
    draft_reply = json.dumps(
        {
            "critique": "Clear same-day urgent care recommendation.",
            "patient_response": (
                "Because of your recent fall, please visit an urgent care clinic today."
            ),
        }
    )
    replies = [decide_reply, draft_reply]

    def _model(_messages):
        calls["n"] += 1
        return replies.pop(0)

    out = reason_and_reply(
        {
            "session_phase": "intake",
            "questions_asked": 4,
            "clinical_checklist": [],
            "factor_states": {"Recent trauma": "affirmed"},
            "matched_factors": ["Recent trauma"],
            "messages": [{"role": "user", "content": "no"}],
            "message": "no",
            "message_normalized": "no",
            "disposition_mode": "llm",
            "risk_hits": [],
            "awaiting_closing_symptoms": True,
            "symptoms_changed": False,
            "closing_prompt_offered": True,
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert calls["n"] == 2
    assert out["disposition_brief"]["primary_condition"] == "Fracture"
    assert out["disposition_brief"]["minimum_triage_level"] == "urgent_care"
    assert "closing_prompt:locked_pending" not in (
        (out.get("agent_trace") or {}).get("notes") or []
    )


@_REQUIRES_GRAPH
def test_weaker_second_decide_cannot_replace_saved_infection_close(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    calls = {"n": 0}
    first_decide = json.dumps(
        {
            "thought": "Fever with back pain fits infection; advise urgent care.",
            "decision": "advise",
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "Infection",
            "triage_level": "urgent_care",
            "cited_factors": ["Fever"],
            "rationale": "Fever is an infection red flag and warrants urgent evaluation.",
            "draft_response": "Please visit an urgent care clinic today.",
        }
    )
    weaker_decide = json.dumps(
        {
            "thought": "No new symptoms; mechanical pain is most likely.",
            "decision": "advise",
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "Non-specific Mechanical Cause",
            "triage_level": "routine_care",
            "cited_factors": ["Fever"],
            "rationale": "Mechanical presentation is most likely.",
            "draft_response": "Please arrange routine care.",
        }
    )
    draft_reply = json.dumps(
        {
            "critique": "Matches urgent care acuity and includes safety net.",
            "patient_response": (
                "Because of your fever, please visit an urgent care clinic today. "
                "If you feel much worse, go to the emergency department."
            ),
        }
    )
    replies = [first_decide]

    def _model(_messages):
        calls["n"] += 1
        return replies.pop(0)

    first = reason_and_reply(
        {
            "session_phase": "intake",
            "questions_asked": 4,
            "clinical_checklist": [],
            "factor_states": {"Fever": "affirmed"},
            "matched_factors": ["Fever"],
            "messages": [{"role": "user", "content": "I have a fever."}],
            "message": "I have a fever.",
            "message_normalized": "I have a fever.",
            "disposition_mode": "llm",
            "risk_hits": [],
            "symptoms_changed": False,
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert calls["n"] == 1
    assert first["final_response"] == CLOSING_PROMPT_TEXT
    assert first["pending_disposition"]["concluded_condition"] == "Infection"
    assert first["pending_disposition"]["triage_level"] == "urgent_care"

    follow = dict(first)
    follow["awaiting_closing_symptoms"] = True
    follow["symptoms_changed"] = False
    follow["closing_prompt"] = False
    follow["closing_prompt_offered"] = True
    follow["message"] = "no"
    follow["message_normalized"] = "no"

    def _follow_model(_messages):
        calls["n"] += 1
        # A second decide would consume this weaker close. The locked path
        # skips Step 2, so the first follow-up call must be the draft.
        if calls["n"] == 2:
            return draft_reply
        return weaker_decide

    second = reason_and_reply(follow, pack=pack, ontology=ontology, model=_follow_model)
    assert calls["n"] == 2
    assert second["disposition_brief"]["primary_condition"] == "Infection"
    assert second["disposition_brief"]["minimum_triage_level"] == "urgent_care"
    assert second["session_phase"] == "dormant"
    assert "closing_prompt:locked_pending" in (
        (second.get("agent_trace") or {}).get("notes") or []
    )
    assert second.get("pending_disposition") is None


def test_reopen_after_closing_prompt_clears_pending_disposition_in_preprocess():
    reopened = _preprocess(
        "yes, my leg feels numb now",
        closing_prompt_offered=True,
        pending_disposition={
            "concluded_condition": "Infection",
            "triage_level": "urgent_care",
        },
    )
    assert reopened["symptoms_changed"] is True
    assert reopened["awaiting_closing_symptoms"] is False
    assert reopened.get("pending_disposition") is None


@_REQUIRES_GRAPH
def test_reopen_after_closing_prompt_clears_pending_disposition_in_analyze(monkeypatch):
    def _fake_analyze(state, **_kwargs):
        return AnalyzeResult(
            thought="The patient reported new saddle numbness.",
            clinical_checklist=list(state.get("clinical_checklist") or []),
            factor_states={
                **dict(state.get("factor_states") or {}),
                "Saddle anaesthesia": "affirmed",
            },
            matched_factors=["Age over 50", "Female sex", "Saddle anaesthesia"],
            symptoms_changed=True,
            patient_question="",
            extraction_entry={
                "source": "amie_kg_analyzer",
                "symptoms_changed": True,
                "accepted_factors": [],
            },
        )

    monkeypatch.setattr(
        "app.orchestrator.nodes.analyze_and_ground_turn",
        _fake_analyze,
    )
    out = analyze_and_ground_node(
        _closing_wait_state(
            "Actually I noticed numbness in the saddle area.",
            pending_disposition={
                "concluded_condition": "Infection",
                "triage_level": "urgent_care",
            },
        )
    )
    assert out["symptoms_changed"] is True
    assert out["awaiting_closing_symptoms"] is False
    assert out.get("pending_disposition") is None


def test_pending_disposition_preserves_optional_posteriors_and_bayesian_drivers():
    posteriors = {"Fracture": 0.42, "Non-specific Mechanical Cause": 0.58}
    drivers = {
        "Fracture": [
            {"factor": "Recent trauma", "state": "affirmed", "delta": 0.25, "direction": "up"}
        ]
    }
    outcome = DecideOutcome(
        decision="advise",
        thought="Trauma history points to fracture.",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        graph_minimum_triage_level="urgent_care",
        agent_triage_level="urgent_care",
        cited_factors=["Recent trauma"],
        rationale="Trauma warrants urgent evaluation.",
        draft_response="Please visit urgent care today.",
        posteriors=posteriors,
        bayesian_drivers=drivers,
    )
    snap = snapshot_pending_disposition(outcome)
    assert snap["posteriors"] == posteriors
    assert snap["bayesian_drivers"] == drivers

    state: dict = {"questions_asked": 3}
    apply_closing_prompt(state, pending=snap)
    restored = pending_disposition_from_state(state)
    assert restored is not None
    assert restored["posteriors"] == posteriors
    assert restored["bayesian_drivers"] == drivers

    # Locked fast-path in decide_next_action restores posteriors and drivers onto DecideOutcome.
    locked = decide_next_action(
        {
            "disposition_mode": "bayesian",
            "awaiting_closing_symptoms": True,
            "symptoms_changed": False,
            "pending_disposition": restored,
        },
        kg_board={"budget": {"questions_remaining": 3}},
        pack=get_domain_pack(),
        ontology=None,  # type: ignore[arg-type]
    )
    assert locked.decision == "advise"
    assert locked.llm_calls == 0
    assert locked.posteriors == posteriors
    assert locked.bayesian_drivers == drivers
    assert locked.question_reason == "amie_kg:advise_bayesian"

    # Backward compatibility: non-Bayesian outcome omits optional keys cleanly.
    plain_snap = snapshot_pending_disposition(
        DecideOutcome(
            decision="advise",
            concluded_condition="Fracture",
            triage_level="urgent_care",
        )
    )
    assert "posteriors" not in plain_snap
    assert "bayesian_drivers" not in plain_snap

