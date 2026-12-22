"""Fixed prompt immediately before a clinical close."""

import json

from app.config import settings
from app.orchestrator.closing_prompt import (
    CLOSING_PROMPT_TEXT,
    CLOSING_SYMPTOM_PROMPT,
    apply_closing_prompt,
    offer_closing_prompt,
)
from app.orchestrator.dormant import DORMANT_REPLY
from app.orchestrator.graph import _route_after_preprocess
from app.orchestrator.nodes import (
    dormant_reply_node,
    policy_gate_node,
    preprocess_and_safety_node,
)
from app.orchestrator.session_resume import resume_values_from_session
from app.services.amie_kg.reasoner import reason_and_reply
from app.session_enrichment import (
    build_disposition_record,
    hide_participant_graphs,
    is_disposition_turn,
    skip_disposition_record,
)
from app.domains import get_domain_pack, load_ontology_for_pack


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


def test_new_symptom_returns_to_a_question_and_can_prompt_again():
    changed = _preprocess("it's worse")
    assert changed["symptoms_changed"] is True
    assert changed["awaiting_closing_symptoms"] is False
    assert changed["closing_prompt"] is False
    assert offer_closing_prompt(changed) is True


def test_bare_yes_repeats_the_prompt():
    answered = _preprocess("yes")
    assert answered["symptoms_changed"] is True
    assert answered["awaiting_closing_symptoms"] is False
    assert offer_closing_prompt(answered) is True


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
            "generator_failed": False,
            "session_phase": "intake",
        }
    )
    assert out["escalated"] is True
    assert out["session_phase"] == "dormant"
    assert CLOSING_PROMPT_TEXT not in out["final_response"]
    assert out["awaiting_closing_symptoms"] is False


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
        }
    )
    draft_reply = json.dumps(
        {
            "patient_response": (
                "Given your sensory changes, please go to the emergency department "
                "right away for an immediate evaluation."
            ),
            "named_factors": ["Neuro sensory deficit"],
            "named_conditions": [],
            "cited_chunk_ids": [],
        }
    )
    replies = [decide_reply, decide_reply, draft_reply]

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
    assert calls["n"] == 3
    assert second["question_reason"] == "amie_kg:advise"
    assert second["session_phase"] == "dormant"
    assert second["disposition_brief"]["primary_condition"] == "CES"
    assert second["disposition_brief"]["minimum_triage_level"] == "emergency_care"
    assert "emergency department" in second["draft_response"].casefold()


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


def test_resume_restores_the_waiting_flag():
    restored = resume_values_from_session(
        {
            "session_id": "s-wait",
            "session_phase": "intake",
            "clinical_checklist": [
                {"text": "back pain", "kind": "symptom", "source": "pattern", "label": "symptom"}
            ],
            "orchestrator": {"awaiting_closing_symptoms": True, "questions_asked": 4},
        }
    )
    assert restored["awaiting_closing_symptoms"] is True
    assert restored["session_phase"] == "intake"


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
