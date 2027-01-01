"""Locked-brief obligations and whole-token abbreviation matching."""

import json

import pytest

from app.config import settings
from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.services.policy import apply_policy
from app.services.wording_checks import (
    advice_failures,
    contains_whole_token,
    explain_advice_failures,
    intake_provenance_failures,
    patient_text_banned,
    phrase_is_affirmative,
    question_recommends_care,
)

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_process_is_not_ces_and_needed_is_not_ed():
    assert contains_whole_token("We will process your answer.", "CES") is False
    assert contains_whole_token("This may be CES.", "CES") is True
    assert contains_whole_token("needed care", "ED") is False
    assert contains_whole_token("Go to the ED now.", "ED") is True
    assert question_recommends_care("I will process that. How old are you?") is False
    assert question_recommends_care("Please go to the emergency department.") is True


def test_hard_risk_policy_gate_returns_static_canned_copy():
    from app.orchestrator.nodes import policy_gate_node

    out = policy_gate_node(
        {
            "draft_response": "Try self-care.",
            "risk_hits": ["chest_pain"],
            "generator_failed": False,
            "question_mode": True,
        }
    )
    _, _, canned = apply_policy("Try self-care.", ["chest_pain"])
    assert out["final_response"] == canned
    assert out["escalated"] is True
    assert out["safety_reason"]
    assert "chest_pain" in out["safety_reason"]
    assert out["question_mode"] is False


def test_generator_failure_is_not_rewritten_by_policy_gate():
    from app.orchestrator.nodes import policy_gate_node

    out = policy_gate_node(
        {
            "draft_response": GENERATOR_SYSTEM_FAILURE_TEXT,
            "risk_hits": [],
            "generator_failed": True,
            "question_mode": False,
        }
    )
    assert out["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out["escalated"] is False
    assert out["session_phase"] == "intake"


def test_bayesian_route_does_not_call_insufficient_info_hook():
    import inspect

    from app.services.bayesian import route as bayesian_route

    source = inspect.getsource(bayesian_route)
    assert "insufficient_info_patient_text" not in source


def test_reasoner_at_cap_with_time_critical_open_advises_with_verified_wording(monkeypatch):
    from app.domains import get_domain_pack, load_ontology_for_pack
    from app.services.amie_kg.reasoner import reason_and_reply

    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    calls = {"n": 0}
    replies = [
        json.dumps(
            {
                "thought": "At budget cap with open neurological findings; advise emergency care.",
                "decision": "advise",
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "CES",
                "triage_level": "emergency_care",
                "cited_factors": ["Neuro sensory deficit"],
                "rationale": "Sensory deficit warrants immediate emergency evaluation.",
                "draft_response": "Please go to the emergency department right away.",
            }
        ),
        json.dumps(
            {
                "critique": "Clear emergency recommendation with immediate timing.",
                "patient_response": (
                    "Because of your sensory changes, please go to the emergency department "
                    "right away for an immediate evaluation."
                ),
            }
        ),
    ]

    def _model(_messages):
        calls["n"] += 1
        return replies.pop(0)

    out = reason_and_reply(
        {
            "session_phase": "intake",
            "questions_asked": settings.max_questions,
            "clinical_checklist": [],
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "matched_factors": ["Neuro sensory deficit"],
            "messages": [{"role": "user", "content": "nothing new"}],
            "message": "nothing new",
            "message_normalized": "nothing new",
            "disposition_mode": "llm",
            "risk_hits": [],
            "awaiting_closing_symptoms": True,
            "symptoms_changed": False,
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert calls["n"] == 2
    assert out["question_reason"] == "amie_kg:advise"
    assert out["session_phase"] == "dormant"
    assert out["wording_check"]["passed"] is True
    assert out["disposition_brief"]["minimum_triage_level"] == "emergency_care"


def test_process_is_not_a_banned_abbreviation_and_probability_fails():
    brief = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    plain = "This fits routine care. We will process that."
    assert patient_text_banned(plain) is False
    assert advice_failures(plain, brief=brief, intake_summary="back pain for a week") == []
    probable = "This fits routine care. The probability is low."
    assert "probability" in advice_failures(probable, brief=brief, intake_summary="")
    percent = "This fits routine care in 20% of similar cases."
    assert "probability" in advice_failures(percent, brief=brief, intake_summary="")


def test_level_match_main_recommendation_and_safety_net():
    routine = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    urgent = {
        "minimum_triage_level": "urgent_care",
        "primary_condition": "Fracture",
        "matched_factors": ["Recent trauma"],
    }
    emergency = {
        "minimum_triage_level": "emergency_care",
        "primary_condition": "CES",
        "matched_factors": ["Saddle anesthesia"],
    }
    assert advice_failures(
        "This fits routine care. If you become weak, go to the emergency department.",
        brief=routine,
        intake_summary="",
    ) == []
    assert "unconditional_higher_acuity" in advice_failures(
        "Go to the emergency department now.",
        brief=routine,
        intake_summary="",
    )
    assert advice_failures(
        "Please go to an urgent care clinic today. If you become weak, go to the emergency department.",
        brief=urgent,
        intake_summary="",
    ) == []
    assert "missing_urgent_destination" in advice_failures(
        "Please get urgent in-person care today.",
        brief=urgent,
        intake_summary="",
    )
    assert "forbidden_main_lower" in advice_failures(
        "This fits routine care.",
        brief=urgent,
        intake_summary="",
    )
    assert advice_failures(
        "Please go to the emergency department now.",
        brief=emergency,
        intake_summary="",
    ) == []
    assert "forbidden_lower_acuity" in advice_failures(
        "This fits routine care.",
        brief=emergency,
        intake_summary="",
    )


def test_question_example_is_not_an_ungrounded_claim():
    asked = "Do you have any other ongoing health conditions (for example diabetes or arthritis)?"
    assert intake_provenance_failures(asked) == []
    stated = intake_provenance_failures("You have Diabetes.")
    assert any(item == "ungrounded:Diabetes" for item in stated)


def test_ungrounded_condition_name_fails_and_paraphrase_passes():
    brief = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    assert advice_failures(
        "This fits routine care.",
        brief=brief,
        intake_summary="back pain for a week",
    ) == []
    named = advice_failures(
        "This Fracture fits routine care.",
        brief=brief,
        intake_summary="back pain for a week",
    )
    assert any(item == "ungrounded:Fracture" for item in named)
    allowed = advice_failures(
        "This Fracture needs urgent care today.",
        brief={
            "minimum_triage_level": "urgent_care",
            "primary_condition": "Fracture",
            "matched_factors": [],
        },
        intake_summary="",
    )
    assert not any(item.startswith("ungrounded:") for item in allowed)


def test_prior_clause_negation_does_not_poison_routine_care_affirmation():
    brief = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    text = (
        "Managing intense back pain for two weeks is understandably difficult, "
        "especially when it limits your movement. Given that your symptoms improved "
        "with over-the-counter care and you have no concerning warning signs, "
        "routine care with self-monitoring at home is appropriate. Please reach out "
        "to your doctor if your pain worsens or if you develop any new symptoms."
    )
    assert phrase_is_affirmative(text, "routine care") is True
    assert advice_failures(text, brief=brief, intake_summary="") == []
    assert phrase_is_affirmative("Do not rely on routine care.", "routine care") is False
    assert (
        phrase_is_affirmative(
            "You have no red flags, but do not rely on routine care.",
            "routine care",
        )
        is False
    )


def test_denied_factor_allowed_in_conditional_safety_net_and_explained_on_repair():
    notes = "denied: Severe pain"
    assert (
        intake_provenance_failures(
            "This fits routine care. If you develop severe pain, go to the emergency department.",
            denied_factors=["Severe pain"],
            checklist_notes=notes,
        )
        == []
    )
    assert (
        intake_provenance_failures(
            "Severe pain was denied. This fits routine care.",
            denied_factors=["Severe pain"],
            checklist_notes=notes,
        )
        == []
    )
    bad = intake_provenance_failures(
        "Given your severe pain, arrange routine care.",
        denied_factors=["Severe pain"],
        checklist_notes=notes,
    )
    assert "denied_as_present:Severe pain" in bad
    explained = explain_advice_failures(
        ["denied_as_present:Severe pain", "explored_as_present:Fever", "too_long:1200"]
    )
    assert "Do not state Severe pain as present" in explained
    assert "Do not state Fever as present" in explained
    assert "under 1200 characters" in explained


def test_emergency_timing_accepts_right_away_and_immediate():
    emergency = {
        "minimum_triage_level": "emergency_care",
        "primary_condition": "CES",
        "matched_factors": ["Saddle anesthesia"],
    }
    right_away = (
        "Given your symptoms and medical history, please go to the emergency "
        "department or call emergency services right away."
    )
    immediate = (
        "Please go to the emergency department for immediate evaluation."
    )
    no_timing = "Please go to the emergency department or call emergency services."
    assert advice_failures(right_away, brief=emergency, intake_summary="") == []
    assert advice_failures(immediate, brief=emergency, intake_summary="") == []
    assert "missing_emergency_timing" in advice_failures(
        no_timing, brief=emergency, intake_summary=""
    )
