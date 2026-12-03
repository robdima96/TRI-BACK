"""Locked-brief obligations and whole-token abbreviation matching."""

import json
from unittest.mock import patch

from app.config import settings
from app.orchestrator.dormant import DORMANT_REPLY
from app.services.disposition_brief import INSUFFICIENT_INFO_TEXT
from app.services.generator import GENERATOR_SYSTEM_FAILURE_TEXT
from app.services.policy import apply_policy
from app.services.wording_checks import (
    contains_whole_token,
    dormant_obligations_met,
    hard_risk_obligations_met,
    insufficient_info_obligations_met,
    question_recommends_care,
)


def test_canned_insufficient_info_and_dormant_pass_negation_rule():
    assert insufficient_info_obligations_met(INSUFFICIENT_INFO_TEXT)
    assert dormant_obligations_met(DORMANT_REPLY)
    _, _, hard = apply_policy("rest at home", ["chest_pain"])
    assert hard_risk_obligations_met(hard)


def test_process_is_not_ces_and_needed_is_not_ed():
    assert contains_whole_token("We will process your answer.", "CES") is False
    assert contains_whole_token("This may be CES.", "CES") is True
    assert contains_whole_token("needed care", "ED") is False
    assert contains_whole_token("Go to the ED now.", "ED") is True
    assert question_recommends_care("I will process that. How old are you?") is False
    assert question_recommends_care("Please go to the emergency department.") is True


def test_self_care_behind_dont_is_not_affirmative():
    assert insufficient_info_obligations_met(
        "I don't have enough information to advise on self-care. "
        "Please arrange in-person assessment now."
    )
    assert not insufficient_info_obligations_met(
        "Self-care is reasonable. Please arrange in-person assessment now."
    )
    assert not insufficient_info_obligations_met(
        "This is a mechanical cause. Please arrange in-person assessment now."
    )


def test_locked_voice_hard_risk_keeps_escalation():
    from app.orchestrator.nodes import policy_gate_node

    good = "Go to the emergency department or call emergency services now."
    with patch(
        "app.services.locked_voice.generator_model_configured",
        return_value=True,
    ), patch(
        "app.services.locked_voice.generate_from_messages",
        return_value=good,
    ):
        out = policy_gate_node(
            {
                "draft_response": "Try self-care.",
                "risk_hits": ["chest_pain"],
                "generator_failed": False,
                "question_mode": True,
            }
        )
    assert out["final_response"] == good
    assert out["escalated"] is True
    assert out["safety_reason"]
    assert "chest_pain" in out["safety_reason"]
    assert out["question_mode"] is False

    with patch(
        "app.services.locked_voice.generator_model_configured",
        return_value=True,
    ), patch(
        "app.services.locked_voice.generate_from_messages",
        return_value="Urgent care or self-care is enough.",
    ):
        failed = policy_gate_node(
            {
                "draft_response": "Try self-care.",
                "risk_hits": ["chest_pain"],
                "generator_failed": False,
                "question_mode": False,
            }
        )
    _, _, canned = apply_policy("Try self-care.", ["chest_pain"])
    assert failed["final_response"] == canned
    assert failed["escalated"] is True


def test_generator_failure_is_not_rewritten_by_locked_voice():
    from app.orchestrator.nodes import policy_gate_node

    with patch(
        "app.services.locked_voice.generate_from_messages",
    ) as mocked:
        out = policy_gate_node(
            {
                "draft_response": GENERATOR_SYSTEM_FAILURE_TEXT,
                "risk_hits": [],
                "generator_failed": True,
                "question_mode": False,
            }
        )
    assert mocked.call_count == 0
    assert out["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert out["escalated"] is False


def test_bayesian_route_does_not_call_insufficient_info_hook():
    import inspect

    from app.services.bayesian import route as bayesian_route

    source = inspect.getsource(bayesian_route)
    assert "insufficient_info_patient_text" not in source


def test_route_insufficient_info_uses_shared_locked_voice_hook(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import run_route_turn

    monkeypatch.setattr(settings, "graphrag_load", False)
    voiced = "Please arrange in-person assessment now."
    with patch(
        "app.services.locked_voice.insufficient_info_patient_text",
        return_value=voiced,
    ) as mocked:
        out = run_route_turn(
            {
                "session_phase": "intake",
                "questions_asked": settings.max_questions,
                "clinical_checklist": [],
                "factor_states": {"Neuro sensory deficit": "affirmed"},
                "matched_factors": [],
                "messages": [{"role": "user", "content": "nothing new"}],
                "message": "nothing new",
                "message_normalized": "nothing new",
                "coverage": {
                    "session_complete": True,
                    "symptoms_complete": True,
                    "ready_for_disposition": True,
                    "missing_slots": [],
                    "active_symptom_id": "s1",
                    "symptom_instances": [
                        {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
                    ],
                },
                "disposition_mode": "deterministic",
                "risk_hits": [],
                "awaiting_closing_symptoms": True,
                "symptoms_changed": False,
            },
            model=lambda messages: json.dumps({"question_mode": False}),
        )
    assert mocked.call_count == 1
    assert out["draft_response"] == voiced


def test_process_is_not_a_banned_abbreviation_and_probability_fails():
    from app.services.wording_checks import advice_failures, patient_text_banned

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
    from app.services.wording_checks import (
        EMERGENCY_LEVEL_FALLBACK,
        ROUTINE_CARE_LEVEL_FALLBACK,
        URGENT_CARE_LEVEL_FALLBACK,
        advice_failures,
    )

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
    assert advice_failures(EMERGENCY_LEVEL_FALLBACK, brief=emergency, intake_summary="") == []
    assert advice_failures(URGENT_CARE_LEVEL_FALLBACK, brief=urgent, intake_summary="") == []
    assert advice_failures(ROUTINE_CARE_LEVEL_FALLBACK, brief=routine, intake_summary="") == []


def test_question_example_is_not_an_ungrounded_claim():
    from app.orchestrator.intake_slots import question_template
    from app.services.wording_checks import intake_provenance_failures

    asked = question_template("comorbidities")
    assert "diabetes" in asked.casefold()
    assert intake_provenance_failures(asked) == []
    stated = intake_provenance_failures("You have Diabetes.")
    assert any(item == "ungrounded:Diabetes" for item in stated)


def test_ungrounded_condition_name_fails_and_paraphrase_passes():
    from app.services.wording_checks import advice_failures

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
    from app.services.wording_checks import advice_failures, phrase_is_affirmative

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
    from app.services.wording_checks import explain_advice_failures, intake_provenance_failures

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


