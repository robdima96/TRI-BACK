"""Intake question validation and rephrase helpers."""

from unittest.mock import patch

from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import select_next_missing_slot
from app.services.intake_llm import (
    _question_matches_slot,
    _rephrase_prompt,
    _sanitize_question,
    rephrase_assistant_text,
)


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


def test_select_promotes_comorbidities_over_symptom_slots():
    cov = _coverage(
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        missing_slots=[
            {"slot": "comorbidities", "satisfied": False},
            {"slot": "symptom_duration", "satisfied": False, "symptom_id": "s1"},
        ],
    )
    slot, _sid = select_next_missing_slot(cov, comorbidities_acknowledged=False)
    assert slot == "comorbidities"


def test_question_matches_slot_rejects_off_topic_medication_question():
    assert (
        _question_matches_slot(
            "How long have you had this pain, and what medications do you take?",
            "symptom_duration",
        )
        is False
    )
    assert (
        _question_matches_slot(
            "How long have you had this low back pain?",
            "symptom_duration",
        )
        is True
    )


def test_sanitize_question_prefers_longest_complete_line():
    raw = "How would you?\nHow would you describe your lower back pain?"
    assert _sanitize_question(raw) == "How would you describe your lower back pain?"


def test_sanitize_question_rejects_truncated_fragment():
    assert _sanitize_question("How would") == ""
    assert _sanitize_question("How would?") == ""
    assert _sanitize_question("Could you describe how?") == ""


def test_sanitize_question_strips_cot_tags():
    raw = (
        "<thinking>pick wording</thinking>\n"
        "<answer>How long have you had your back pain?</answer>"
    )
    assert _sanitize_question(raw) == "How long have you had your back pain?"


@patch("app.services.intake_llm.generator_model_configured", return_value=True)
@patch("app.services.intake_llm.generate_from_messages")
def test_rephrase_assistant_text_retries_when_identical(mock_gen, _mock_cfg):
    mock_gen.side_effect = [
        '{"text": "How old are you in years?"}',
        '{"text": "Could you share your age in years?"}',
    ]
    out = rephrase_assistant_text("How old are you in years?", topic="the patient's age")
    assert out == "Could you share your age in years?"
    assert mock_gen.call_count == 2
    first_prompt = mock_gen.call_args_list[0].args[0][0]["content"]
    second_prompt = mock_gen.call_args_list[1].args[0][0]["content"]
    assert "Required topic: the patient's age" in first_prompt
    assert "Required topic: the patient's age" in second_prompt


def test_question_matches_slot_accepts_expanded_synonyms():
    assert _question_matches_slot("What is your date of birth?", "age") is True
    assert _question_matches_slot("What year were you born?", "age") is True
    assert _question_matches_slot("How bad is the pain right now?", "symptom_severity") is True
    assert _question_matches_slot("How strong is your back pain?", "symptom_severity") is True
    assert _question_matches_slot("How much does it hurt?", "symptom_severity") is True
    assert _question_matches_slot("What is the pain like?", "symptom_quality") is True
    assert _question_matches_slot("What kind of pain is it?", "symptom_quality") is True
    assert _question_matches_slot("What sort of discomfort is it?", "symptom_quality") is True


def test_rephrase_prompt_includes_wording_rules_with_and_without_topic():
    with_topic = _rephrase_prompt("How old are you?", topic="the patient's age")
    assert "Required topic: the patient's age" in with_topic
    assert "medications unless the original already asks about them" in with_topic
    assert "short preamble then a question, keep that shape" in with_topic

    without_topic = _rephrase_prompt("How old are you?")
    assert "Required topic:" not in without_topic
    assert "ask the same thing as the original" in without_topic
