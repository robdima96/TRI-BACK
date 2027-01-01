"""Assistant-bubble rephrase helpers."""

from unittest.mock import patch

from app.services.intake_llm import (
    _parse_rephrase_text,
    _rephrase_prompt,
    rephrase_assistant_text,
)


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


def test_rephrase_prompt_includes_wording_rules_with_and_without_topic():
    with_topic = _rephrase_prompt("How old are you?", topic="the patient's age")
    assert "Required topic: the patient's age" in with_topic
    assert "medications unless the original already asks about them" in with_topic
    assert "short preamble then a question, keep that shape" in with_topic

    without_topic = _rephrase_prompt("How old are you?")
    assert "Required topic:" not in without_topic
    assert "ask the same thing as the original" in without_topic


def test_parse_rephrase_text_handles_markdown_fenced_json():
    fenced = '```json\n{"text": "Could you share your age?"}\n```'
    assert _parse_rephrase_text(fenced) == "Could you share your age?"

    with_preamble = 'Here is the rewrite:\n```json\n{"text": "When did the pain begin?"}\n```'
    assert _parse_rephrase_text(with_preamble) == "When did the pain begin?"

    assert _parse_rephrase_text("Plain text fallback") == "Plain text fallback"

