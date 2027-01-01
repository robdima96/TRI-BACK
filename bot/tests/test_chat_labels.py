"""Disposition labels and Vertex token totals on a chat response."""

from types import SimpleNamespace

import pytest

from app.config import settings
from app.main import chat_outcome_fields
from app.schemas import ChatResponse
from app.services.generator_backends import (
    add_usage,
    begin_turn_usage,
    current_turn_usage,
    end_turn_usage,
    generate_vertex,
    note_response_usage,
)


@pytest.fixture
def vertex_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "generator_backend", "vertex")
    monkeypatch.setattr(settings, "generator_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "vertex_project_id", "test-project")
    monkeypatch.setattr(settings, "vertex_location", "us")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)


def _meta(prompt: int, candidates: int, thoughts: int, total: int) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        total_token_count=total,
    )


def test_vertex_calls_sum_including_thoughts():
    begin_turn_usage()
    try:
        note_response_usage(SimpleNamespace(usage_metadata=_meta(10, 4, 1, 15)))
        note_response_usage(SimpleNamespace(usage_metadata=_meta(6, 2, 0, 8)))
        turn = current_turn_usage()
    finally:
        end_turn_usage()
    assert turn == {
        "prompt_tokens": 16,
        "output_tokens": 7,
        "total_tokens": 23,
        "reasoning_tokens": 1,
        "calls": 2,
        "prompt_chars": 0,
        "output_chars": 0,
    }
    session = add_usage({"prompt_tokens": 1, "output_tokens": 1, "total_tokens": 2}, turn)
    assert session == {
        "prompt_tokens": 17,
        "output_tokens": 8,
        "total_tokens": 25,
        "reasoning_tokens": 1,
        "calls": 2,
        "prompt_chars": 0,
        "output_chars": 0,
    }
    assert add_usage(None, None) is None


def test_generate_vertex_records_usage(vertex_settings, monkeypatch):
    class FakePart:
        @staticmethod
        def from_text(text=""):
            return text

    class FakeContent:
        def __init__(self, role, parts):
            self.role = role
            self.parts = parts

    class FakeThinkingConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeGenConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTypes:
        Part = FakePart
        Content = FakeContent
        ThinkingConfig = FakeThinkingConfig
        GenerateContentConfig = FakeGenConfig

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            del model, contents, config
            answer = SimpleNamespace(thought=False, text="ok")
            content = SimpleNamespace(parts=[answer])
            candidate = SimpleNamespace(content=content, finish_reason="STOP", safety_ratings=None)
            return SimpleNamespace(
                candidates=[candidate],
                text="ok",
                usage_metadata=_meta(9, 3, 2, 14),
                prompt_feedback=None,
            )

    import app.services.generator_backends as gb

    monkeypatch.setattr(gb, "_vertex_client", SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gb, "_genai_types", lambda: FakeTypes)
    begin_turn_usage()
    try:
        assert generate_vertex(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=32,
        ) == "ok"
        # A second checklist-style call is part of the same request total.
        assert generate_vertex(
            [{"role": "user", "content": "again"}],
            max_new_tokens=32,
        ) == "ok"
        assert current_turn_usage() == {
            "prompt_tokens": 18,
            "output_tokens": 10,
            "total_tokens": 28,
            "reasoning_tokens": 4,
            "calls": 2,
            "prompt_chars": 7,
            "output_chars": 4,
        }
    finally:
        end_turn_usage()


def test_disposition_response_carries_labels_and_usage():
    usage = {"prompt_tokens": 11, "output_tokens": 4, "total_tokens": 15}
    fields = chat_outcome_fields(
        {
            "session_phase": "dormant",
            "disposition_brief": {
                "primary_condition": "CES",
                "minimum_triage_level": "emergency_care",
            },
        },
        usage,
    )
    response = ChatResponse(
        session_id="s",
        response="Please go to emergency care.",
        citations=[],
        escalated=False,
        safety_reason=None,
        disposition_turn=True,
        **fields,
    )
    assert response.primary_condition == "CES"
    assert response.triage_level == "emergency_care"
    assert response.usage is not None
    assert response.usage.total_tokens == 15


def test_question_turn_leaves_labels_empty_and_keeps_tokens():
    usage = {"prompt_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    fields = chat_outcome_fields(
        {
            "question_mode": True,
            "session_phase": "intake",
            "disposition_brief": {
                "primary_condition": "CES",
                "minimum_triage_level": "emergency_care",
            },
        },
        usage,
    )
    assert fields["primary_condition"] == ""
    assert fields["triage_level"] == ""
    assert fields["graph_minimum_triage_level"] == ""
    assert fields["agent_triage_level"] == ""
    assert fields["triage_escalated_by_agent"] is False
    assert fields["agent_triage_reason"] == ""
    assert fields["usage"]["total_tokens"] == 5


def test_disposition_response_carries_audit_fields():
    fields = chat_outcome_fields(
        {
            "session_phase": "dormant",
            "disposition_brief": {
                "primary_condition": "CES",
                "minimum_triage_level": "emergency_care",
                "graph_minimum_triage_level": "urgent_care",
                "agent_triage_level": "emergency_care",
                "triage_escalated_by_agent": True,
                "agent_triage_reason": "Saddle anaesthesia confirmed.",
            },
            "question_reason": "specific_factor_converged:CES",
        },
        None,
    )
    assert fields["graph_minimum_triage_level"] == "urgent_care"
    assert fields["agent_triage_level"] == "emergency_care"
    assert fields["triage_escalated_by_agent"] is True
    assert fields["agent_triage_reason"] == "Saddle anaesthesia confirmed."
    assert fields["question_reason"] == "specific_factor_converged:CES"


def test_question_turn_keeps_question_reason_without_brief_labels():
    fields = chat_outcome_fields(
        {
            "question_mode": True,
            "session_phase": "intake",
            "question_reason": "slot:mechanical",
            "disposition_brief": {
                "primary_condition": "CES",
                "minimum_triage_level": "emergency_care",
                "graph_minimum_triage_level": "urgent_care",
            },
        },
        None,
    )
    assert fields["primary_condition"] == ""
    assert fields["graph_minimum_triage_level"] == ""
    assert fields["question_reason"] == "slot:mechanical"
    assert fields["agent_below_floor_clamped"] is False
    assert fields["turn_interventions"] == []


def test_disposition_response_exposes_floor_clamp_and_turn_interventions():
    fields = chat_outcome_fields(
        {
            "session_phase": "dormant",
            "disposition_brief": {
                "primary_condition": "CES",
                "minimum_triage_level": "emergency_care",
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "urgent_care",
                "agent_below_floor_clamped": True,
            },
            "agent_trace": {
                "agent_below_floor_clamped": True,
                "notes": [
                    "rail_override:triage_floor_clamped:urgent_care->emergency_care",
                    "step2_retry:malformed_json",
                ],
            },
        },
        None,
    )
    response = ChatResponse(
        session_id="s-clamp",
        response="Please go to the emergency department.",
        citations=[],
        escalated=False,
        safety_reason=None,
        disposition_turn=True,
        **fields,
    )
    assert response.agent_below_floor_clamped is True
    assert response.turn_interventions == ["triage_floor_clamped", "step2_retry"]

