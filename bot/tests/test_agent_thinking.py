"""Shared JSON extraction and Vertex thinking / JSON-mime forwarding."""

from __future__ import annotations

from unittest.mock import patch

from app.services.agentic_graph_rag.json_utils import _first_json_object
from app.services.generator import generate_from_messages


def test_first_json_object_extracts_fenced_and_nested_objects():
    assert _first_json_object("") is None
    assert _first_json_object("no braces here") is None
    fenced = 'Here is the commit:\n```json\n{"question_mode": true, "slot_being_asked": "age"}\n```'
    assert _first_json_object(fenced) == {
        "question_mode": True,
        "slot_being_asked": "age",
    }
    nested = 'prefix {"action": "get_factor_paths", "action_input": {"factors": ["Recent trauma"]}} trailing'
    assert _first_json_object(nested) == {
        "action": "get_factor_paths",
        "action_input": {"factors": ["Recent trauma"]},
    }


@patch("app.services.generator.generator_backends.generate_vertex")
def test_generate_from_messages_supports_medium_thinking_and_json_mime(mock_vertex, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "generator_backend", "vertex")
    monkeypatch.setattr(settings, "vertex_project_id", "test-project")
    monkeypatch.setattr(settings, "vertex_location", "us")
    mock_vertex.return_value = '{"question_mode": false}'

    raw = generate_from_messages(
        [{"role": "user", "content": "commit"}],
        max_new_tokens=256,
        temperature=0.2,
        thinking_level="MEDIUM",
        response_mime_type="application/json",
    )
    assert _first_json_object(raw) == {"question_mode": False}
    assert mock_vertex.call_args.kwargs["thinking_level"] == "MEDIUM"
    assert mock_vertex.call_args.kwargs["response_mime_type"] == "application/json"
