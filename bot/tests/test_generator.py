"""Generator backend selection, transport, and output hygiene."""

from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings, _normalize_openai_auth, settings
from app.services.generator import (
    GENERATOR_SYSTEM_FAILURE_TEXT,
    _generate_local_messages,
    default_system_instruction,
    effective_decoding_metadata,
    generate_from_messages,
    generator_model_configured,
    generator_status_detail,
    is_generator_system_failure,
)
from app.services.generator_backends import (
    DEFAULT_THINKING_LEVEL,
    GenerationEmptyError,
    GenerationTruncatedError,
    _extract_response_text,
    _split_system_messages,
    _strip_reasoning_blocks,
    _to_contents,
    _to_openai_strict_schema,
    add_usage,
    begin_turn_usage,
    bumped_output_tokens,
    clear_openai_schema_fallback_cache,
    current_turn_schema_mode,
    current_turn_usage,
    end_turn_usage,
    generate_openai_compat,
    generate_vertex,
    normalize_system_messages,
    vertex_location_is_regional,
    vertex_location_problem,
)
from app.services.vertex_auth import clear_adc_token_cache, mint_adc_bearer_token


@pytest.fixture
def vertex_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "generator_backend", "vertex")
    monkeypatch.setattr(settings, "generator_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "vertex_project_id", "test-project")
    monkeypatch.setattr(settings, "vertex_location", "us")
    monkeypatch.setattr(settings, "thinking_level", "MINIMAL")
    monkeypatch.setattr(settings, "vertex_send_temperature", False)
    monkeypatch.setattr(settings, "generator_temperature", None)
    monkeypatch.setattr(settings, "generator_seed", None)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)


@pytest.fixture(autouse=True)
def _vertex_adc_ok_for_tests(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "app.services.generator.vertex_adc_status",
        lambda: (True, "user ADC (test)"),
    )


def test_generator_configured_for_vertex(vertex_settings):
    assert generator_model_configured() is True
    assert "vertex" in generator_status_detail()
    assert "gemini-3.5-flash-lite" in generator_status_detail()


def test_generator_not_configured_for_vertex_without_project(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "generator_backend", "vertex")
    monkeypatch.setattr(settings, "vertex_project_id", None)
    assert generator_model_configured() is False


@patch("app.services.generator_backends.generate_vertex")
def test_generate_from_messages_routes_to_vertex(mock_vertex, vertex_settings):
    mock_vertex.return_value = "How long have you had the pain?"
    out = generate_from_messages(
        [{"role": "user", "content": "hello"}],
        max_new_tokens=64,
        temperature=0.2,
    )
    assert out == "How long have you had the pain?"
    mock_vertex.assert_called_once()
    assert mock_vertex.call_args.kwargs["thinking_level"] is None
    assert mock_vertex.call_args.kwargs["response_mime_type"] is None


@patch("app.services.generator_backends.generate_vertex")
def test_generate_from_messages_forwards_thinking_and_schema(
    mock_vertex, vertex_settings
):
    mock_vertex.return_value = '{"ok": true}'
    schema = {"type": "OBJECT"}
    generate_from_messages(
        [{"role": "user", "content": "hello"}],
        max_new_tokens=32,
        thinking_level="MEDIUM",
        response_mime_type="application/json",
        response_schema=schema,
    )
    kwargs = mock_vertex.call_args.kwargs
    assert kwargs["thinking_level"] == "MEDIUM"
    assert kwargs["response_mime_type"] == "application/json"
    assert kwargs["response_schema"] is schema


def test_generate_from_messages_rejects_unknown_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "generator_backend", "legacy-remote")
    with pytest.raises(RuntimeError, match="unsupported TRI_BACK_GENERATOR_BACKEND"):
        generate_from_messages(
            [{"role": "user", "content": "hello"}],
            max_new_tokens=16,
            temperature=0.1,
        )


def test_generator_system_failure_copy_is_non_clinical():
    assert is_generator_system_failure(GENERATOR_SYSTEM_FAILURE_TEXT) is True
    assert is_generator_system_failure("Please go to urgent care.") is False
    assert "emergency department" not in GENERATOR_SYSTEM_FAILURE_TEXT.lower()
    assert "[source:" not in GENERATOR_SYSTEM_FAILURE_TEXT


@patch("app.services.generator_backends.generate_vertex")
def test_generate_from_messages_prepends_shared_system_instruction(
    mock_vertex, vertex_settings
):
    mock_vertex.return_value = "ok"
    expected_instruction = default_system_instruction()
    generate_from_messages(
        [
            {"role": "system", "content": "Caller task rules."},
            {"role": "user", "content": "hello"},
        ]
    )
    sent = mock_vertex.call_args.args[0]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"] == expected_instruction
    assert "knowledge graph" in sent[0]["content"]
    assert "<thinking>" not in sent[0]["content"]
    assert "Write only the patient-facing recommendation" not in sent[0]["content"]
    assert "only when the task asks for a disposition" in sent[0]["content"]
    assert "same-day appointment" in sent[0]["content"]
    assert sent[1] == {"role": "system", "content": "Caller task rules."}
    assert sent[2] == {"role": "user", "content": "hello"}

    generate_from_messages(sent)
    again = mock_vertex.call_args.args[0]
    assert again[0]["content"] == expected_instruction
    assert again[1]["content"] != expected_instruction

    generate_from_messages(
        [{"role": "user", "content": "hello"}],
        system_instruction="Custom domain system prompt.",
    )
    custom = mock_vertex.call_args.args[0]
    assert custom[0] == {"role": "system", "content": "Custom domain system prompt."}


def test_extract_response_text_raises_on_empty_max_tokens():
    part = MagicMock()
    part.thought = False
    part.text = ""
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    candidate.finish_reason = "MAX_TOKENS"
    candidate.safety_ratings = None
    response = MagicMock()
    response.candidates = [candidate]
    response.text = ""
    with pytest.raises(GenerationEmptyError) as exc:
        _extract_response_text(response)
    assert "MAX_TOKENS" in str(exc.value)


def test_extract_response_text_skips_thought_parts():
    thought = MagicMock()
    thought.thought = True
    thought.text = "internal reasoning"
    answer = MagicMock()
    answer.thought = False
    answer.text = "Go to urgent care."
    content = MagicMock()
    content.parts = [thought, answer]
    candidate = MagicMock()
    candidate.content = content
    candidate.finish_reason = "STOP"
    candidate.safety_ratings = None
    response = MagicMock()
    response.candidates = [candidate]
    assert _extract_response_text(response) == "Go to urgent care."


def test_split_system_and_contents_mapping():
    class FakePart:
        @staticmethod
        def from_text(text=""):
            return text

    class FakeContent:
        def __init__(self, role, parts):
            self.role = role
            self.parts = parts

    types = MagicMock()
    types.Part = FakePart
    types.Content = FakeContent

    instruction, rest = _split_system_messages(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ]
    )
    assert instruction == "Be brief."
    contents = _to_contents(rest, types)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[-1].role == "user"


def test_to_contents_rejects_trailing_model_turn():
    class FakePart:
        @staticmethod
        def from_text(text=""):
            return text

    class FakeContent:
        def __init__(self, role, parts):
            self.role = role
            self.parts = parts

    types = MagicMock()
    types.Part = FakePart
    types.Content = FakeContent
    with pytest.raises(ValueError, match="last contents turn"):
        _to_contents(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            types,
        )


def test_generate_vertex_thinking_config_and_no_temperature(vertex_settings, monkeypatch):
    captured: dict = {}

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
            captured["thinking"] = kwargs

    class FakeGenConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeTypes:
        Part = FakePart
        Content = FakeContent
        ThinkingConfig = FakeThinkingConfig
        GenerateContentConfig = FakeGenConfig

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            answer = MagicMock(thought=False, text="ok")
            content = MagicMock(parts=[answer])
            candidate = MagicMock(
                content=content, finish_reason="STOP", safety_ratings=None
            )
            return MagicMock(candidates=[candidate], text="ok")

    class FakeClient:
        models = FakeModels()

    import app.services.generator_backends as gb

    monkeypatch.setattr(gb, "_vertex_client", FakeClient())
    monkeypatch.setattr(gb, "_genai_types", lambda: FakeTypes)

    out = generate_vertex(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        max_new_tokens=64,
        temperature=0.05,
        thinking_level=None,
    )
    assert out == "ok"
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert captured["thinking"]["thinking_level"] == DEFAULT_THINKING_LEVEL
    assert captured["thinking"]["include_thoughts"] is False
    assert "temperature" not in captured["config"]
    assert "top_p" not in captured["config"]
    assert captured["config"]["max_output_tokens"] == 64
    assert captured["config"]["system_instruction"] == "sys"


def test_vertex_location_rejects_cloud_run_regions():
    assert vertex_location_is_regional("us-central1") is True
    assert vertex_location_is_regional("europe-west1") is True
    assert vertex_location_is_regional("us") is False
    assert vertex_location_is_regional("global") is False
    assert vertex_location_problem("us-central1")
    assert vertex_location_problem("us") is None


def test_generator_not_configured_for_regional_vertex_location(
    vertex_settings, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "vertex_location", "us-central1")
    assert generator_model_configured() is False
    detail = generator_status_detail()
    assert "us-central1" in detail
    assert "multi-region" in detail


def test_ensure_vertex_client_refuses_regional_location(
    vertex_settings, monkeypatch: pytest.MonkeyPatch
):
    import app.services.generator_backends as gb

    monkeypatch.setattr(settings, "vertex_location", "us-central1")
    monkeypatch.setattr(gb, "_vertex_client", None)
    with pytest.raises(RuntimeError, match="us-central1"):
        gb._ensure_vertex_client()


def test_extract_response_text_raises_on_empty_unknown_finish():
    part = MagicMock()
    part.thought = False
    part.text = ""
    content = MagicMock()
    content.parts = [part]
    candidate = MagicMock()
    candidate.content = content
    candidate.finish_reason = None
    candidate.safety_ratings = None
    response = MagicMock()
    response.candidates = [candidate]
    response.prompt_feedback = None
    with pytest.raises(GenerationEmptyError) as exc:
        _extract_response_text(response)
    assert "finish_reason=unknown" in str(exc.value)


def test_extract_response_text_thought_only_does_not_leak():
    thought = MagicMock()
    thought.thought = True
    thought.text = "internal reasoning that must not leak"
    content = MagicMock()
    content.parts = [thought]
    candidate = MagicMock()
    candidate.content = content
    candidate.finish_reason = None
    candidate.safety_ratings = None
    response = MagicMock()
    response.candidates = [candidate]
    response.text = "internal reasoning that must not leak"
    response.prompt_feedback = None
    with pytest.raises(GenerationEmptyError) as exc:
        _extract_response_text(response)
    assert "internal reasoning" not in str(exc.value)


def _fake_vertex_stack(monkeypatch, generate_content):
    captured: dict = {"thinking_levels": []}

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
            captured["thinking_levels"].append(kwargs.get("thinking_level"))
            self.thinking_level = kwargs.get("thinking_level")
            self.include_thoughts = kwargs.get("include_thoughts")

    class FakeGenConfig:
        def __init__(self, **kwargs):
            self.thinking_config = kwargs.get("thinking_config")
            self.max_output_tokens = kwargs.get("max_output_tokens")
            captured["config"] = kwargs
            captured.setdefault("configs", []).append(kwargs)

    class FakeTypes:
        Part = FakePart
        Content = FakeContent
        ThinkingConfig = FakeThinkingConfig
        GenerateContentConfig = FakeGenConfig

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            return generate_content(model=model, contents=contents, config=config)

    class FakeClient:
        models = FakeModels()

    import app.services.generator_backends as gb

    monkeypatch.setattr(gb, "_vertex_client", FakeClient())
    monkeypatch.setattr(gb, "_genai_types", lambda: FakeTypes)
    monkeypatch.setattr(gb, "_RETRY_SLEEP_SEC", 0)
    return captured


def _empty_candidate_response(*, finish=None, thought_only=False):
    part = MagicMock()
    part.thought = thought_only
    part.text = "secret" if thought_only else ""
    content = MagicMock(parts=[part])
    candidate = MagicMock(
        content=content, finish_reason=finish, safety_ratings=None
    )
    response = MagicMock()
    response.candidates = [candidate]
    response.text = ""
    response.prompt_feedback = None
    return response


def test_generate_vertex_retries_empty_medium_at_minimal(vertex_settings, monkeypatch):
    calls = {"n": 0}

    def generate_content(*, model, contents, config):
        calls["n"] += 1
        level = config.thinking_config.thinking_level
        if level == "MEDIUM":
            return _empty_candidate_response(finish=None, thought_only=True)
        answer = MagicMock(thought=False, text="Go to urgent care.")
        content = MagicMock(parts=[answer])
        candidate = MagicMock(
            content=content, finish_reason="STOP", safety_ratings=None
        )
        return MagicMock(candidates=[candidate], text="Go to urgent care.")

    captured = _fake_vertex_stack(monkeypatch, generate_content)
    out = generate_vertex(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        thinking_level="MEDIUM",
    )
    assert out == "Go to urgent care."
    assert calls["n"] == 2
    assert captured["thinking_levels"] == ["MEDIUM", "MINIMAL"]


def test_generate_vertex_both_empty_raises(vertex_settings, monkeypatch):
    calls = {"n": 0}

    def generate_content(*, model, contents, config):
        calls["n"] += 1
        return _empty_candidate_response(finish=None)

    captured = _fake_vertex_stack(monkeypatch, generate_content)
    with pytest.raises(GenerationEmptyError, match="finish_reason=unknown"):
        generate_vertex(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=64,
            thinking_level="MEDIUM",
        )
    assert calls["n"] == 2
    assert captured["thinking_levels"] == ["MEDIUM", "MINIMAL"]


def test_generate_vertex_minimal_empty_does_not_retry_identically(
    vertex_settings, monkeypatch
):
    calls = {"n": 0}

    def generate_content(*, model, contents, config):
        calls["n"] += 1
        return _empty_candidate_response(finish=None)

    captured = _fake_vertex_stack(monkeypatch, generate_content)
    with pytest.raises(GenerationEmptyError, match="finish_reason=unknown"):
        generate_vertex(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=64,
            thinking_level="MINIMAL",
        )
    assert calls["n"] == 1
    assert captured["thinking_levels"] == ["MINIMAL"]


def test_generate_vertex_does_not_retry_404(vertex_settings, monkeypatch):
    class NotFound(Exception):
        status_code = 404

    def generate_content(*, model, contents, config):
        raise NotFound("Publisher model was not found")

    _fake_vertex_stack(monkeypatch, generate_content)
    with pytest.raises(NotFound):
        generate_vertex(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=64,
            thinking_level="MINIMAL",
        )


def _nonempty_max_tokens_response(text: str = '{"thought": "partial'):
    part = MagicMock()
    part.thought = False
    part.text = text
    content = MagicMock(parts=[part])
    candidate = MagicMock(
        content=content, finish_reason="MAX_TOKENS", safety_ratings=None
    )
    return MagicMock(candidates=[candidate], text=text, usage_metadata=None)


def test_extract_response_text_rejects_non_empty_max_tokens_when_flag_true():
    response = _nonempty_max_tokens_response()
    with pytest.raises(GenerationTruncatedError) as exc:
        _extract_response_text(response, reject_max_tokens=True)
    assert isinstance(exc.value, GenerationEmptyError)
    assert "MAX_TOKENS" in str(exc.value)
    assert _extract_response_text(response, reject_max_tokens=False) == '{"thought": "partial'


def test_generate_vertex_bumps_budget_on_max_tokens_at_minimal(vertex_settings, monkeypatch):
    calls = {"n": 0}

    def generate_content(*, model, contents, config):
        calls["n"] += 1
        if calls["n"] == 1:
            return _nonempty_max_tokens_response()
        answer = MagicMock(thought=False, text='{"thought": "ok", "decision": "ask"}')
        content = MagicMock(parts=[answer])
        candidate = MagicMock(
            content=content, finish_reason="STOP", safety_ratings=None
        )
        return MagicMock(
            candidates=[candidate],
            text='{"thought": "ok", "decision": "ask"}',
        )

    captured = _fake_vertex_stack(monkeypatch, generate_content)
    out = generate_vertex(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        thinking_level="MINIMAL",
        response_mime_type="application/json",
    )
    assert out == '{"thought": "ok", "decision": "ask"}'
    assert calls["n"] == 2
    assert captured["thinking_levels"] == ["MINIMAL", "MINIMAL"]
    assert [c.get("max_output_tokens") for c in captured["configs"]] == [64, 128]


def test_generate_vertex_logs_near_cap_usage(vertex_settings, monkeypatch, caplog):
    def generate_content(*, model, contents, config):
        answer = MagicMock(thought=False, text="ok")
        content = MagicMock(parts=[answer])
        candidate = MagicMock(
            content=content, finish_reason="STOP", safety_ratings=None
        )
        usage = MagicMock()
        usage.candidates_token_count = 50
        usage.thoughts_token_count = 10
        return MagicMock(candidates=[candidate], text="ok", usage_metadata=usage)

    _fake_vertex_stack(monkeypatch, generate_content)
    with caplog.at_level("WARNING", logger="app.services.generator_backends"):
        out = generate_vertex(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=64,
            thinking_level="MINIMAL",
        )
    assert out == "ok"
    joined = " ".join(rec.message for rec in caplog.records)
    assert "vertex output near cap" in joined
    assert "candidates=50" in joined
    assert "thoughts=10" in joined


@pytest.fixture
def openai_settings(monkeypatch: pytest.MonkeyPatch):
    clear_openai_schema_fallback_cache()
    clear_adc_token_cache()
    monkeypatch.setattr(settings, "generator_backend", "openai_compat")
    monkeypatch.setattr(settings, "generator_model", "gpt-4o-mini")
    monkeypatch.setattr(settings, "openai_base_url", "https://api.example.test/v1")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "openai_auth", "api_key")
    monkeypatch.setattr(settings, "openai_timeout_sec", 300.0)
    monkeypatch.setattr(settings, "openai_strict_schema", True)
    monkeypatch.setattr(settings, "openai_enable_thinking", None)
    monkeypatch.setattr(settings, "generator_temperature", None)
    monkeypatch.setattr(settings, "generator_seed", None)
    import app.services.generator_backends as gb

    monkeypatch.setattr(gb, "_RETRY_SLEEP_SEC", 0)
    yield
    clear_openai_schema_fallback_cache()
    clear_adc_token_cache()


def _fake_http_response(
    status_code: int = 200,
    *,
    json_data: dict | None = None,
    text: str = "",
):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else {}

    def _raise():
        if status_code >= 400:
            raise RuntimeError(f"HTTP {status_code}: {text}")

    resp.raise_for_status.side_effect = _raise
    return resp


def test_normalize_system_messages_merges_system_and_drops_empty_turns():
    merged = normalize_system_messages(
        [
            {"role": "system", "content": "Shared domain rules."},
            {"role": "system", "content": "   "},
            {"role": "user", "content": "   "},
            {"role": "system", "content": "Task-specific contract."},
            {"role": "user", "content": "My lower back hurts."},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "When did it start?"},
            {"role": "user", "content": "Yesterday."},
        ]
    )
    assert merged == [
        {
            "role": "system",
            "content": "Shared domain rules.\n\nTask-specific contract.",
        },
        {"role": "user", "content": "My lower back hurts."},
        {"role": "assistant", "content": "When did it start?"},
        {"role": "user", "content": "Yesterday."},
    ]

    no_sys = normalize_system_messages(
        [
            {"role": "system", "content": "  "},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "   "},
        ]
    )
    assert no_sys == [{"role": "user", "content": "hello"}]


def test_to_openai_strict_schema_enforces_recursive_strict_mode_and_lowercase_types():
    vertex_style_schema = {
        "type": "OBJECT",
        "properties": {
            "decision": {"type": "STRING", "enum": ["ask", "advise"]},
            "meta": {
                "type": "OBJECT",
                "properties": {
                    "confidence": {"type": ["NUMBER", "NULL"]},
                },
            },
            "updates": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "factor": {"type": "STRING"},
                        "state": {"type": "STRING"},
                    },
                },
            },
            "extra": {
                "anyOf": [
                    {
                        "type": "OBJECT",
                        "properties": {"note": {"type": "STRING"}},
                    },
                    {"type": "NULL"},
                ]
            },
        },
    }
    strict = _to_openai_strict_schema(vertex_style_schema)

    # Original input schema must not be mutated
    assert vertex_style_schema["type"] == "OBJECT"
    assert "additionalProperties" not in vertex_style_schema

    assert strict["type"] == "object"
    assert strict["additionalProperties"] is False
    assert strict["required"] == ["decision", "meta", "updates", "extra"]

    meta = strict["properties"]["meta"]
    assert meta["type"] == "object"
    assert meta["additionalProperties"] is False
    assert meta["required"] == ["confidence"]
    assert meta["properties"]["confidence"]["type"] == ["number", "null"]

    item = strict["properties"]["updates"]["items"]
    assert strict["properties"]["updates"]["type"] == "array"
    assert item["type"] == "object"
    assert item["additionalProperties"] is False
    assert item["required"] == ["factor", "state"]

    branch = strict["properties"]["extra"]["anyOf"][0]
    assert branch["type"] == "object"
    assert branch["additionalProperties"] is False
    assert branch["required"] == ["note"]
    assert strict["properties"]["extra"]["anyOf"][1]["type"] == "null"


def test_generate_openai_compat_merges_system_and_sends_strict_json_schema(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    sent_payloads: list[dict] = []

    def fake_post(url, *, headers, json, timeout):
        sent_payloads.append({"url": url, "headers": headers, "json": json})
        return _fake_http_response(
            200,
            json_data={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"decision": "ask", "items": []}'},
                    }
                ]
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)

    schema = {
        "type": "OBJECT",
        "properties": {
            "decision": {"type": "STRING"},
            "items": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {"name": {"type": "STRING"}},
                },
            },
        },
    }
    out = generate_openai_compat(
        [
            {"role": "system", "content": "System A."},
            {"role": "system", "content": "System B."},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "Back pain."},
        ],
        max_new_tokens=128,
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=schema,
        schema_name="triage_decision",
    )
    assert out == '{"decision": "ask", "items": []}'
    assert len(sent_payloads) == 1
    body = sent_payloads[0]["json"]
    assert body["messages"] == [
        {"role": "system", "content": "System A.\n\nSystem B."},
        {"role": "user", "content": "Back pain."},
    ]
    rf = body["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "triage_decision"
    assert rf["json_schema"]["strict"] is True
    strict_schema = rf["json_schema"]["schema"]
    assert strict_schema["type"] == "object"
    assert strict_schema["additionalProperties"] is False
    assert strict_schema["required"] == ["decision", "items"]
    nested_item = strict_schema["properties"]["items"]["items"]
    assert nested_item["type"] == "object"
    assert nested_item["additionalProperties"] is False
    assert nested_item["required"] == ["name"]


def test_generate_from_messages_routes_openai_compat_with_schema(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    captured: dict = {}

    def fake_openai(messages, **kwargs):
        captured["messages"] = messages
        captured["kwargs"] = kwargs
        return '{"ok": true}'

    monkeypatch.setattr(
        "app.services.generator_backends.generate_openai_compat", fake_openai
    )
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    out = generate_from_messages(
        [
            {"role": "system", "content": "Caller task."},
            {"role": "user", "content": "hello"},
        ],
        max_new_tokens=96,
        temperature=0.15,
        response_mime_type="application/json",
        response_schema=schema,
    )
    assert out == '{"ok": true}'
    assert captured["kwargs"]["response_mime_type"] == "application/json"
    assert captured["kwargs"]["response_schema"] is schema
    # Shared system instruction was prepended ahead of caller system turn
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1] == {"role": "system", "content": "Caller task."}


def test_generate_openai_compat_schema_fallback_caches_and_drops_response_format(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    sent_rfs: list[object] = []
    responses: list[object] = [
        # Call 1 attempt 1: strict json_schema rejected with 400
        _fake_http_response(
            400,
            text='{"error": "response_format json_schema strict is not supported"}',
        ),
        # Call 1 attempt 2: json_object succeeds
        _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok": 1}'}}
                ]
            },
        ),
        # Call 2: cache hits -> immediately sends json_object and succeeds
        _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok": 2}'}}
                ]
            },
        ),
    ]

    def fake_post(url, *, headers, json, timeout):
        sent_rfs.append(json.get("response_format"))
        return responses.pop(0)

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    schema = {"type": "object", "properties": {"ok": {"type": "integer"}}}

    out1 = generate_openai_compat(
        [{"role": "user", "content": "first"}],
        max_new_tokens=64,
        response_mime_type="application/json",
        response_schema=schema,
    )
    assert out1 == '{"ok": 1}'

    out2 = generate_openai_compat(
        [{"role": "user", "content": "second"}],
        max_new_tokens=64,
        response_mime_type="application/json",
        response_schema=schema,
    )
    assert out2 == '{"ok": 2}'
    assert [rf["type"] if isinstance(rf, dict) else rf for rf in sent_rfs] == [
        "json_schema",
        "json_object",
        "json_object",
    ]

    # Fresh cache: 422 on json_schema -> 422 on json_object -> drops response_format
    clear_openai_schema_fallback_cache()
    sent_rfs.clear()
    responses.extend(
        [
            _fake_http_response(
                422,
                text="additionalProperties in json_schema is unsupported",
            ),
            _fake_http_response(
                422,
                text="response_format is not supported for this model",
            ),
            _fake_http_response(
                200,
                json_data={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": '{"ok": 3}'}}
                    ]
                },
            ),
        ]
    )
    out3 = generate_openai_compat(
        [{"role": "user", "content": "third"}],
        max_new_tokens=64,
        response_mime_type="application/json",
        response_schema=schema,
    )
    assert out3 == '{"ok": 3}'
    assert [rf["type"] if isinstance(rf, dict) else rf for rf in sent_rfs] == [
        "json_schema",
        "json_object",
        None,
    ]


def test_generate_openai_compat_respects_strict_schema_disabled(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "openai_strict_schema", False)
    seen_payloads: list[dict] = []

    def fake_post(url, *, headers, json, timeout):
        seen_payloads.append(json)
        return _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok": true}'}}
                ]
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    out = generate_openai_compat(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        response_mime_type="application/json",
        response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert out == '{"ok": true}'
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}


def test_generate_openai_compat_bumps_max_tokens_on_length_empty_and_truncated_json(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    assert bumped_output_tokens(64) == 128
    assert bumped_output_tokens(6000) == 8192
    assert bumped_output_tokens(8192) is None

    import httpx

    # Case 1: finish_reason="length" with empty content -> bumps max_tokens once
    seen_budgets: list[int] = []
    empty_seq = [
        _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "length", "message": {"content": ""}}]
            },
        ),
        _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Full reply."}}
                ]
            },
        ),
    ]

    def fake_post_empty(url, *, headers, json, timeout):
        seen_budgets.append(json["max_tokens"])
        return empty_seq.pop(0)

    monkeypatch.setattr(httpx, "post", fake_post_empty)
    out_empty = generate_openai_compat(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
    )
    assert out_empty == "Full reply."
    assert seen_budgets == [64, 128]

    # Case 2: finish_reason="length" with truncated JSON -> bumps max_tokens once
    seen_budgets.clear()
    trunc_seq = [
        _fake_http_response(
            200,
            json_data={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"decision": "ask'},
                    }
                ]
            },
        ),
        _fake_http_response(
            200,
            json_data={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"decision": "ask"}'},
                    }
                ]
            },
        ),
    ]

    def fake_post_trunc(url, *, headers, json, timeout):
        seen_budgets.append(json["max_tokens"])
        return trunc_seq.pop(0)

    monkeypatch.setattr(httpx, "post", fake_post_trunc)
    out_trunc = generate_openai_compat(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        response_mime_type="application/json",
    )
    assert out_trunc == '{"decision": "ask"}'
    assert seen_budgets == [64, 128]


def test_generate_local_messages_normalizes_system_turns_and_bumps_max_new_tokens(
    monkeypatch: pytest.MonkeyPatch,
):
    import torch
    import app.services.generator as gen_mod

    class _FakeInputs(dict):
        def to(self, _device):
            return self

    class _FakeTokenizer:
        eos_token_id = 2

        def __init__(self, decode_outputs: list[str]):
            self.applied_messages: list[list[dict[str, str]]] = []
            self._decode_outputs = list(decode_outputs)

        def apply_chat_template(
            self, messages, *, tokenize=False, add_generation_prompt=True
        ):
            self.applied_messages.append(messages)
            return "PROMPT"

        def __call__(self, prompt, return_tensors="pt"):
            return _FakeInputs(input_ids=torch.tensor([[10, 11, 12]]))

        def decode(self, tokens, skip_special_tokens=True):
            return self._decode_outputs.pop(0)

    class _FakeModel:
        device = "cpu"

        def __init__(self, generated_token_seqs: list[list[int]]):
            self.seen_max_new_tokens: list[int] = []
            self._seqs = list(generated_token_seqs)

        def generate(self, **kwargs):
            self.seen_max_new_tokens.append(kwargs["max_new_tokens"])
            prompt_ids = kwargs["input_ids"][0].tolist()
            gen_ids = self._seqs.pop(0)
            return torch.tensor([prompt_ids + gen_ids])

    monkeypatch.setattr(gen_mod, "_ensure_generator", lambda _d: True)

    # Case 1: Multiple system turns normalized + truncated JSON hitting limit bumps once (4 -> 8)
    tok_json = _FakeTokenizer(['{"decision": "as', '{"decision": "ask"}'])
    mdl_json = _FakeModel(
        [
            [20, 21, 22, 23],  # length == 4, last != eos(2) -> hit_limit
            [20, 21, 22, 2],  # ends with eos(2) -> complete
        ]
    )
    monkeypatch.setattr(gen_mod, "_tok_gen", tok_json)
    monkeypatch.setattr(gen_mod, "_mdl_gen", mdl_json)

    out_json = _generate_local_messages(
        [
            {"role": "system", "content": "Shared instruction."},
            {"role": "system", "content": "Step 2 contract."},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "My back hurts."},
        ],
        max_new_tokens=4,
        temperature=0.2,
        response_mime_type="application/json",
    )
    assert out_json == '{"decision": "ask"}'
    assert tok_json.applied_messages == [
        [
            {
                "role": "system",
                "content": "Shared instruction.\n\nStep 2 contract.",
            },
            {"role": "user", "content": "My back hurts."},
        ]
    ]
    assert mdl_json.seen_max_new_tokens == [4, 8]

    # Case 2: Empty decoded output hitting token limit bumps once (4 -> 8)
    tok_empty = _FakeTokenizer(["", "Complete reply."])
    mdl_empty = _FakeModel(
        [
            [30, 31, 32, 33],  # length == 4, last != eos(2), decoded == ""
            [30, 31, 2],  # complete
        ]
    )
    monkeypatch.setattr(gen_mod, "_tok_gen", tok_empty)
    monkeypatch.setattr(gen_mod, "_mdl_gen", mdl_empty)

    out_empty = _generate_local_messages(
        [{"role": "user", "content": "Hello"}],
        max_new_tokens=4,
        temperature=0.2,
    )
    assert out_empty == "Complete reply."
    assert mdl_empty.seen_max_new_tokens == [4, 8]

    # Case 3: Non-JSON output hitting token limit is returned without retrying
    tok_plain = _FakeTokenizer(["Partial plain prose"])
    mdl_plain = _FakeModel([[40, 41, 42, 43]])
    monkeypatch.setattr(gen_mod, "_tok_gen", tok_plain)
    monkeypatch.setattr(gen_mod, "_mdl_gen", mdl_plain)

    out_plain = _generate_local_messages(
        [{"role": "user", "content": "Hello"}],
        max_new_tokens=4,
        temperature=0.2,
        response_mime_type=None,
    )
    assert out_plain == "Partial plain prose"
    assert mdl_plain.seen_max_new_tokens == [4]


# ---------------------------------------------------------------------------
# Wave 1A: ADC auth, timeout, thinking controls, decoding parity & usage
# ---------------------------------------------------------------------------


def test_config_defaults_and_openai_auth_normalization():
    s = Settings()
    assert s.openai_auth == "api_key"
    assert s.openai_timeout_sec == 300.0
    assert s.openai_enable_thinking is None
    assert s.generator_temperature is None
    assert s.generator_seed is None
    assert s.vertex_send_temperature is False

    assert _normalize_openai_auth(None) == "api_key"
    assert _normalize_openai_auth("API_KEY") == "api_key"
    assert _normalize_openai_auth(" adc ") == "adc"
    with pytest.raises(ValueError, match="TRI_BACK_OPENAI_AUTH"):
        _normalize_openai_auth("oauth")


def test_mint_adc_bearer_token_caches_and_refreshes_only_when_needed():
    clear_adc_token_cache()

    class FakeCreds:
        def __init__(self) -> None:
            self.token: str | None = None
            self.valid = False
            self.expired = True
            self.refresh_calls = 0

        def refresh(self, _request) -> None:
            self.refresh_calls += 1
            self.token = f"fake-adc-token-{self.refresh_calls}"
            self.valid = True
            self.expired = False

    fake_creds = FakeCreds()
    with patch("google.auth.default", return_value=(fake_creds, "proj")) as mock_default:
        tok1 = mint_adc_bearer_token()
        tok2 = mint_adc_bearer_token()
        assert tok1 == "fake-adc-token-1"
        assert tok2 == "fake-adc-token-1"
        assert mock_default.call_count == 1
        assert mock_default.call_args.kwargs["scopes"] == [
            "https://www.googleapis.com/auth/cloud-platform"
        ]
        assert fake_creds.refresh_calls == 1

        # Expiry triggers a single refresh on the cached credentials object
        fake_creds.valid = False
        fake_creds.expired = True
        tok3 = mint_adc_bearer_token()
        assert tok3 == "fake-adc-token-2"
        assert mock_default.call_count == 1
        assert fake_creds.refresh_calls == 2

        # force_refresh reloads credentials and mints a fresh token
        tok4 = mint_adc_bearer_token(force_refresh=True)
        assert tok4 == "fake-adc-token-3"
        assert mock_default.call_count == 2
        assert fake_creds.refresh_calls == 3

    clear_adc_token_cache()


def test_openai_compat_adc_auth_and_readiness_and_no_secret_leak(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "openai_auth", "adc")
    monkeypatch.setattr(settings, "openai_api_key", "sk-must-not-be-used")

    # 1. Missing ADC fails readiness
    monkeypatch.setattr(
        "app.services.generator.vertex_adc_status",
        lambda: (False, "no Application Default Credentials"),
    )
    assert generator_model_configured() is False
    detail = generator_status_detail()
    assert "no Application Default Credentials" in detail
    assert "auth=adc" in detail
    assert "sk-must-not-be-used" not in detail

    # 2. ADC ok, but token mint fails -> readiness False without leaking token text
    monkeypatch.setattr(
        "app.services.generator.vertex_adc_status",
        lambda: (True, "user ADC (test)"),
    )
    monkeypatch.setattr(
        "app.services.generator.mint_adc_bearer_token",
        MagicMock(side_effect=RuntimeError("secret-token-xyz should never appear")),
    )
    assert generator_model_configured() is False
    fail_detail = generator_status_detail()
    assert "RuntimeError" in fail_detail
    assert "secret-token-xyz" not in fail_detail

    # 3. ADC ok + token mint ok -> readiness True and bearer token sent on HTTP call
    minted = MagicMock(side_effect=["adc-bearer-1", "adc-bearer-2"])
    monkeypatch.setattr("app.services.generator.mint_adc_bearer_token", minted)
    assert generator_model_configured() is True
    ok_detail = generator_status_detail()
    assert ok_detail.startswith("ok (")
    assert "auth=adc" in ok_detail
    assert "adc-bearer-1" not in ok_detail

    seen_headers: list[dict] = []
    seen_timeouts: list[float] = []
    responses = [
        _fake_http_response(401, text="expired bearer"),
        _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
            },
        ),
    ]

    def fake_post(url, *, headers, json, timeout):
        seen_headers.append(dict(headers))
        seen_timeouts.append(timeout)
        return responses.pop(0)

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(
        "app.services.vertex_auth.mint_adc_bearer_token",
        MagicMock(side_effect=["adc-bearer-first", "adc-bearer-refreshed"]),
    )
    out = generate_openai_compat([{"role": "user", "content": "hi"}], max_new_tokens=32)
    assert out == "ok"
    assert seen_headers[0]["Authorization"] == "Bearer adc-bearer-first"
    assert seen_headers[1]["Authorization"] == "Bearer adc-bearer-refreshed"
    assert seen_timeouts == [300.0, 300.0]


def test_openai_compat_static_api_key_and_custom_timeout(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "openai_auth", "api_key")
    monkeypatch.setattr(settings, "openai_api_key", "sk-static-123")
    monkeypatch.setattr(settings, "openai_timeout_sec", 145.5)

    assert generator_model_configured() is True
    assert "sk-static-123" not in generator_status_detail()

    captured: dict = {}

    def fake_post(url, *, headers, json, timeout):
        captured["headers"] = dict(headers)
        captured["timeout"] = timeout
        return _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    assert generate_openai_compat([{"role": "user", "content": "x"}], max_new_tokens=16) == "hi"
    assert captured["headers"]["Authorization"] == "Bearer sk-static-123"
    assert captured["timeout"] == 145.5


def test_openai_compat_thinking_toggle_and_defensive_tag_stripping(
    openai_settings, monkeypatch: pytest.MonkeyPatch, caplog
):
    cleaned, stripped = _strip_reasoning_blocks(
        "<thought>internal scratchpad</thought>\n{\"decision\": \"ask\"}"
    )
    assert stripped is True
    assert cleaned == '{"decision": "ask"}'

    cleaned_think, stripped_think = _strip_reasoning_blocks(
        "<think>step by step</think> Final answer."
    )
    assert stripped_think is True
    assert cleaned_think == "Final answer."

    plain, stripped_plain = _strip_reasoning_blocks("No tags here.")
    assert stripped_plain is False
    assert plain == "No tags here."

    payloads: list[dict] = []
    contents = [
        "<thought>leaked chain</thought> {\"ok\": true}",
        "plain answer",
        "<think>only thoughts</think>",
    ]

    def fake_post(url, *, headers, json, timeout):
        payloads.append(json)
        return _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": contents.pop(0)}}
                ]
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)

    # 1. openai_enable_thinking=False sends chat_template_kwargs and strips leaked tags
    monkeypatch.setattr(settings, "openai_enable_thinking", False)
    with caplog.at_level("WARNING", logger="app.services.generator_backends"):
        out1 = generate_openai_compat(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=64,
        )
    assert out1 == '{"ok": true}'
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert any("stripped leaked reasoning block" in r.message for r in caplog.records)

    # 2. openai_enable_thinking=None omits chat_template_kwargs
    monkeypatch.setattr(settings, "openai_enable_thinking", None)
    out2 = generate_openai_compat(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=64,
    )
    assert out2 == "plain answer"
    assert "chat_template_kwargs" not in payloads[1]

    # 3. Thought-only output raises GenerationEmptyError after stripping
    with pytest.raises(GenerationEmptyError):
        generate_openai_compat([{"role": "user", "content": "hi"}], max_new_tokens=64)


def test_openai_compat_max_completion_tokens_fallback_and_cache(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    seen_payloads: list[dict] = []
    responses = [
        _fake_http_response(
            400,
            text='{"error": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."}',
        ),
        _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": "first"}}]
            },
        ),
        _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": "second"}}]
            },
        ),
    ]

    def fake_post(url, *, headers, json, timeout):
        seen_payloads.append(dict(json))
        return responses.pop(0)

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)

    assert generate_openai_compat([{"role": "user", "content": "1"}], max_new_tokens=48) == "first"
    assert generate_openai_compat([{"role": "user", "content": "2"}], max_new_tokens=64) == "second"

    assert "max_tokens" in seen_payloads[0] and "max_completion_tokens" not in seen_payloads[0]
    assert seen_payloads[1]["max_completion_tokens"] == 48 and "max_tokens" not in seen_payloads[1]
    # Second call hits cache immediately
    assert seen_payloads[2]["max_completion_tokens"] == 64 and "max_tokens" not in seen_payloads[2]


def test_temperature_seed_and_vertex_send_temperature_controls(
    vertex_settings, monkeypatch: pytest.MonkeyPatch
):
    # Vertex with vertex_send_temperature=False omits temperature even if override is set
    monkeypatch.setattr(settings, "generator_temperature", 0.0)
    monkeypatch.setattr(settings, "vertex_send_temperature", False)

    def _ok_vertex(*, model, contents, config):
        answer = MagicMock(thought=False, text="ok")
        content = MagicMock(parts=[answer])
        candidate = MagicMock(content=content, finish_reason="STOP", safety_ratings=None)
        return MagicMock(candidates=[candidate], text="ok", usage_metadata=None)

    captured_off = _fake_vertex_stack(monkeypatch, _ok_vertex)
    assert generate_vertex([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.7) == "ok"
    assert "temperature" not in captured_off["config"]

    # Vertex with vertex_send_temperature=True sends uniform generator_temperature override
    monkeypatch.setattr(settings, "vertex_send_temperature", True)
    captured_on = _fake_vertex_stack(monkeypatch, _ok_vertex)
    assert generate_vertex([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.7) == "ok"
    assert captured_on["config"]["temperature"] == 0.0

    # Without generator_temperature override, vertex_send_temperature=True uses call-site temp
    monkeypatch.setattr(settings, "generator_temperature", None)
    captured_callsite = _fake_vertex_stack(monkeypatch, _ok_vertex)
    assert generate_vertex([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.35) == "ok"
    assert captured_callsite["config"]["temperature"] == 0.35

    # OpenAI-compat honors uniform generator_temperature and generator_seed
    clear_openai_schema_fallback_cache()
    monkeypatch.setattr(settings, "generator_backend", "openai_compat")
    monkeypatch.setattr(settings, "openai_base_url", "https://api.example.test/v1")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "openai_auth", "api_key")
    monkeypatch.setattr(settings, "generator_temperature", 0.05)
    monkeypatch.setattr(settings, "generator_seed", 42)

    seen: list[dict] = []

    def fake_post(url, *, headers, json, timeout):
        seen.append(dict(json))
        return _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    out = generate_from_messages(
        [{"role": "user", "content": "hi"}],
        max_new_tokens=32,
        temperature=0.8,
        system_instruction="",
    )
    assert out == "ok"
    assert seen[0]["temperature"] == 0.05
    assert seen[0]["seed"] == 42


def test_effective_schema_mode_and_tokenizer_invariant_usage_tracking(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    import httpx

    schema = {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}}

    # 1. Strict json_schema succeeds -> effective_schema_mode == "json_schema"
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, *, headers, json, timeout: _fake_http_response(
            200,
            json_data={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok": true}'}}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "total_tokens": 125,
                    "completion_tokens_details": {"reasoning_tokens": 7},
                },
            },
        ),
    )
    begin_turn_usage()
    try:
        out = generate_openai_compat(
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "hello"},
            ],
            max_new_tokens=64,
            response_mime_type="application/json",
            response_schema=schema,
        )
        assert out == '{"ok": true}'
        assert current_turn_schema_mode() == "json_schema"
        u1 = current_turn_usage()
    finally:
        end_turn_usage()

    assert u1 == {
        "prompt_tokens": 100,
        "output_tokens": 25,
        "total_tokens": 125,
        "reasoning_tokens": 7,
        "calls": 1,
        "prompt_chars": len("SYS") + len("hello"),
        "output_chars": len('{"ok": true}'),
    }

    # 2. Fallback json_schema -> json_object -> plain tracked accurately
    clear_openai_schema_fallback_cache()
    seq = [
        _fake_http_response(400, text="json_schema is not supported"),
        _fake_http_response(400, text="response_format is unsupported"),
        _fake_http_response(
            200,
            json_data={
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": false}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        ),
    ]
    monkeypatch.setattr(httpx, "post", lambda url, *, headers, json, timeout: seq.pop(0))
    begin_turn_usage()
    try:
        generate_openai_compat(
            [{"role": "user", "content": "abcd"}],
            max_new_tokens=64,
            response_mime_type="application/json",
            response_schema=schema,
        )
        assert current_turn_schema_mode() == "plain"
        u2 = current_turn_usage()
    finally:
        end_turn_usage()

    merged = add_usage(u1, u2)
    assert merged == {
        "prompt_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
        "reasoning_tokens": 7,
        "calls": 2,
        "prompt_chars": len("SYS") + len("hello") + len("abcd"),
        "output_chars": len('{"ok": true}') + len('{"ok": false}'),
    }

    # 3. Legacy 3-key usage dict merges cleanly with 7-key usage dict
    legacy_merged = add_usage(
        {"prompt_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        u2,
    )
    assert legacy_merged == {
        "prompt_tokens": 25,
        "output_tokens": 8,
        "total_tokens": 33,
        "reasoning_tokens": 0,
        "calls": 1,
        "prompt_chars": 4,
        "output_chars": len('{"ok": false}'),
    }


def test_effective_decoding_metadata_and_meta_toggles_no_secret_leak(
    openai_settings, monkeypatch: pytest.MonkeyPatch
):
    from app.main import chat_outcome_fields
    from app.readiness import bot_provenance_payload

    monkeypatch.setattr(settings, "openai_auth", "adc")
    monkeypatch.setattr(settings, "openai_api_key", "sk-super-secret-value")
    monkeypatch.setattr(settings, "openai_base_url", "https://private-endpoint.example/v1")
    monkeypatch.setattr(settings, "openai_enable_thinking", False)
    monkeypatch.setattr(settings, "generator_temperature", 0.0)
    monkeypatch.setattr(settings, "generator_seed", 7)
    monkeypatch.setattr(settings, "vertex_send_temperature", False)

    meta_dec = effective_decoding_metadata(effective_schema_mode="json_schema")
    assert meta_dec == {
        "generator_backend": "openai_compat",
        "generator_model": "gpt-4o-mini",
        "effective_temperature": 0.0,
        "temperature_sent": True,
        "thinking_config": "disabled",
        "openai_enable_thinking": False,
        "openai_strict_schema": True,
        "effective_schema_mode": "json_schema",
        "generator_seed": 7,
    }

    fields = chat_outcome_fields({}, None, effective_schema_mode="json_schema")
    assert fields["effective_temperature"] == 0.0
    assert fields["temperature_sent"] is True
    assert fields["thinking_config"] == "disabled"
    assert fields["effective_schema_mode"] == "json_schema"
    assert fields["generator_seed"] == 7

    prov = bot_provenance_payload()
    toggles = prov["config_toggles"]
    assert toggles["openai_auth"] == "adc"
    assert toggles["openai_enable_thinking"] is False
    assert toggles["generator_temperature"] == 0.0
    assert toggles["generator_seed"] == 7
    assert toggles["vertex_send_temperature"] is False

    import json

    serialized = json.dumps({"meta": meta_dec, "fields": fields, "prov": prov})
    assert "sk-super-secret-value" not in serialized
    assert "private-endpoint.example" not in serialized

    # Vertex backend metadata reflects thinking_level and vertex_send_temperature
    monkeypatch.setattr(settings, "generator_backend", "vertex")
    monkeypatch.setattr(settings, "thinking_level", "MINIMAL")
    monkeypatch.setattr(settings, "vertex_send_temperature", False)
    v_meta = effective_decoding_metadata(effective_schema_mode="vertex_schema")
    assert v_meta["temperature_sent"] is False
    assert v_meta["thinking_config"] == "MINIMAL"
    assert v_meta["effective_schema_mode"] == "vertex_schema"


