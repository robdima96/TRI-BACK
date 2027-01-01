import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

_REQUIRES_GRAPH = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)

client = TestClient(app)


@_REQUIRES_GRAPH
def test_chat_endpoint_returns_response():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s-001", "message": "I have low back pain for 2 weeks."},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == "s-001"
    assert payload["response"]
    assert isinstance(payload["citations"], list)
    assert payload["escalated"] is False


@_REQUIRES_GRAPH
def test_chat_endpoint_escalates_on_red_flag():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s-002", "message": "I have chest pain and cannot breathe."},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["escalated"] is True
    assert payload["safety_reason"] is not None


def test_chat_refuses_when_graph_not_ready(monkeypatch):
    monkeypatch.setattr(
        "app.main.probe_graph",
        lambda: (False, "FactorSheetError: factors CSV missing"),
    )
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s-graph", "message": "I'm a 70 year old man"},
    )
    assert response.status_code == 503
    assert "FactorSheetError" in response.json()["detail"]


def test_chat_maps_pipeline_error_to_503(monkeypatch):
    from app.main import chat_graph

    monkeypatch.setattr("app.main.probe_graph", lambda: (True, "ok"))

    def boom(*_args, **_kwargs):
        raise RuntimeError("checkpoint locked")

    monkeypatch.setattr(chat_graph, "invoke", boom)
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "s-boom", "message": "I'm a 70 year old man"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "RuntimeError: checkpoint locked"


def test_chat_endpoint_rejects_blank_session_id():
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "   ", "message": "hello"},
    )
    assert response.status_code == 400


@_REQUIRES_GRAPH
def test_lifespan_caches_probe_graph_for_chat_while_ready_probes_live(monkeypatch):
    import app.main as main_mod
    import app.readiness as readiness_mod

    monkeypatch.setattr("app.services.warmup.warmup_runtime", lambda: None)
    calls = {"startup_or_chat": 0, "ready": 0}

    def counted_main_probe():
        calls["startup_or_chat"] += 1
        return True, "ok (cached)"

    def counted_ready_probe():
        calls["ready"] += 1
        return True, "ok (live)"

    monkeypatch.setattr(main_mod, "_default_probe_graph", counted_main_probe)
    monkeypatch.setattr(main_mod, "probe_graph", counted_main_probe)
    monkeypatch.setattr(readiness_mod, "probe_graph", counted_ready_probe)

    with TestClient(app) as scoped_client:
        assert calls["startup_or_chat"] == 1
        r1 = scoped_client.post(
            "/api/v1/chat",
            json={"session_id": "s-cache-1", "message": "I have low back pain."},
        )
        r2 = scoped_client.post(
            "/api/v1/chat",
            json={"session_id": "s-cache-2", "message": "I have low back pain."},
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert calls["startup_or_chat"] == 1

        scoped_client.get("/ready")
        scoped_client.get("/ready")
        assert calls["ready"] == 2


def test_chat_rejects_invalid_disposition_mode_with_400():
    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "s-bad-mode",
            "message": "I have low back pain.",
            "disposition_mode": "not_a_real_mode",
        },
    )
    assert response.status_code == 400
    assert "unsupported TRI_BACK_DISPOSITION_MODE" in response.json()["detail"]


def test_chat_redacts_503_errors_when_open_api_disabled(monkeypatch):
    from app.main import chat_graph

    monkeypatch.setattr(settings, "bot_api_key", "secret-token")
    monkeypatch.setattr(settings, "allow_open_api", False)
    headers = {"Authorization": "Bearer secret-token"}

    monkeypatch.setattr(
        "app.main.probe_graph",
        lambda: (False, "FactorSheetError: secret internal path"),
    )
    r_graph = client.post(
        "/api/v1/chat",
        json={"session_id": "s-redact-graph", "message": "hello"},
        headers=headers,
    )
    assert r_graph.status_code == 503
    assert r_graph.json()["detail"] == "service temporarily unavailable"

    monkeypatch.setattr("app.main.probe_graph", lambda: (True, "ok"))

    def boom(*_args, **_kwargs):
        raise RuntimeError("sqlite disk path leaked")

    monkeypatch.setattr(chat_graph, "invoke", boom)
    r_boom = client.post(
        "/api/v1/chat",
        json={"session_id": "s-redact-boom", "message": "hello"},
        headers=headers,
    )
    assert r_boom.status_code == 503
    assert r_boom.json()["detail"] == "service temporarily unavailable"


def test_chat_passes_stripped_session_id_to_graph_invoke(monkeypatch):
    from app.main import chat_graph

    monkeypatch.setattr("app.main.probe_graph", lambda: (True, "ok"))
    captured: dict = {}

    def _fake_invoke(payload, config):
        captured["session_id"] = payload["session_id"]
        captured["thread_id"] = config["configurable"]["thread_id"]
        return {
            "session_id": payload["session_id"],
            "messages": payload["messages"],
            "clinical_checklist": [],
            "final_response": "How old are you?",
            "escalated": False,
            "safety_reason": None,
            "question_mode": True,
            "questions_asked": 1,
            "coverage": {"ready_for_disposition": False, "missing_slots": ["age"]},
        }

    monkeypatch.setattr(chat_graph, "invoke", _fake_invoke)
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "  s-trim-1  ", "message": "back pain"},
    )
    assert response.status_code == 200
    assert captured == {"session_id": "s-trim-1", "thread_id": "s-trim-1"}
    assert response.json()["session_id"] == "s-trim-1"

