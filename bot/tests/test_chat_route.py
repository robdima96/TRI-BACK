from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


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
