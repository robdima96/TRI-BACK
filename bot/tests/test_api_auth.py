"""Tests for optional TRI_BACK_BOT_API_KEY on /api/v1/chat."""

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)


def test_chat_allows_when_api_key_unset(monkeypatch):
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "allow_open_api", True)
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "auth-open", "message": "I have low back pain for 2 weeks."},
    )
    assert response.status_code == 200


def test_chat_rejects_when_key_unset_and_open_api_off(monkeypatch):
    monkeypatch.setattr(settings, "bot_api_key", None)
    monkeypatch.setattr(settings, "allow_open_api", False)
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "auth-closed", "message": "hello"},
    )
    assert response.status_code == 401


def test_chat_rejects_missing_bearer_when_key_set(monkeypatch):
    monkeypatch.setattr(settings, "bot_api_key", "test-secret-key")
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "auth-deny", "message": "hello"},
    )
    assert response.status_code == 401


def test_chat_accepts_valid_bearer(monkeypatch):
    monkeypatch.setattr(settings, "bot_api_key", "test-secret-key")
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "auth-ok", "message": "I have low back pain for 2 weeks."},
        headers={"Authorization": "Bearer test-secret-key"},
    )
    assert response.status_code == 200


def test_chat_rejects_wrong_bearer(monkeypatch):
    monkeypatch.setattr(settings, "bot_api_key", "test-secret-key")
    response = client.post(
        "/api/v1/chat",
        json={"session_id": "auth-bad", "message": "hello"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401


def test_rate_limit_prunes_expired_empty_keys(monkeypatch):
    from starlette.requests import Request

    from app.services.public_host import api_auth

    monkeypatch.setattr(settings, "chat_rate_limit", 5)
    monkeypatch.setattr(settings, "chat_rate_window_sec", 60.0)
    api_auth._session_hits.clear()
    api_auth._ip_hits.clear()

    clock = {"now": 100.0}
    monkeypatch.setattr(api_auth.time, "monotonic", lambda: clock["now"])

    def _make_req(ip: str) -> Request:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/chat",
            "headers": [],
            "client": (ip, 12345),
        }
        return Request(scope)

    api_auth.enforce_chat_rate_limit(_make_req("10.0.0.1"), "stale_sess")
    assert "stale_sess" in api_auth._session_hits
    assert "10.0.0.1" in api_auth._ip_hits

    # Advance past window; next request from another session/IP prunes and deletes empty keys.
    clock["now"] = 200.0
    api_auth.enforce_chat_rate_limit(_make_req("10.0.0.2"), "active_sess")
    assert "stale_sess" not in api_auth._session_hits
    assert "10.0.0.1" not in api_auth._ip_hits
    assert list(api_auth._session_hits.keys()) == ["active_sess"]
    assert list(api_auth._ip_hits.keys()) == ["10.0.0.2"]
