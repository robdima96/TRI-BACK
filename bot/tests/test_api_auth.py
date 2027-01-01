"""Tests for optional TRI_BACK_BOT_API_KEY on /api/v1/chat."""

from concurrent.futures import ThreadPoolExecutor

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


@_REQUIRES_GRAPH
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


def test_rate_limit_is_thread_safe_under_concurrent_pruning(monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    from app.services.public_host import api_auth

    monkeypatch.setattr(settings, "chat_rate_limit", 5)
    monkeypatch.setattr(settings, "chat_rate_window_sec", 60.0)
    with api_auth._RATE_LIMIT_LOCK:
        api_auth._session_hits.clear()
        api_auth._ip_hits.clear()

    def _make_req(ip: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/v1/chat",
                "headers": [],
                "client": (ip, 12345),
            }
        )

    # Seed expired entries so concurrent calls actively prune and mutate the dicts.
    stale_ts = api_auth.time.monotonic() - 120.0
    with api_auth._RATE_LIMIT_LOCK:
        for i in range(25):
            api_auth._session_hits[f"stale_{i}"].append(stale_ts)
            api_auth._ip_hits[f"10.1.0.{i}"].append(stale_ts)

    def _worker(idx: int) -> str:
        try:
            api_auth.enforce_chat_rate_limit(_make_req("10.2.0.1"), "shared_sess")
            return "ok"
        except HTTPException as exc:
            return f"http_{exc.status_code}"

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(_worker, range(12)))

    assert outcomes.count("ok") == 5
    assert outcomes.count("http_429") == 7
    with api_auth._RATE_LIMIT_LOCK:
        assert not any(k.startswith("stale_") for k in api_auth._session_hits)
        assert not any(k.startswith("10.1.0.") for k in api_auth._ip_hits)


def test_ip_rate_limit_429_does_not_burn_session_quota(monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    from app.services.public_host import api_auth

    monkeypatch.setattr(settings, "chat_rate_limit", 2)
    monkeypatch.setattr(settings, "chat_rate_window_sec", 60.0)
    with api_auth._RATE_LIMIT_LOCK:
        api_auth._session_hits.clear()
        api_auth._ip_hits.clear()

    clock = {"now": 500.0}
    monkeypatch.setattr(api_auth.time, "monotonic", lambda: clock["now"])

    def _make_req(ip: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/v1/chat",
                "headers": [],
                "client": (ip, 12345),
            }
        )

    # Exhaust the IP bucket (3 * limit = 6) using other sessions.
    for i in range(6):
        api_auth.enforce_chat_rate_limit(_make_req("10.9.0.1"), f"other_{i // 2}")

    # A fresh session hitting the saturated IP must get 429 without consuming session quota.
    with pytest.raises(HTTPException) as exc_info:
        api_auth.enforce_chat_rate_limit(_make_req("10.9.0.1"), "fresh_sess")
    assert exc_info.value.status_code == 429
    assert "client" in exc_info.value.detail
    with api_auth._RATE_LIMIT_LOCK:
        assert "fresh_sess" not in api_auth._session_hits
        assert len(api_auth._ip_hits["10.9.0.1"]) == 6

    # Same session from another IP still has its full quota (2 requests).
    api_auth.enforce_chat_rate_limit(_make_req("10.9.0.2"), "fresh_sess")
    api_auth.enforce_chat_rate_limit(_make_req("10.9.0.2"), "fresh_sess")
    with api_auth._RATE_LIMIT_LOCK:
        assert len(api_auth._session_hits["fresh_sess"]) == 2


