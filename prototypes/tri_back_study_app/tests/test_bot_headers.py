"""Cloud Run identity token + API key header layout and 50-min TTL cache."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from tri_back_study_app.adapters import http_client
from tri_back_study_app.adapters.http_client import (
    async_bot_headers,
    async_fetch_cloud_run_identity_token,
    bot_headers,
    clear_identity_token_cache,
    fetch_cloud_run_identity_token,
)


def test_local_api_key_only():
    with patch(
        "tri_back_study_app.adapters.http_client.fetch_cloud_run_identity_token",
        return_value=None,
    ):
        headers = bot_headers(api_key="secret", base_url="http://127.0.0.1:8001")
    assert headers == {"Authorization": "Bearer secret"}


def test_hosted_api_key_plus_identity():
    with patch(
        "tri_back_study_app.adapters.http_client.fetch_cloud_run_identity_token",
        return_value="ya29.id-token",
    ) as fetch:
        headers = bot_headers(
            api_key="secret",
            base_url="https://tri-back-PLACEHOLDER-uc.a.run.app",
        )
    fetch.assert_called_once()
    assert headers["Authorization"] == "Bearer secret"
    assert headers["X-Serverless-Authorization"] == "Bearer ya29.id-token"


def test_hosted_identity_only_when_no_api_key():
    with patch(
        "tri_back_study_app.adapters.http_client.fetch_cloud_run_identity_token",
        return_value="ya29.id-token",
    ):
        headers = bot_headers(
            api_key="",
            base_url="https://tri-back-PLACEHOLDER-uc.a.run.app",
        )
    assert headers == {"Authorization": "Bearer ya29.id-token"}


def test_cloud_run_identity_token_50_min_ttl_cache(monkeypatch):
    clear_identity_token_cache()
    clock = {"now": 1000.0}
    monkeypatch.setattr(http_client.time, "monotonic", lambda: clock["now"])

    tokens = iter(["ya29.first", "ya29.second"])
    calls = {"sync": 0}

    def fake_get(*_args, **_kwargs):
        calls["sync"] += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.text = next(tokens)
        return resp

    monkeypatch.setattr(http_client.httpx, "get", fake_get)
    audience = "https://tri-back-PLACEHOLDER-uc.a.run.app/"

    assert fetch_cloud_run_identity_token(audience) == "ya29.first"
    assert calls["sync"] == 1

    # Still within 50-minute (3000s) TTL -> served from cache without hitting metadata.
    clock["now"] = 1000.0 + 2999.0
    assert fetch_cloud_run_identity_token(audience) == "ya29.first"
    assert calls["sync"] == 1

    # Past 50-minute TTL -> refreshes from metadata.
    clock["now"] = 1000.0 + 3001.0
    assert fetch_cloud_run_identity_token(audience) == "ya29.second"
    assert calls["sync"] == 2
    clear_identity_token_cache()


def test_async_cloud_run_token_fetches_via_async_client_and_caches(monkeypatch):
    clear_identity_token_cache()
    clock = {"now": 500.0}
    monkeypatch.setattr(http_client.time, "monotonic", lambda: clock["now"])

    resp1 = MagicMock(status_code=200, text="ya29.async-1")
    resp2 = MagicMock(status_code=200, text="ya29.async-2")
    client = AsyncMock()
    client.get = AsyncMock(side_effect=[resp1, resp2])

    audience = "https://tri-back-PLACEHOLDER-uc.a.run.app"
    with (
        patch.object(http_client.httpx, "AsyncClient", return_value=client),
        patch.object(http_client.httpx, "get", side_effect=AssertionError("sync get called")),
    ):
        headers_1 = asyncio.run(async_bot_headers(api_key="secret", base_url=audience))
        clock["now"] = 500.0 + 1200.0
        headers_2 = asyncio.run(async_bot_headers(api_key="secret", base_url=audience))
        assert client.get.await_count == 1
        assert headers_1["X-Serverless-Authorization"] == "Bearer ya29.async-1"
        assert headers_2["X-Serverless-Authorization"] == "Bearer ya29.async-1"

        clock["now"] = 500.0 + 3005.0
        tok = asyncio.run(async_fetch_cloud_run_identity_token(audience))
        assert tok == "ya29.async-2"
        assert client.get.await_count == 2
    clear_identity_token_cache()
