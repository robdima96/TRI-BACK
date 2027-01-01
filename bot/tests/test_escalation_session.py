"""Escalation uses current-turn checklist only and persists top-level session flags."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.session_store import load_session

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)

client = TestClient(app)


def test_escalation_persists_top_level_flags_and_drops_on_follow_up():
    sid = "sess-escalation-followup"
    r1 = client.post(
        "/api/v1/chat",
        json={
            "session_id": sid,
            "message": "I have chest pain and cannot breathe.",
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["escalated"] is True
    assert body1["safety_reason"]

    stored1 = load_session(sid)
    assert stored1 is not None
    assert stored1["escalated"] is True
    assert stored1["safety_reason"] == body1["safety_reason"]

    r2 = client.post(
        "/api/v1/chat",
        json={
            "session_id": sid,
            "message": "Actually I feel fine now, just asking about stretching exercises.",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["escalated"] is False
    stored2 = load_session(sid)
    assert stored2 is not None
    assert stored2["escalated"] is False
    assert stored2["safety_reason"] is None
