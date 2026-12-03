from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_ready_response_shape():
    r = client.get("/ready")
    assert r.status_code in (200, 503)
    data = r.json()
    assert data.get("status") in ("ready", "not_ready")
    checks = data.get("checks", {})
    for name in ("rag", "checkpointer", "generator", "encoder", "graph"):
        assert name in checks
        assert "ok" in checks[name] and isinstance(checks[name]["ok"], bool)
        assert "detail" in checks[name]


def test_ready_hides_exception_text_when_open_api_off(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "allow_open_api", False)
    r = client.get("/ready")
    assert r.status_code in (200, 503)
    for check in r.json().get("checks", {}).values():
        assert check.get("detail") in ("ok", "error")


def test_checkpointer_uses_wal_and_readonly_probe_does_not_lock_writer():
    from app.orchestrator.checkpointing import get_checkpointer
    from app.readiness import probe_checkpointer

    saver = get_checkpointer()
    mode = saver.conn.execute("PRAGMA journal_mode;").fetchone()[0]
    busy = saver.conn.execute("PRAGMA busy_timeout;").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert int(busy) == 5000

    # Hold an active write transaction on saver.conn while /ready probes via WAL read-only URI.
    saver.conn.execute("CREATE TABLE IF NOT EXISTS _probe_test (x INT)")
    saver.conn.execute("BEGIN IMMEDIATE")
    try:
        ok, detail = probe_checkpointer()
        assert ok is True
        assert detail == "ok"
    finally:
        saver.conn.rollback()
