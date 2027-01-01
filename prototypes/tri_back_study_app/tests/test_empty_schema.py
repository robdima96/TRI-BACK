"""First start creates an empty study database and does not seed users."""

from __future__ import annotations

from tri_back_study_app.db.connection import init_schema
from tri_back_study_app.db import users as users_db


def test_init_schema_creates_empty_users(tmp_path, monkeypatch):
    db_path = tmp_path / "tri_back.db"
    monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", db_path)
    init_schema()
    assert db_path.is_file()
    assert users_db.list_users() == []


def test_db_connection_memoizes_and_reinitializes_if_removed(tmp_path, monkeypatch):
    import sqlite3
    from tri_back_study_app.db import connection as db_conn

    db_path = tmp_path / "memo.db"
    monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", db_path)

    schema_calls = {"n": 0}
    orig_schema_sql = db_conn._schema_sql

    def counted_schema(schema_path=None):
        schema_calls["n"] += 1
        return orig_schema_sql(schema_path)

    connect_timeouts: list[float] = []
    orig_connect = sqlite3.connect

    def spy_connect(*args, **kwargs):
        connect_timeouts.append(kwargs.get("timeout"))
        return orig_connect(*args, **kwargs)

    monkeypatch.setattr(db_conn, "_schema_sql", counted_schema)
    monkeypatch.setattr(db_conn.sqlite3, "connect", spy_connect)

    assert users_db.list_users() == []
    assert schema_calls["n"] == 1
    assert users_db.list_users() == []
    assert schema_calls["n"] == 1
    assert connect_timeouts == [15.0, 15.0]

    # Removing the file at the same path must trigger schema re-initialization.
    db_path.unlink()
    assert users_db.list_users() == []
    assert schema_calls["n"] == 2


def test_run_local_does_not_seed():
    from pathlib import Path
    import importlib.util

    run_local = Path(__file__).resolve().parents[1] / "scripts" / "run_local.py"
    text = run_local.read_text(encoding="utf-8")
    assert "seed_users" not in text
    assert "generate_roster" not in text
    spec = importlib.util.spec_from_file_location("tri-back_run_local", run_local)
    assert spec is not None
