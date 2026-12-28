"""Auth hydration from server-side tokens and session snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest

from tri_back_study_app.auth.hydrate import (
    auth_fields_from_token,
    memory_identity_pending_cookie,
)
from tri_back_study_app.db.auth_tokens import create_token
from tri_back_study_app.session_store import init_session


@pytest.fixture()
def isolated(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", tmp_path / "tri_back.db")
    monkeypatch.setattr("tri_back_study_app.session_store.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("tri_back_study_app.config.SESSIONS_DIR", tmp_path)
    return tmp_path


def test_auth_fields_from_token(isolated: Path):
    init_session(
        "admin_1",
        study_id="admin",
        role="admin",
        group_id=3,
        login_count=1,
        login_at="2026-07-03T18:00:00-07:00",
    )
    token = create_token(study_id="admin", role="admin", session_file_id="admin_1")
    fields = auth_fields_from_token(token)
    assert fields is not None
    assert fields["is_authenticated"] is True
    assert fields["study_id"] == "admin"
    assert fields["role"] == "admin"
    assert fields["group_id"] == 3
    assert fields["session_id"] == "admin_1"


def test_auth_fields_missing_token(isolated: Path):
    assert auth_fields_from_token("") is None
    assert auth_fields_from_token("missing_1") is None


def test_memory_identity_pending_cookie():
    assert memory_identity_pending_cookie(
        is_authenticated=True, session_file_id="admin_57"
    )
    assert not memory_identity_pending_cookie(
        is_authenticated=True, session_file_id=""
    )
    assert not memory_identity_pending_cookie(
        is_authenticated=False, session_file_id="admin_57"
    )
    assert not memory_identity_pending_cookie(
        is_authenticated=False, session_file_id=""
    )
