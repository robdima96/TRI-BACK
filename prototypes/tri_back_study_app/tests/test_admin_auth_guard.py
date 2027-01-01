"""Admin dashboard route authorization guard tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tri_back_study_app.auth.passwords import hash_password
from tri_back_study_app.db import login_events as login_db
from tri_back_study_app.db import users as users_db
from tri_back_study_app.db.auth_tokens import create_token
from tri_back_study_app.db.connection import init_schema
from tri_back_study_app.pages.admin import AdminState
from tri_back_study_app.session_store import init_session
from tri_back_study_app.state.auth_state import AuthState


@pytest.fixture()
def isolated_env(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "study.db"
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", db_path)
    monkeypatch.setattr("tri_back_study_app.config.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("tri_back_study_app.session_store.SESSIONS_DIR", sessions_dir)
    init_schema()
    users_db.insert_user("425", hash_password("secretpass12"), 2)
    login_db.record_login_event(
        study_id="425",
        role="participant",
        session_id="425_1",
        group_id=2,
        login_at="2026-09-23T12:00:00-07:00",
    )
    init_session(
        "admin_2",
        study_id="admin",
        role="admin",
        group_id=1,
        login_count=2,
        login_at="2026-09-23T12:05:00-07:00",
    )
    init_session(
        "425_1",
        study_id="425",
        role="participant",
        group_id=2,
        login_count=1,
        login_at="2026-09-23T12:00:00-07:00",
    )
    return tmp_path


def _is_redirect_to_root(event) -> bool:
    if event is None or not hasattr(event, "handler"):
        return False
    if getattr(event.handler.fn, "__qualname__", "") != "_redirect":
        return False
    for k, v in getattr(event, "args", ()):
        if getattr(k, "_js_expr", "") == "path":
            return getattr(v, "_js_expr", "") == '"/"'
    return False


def _make_admin_state(auth: AuthState) -> AdminState:
    state = AdminState(_reflex_internal_init=True)
    state.users_json = '[{"stale": true}]'
    state.logins_json = '[{"stale": true}]'
    state.sessions_json = '[{"stale": true}]'
    state.group_summary = "Arm 1: 99"
    state.selected_session_json = '{"stale": true}'

    async def fake_get_state(cls):
        assert cls is AuthState
        return auth

    object.__setattr__(state, "get_state", fake_get_state)
    return state


def test_load_data_blocks_unauthenticated_and_redirects(isolated_env, monkeypatch):
    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.users_db.list_users",
        lambda: (_ for _ in ()).throw(AssertionError("list_users must not run")),
    )
    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.login_db.list_login_events",
        lambda: (_ for _ in ()).throw(AssertionError("list_login_events must not run")),
    )
    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.sessions_for_current_admin",
        lambda _sid: (_ for _ in ()).throw(
            AssertionError("sessions_for_current_admin must not run")
        ),
    )

    auth = AuthState(_reflex_internal_init=True)
    admin = _make_admin_state(auth)

    result = asyncio.run(AdminState.load_data.fn(admin))
    assert _is_redirect_to_root(result)
    assert admin.users_json == "[]"
    assert admin.logins_json == "[]"
    assert admin.sessions_json == "[]"
    assert admin.group_summary == ""
    assert admin.selected_session_json == ""


def test_load_data_blocks_participant_and_redirects(isolated_env, monkeypatch):
    token = create_token(study_id="425", role="participant", session_file_id="425_1")
    auth = AuthState(_reflex_internal_init=True)
    auth.auth_token = token

    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.users_db.list_users",
        lambda: (_ for _ in ()).throw(AssertionError("list_users must not run")),
    )
    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.login_db.list_login_events",
        lambda: (_ for _ in ()).throw(AssertionError("list_login_events must not run")),
    )
    monkeypatch.setattr(
        "tri_back_study_app.pages.admin.sessions_for_current_admin",
        lambda _sid: (_ for _ in ()).throw(
            AssertionError("sessions_for_current_admin must not run")
        ),
    )

    admin = _make_admin_state(auth)
    result = asyncio.run(AdminState.load_data.fn(admin))
    assert _is_redirect_to_root(result)
    assert admin.users_json == "[]"
    assert admin.logins_json == "[]"
    assert admin.sessions_json == "[]"
    assert admin.group_summary == ""
    assert admin.selected_session_json == ""


def test_load_data_allows_authenticated_admin_own_session_only(isolated_env):
    token = create_token(study_id="admin", role="admin", session_file_id="admin_2")
    auth = AuthState(_reflex_internal_init=True)
    auth.auth_token = token
    admin = _make_admin_state(auth)

    result = asyncio.run(AdminState.load_data.fn(admin))
    assert result is None
    users = json.loads(admin.users_json)
    assert [u["study_id"] for u in users] == ["425"]
    logins = json.loads(admin.logins_json)
    assert len(logins) == 1
    assert admin.group_summary == "Arm 2: 1"
    sessions = json.loads(admin.sessions_json)
    assert [s["session_id"] for s in sessions] == ["admin_2"]
    selected = json.loads(admin.selected_session_json)
    assert selected["session_id"] == "admin_2"
