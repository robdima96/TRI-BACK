"""Login logging tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from tri_back_study_app.auth.passwords import hash_password
from tri_back_study_app.auth.session import login_participant
from tri_back_study_app.config import STUDY_DB_PATH
from tri_back_study_app.db import login_events as login_db
from tri_back_study_app.db import users as users_db
from tri_back_study_app.db.connection import init_schema


@pytest.fixture()
def temp_db(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", db_path)
        init_schema()
        users_db.insert_user("425", hash_password("secretpass12"), 2)
        yield db_path


def test_login_records_event_and_increments_count(temp_db):
    result = login_participant("425", "secretpass12")
    assert result.ok
    assert result.session_id == "425_1"
    assert result.login_count == 1
    user = users_db.get_user_by_study_id("425")
    assert user["login_count"] == 1
    events = login_db.list_login_events()
    assert len(events) == 1
    assert events[0]["study_id"] == "425"
    assert events[0]["session_id"] == "425_1"
    assert events[0]["group_id"] == 2

    result2 = login_participant("425", "secretpass12")
    assert result2.session_id == "425_2"
    assert result2.login_count == 2


def test_login_participant_normalizes_whitespace_study_id(temp_db):
    result = login_participant("  425  ", "secretpass12")
    assert result.ok
    assert result.study_id == "425"
    assert result.session_id == "425_1"
    assert result.login_count == 1
    events = login_db.list_login_events()
    assert len(events) == 1
    assert events[0]["study_id"] == "425"


def test_login_rate_limit_is_shared_module_level_sliding_window(monkeypatch):
    from tri_back_study_app.config import LOGIN_RATE_LIMIT, LOGIN_RATE_WINDOW_SEC
    from tri_back_study_app.state import auth_state
    from tri_back_study_app.state.auth_state import (
        AuthState,
        _is_rate_limited,
        _record_failed_attempt,
        _reset_failed_attempts,
    )

    clock = {"now": 1000.0}
    monkeypatch.setattr(auth_state.time, "monotonic", lambda: clock["now"])
    _reset_failed_attempts()
    try:
        for i in range(LOGIN_RATE_LIMIT):
            clock["now"] = 1000.0 + i
            assert not _is_rate_limited(" 425 ")
            _record_failed_attempt("425")

        clock["now"] = 1000.0 + LOGIN_RATE_LIMIT
        # Shared across distinct AuthState instances and whitespace/case variants.
        s1 = AuthState(_reflex_internal_init=True)
        s2 = AuthState(_reflex_internal_init=True)
        assert s1 is not s2
        assert s1._rate_limited("  425  ") is True
        assert s2._rate_limited("425") is True
        assert s2._rate_limited("999") is False
        # Window slides cleanly after LOGIN_RATE_WINDOW_SEC.
        clock["now"] = 1000.0 + LOGIN_RATE_LIMIT + LOGIN_RATE_WINDOW_SEC + 1.0
        assert s1._rate_limited("425") is False
    finally:
        _reset_failed_attempts()
