"""GCS FUSE OSError resilience and loading-state cleanup tests."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from tri_back_study_app.adapters.base import ChatTurnResult
from tri_back_study_app.db.auth_tokens import create_token, get_valid_token
from tri_back_study_app.db.connection import init_schema
from tri_back_study_app.session_store import init_session
from tri_back_study_app.state.auth_state import AuthState
from tri_back_study_app.state.chat_state import ChatState


@pytest.fixture()
def isolated_env(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "study.db"
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr("tri_back_study_app.config.STUDY_DB_PATH", db_path)
    monkeypatch.setattr("tri_back_study_app.config.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("tri_back_study_app.session_store.SESSIONS_DIR", sessions_dir)
    init_schema()
    init_session(
        "admin_1",
        study_id="admin",
        role="admin",
        group_id=1,
        login_count=1,
        login_at="2026-09-23T12:00:00-07:00",
    )
    token = create_token(study_id="admin", role="admin", session_file_id="admin_1")
    return token


class _DummyAsyncSelf:
    """Allows invoking @rx.event(background=True) functions that do `async with self:`."""

    def __init__(self, state):
        self._state = state

    def __getattr__(self, name):
        return getattr(self._state, name)

    def __setattr__(self, name, value):
        if name == "_state":
            object.__setattr__(self, name, value)
        else:
            setattr(self._state, name, value)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def test_send_message_survives_save_session_oserror_and_clears_loading(
    isolated_env, monkeypatch, caplog
):
    token = isolated_env
    chat = ChatState(_reflex_internal_init=True)
    chat.auth_token = token
    chat.draft = "My lower back hurts."

    class _FakeAdapter:
        async def send_message(self, session_id: str, message: str) -> ChatTurnResult:
            return ChatTurnResult(session_id=session_id, response="How old are you?")

    monkeypatch.setattr(
        "tri_back_study_app.state.chat_state.get_presentation_adapter",
        lambda _gid: _FakeAdapter(),
    )
    monkeypatch.setattr(
        "tri_back_study_app.state.chat_state.save_session",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("GCS FUSE stale handle")),
    )

    wrapped = _DummyAsyncSelf(chat)
    with caplog.at_level(logging.WARNING):
        asyncio.run(ChatState.send_message.fn(wrapped))

    assert chat.loading is False
    assert len(chat.messages) == 2
    assert chat.messages[-1]["content"] == "How old are you?"
    assert "turn overlay save failed" in caplog.text


def test_persist_messages_survives_oserror(isolated_env, monkeypatch, caplog):
    token = isolated_env
    chat = ChatState(_reflex_internal_init=True)
    chat.auth_token = token
    assert chat._ensure_authenticated() is True

    monkeypatch.setattr(
        "tri_back_study_app.state.chat_state.save_session",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("read-only FUSE mount")),
    )
    with caplog.at_level(logging.WARNING):
        chat._persist_messages()
    assert "message overlay save failed" in caplog.text


def test_end_session_revokes_token_even_when_stamp_raises_oserror(
    isolated_env, monkeypatch, caplog
):
    token = isolated_env
    auth = AuthState(_reflex_internal_init=True)
    auth.auth_token = token
    assert auth._ensure_authenticated() is True

    monkeypatch.setattr(
        "tri_back_study_app.state.auth_state.stamp_session_json",
        lambda _sid: (_ for _ in ()).throw(OSError("GCS FUSE EIO")),
    )
    with caplog.at_level(logging.WARNING):
        auth._end_session()

    assert get_valid_token(token) is None
    assert auth.auth_token == ""
    assert auth.is_authenticated is False
    assert "logout session stamp failed" in caplog.text
