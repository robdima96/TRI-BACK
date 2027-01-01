"""Authentication state shared across pages."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import reflex as rx

from tri_back_study_app.adapters.http_client import ping_bot_ready
from tri_back_study_app.auth.hydrate import (
    auth_fields_from_token,
    memory_identity_pending_cookie,
)
from tri_back_study_app.auth.logout import (
    LOGOUT_CONFIRM_TIMEOUT_SEC,
    should_complete_logout,
    should_disarm_logout,
    stamp_session_json,
)
from tri_back_study_app.auth.session import login_admin, login_participant
from tri_back_study_app.config import (
    LOGIN_RATE_LIMIT,
    LOGIN_RATE_WINDOW_SEC,
    PUBLIC_ACCESS,
    SESSION_COOKIE_MAX_AGE,
)
from tri_back_study_app.db.auth_tokens import create_token, get_valid_token, revoke_token
from tri_back_study_app.session_store import init_session

_LOGIN_ATTEMPTS_LOCK = threading.Lock()
_LOGIN_FAILED_ATTEMPTS: dict[str, list[float]] = {}


def _rate_limit_key(identifier: str) -> str:
    return (identifier or "").strip().casefold() or "__anonymous__"


def _prune_attempts_locked(key: str, now: float) -> list[float]:
    window_start = now - LOGIN_RATE_WINDOW_SEC
    attempts = [t for t in _LOGIN_FAILED_ATTEMPTS.get(key, ()) if t >= window_start]
    if attempts:
        _LOGIN_FAILED_ATTEMPTS[key] = attempts
    else:
        _LOGIN_FAILED_ATTEMPTS.pop(key, None)
    return attempts


def _is_rate_limited(identifier: str, *, now: float | None = None) -> bool:
    key = _rate_limit_key(identifier)
    ts = time.monotonic() if now is None else now
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = _prune_attempts_locked(key, ts)
        return len(attempts) >= LOGIN_RATE_LIMIT


def _record_failed_attempt(identifier: str, *, now: float | None = None) -> int:
    key = _rate_limit_key(identifier)
    ts = time.monotonic() if now is None else now
    with _LOGIN_ATTEMPTS_LOCK:
        if len(_LOGIN_FAILED_ATTEMPTS) > 1000:
            window_start = ts - LOGIN_RATE_WINDOW_SEC
            stale = [
                k
                for k, vals in _LOGIN_FAILED_ATTEMPTS.items()
                if not any(t >= window_start for t in vals)
            ]
            for k in stale:
                _LOGIN_FAILED_ATTEMPTS.pop(k, None)
        attempts = _prune_attempts_locked(key, ts)
        attempts.append(ts)
        _LOGIN_FAILED_ATTEMPTS[key] = attempts
        return len(attempts)


def _reset_failed_attempts(identifier: str | None = None) -> None:
    with _LOGIN_ATTEMPTS_LOCK:
        if identifier is None:
            _LOGIN_FAILED_ATTEMPTS.clear()
        else:
            _LOGIN_FAILED_ATTEMPTS.pop(_rate_limit_key(identifier), None)


class AuthState(rx.State):
    admin_selected_arm: int = 1
    auth_token: str = rx.Cookie(
        name="tri_back_sid",
        path="/",
        max_age=SESSION_COOKIE_MAX_AGE,
        secure=True if PUBLIC_ACCESS else None,
        same_site="lax",
    )
    login_error: str = ""
    logout_confirming: bool = False
    _logout_arm_id: int = 0
    _is_authenticated: bool = False
    _study_id: str = ""
    _role: str = ""
    _group_id: int = 1
    _session_file_id: str = ""
    _login_count: int = 0
    _login_at: str = ""

    @rx.var
    def is_authenticated(self) -> bool:
        return bool(self._is_authenticated)

    @rx.var
    def study_id(self) -> str:
        return self._study_id

    @rx.var
    def role(self) -> str:
        return self._role

    @rx.var
    def group_id(self) -> int:
        return int(self._group_id or 1)

    @rx.var
    def session_id(self) -> str:
        """Session file id for display. Never the cookie token."""
        return self._session_file_id

    @rx.var
    def login_count(self) -> int:
        return int(self._login_count or 0)

    @rx.var
    def login_at(self) -> str:
        return self._login_at

    def _file_id(self) -> str:
        return (self._session_file_id or "").strip()

    def _apply_token_fields(self, fields: dict) -> None:
        self._is_authenticated = True
        self._study_id = str(fields.get("study_id") or "")
        self._role = str(fields.get("role") or "")
        self._group_id = int(fields.get("group_id") or 1)
        self._session_file_id = str(fields.get("session_id") or "")
        self._login_count = int(fields.get("login_count") or 0)
        self._login_at = str(fields.get("login_at") or "")

    def _hydrate_from_token(self) -> bool:
        fields = auth_fields_from_token(self.auth_token)
        if not fields:
            self._clear_identity()
            return False
        self._apply_token_fields(fields)
        return True

    def _ensure_authenticated(self) -> bool:
        row = get_valid_token(self.auth_token)
        if row:
            return self._hydrate_from_token()
        if memory_identity_pending_cookie(
            is_authenticated=self._is_authenticated,
            session_file_id=self._session_file_id,
        ):
            return True
        self._clear_identity()
        return False

    def _clear_identity(self) -> None:
        self._is_authenticated = False
        self._study_id = ""
        self._role = ""
        self._group_id = 1
        self._session_file_id = ""
        self._login_count = 0
        self._login_at = ""

    @rx.event
    def require_login(self):
        if not self._ensure_authenticated():
            return rx.redirect("/")

    @rx.event
    def require_admin(self):
        if not self._ensure_authenticated() or self._role != "admin":
            return rx.redirect("/")

    def _rate_limited(self, identifier: str = "") -> bool:
        return _is_rate_limited(identifier)

    @rx.event(background=True)
    async def ping_bot_warmup(self):
        """Fire-and-forget wake of the bot service (graph / Vertex lifespan)."""
        await ping_bot_ready()

    @rx.event
    async def login_participant_submit(self, form_data: dict):
        study_id = (form_data.get("study_id") or "").strip()
        password = form_data.get("password") or ""
        if self._rate_limited(study_id):
            self.login_error = "Too many attempts. Please wait and try again."
            return
        result = login_participant(study_id, password)
        if not result.ok:
            _record_failed_attempt(study_id)
            self.login_error = result.error or "Invalid credentials"
            return
        _reset_failed_attempts(study_id)
        self._apply_login(result)
        from tri_back_study_app.state.chat_state import ChatState

        return [
            AuthState.ping_bot_warmup,
            ChatState.mount_chat(False),
            rx.redirect("/chat"),
        ]

    @rx.event
    async def login_admin_submit(self, form_data: dict):
        username = (form_data.get("username") or "").strip()
        password = form_data.get("password") or ""
        if self._rate_limited(username):
            self.login_error = "Too many attempts. Please wait and try again."
            return
        arm_raw = form_data.get("arm") or str(self.admin_selected_arm)
        try:
            selected_arm = int(arm_raw)
        except ValueError:
            selected_arm = self.admin_selected_arm
        result = login_admin(username, password, selected_arm)
        if not result.ok:
            _record_failed_attempt(username)
            self.login_error = result.error or "Invalid credentials"
            return
        _reset_failed_attempts(username)
        self.admin_selected_arm = selected_arm
        self._apply_login(result)
        from tri_back_study_app.state.chat_state import ChatState

        return [
            AuthState.ping_bot_warmup,
            ChatState.mount_chat(False),
            rx.redirect("/chat"),
        ]

    def _apply_login(self, result) -> None:
        file_id = result.session_id or ""
        init_session(
            file_id,
            study_id=result.study_id or "",
            role=result.role or "",
            group_id=int(result.group_id or 1),
            login_count=int(result.login_count or 1),
            login_at=result.login_at or "",
        )
        token = create_token(
            study_id=result.study_id or "",
            role=result.role or "",
            session_file_id=file_id,
        )
        self.auth_token = token
        self._apply_token_fields(
            {
                "study_id": result.study_id or "",
                "role": result.role or "",
                "group_id": int(result.group_id or 1),
                "session_id": file_id,
                "login_count": int(result.login_count or 1),
                "login_at": result.login_at or "",
            }
        )
        self.login_error = ""
        self.logout_confirming = False
        self._logout_arm_id = 0

    def _end_session(self) -> None:
        """Revoke the cookie token and stamp the session file."""
        file_id = self._file_id()
        try:
            stamp_session_json(file_id)
        except OSError:
            logging.getLogger(__name__).warning(
                "logout session stamp failed session=%s",
                file_id,
                exc_info=True,
            )
        revoke_token(self.auth_token)
        self.auth_token = ""
        self._clear_identity()
        self.login_error = ""
        self.logout_confirming = False
        self._logout_arm_id = 0

    def _arm_logout_confirm(self) -> int:
        self.logout_confirming = True
        self._logout_arm_id += 1
        return self._logout_arm_id

    @rx.event(background=True)
    async def disarm_logout_confirm(self, arm_id: int):
        """Restore the idle Logout button if the confirm click never comes."""
        await asyncio.sleep(float(LOGOUT_CONFIRM_TIMEOUT_SEC))
        async with self:
            if should_disarm_logout(self.logout_confirming, self._logout_arm_id, arm_id):
                self.logout_confirming = False

    @rx.event
    def request_logout(self):
        """First click arms; second click ends the session with no delay."""
        if not should_complete_logout(self.logout_confirming):
            arm_id = self._arm_logout_confirm()
            return AuthState.disarm_logout_confirm(arm_id)
        self._end_session()
        return rx.redirect("/")

    @rx.event
    def logout(self):
        """Immediate teardown (same as the confirmed second click)."""
        self._end_session()
        return rx.redirect("/")
