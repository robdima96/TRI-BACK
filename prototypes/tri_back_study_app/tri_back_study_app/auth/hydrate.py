"""Restore auth fields from a server-side token, then the session file."""

from __future__ import annotations

from typing import Any

from tri_back_study_app.db.auth_tokens import get_valid_token
from tri_back_study_app.session_store import load_session


def memory_identity_pending_cookie(
    *,
    is_authenticated: bool,
    session_file_id: str,
) -> bool:
    """True when this socket already logged in but the Cookie has not round-tripped.

    Reflex Cookie vars are client-owned. ``_apply_login`` sets in-memory identity
    and queues the cookie; the next event (``mount_chat``) often still sees an
    empty cookie. Treating that as logout wipes the login and bounces to ``/``.
    """
    return bool(is_authenticated) and bool((session_file_id or "").strip())


def auth_fields_from_token(token: str) -> dict[str, Any] | None:
    """Resolve a cookie token to study fields. Never treats the token as a file id."""
    row = get_valid_token(token)
    if not row:
        return None
    file_id = str(row["session_file_id"] or "").strip()
    if not file_id:
        return None
    data = load_session(file_id) or {}
    return {
        "is_authenticated": True,
        "study_id": str(data.get("study_id") or row["study_id"] or ""),
        "role": str(data.get("role") or row["role"] or ""),
        "group_id": int(data.get("group_id") or 1),
        "session_id": file_id,
        "login_count": int(data.get("login_count") or 0),
        "login_at": str(data.get("login_at") or ""),
    }
