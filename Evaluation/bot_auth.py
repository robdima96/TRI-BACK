"""Same bot credentials the study app sends on chat calls.

The key comes from the process environment or from ``Evaluation/.env``
(``TRI_BACK_BOT_API_KEY``). Header construction is the study app's
``bot_headers``: Bearer key, and a Cloud Run identity token when the bot URL
is hosted.

Off Google Cloud there is no metadata server. A service-account key in
``GOOGLE_APPLICATION_CREDENTIALS`` mints the identity token instead, so a laptop
can reach the private bot. That account needs Cloud Run Invoker on the bot.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from eval_env import default_bot_url, load_env

_APP = Path(__file__).resolve().parent
_REPO = _APP.parent
_STUDY = _REPO / "prototypes" / "tri_back_study_app"

# Google ID tokens last an hour. Refresh well before that.
_TOKEN_TTL_SECONDS = 45 * 60
_token_lock = threading.Lock()
_token_cache: dict[str, tuple[str, float]] = {}


def bot_api_key() -> str:
    """Shared secret for ``Authorization: Bearer``, or empty when unset."""
    load_env()
    return (os.environ.get("TRI_BACK_BOT_API_KEY") or "").strip()


def key_file_identity_token(audience: str) -> str | None:
    """ID token for a private Cloud Run URL from the service-account key, or None."""
    load_env()
    audience = (audience or "").strip().rstrip("/")
    if not audience.startswith("https://") or not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return None
    now = time.monotonic()
    with _token_lock:
        cached = _token_cache.get(audience)
        if cached and cached[1] > now:
            return cached[0]
    try:
        from google.auth.transport.requests import Request
        from google.oauth2 import id_token

        token = id_token.fetch_id_token(Request(), audience)
    except Exception:  # noqa: BLE001 — no key, wrong key type, or offline: send the API key alone
        return None
    if not token:
        return None
    with _token_lock:
        _token_cache[audience] = (token, now + _TOKEN_TTL_SECONDS)
    return token


def chat_headers(base_url: str | None = None) -> dict[str, str]:
    """Headers for ``POST /api/v1/chat``, matching the study app."""
    key = bot_api_key()
    url = (base_url or default_bot_url()).rstrip("/")
    headers = {"Content-Type": "application/json"}
    if str(_STUDY) not in sys.path:
        sys.path.insert(0, str(_STUDY))
    try:
        from tri_back_study_app.adapters.http_client import bot_headers

        headers.update(bot_headers(api_key=key, base_url=url))
    except Exception:
        if key:
            headers["Authorization"] = f"Bearer {key}"
    has_identity = "X-Serverless-Authorization" in headers or (
        not key and "Authorization" in headers
    )
    if not has_identity:
        token = key_file_identity_token(url)
        if token and key:
            headers["X-Serverless-Authorization"] = f"Bearer {token}"
        elif token:
            headers["Authorization"] = f"Bearer {token}"
    return headers
