"""Load ``Evaluation/.env`` once, before anything reads the environment.

A relative ``GOOGLE_APPLICATION_CREDENTIALS`` is taken from this folder, so a
key file saved next to ``.env`` works however the app was started.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE / ".env"
DEFAULT_BOT_URL = "http://127.0.0.1:8001"

_loaded = False


def load_env() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    if ENV_FILE.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError:
            pass
        else:
            # Blank lines from .env.example must not shadow bot/.env or break Google auth.
            for name, value in dotenv_values(ENV_FILE).items():
                value = (value or "").strip()
                if value and not (os.environ.get(name) or "").strip():
                    os.environ[name] = value
    key = (os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
    if not key:
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    elif not Path(key).is_absolute():
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str((HERE / key).resolve())


def env_bot_url() -> str:
    """``TRI_BACK_BOT_URL`` from the environment or ``.env``, or empty."""
    load_env()
    return (os.environ.get("TRI_BACK_BOT_URL") or "").strip().rstrip("/")


def default_bot_url() -> str:
    return env_bot_url() or DEFAULT_BOT_URL
