"""Vertex AI authentication via Application Default Credentials.

Locally: prefer user ADC from ``gcloud auth application-default login``.
On Cloud Run / GCE: metadata-server credentials from ``google.auth.default()``.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

_ADC_WIN: Path | None = (
    Path(os.environ["APPDATA"]) / "gcloud" / "application_default_credentials.json"
    if os.environ.get("APPDATA")
    else None
)
_ADC_UNIX = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
_CLOUD_PLATFORM_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/cloud-platform",
)

_ADC_TOKEN_LOCK = threading.Lock()
_cached_adc_credentials: Any = None


def clear_adc_token_cache() -> None:
    """Drop cached ADC credentials (primarily for unit tests)."""
    global _cached_adc_credentials
    with _ADC_TOKEN_LOCK:
        _cached_adc_credentials = None


def mint_adc_bearer_token(*, force_refresh: bool = False) -> str:
    """Mint (or return cached valid) Google Cloud OAuth2 bearer token via ADC.

    Uses ``google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])``
    and refreshes credentials only when ``force_refresh`` is True, no token is
    present, or credentials are invalid/expired.
    """
    global _cached_adc_credentials
    try:
        import google.auth
        from google.auth.transport.requests import Request
    except ImportError as exc:
        raise RuntimeError(
            "google-auth not installed; pip install -e '.[generator-api]'"
        ) from exc

    with _ADC_TOKEN_LOCK:
        creds = _cached_adc_credentials
        if force_refresh or creds is None:
            creds, _ = google.auth.default(scopes=list(_CLOUD_PLATFORM_SCOPES))
            _cached_adc_credentials = creds

        token = getattr(creds, "token", None)
        valid = bool(getattr(creds, "valid", False))
        expired = getattr(creds, "expired", False) is True
        if force_refresh or not token or not valid or expired:
            creds.refresh(Request())
            token = getattr(creds, "token", None)

        if not isinstance(token, str) or not token.strip():
            raise RuntimeError("ADC credential refresh did not yield a bearer token")
        return token.strip()


def _adc_file_path() -> Path | None:
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return Path(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])
    if _ADC_WIN is not None and _ADC_WIN.is_file():
        return _ADC_WIN
    if _ADC_UNIX.is_file():
        return _ADC_UNIX
    return None


def _on_cloud_run() -> bool:
    return bool(os.environ.get("K_SERVICE") or os.environ.get("CLOUD_RUN_JOB"))


def vertex_adc_status() -> tuple[bool, str]:
    """
    Return whether Vertex can use Application Default Credentials.

    Prefers user ADC from ``gcloud auth application-default login``.
    On Cloud Run, accepts the runtime service-account via the metadata server.
    Warns when ``GOOGLE_APPLICATION_CREDENTIALS`` points at a service account key
    (local misuse); that env is unusual on Cloud Run.
    """
    key_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if key_path and not _on_cloud_run():
        return (
            False,
            "GOOGLE_APPLICATION_CREDENTIALS is set — unset it for user ADC "
            f"({key_path})",
        )

    try:
        import google.auth
    except ImportError:
        return (
            False,
            "google-auth not installed; pip install -e '.[generator-api]'",
        )

    adc_path = _adc_file_path() if not key_path else Path(key_path)

    try:
        credentials, default_project = google.auth.default()
    except Exception as exc:
        if adc_path is None and not _on_cloud_run():
            return (
                False,
                "no Application Default Credentials — run: "
                "gcloud auth application-default login",
            )
        return False, f"ADC load failed: {type(exc).__name__}: {exc}"

    cred_type = type(credentials).__name__
    if adc_path is not None and adc_path.is_file() and not key_path:
        detail = f"user ADC via {adc_path} (credentials={cred_type}"
    elif _on_cloud_run():
        detail = f"Cloud Run runtime SA (credentials={cred_type}"
    else:
        detail = f"ADC (credentials={cred_type}"
    if default_project:
        detail += f", quota_project={default_project}"
    detail += ")"
    return True, detail
