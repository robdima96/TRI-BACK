import os
from pathlib import Path

import reflex as rx
from reflex_base.constants.state import StateManagerMode
from reflex_base.plugins.sitemap import SitemapPlugin
from reflex_components_radix.plugin import RadixThemesPlugin

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
except ImportError:
    pass


def exclude_sqlite_from_hot_reload(root: Path | None = None) -> str:
    """SQLite lives under data/; watching it recompiles mid-login and drops the WS."""
    data_dir = (root or Path(__file__).resolve().parent) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        p for p in (os.environ.get("REFLEX_HOT_RELOAD_EXCLUDE_PATHS") or "").split(os.pathsep) if p
    ]
    data_s = str(data_dir.resolve())
    if data_s not in existing:
        existing.append(data_s)
    joined = os.pathsep.join(existing)
    os.environ["REFLEX_HOT_RELOAD_EXCLUDE_PATHS"] = joined
    return joined


exclude_sqlite_from_hot_reload()


def public_reflex_settings(*, public: bool) -> dict:
    """Local ports, or same-origin API URL for the Cloud Run / Caddy export.

    Public mode must not bake a hostname into ``api_url``. The browser already
    opened the study host; Caddy proxies ``/_event`` and ``/_reflex`` on that same origin.
    """
    if not public:
        return {
            "frontend_port": 3000,
            "backend_port": 8000,
            # Cloud-synced folders + disk state manager can race (stale login_error, lost redirects).
            "state_manager_mode": StateManagerMode.MEMORY,
        }
    # Do not set api_url/deploy_url. An empty string makes `reflex export`
    # fail (Invalid URL: "/_event"). Omitting them keeps the hostname out of
    # the image; the browser uses this page origin and Caddy proxies /_event
    # and /_reflex/session.
    return {
        "backend_port": 8000,
        "cors_allowed_origins": ["*"],
    }


_public = (os.getenv("TRI_BACK_PUBLIC_ACCESS") or "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

_config_kwargs: dict = {
    "app_name": "tri_back_study_app",
    "plugins": [
        RadixThemesPlugin(
            theme=rx.theme(accent_color="blue", appearance="light", has_background=False),
        ),
    ],
    "disable_plugins": [SitemapPlugin],
}
_config_kwargs.update(public_reflex_settings(public=_public))

config = rx.Config(**_config_kwargs)
