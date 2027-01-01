"""Default filesystem paths for the local clinical knowledge-graph pack."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_BOT_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = Path(__file__).resolve().parents[4]
_BOT_ENV = _BOT_ROOT / ".env"

_KB_MANUAL = (
    _BOT_ROOT / "Knowledge Base" / "Red Flags" / "chunks" / "manual"
)
_DEFAULT_CSV = _KB_MANUAL / "red_flags_edges_v6_2026.12.25.csv"
_DEFAULT_INVENTORY = _KB_MANUAL / "red_flags_inventory_v6_2026.12.25.json"
_DEFAULT_FACTORS = _KB_MANUAL / "red_flags_factors_v6_2026.12.25.csv"


def resolve_env_path(var_name: str, fallback: Path) -> Path:
    """Resolve ``TRI_BACK_GRAPH_*`` from environment or ``bot/.env``."""
    # bot/.env is authoritative for TRI-BACK graph pointers; do not override
    # already-exported process env (tests / CLI overrides).
    if _BOT_ENV.is_file():
        load_dotenv(_BOT_ENV, override=False)
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return fallback
    path = Path(raw)
    if not path.is_absolute():
        repo_cand = (_REPO_ROOT / path).resolve()
        if repo_cand.exists():
            return repo_cand
        bot_cand = (_BOT_ROOT / path).resolve()
        if bot_cand.exists():
            return bot_cand
        return path.resolve()
    return path.resolve()


DEFAULT_INVENTORY_PATH = resolve_env_path("TRI_BACK_GRAPH_INVENTORY", _DEFAULT_INVENTORY)
DEFAULT_CSV_PATH = resolve_env_path("TRI_BACK_GRAPH_CSV", _DEFAULT_CSV)
DEFAULT_FACTORS_PATH = resolve_env_path("TRI_BACK_GRAPH_FACTORS", _DEFAULT_FACTORS)

__all__ = [
    "DEFAULT_CSV_PATH",
    "DEFAULT_FACTORS_PATH",
    "DEFAULT_INVENTORY_PATH",
    "resolve_env_path",
]
