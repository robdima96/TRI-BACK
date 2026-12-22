"""GraphRAG: checklist-driven traversal of the red-flags knowledge graph."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from app.services.graphrag.pack_paths import (
    DEFAULT_CSV_PATH,
    DEFAULT_FACTORS_PATH,
    DEFAULT_INVENTORY_PATH,
)
from app.services.graphrag.schemas import GraphTraversalTrace

if TYPE_CHECKING:
    from app.services.graphrag.local_graph import LocalGraphClient

__all__ = [
    "DEFAULT_CSV_PATH",
    "DEFAULT_FACTORS_PATH",
    "DEFAULT_INVENTORY_PATH",
    "GraphTraversalTrace",
    "LocalGraphClient",
    "get_graph_client",
    "graphrag_configured",
    "traverse_from_turn",
]


def graphrag_configured(env_path: Path | None = None) -> bool:
    """True when local CSV graph is available (always for default pack path)."""
    del env_path
    return DEFAULT_CSV_PATH.is_file()


def traverse_from_turn(*args, **kwargs):
    from app.services.graphrag.orchestrator import traverse_from_turn as _fn

    return _fn(*args, **kwargs)


def get_graph_client(*args, **kwargs):
    from app.services.graphrag.local_graph import get_graph_client as _fn

    return _fn(*args, **kwargs)


def __getattr__(name: str):
    if name == "LocalGraphClient":
        from app.services.graphrag.local_graph import LocalGraphClient

        return LocalGraphClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
