"""Aggregated dependency checks for ``GET /ready``."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from app.config import settings
from app.orchestrator.checkpointing import get_checkpointer
from app.services.encoder import encoder_is_available, encoder_status_detail
from app.services.generator import generator_model_configured, generator_status_detail


def probe_rag() -> tuple[bool, str]:
    if not settings.rag_load:
        return True, "skipped (TRI_BACK_RAG=0)"
    try:
        from app.services.rag.store import get_sub_collection, list_sub_collections

        counts = []
        for name in list_sub_collections():
            counts.append(f"{name}={get_sub_collection(name).count()}")
        return True, "ok (" + ", ".join(counts) + ")"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def probe_checkpointer() -> tuple[bool, str]:
    try:
        get_checkpointer()
        raw_path = str(settings.checkpoint_sqlite_path or "").strip()
        if raw_path == ":memory:":
            with closing(sqlite3.connect(":memory:", timeout=5.0)) as conn:
                row = conn.execute("SELECT 1").fetchone()
        else:
            db_path = Path(raw_path).resolve()
            uri = f"{db_path.as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
                conn.execute("PRAGMA busy_timeout=5000;")
                row = conn.execute("SELECT 1").fetchone()
        if not row or row[0] != 1:
            return False, "unexpected SELECT 1 result"
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def probe_generator() -> tuple[bool, str]:
    if generator_model_configured():
        return True, generator_status_detail()
    return False, generator_status_detail()


def probe_encoder() -> tuple[bool, str]:
    detail = encoder_status_detail()
    if encoder_is_available():
        return True, detail
    return False, detail


def probe_graph() -> tuple[bool, str]:
    """Load the active triage pack (edges, factors, inventory) and its client."""
    if not settings.graphrag_load:
        return True, "skipped (TRI_BACK_GRAPH_RAG=0)"
    try:
        from app.triage_profiles import (
            get_triage_profile,
            graph_client_for_profile,
            load_ontology_for_profile,
        )

        profile = get_triage_profile()
        ontology = load_ontology_for_profile(profile)
        graph_client_for_profile(profile)
        return (
            True,
            f"ok ({profile.id}: {len(ontology.conditions)} conditions, "
            f"{len(ontology.all_factors)} factors)",
        )
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _public_detail(ok: bool, detail: str) -> str:
    """Omit exception text when the open-API flag is off."""
    if settings.allow_open_api:
        return detail
    return "ok" if ok else "error"


def readiness_payload() -> dict:
    rag_ok, rag_detail = probe_rag()
    cp_ok, cp_detail = probe_checkpointer()
    gen_ok, gen_detail = probe_generator()
    enc_ok, enc_detail = probe_encoder()
    graph_ok, graph_detail = probe_graph()
    all_ok = rag_ok and cp_ok and gen_ok and enc_ok and graph_ok
    return {
        "status": "ready" if all_ok else "not_ready",
        "checks": {
            "rag": {"ok": rag_ok, "detail": _public_detail(rag_ok, rag_detail)},
            "checkpointer": {"ok": cp_ok, "detail": _public_detail(cp_ok, cp_detail)},
            "generator": {"ok": gen_ok, "detail": _public_detail(gen_ok, gen_detail)},
            "encoder": {"ok": enc_ok, "detail": _public_detail(enc_ok, enc_detail)},
            "graph": {"ok": graph_ok, "detail": _public_detail(graph_ok, graph_detail)},
        },
    }
