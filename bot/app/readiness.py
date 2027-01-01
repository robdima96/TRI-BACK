"""Aggregated dependency checks for ``GET /ready`` and provenance for ``GET /meta``."""

from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from typing import Any

from app.config import settings
from app.orchestrator.checkpointing import get_checkpointer
from app.services.generator import generator_model_configured, generator_status_detail

# mtime/size cache: (resolved_path_str, mtime_ns, size) -> sha256 hex digest
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _file_sha256(path: Path | None) -> dict[str, Any]:
    """Return ``{file, sha256, exists}`` without exposing host filesystem paths.

    Cached by ``(resolved_path, mtime_ns, size)`` so live edits immediately
    refresh the digest.
    """
    if path is None:
        return {"file": None, "sha256": None, "exists": False}
    name = path.name or None
    try:
        resolved = path.resolve()
        if not resolved.is_file():
            return {"file": name, "sha256": None, "exists": False}
        st = resolved.stat()
        key = (str(resolved), st.st_mtime_ns, st.st_size)
        digest = _FILE_SHA256_CACHE.get(key)
        if digest is None:
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            _FILE_SHA256_CACHE[key] = digest
        return {"file": resolved.name, "sha256": digest, "exists": True}
    except OSError:
        return {"file": name, "sha256": None, "exists": False}


def bot_provenance_payload() -> dict[str, Any]:
    """Return reproducible provenance metadata for the active bot configuration."""
    from app.domains import get_domain_pack

    pack = get_domain_pack()
    graph_version = (pack.graph_version or "").strip() or (
        pack.graph_csv.stem if pack.graph_csv and pack.graph_csv.name else ""
    )
    return {
        "app_version": str(settings.app_version),
        "domain_pack_id": str(pack.id),
        "graph_version": graph_version,
        "generator_backend": str(settings.generator_backend or ""),
        "generator_model": str(settings.generator_model or ""),
        "prompts": {
            "system_instruction": _file_sha256(pack.system_instruction_path),
            "step1_prompt_addendum": _file_sha256(pack.step1_prompt_addendum_path),
            "step2_framework": _file_sha256(pack.step2_framework_path),
            "step2_guidance": _file_sha256(pack.step2_guidance_path),
        },
        "knowledge_graph": {
            "graph_csv": _file_sha256(pack.graph_csv),
            "graph_factors": _file_sha256(pack.graph_factors),
            "graph_inventory": _file_sha256(pack.graph_inventory),
        },
        "config_toggles": {
            "disposition_mode": str(settings.disposition_mode),
            "max_questions": int(settings.max_questions),
            "bundle_red_flag_neighbourhoods": bool(
                settings.bundle_red_flag_neighbourhoods
            ),
            "rag_load": bool(settings.rag_load),
            "graphrag_load": bool(settings.graphrag_load),
            "local_encoders_load": bool(settings.local_encoders_load),
            "route_max_repair_calls": int(settings.route_max_repair_calls),
            "route_max_reply_chars": int(settings.route_max_reply_chars),
            "thinking_level": str(settings.thinking_level),
            "openai_auth": str(settings.openai_auth),
            "openai_strict_schema": bool(settings.openai_strict_schema),
            "openai_enable_thinking": settings.openai_enable_thinking,
            "generator_temperature": settings.generator_temperature,
            "generator_seed": settings.generator_seed,
            "vertex_send_temperature": bool(settings.vertex_send_temperature),
            "triage_floor_clamp": bool(settings.triage_floor_clamp),
            "closing_prompt": bool(settings.closing_prompt),
            "kg_board_sort": str(settings.kg_board_sort),
        },
    }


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
    """Probe optional local encoder models when ``TRI_BACK_LOCAL_ENCODERS=1``."""
    if not settings.local_encoders_load:
        return True, "skipped (TRI_BACK_LOCAL_ENCODERS=0)"

    all_ok = True
    parts: list[str] = []

    from app.services.gliner_ner import gliner_configured, gliner_model_dir
    from app.services.utterance_spans import (
        query_classifier_configured,
        sat_splitter_configured,
    )

    if gliner_configured():
        parts.append("gliner=ok")
    else:
        all_ok = False
        parts.append(f"gliner=missing ({gliner_model_dir()})")

    if sat_splitter_configured():
        parts.append("sat_splitter=ok")
    else:
        all_ok = False
        parts.append(f"sat_splitter=missing ({settings.sat_splitter_dir})")

    if query_classifier_configured():
        parts.append("query_classifier=ok")
    else:
        all_ok = False
        parts.append(f"query_classifier=missing ({settings.query_classifier_dir})")

    return all_ok, "; ".join(parts)


def probe_graph() -> tuple[bool, str]:
    """Load the active domain pack (edges, factors, inventory) and its client."""
    if not settings.graphrag_load:
        return True, "skipped (TRI_BACK_GRAPH_RAG=0)"
    try:
        from app.domains import (
            get_domain_pack,
            graph_client_for_pack,
            load_ontology_for_pack,
        )

        pack = get_domain_pack()
        ontology = load_ontology_for_pack(pack)
        graph_client_for_pack(pack)
        return (
            True,
            f"ok ({pack.id}: {len(ontology.conditions)} conditions, "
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
        "provenance": bot_provenance_payload(),
    }
