"""Eager load enabled dependencies so the first user turn is not a cold start.

Optional local encoders (GliNER, SaT splitter, miniBERT query classifier —
disabled by default), optional Clinical_sBERT embeddings, the local KG pack,
and the generator/Vertex ADC handshake are otherwise lazy-loaded on the first
``/api/v1/chat`` request. Call :func:`warmup_runtime` from the FastAPI lifespan
so enabled dependencies warm up at process start.
"""

from __future__ import annotations

import logging
import time

from app.config import settings
from app.domains import get_domain_pack

_log = logging.getLogger(__name__)


def warmup_runtime() -> None:
    """Best-effort preload of encoder / GliNER / generator backends.

    Failures are logged and swallowed so a flaky warm-up never blocks API
    startup; the first real request can still try again.
    """
    t0 = time.perf_counter()
    pack = get_domain_pack()
    _warmup_gliner(pack)
    _warmup_sat_splitter(pack)
    _warmup_query_classifier(pack)
    _warmup_rag_embedding()
    _warmup_lexical_index(pack)
    _warmup_generator(pack)
    _warmup_graph()
    _log.info("runtime warmup finished in %.2fs", time.perf_counter() - t0)


def _warmup_gliner(pack=None) -> None:
    if not settings.local_encoders_load:
        _log.info("warmup: GliNER skipped (TRI_BACK_LOCAL_ENCODERS=0)")
        return
    try:
        from app.services.gliner_ner import _get_gliner_model, gliner_configured

        if not gliner_configured():
            _log.warning("warmup: GliNER not configured; skipping")
            return
        model = _get_gliner_model()
        if model is None:
            _log.warning("warmup: GliNER failed to load")
            return
        # Tiny inference pass so weights + runtime are fully primed.
        try:
            from app.services.gliner_ner import gliner_items_from_text

            active_pack = pack or get_domain_pack()
            probe = active_pack.warmup_probes.get("gliner") or "warmup symptom"
            gliner_items_from_text(probe)
        except Exception as exc:  # noqa: BLE001 — warm-up must not raise
            _log.debug("warmup: GliNER probe inference skipped: %s", exc)
        _log.info("warmup: GliNER ready")
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: GliNER error: %s", exc)


def _warmup_sat_splitter(pack=None) -> None:
    if not settings.local_encoders_load:
        _log.info("warmup: SaT splitter skipped (TRI_BACK_LOCAL_ENCODERS=0)")
        return
    try:
        from app.services.utterance_spans import (
            sat_splitter_configured,
            split_idea_spans,
        )

        if not sat_splitter_configured():
            _log.warning("warmup: SaT splitter not configured; skipping")
            return
        active_pack = pack or get_domain_pack()
        probe = (
            active_pack.warmup_probes.get("sat_splitter")
            or "warmup yes I have pain but what does that mean"
        )
        split_idea_spans(probe)
        _log.info("warmup: SaT splitter ready")
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: SaT splitter error: %s", exc)


def _warmup_query_classifier(pack=None) -> None:
    if not settings.local_encoders_load:
        _log.info("warmup: query classifier skipped (TRI_BACK_LOCAL_ENCODERS=0)")
        return
    try:
        from app.services.utterance_spans import (
            classify_span_kind,
            query_classifier_configured,
        )

        if not query_classifier_configured():
            _log.warning("warmup: query classifier not configured; skipping")
            return
        active_pack = pack or get_domain_pack()
        q_probe = (
            active_pack.warmup_probes.get("query_classifier_question")
            or "what does that mean?"
        )
        s_probe = (
            active_pack.warmup_probes.get("query_classifier_statement")
            or "it feels worse today"
        )
        classify_span_kind(q_probe)
        classify_span_kind(s_probe)
        _log.info("warmup: query classifier ready")
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: query classifier error: %s", exc)


def _warmup_rag_embedding() -> None:
    if not settings.rag_load:
        _log.info("warmup: RAG embedding skipped (TRI_BACK_RAG=0)")
        return
    try:
        from app.services.rag.embeddings import (
            compute_query_embedding,
            rag_embedding_model_configured,
        )

        if not rag_embedding_model_configured():
            _log.warning("warmup: RAG embedding model not configured; skipping")
            return
        vec = compute_query_embedding("warmup")
        _log.info("warmup: RAG embedding ready (dim=%d)", len(vec))
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: RAG embedding error: %s", exc)


def _warmup_lexical_index(pack=None) -> None:
    if not settings.rag_load:
        _log.info("warmup: lexical Chroma index skipped (TRI_BACK_RAG=0)")
        return
    try:
        from app.services.rag.chunk_retrieval import warm_lexical_doc_index

        active_pack = pack or get_domain_pack()
        n = warm_lexical_doc_index(pack=active_pack)
        _log.info("warmup: lexical Chroma index ready (%d docs)", n)
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: lexical Chroma index error: %s", exc)


def _warmup_graph() -> None:
    """Load the active domain pack at process start so the first chat turn is not the first open."""
    if not settings.graphrag_load:
        _log.info("warmup: graph skipped (TRI_BACK_GRAPH_RAG=0)")
        return
    try:
        from app.readiness import probe_graph

        ok, detail = probe_graph()
        if ok:
            _log.info("warmup: graph ready (%s)", detail)
        else:
            _log.warning("warmup: graph not ready: %s", detail)
    except Exception as exc:  # noqa: BLE001 — warm-up must not raise
        _log.warning("warmup: graph error: %s", exc)


def _warmup_generator(pack=None) -> None:
    try:
        from app.services.generator import (
            generate_from_messages,
            generator_model_configured,
        )

        if not generator_model_configured():
            _log.warning("warmup: generator not configured; skipping")
            return
        active_pack = pack or get_domain_pack()
        # Tiny completion forces Vertex ADC + TLS + model handshake.
        generate_from_messages(
            [{"role": "user", "content": "Reply with exactly: ok"}],
            max_new_tokens=64,
            temperature=0.0,
            system_instruction=active_pack.load_system_instruction(),
        )
        _log.info("warmup: generator ready")
    except Exception as exc:  # noqa: BLE001
        _log.warning("warmup: generator error: %s", exc)
