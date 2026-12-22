"""Semantic chunk retrieval from Chroma with graph-aligned chunk_id."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.config import settings
from app.domains import get_domain_pack
from app.schemas import ChecklistItem, ChecklistItemDump, ChunkMatch, Evidence
from app.services.graphrag.pack_paths import DEFAULT_INVENTORY_PATH
from app.services.rag.embeddings import compute_query_embedding
from app.services.rag.store import get_sub_collection, validate_sub_collection

if TYPE_CHECKING:
    from app.domains.base import DomainPack

_log = logging.getLogger(__name__)
_WS = re.compile(r"\s+")


def _resolve_pack(pack: DomainPack | None) -> DomainPack:
    return pack if pack is not None else get_domain_pack()


def known_chunk_ids(
    inventory_path: str | Path | None = None,
    *,
    pack: DomainPack | None = None,
) -> frozenset[str]:
    """Load canonical chunk IDs from the graph inventory JSON."""
    if inventory_path is not None:
        path = Path(inventory_path)
    elif pack is not None and pack.graph_inventory:
        path = Path(pack.graph_inventory)
    else:
        path = Path(DEFAULT_INVENTORY_PATH)
    if not path.is_file():
        return frozenset()
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = data.get("chunk_ids") or []
    return frozenset(str(c) for c in chunks)


@dataclass(frozen=True)
class _IndexedDoc:
    chunk_id: str
    source: str
    text: str
    sub_collection: str


# Compact lexical index: sub_collection -> docs. Built once at warmup (or
# lazily on first lexical match) so we never re-dump full Chroma collections.
_LEXICAL_DOC_INDEX: dict[str, tuple[_IndexedDoc, ...]] | None = None


def _distance_to_score(d: float) -> float:
    return max(0.0, min(1.0, 1.0 / (1.0 + max(0.0, d))))


def _embedding_dim_ok(query_embedding: list[float]) -> bool:
    return (
        len(query_embedding) == settings.encoder_embedding_dim if query_embedding else False
    )


def _parse_checklist(
    checklist: list[ChecklistItem] | list[ChecklistItemDump],
) -> list[ChecklistItem]:
    parsed: list[ChecklistItem] = []
    for row in checklist:
        if isinstance(row, ChecklistItem):
            parsed.append(row)
        else:
            parsed.append(ChecklistItem.model_validate(row))
    return parsed


def _checklist_search_patterns(
    items: list[ChecklistItem],
    *,
    lexical_stopwords: frozenset[str] | None = None,
) -> list[re.Pattern[str]]:
    stopwords = (
        lexical_stopwords
        if lexical_stopwords is not None
        else get_domain_pack().lexical_stopwords
    )
    patterns: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for item in items:
        text = _WS.sub(" ", (item.text or "").strip())
        if len(text) < 3:
            continue
        key = text.casefold()
        words = re.findall(r"[a-z0-9]+", key)
        has_informative_word = any(
            len(w) >= 3 and w not in stopwords for w in words
        )
        if key not in stopwords and has_informative_word and key not in seen:
            seen.add(key)
            escaped = re.escape(text)
            prefix = r"\b" if re.match(r"\w", text[0]) else ""
            suffix = r"\b" if re.match(r"\w", text[-1]) else ""
            patterns.append(re.compile(rf"{prefix}{escaped}{suffix}", re.IGNORECASE))
        for tok in words:
            if len(tok) >= 4 and tok not in stopwords and tok not in seen:
                seen.add(tok)
                patterns.append(re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE))
    return patterns


def _load_collection_docs(
    canonical: str,
    *,
    allowed_collections: Sequence[str] | None = None,
) -> tuple[_IndexedDoc, ...]:
    coll = get_sub_collection(canonical, allowed_collections=allowed_collections)
    if coll.count() == 0:
        return ()
    res = coll.get(include=["documents", "metadatas"])
    ids0 = res.get("ids") or []
    docs0 = res.get("documents") or [""] * len(ids0)
    metas0 = res.get("metadatas") or [{}] * len(ids0)
    out: list[_IndexedDoc] = []
    for cid, doc, meta in zip(ids0, docs0, metas0):
        meta = meta or {}
        text = str(doc or "")
        if not text:
            continue
        out.append(
            _IndexedDoc(
                chunk_id=str(meta.get("chunk_id") or cid),
                source=str(meta.get("source", cid)),
                text=text,
                sub_collection=canonical,
            )
        )
    return tuple(out)


def warm_lexical_doc_index(
    *,
    sub_collections: Sequence[str] | None = None,
    pack: DomainPack | None = None,
    force: bool = False,
) -> int:
    """Load Chroma documents into an in-memory index for lexical matching.

    Returns the total number of indexed documents. Safe to call repeatedly;
    no-ops when the index is already warm unless ``force=True``.
    """
    global _LEXICAL_DOC_INDEX
    if not settings.rag_load:
        _LEXICAL_DOC_INDEX = {}
        return 0
    if _LEXICAL_DOC_INDEX is not None and not force:
        return sum(len(v) for v in _LEXICAL_DOC_INDEX.values())

    active_pack = _resolve_pack(pack)
    allowed = active_pack.chroma_collections or None
    targets = list(sub_collections) if sub_collections else list(active_pack.primary_collections)
    index: dict[str, tuple[_IndexedDoc, ...]] = {}
    for name in targets:
        try:
            canonical = validate_sub_collection(name, allowed_collections=allowed)
        except ValueError:
            continue
        try:
            index[canonical] = _load_collection_docs(
                canonical,
                allowed_collections=allowed,
            )
        except Exception as exc:  # noqa: BLE001 — warmup must not raise
            _log.warning("lexical index load failed for %s: %s", canonical, exc)
            index[canonical] = ()
    _LEXICAL_DOC_INDEX = index
    total = sum(len(v) for v in index.values())
    _log.info(
        "lexical doc index ready (%d docs across %d collections)",
        total,
        len(index),
    )
    return total


def invalidate_lexical_doc_index() -> None:
    """Drop the cached index (e.g. after Chroma ingest/clear)."""
    global _LEXICAL_DOC_INDEX
    _LEXICAL_DOC_INDEX = None


def _indexed_docs_for(
    canonical: str,
    *,
    allowed_collections: Sequence[str] | None = None,
) -> tuple[_IndexedDoc, ...]:
    global _LEXICAL_DOC_INDEX
    if _LEXICAL_DOC_INDEX is None:
        warm_lexical_doc_index()
    assert _LEXICAL_DOC_INDEX is not None
    cached = _LEXICAL_DOC_INDEX.get(canonical)
    if cached is not None:
        return cached
    docs = _load_collection_docs(canonical, allowed_collections=allowed_collections)
    _LEXICAL_DOC_INDEX[canonical] = docs
    return docs


def match_checklist_to_chroma_chunks(
    checklist: list[ChecklistItem] | list[ChecklistItemDump],
    *,
    sub_collections: Sequence[str] | None = None,
    pack: DomainPack | None = None,
    inventory_path: str | Path | None = None,
    lexical_stopwords: frozenset[str] | None = None,
) -> list[ChunkMatch]:
    """Lexical / regex match of checklist text against indexed Chroma documents."""
    if not settings.rag_load:
        return []
    active_pack = _resolve_pack(pack)
    stopwords = (
        lexical_stopwords
        if lexical_stopwords is not None
        else active_pack.lexical_stopwords
    )
    items = _parse_checklist(checklist)
    patterns = _checklist_search_patterns(items, lexical_stopwords=stopwords)
    if not patterns:
        return []

    allowed = active_pack.chroma_collections or None
    targets = list(sub_collections) if sub_collections else list(active_pack.primary_collections)
    known = known_chunk_ids(inventory_path=inventory_path, pack=active_pack)
    by_id: dict[str, ChunkMatch] = {}

    for name in targets:
        try:
            canonical = validate_sub_collection(name, allowed_collections=allowed)
        except ValueError:
            continue
        for doc in _indexed_docs_for(canonical, allowed_collections=allowed):
            if known and doc.chunk_id not in known:
                _log.debug("chunk_id %r not in inventory", doc.chunk_id)
            hit_count = sum(1 for p in patterns if p.search(doc.text))
            if hit_count == 0:
                continue
            score = round(min(0.65, 0.45 + 0.05 * hit_count), 4)
            prev = by_id.get(doc.chunk_id)
            if prev is None or score > prev.score:
                by_id[doc.chunk_id] = ChunkMatch(
                    chunk_id=doc.chunk_id,
                    source=doc.source,
                    snippet=doc.text[:2000],
                    score=score,
                    sub_collection=canonical,
                )
    return sorted(by_id.values(), key=lambda c: c.score, reverse=True)


def _merge_chunk_matches(*groups: list[ChunkMatch]) -> list[ChunkMatch]:
    by_id: dict[str, ChunkMatch] = {}
    for group in groups:
        for match in group:
            prev = by_id.get(match.chunk_id)
            if prev is None or match.score > prev.score:
                by_id[match.chunk_id] = match
    return sorted(by_id.values(), key=lambda c: c.score, reverse=True)


def retrieve_chunk_matches(
    query: str,
    query_embedding: list[float] | None = None,
    *,
    top_k: int | None = None,
    sub_collections: Sequence[str] | None = None,
    pack: DomainPack | None = None,
    inventory_path: str | Path | None = None,
) -> list[ChunkMatch]:
    """Query Chroma with Clinical_sBERT embedding; return chunk matches with ``chunk_id``."""
    if not settings.rag_load:
        return []

    k = top_k if top_k is not None else settings.rag_top_k
    text = (query or "").strip()
    if not text:
        return []

    vec = list(query_embedding or [])
    if not _embedding_dim_ok(vec):
        vec = compute_query_embedding(text)
    if not _embedding_dim_ok(vec):
        return []

    active_pack = _resolve_pack(pack)
    allowed = active_pack.chroma_collections or None
    targets = list(sub_collections) if sub_collections else list(active_pack.primary_collections)
    known = known_chunk_ids(inventory_path=inventory_path, pack=active_pack)
    candidates: list[ChunkMatch] = []

    for name in targets:
        try:
            canonical = validate_sub_collection(name, allowed_collections=allowed)
        except ValueError:
            continue
        coll = get_sub_collection(canonical, allowed_collections=allowed)
        count = coll.count()
        if count == 0:
            continue
        n_results = min(k, max(1, count))
        res = coll.query(
            query_embeddings=[vec],
            n_results=n_results,
            include=["distances", "documents", "metadatas"],
        )
        ids0 = res["ids"][0] if res["ids"] else []
        dists0 = res["distances"][0] if res.get("distances") else [0.0] * len(ids0)
        docs0 = res["documents"][0] if res.get("documents") else [""] * len(ids0)
        metas0 = res["metadatas"][0] if res.get("metadatas") else [{}] * len(ids0)

        for cid, d, doc, m in zip(ids0, dists0, docs0, metas0):
            meta = m or {}
            chunk_id = str(meta.get("chunk_id") or cid)
            if known and chunk_id not in known:
                _log.debug("chunk_id %r not in inventory", chunk_id)
            src = str(meta.get("source", chunk_id))
            snippet = str(doc or "")[:2000]
            candidates.append(
                ChunkMatch(
                    chunk_id=chunk_id,
                    source=src,
                    snippet=snippet,
                    score=_distance_to_score(float(d)),
                    sub_collection=canonical,
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:k]


def retrieve_rag_chunk_matches(
    query: str,
    query_embedding: list[float] | None,
    checklist: list[ChecklistItem] | list[ChecklistItemDump],
    *,
    top_k: int | None = None,
    sub_collections: Sequence[str] | None = None,
    pack: DomainPack | None = None,
    inventory_path: str | Path | None = None,
    lexical_stopwords: frozenset[str] | None = None,
) -> list[ChunkMatch]:
    """RAG path: Chroma semantic search + checklist lexical matches over chunk text."""
    semantic = retrieve_chunk_matches(
        query,
        query_embedding,
        top_k=top_k,
        sub_collections=sub_collections,
        pack=pack,
        inventory_path=inventory_path,
    )
    lexical = match_checklist_to_chroma_chunks(
        checklist,
        sub_collections=sub_collections,
        pack=pack,
        inventory_path=inventory_path,
        lexical_stopwords=lexical_stopwords,
    )
    k = top_k if top_k is not None else settings.rag_top_k
    return _merge_chunk_matches(semantic, lexical)[:k]


def chunk_matches_to_evidence(matches: list[ChunkMatch]) -> list[Evidence]:
    return [
        Evidence(
            source=m.source,
            snippet=m.snippet,
            score=m.score,
            chunk_id=m.chunk_id,
        )
        for m in matches
    ]
