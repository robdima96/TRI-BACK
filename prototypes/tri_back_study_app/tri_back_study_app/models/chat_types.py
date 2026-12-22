"""TypedDict models for chat UI state (Reflex 0.9 foreach compatibility)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict


class CitationItem(TypedDict):
    source: str
    snippet: str
    chunk_id: str
    score: float


class ReasoningStepItem(TypedDict):
    title: str
    summary: str


class ChatMessageItem(TypedDict):
    message_id: str
    role: str
    content: str
    reasoning_text: str
    reasoning_steps: list[ReasoningStepItem]
    graph_json: str
    has_graph: bool
    citations: list[CitationItem]
    timestamp: str
    feedback_rating: str
    question_mode: bool
    rephrased: bool


def normalize_reasoning_steps(
    items: Any,
    *,
    max_items: int = 15,
) -> list[ReasoningStepItem]:
    """Sanitize raw reasoning step items into clean 1..max_items TypedDicts."""
    if not isinstance(items, (list, tuple)):
        return []
    out: list[ReasoningStepItem] = []
    limit = max(1, int(max_items))
    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        title = " ".join(str(entry.get("title") or "").split()).strip()
        summary = " ".join(str(entry.get("summary") or "").split()).strip()
        if not summary:
            continue
        if not title:
            title = f"Step {len(out) + 1}"
        out.append(ReasoningStepItem(title=title, summary=summary))
        if len(out) >= limit:
            break
    return out


def normalize_citation(raw: dict) -> CitationItem:
    chunk_id = raw.get("chunk_id")
    return CitationItem(
        source=str(raw.get("source") or ""),
        snippet=str(raw.get("snippet") or ""),
        chunk_id=str(chunk_id) if chunk_id else "",
        score=float(raw.get("score") or 0.0),
    )


def normalize_citations(items: list[dict] | None) -> list[CitationItem]:
    return [normalize_citation(item) for item in (items or [])]


def is_display_citation(item: CitationItem | dict) -> bool:
    """Drop graph/factor debug stubs that are not literature citations."""
    source = str(item.get("source") or "")
    chunk_id = str(item.get("chunk_id") or "")
    if source.startswith("factor:") or source.startswith("graph:"):
        return False
    if "-[" in source:
        return False
    # Bare chunk ids duplicated after titled literature citations.
    if chunk_id and source == chunk_id:
        return False
    if source.startswith("r_") and source[2:].isdigit():
        return False
    return True


def filter_display_citations(items: list[dict] | None) -> list[CitationItem]:
    return [c for c in normalize_citations(items) if is_display_citation(c)]


def empty_message(
    *,
    message_id: str,
    role: str,
    content: str,
    timestamp: str,
    citations: list[CitationItem] | None = None,
    reasoning_text: str = "",
    reasoning_steps: list[ReasoningStepItem] | None = None,
    graph_json: str = "",
    has_graph: bool = False,
    feedback_rating: str = "",
    question_mode: bool = False,
    rephrased: bool = False,
) -> ChatMessageItem:
    return ChatMessageItem(
        message_id=message_id,
        role=role,
        content=content,
        reasoning_text=reasoning_text,
        reasoning_steps=normalize_reasoning_steps(reasoning_steps),
        graph_json=graph_json,
        has_graph=has_graph,
        citations=citations or [],
        timestamp=timestamp,
        feedback_rating=feedback_rating,
        question_mode=question_mode,
        rephrased=rephrased,
    )
