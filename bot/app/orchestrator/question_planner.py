"""Shared question-matching helpers and stop-reason constants for ``route``."""

from __future__ import annotations

import re

from app.services.agentic_graph_rag.ontology import FactorQuestionSpec

INSUFFICIENT_INFO_REASON = "insufficient_info_time_critical"

_QUESTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "your",
        "have",
        "with",
        "when",
        "what",
        "where",
        "which",
        "that",
        "this",
        "from",
        "into",
        "over",
        "more",
        "less",
        "very",
        "much",
        "some",
        "there",
        "been",
        "were",
        "they",
        "them",
        "their",
        "about",
        "around",
        "after",
        "before",
        "while",
        "during",
        "would",
        "could",
        "should",
        "does",
        "doing",
        "make",
        "makes",
        "made",
        "feel",
        "feels",
        "feeling",
        "pain",
        "back",
        "lower",
        "symptom",
        "symptoms",
        "notice",
        "noticed",
        "specific",
        "specifically",
        "small",
        "area",
        "tends",
        "tend",
        "such",
        "example",
        "other",
        "being",
        "able",
        "hurt",
        "hurts",
    }
)


def _content_tokens(*blobs: str) -> set[str]:
    tokens: set[str] = set()
    for blob in blobs:
        tokens.update(
            t
            for t in re.findall(r"[a-z0-9]+", (blob or "").casefold())
            if len(t) > 3 and t not in _QUESTION_STOPWORDS
        )
    return tokens


def _has_question_sentence(question: str) -> bool:
    """True when some sentence asks a question. A later sentence may follow."""
    text = (question or "").strip()
    return re.search(r"[^.!?\s][^.!?]*\?", text) is not None


def _question_matches_factor(question: str, spec: FactorQuestionSpec) -> bool:
    """True when a question sentence is present and a factor needle hits at word boundary."""
    text = (question or "").strip()
    if not _has_question_sentence(text):
        return False
    hay = text.casefold()
    needles = _content_tokens(spec.intent, spec.fallback, *spec.synonyms)
    return bool(needles) and any(
        re.search(rf"\b{re.escape(n)}", hay) is not None for n in needles
    )
