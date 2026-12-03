"""Clause-bounded, span-scoped polarity resolution (``affirmed`` | ``denied`` | ``unknown``).

Shared across :mod:`app.services.encoder`, :mod:`app.services.policy`,
:mod:`app.services.rag.factor_matcher`, :mod:`app.orchestrator.factor_answers`,
and :mod:`app.services.agentic_graph_rag.route_chart`.

Negation and uncertainty cues are inspected within an 8-token window *before* a
candidate span, bounded on the left by punctuation or contrastive conjunctions
(``but``, ``however``, ``although`` — intentionally *not* coordinating ``and`` / ``or``).
Thus ``"no bladder or bowel problems"`` denies both findings, whereas
``"my back is killing me, no bowel problems"`` denies ``Bowel dysfunction`` while
keeping the back-pain clause ``affirmed``.
"""

from __future__ import annotations

import re
from typing import Literal

FactorPolarity = Literal["affirmed", "denied", "unknown"]

FACTOR_STATE_UNKNOWN = "unknown"
FACTOR_STATE_AFFIRMED = "affirmed"
FACTOR_STATE_DENIED = "denied"
ASKED_FACTOR_NOT_ANSWERED = "not_answered"

# Contrastive / sentence boundaries — not coordinating "and"/"or", so
# "no bladder or bowel problems" still sees the leading "no".
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:,|;|:|\.|!|\?|"
    r"\bbut\b|\bhowever\b|\balthough\b|\bthough\b|"
    r"\bexcept\b|\bwhereas\b|\bwhile\b|\byet\b|"
    r"\bactually\b|\binstead\b)",
    re.IGNORECASE,
)

# Check before the generic "not" cue so "I'm not sure" stays unknown.
_UNCERTAINTY_RE = re.compile(
    r"\b(?:"
    r"not\s+sure|unsure|uncertain|"
    r"don'?t\s+know|do\s+not\s+know|idk|"
    r"no\s+idea|not\s+certain"
    r")\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no|not|never|none|neither|nor|"
    r"denies|denied|denying|"
    r"without|"
    r"nothing\s+like|"
    r"haven'?t(?:\s+had)?|hasn'?t(?:\s+had)?|"
    r"have\s+not(?:\s+had)?|has\s+not(?:\s+had)?|"
    r"don'?t|doesn'?t|didn'?t|"
    r"do\s+not|does\s+not|did\s+not|"
    r"isn'?t|aren'?t|wasn'?t|weren'?t|"
    r"can'?t|cannot|couldn'?t|"
    r"no\s+sign\s+of|no\s+history\s+of"
    r")\b",
    re.IGNORECASE,
)

_LEADING_NEG_RE = re.compile(
    r"^\s*(?:no|not|never|none|denies|denied|without|nothing\s+like)\b",
    re.IGNORECASE,
)

_WINDOW_TOKENS = 8


def _clause_prefix(text: str, start: int) -> str:
    prefix = text[: max(0, start)]
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(prefix))
    if boundaries:
        prefix = prefix[boundaries[-1].end() :]
    return prefix


def _window(text: str) -> str:
    tokens = text.split()
    if len(tokens) <= _WINDOW_TOKENS:
        return text
    return " ".join(tokens[-_WINDOW_TOKENS:])


def polarity_for_span(text: str, start: int, end: int) -> FactorPolarity:
    """Polarity of a match at ``[start, end)`` inside ``text``.

    ``"I'm not sure"`` (and similar hedges) stay ``unknown``, never ``denied``.

    Invariant: the early guard returns ``unknown`` only for empty ``text``,
    ``start < 0``, or ``end < start``. Zero-width ``(0, 0)`` on non-empty text
    intentionally falls through to ``affirmed`` for whole-item callers; tools
    requiring a real span hit (e.g. ``route_chart.supported_polarity``) must
    reject ``end <= start`` before calling this function.
    """
    if not text or start < 0 or end < start:
        return FACTOR_STATE_UNKNOWN

    clause_prefix = _clause_prefix(text, start)
    window = _window(clause_prefix)
    span = text[start:end]

    # Check uncertainty before generic negation because phrases like "not sure"
    # and "don't know" contain negation tokens that would otherwise read as denied.
    if _UNCERTAINTY_RE.search(window) or _UNCERTAINTY_RE.search(span):
        return FACTOR_STATE_UNKNOWN
    if _NEGATION_RE.search(window):
        return FACTOR_STATE_DENIED
    # Whole-item kind/label matches start at 0; "no weight loss" has no prefix.
    if start == 0 and _LEADING_NEG_RE.search(span):
        return FACTOR_STATE_DENIED
    return FACTOR_STATE_AFFIRMED


def _word_bounded_pattern(needle: str) -> re.Pattern[str]:
    escaped = re.escape(needle)
    prefix = r"\b" if needle and re.match(r"\w", needle[0]) else ""
    suffix = r"\b" if needle and re.match(r"\w", needle[-1]) else ""
    return re.compile(rf"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _clause_bounds(text: str, pos: int) -> tuple[int, int]:
    left = 0
    for m in _CLAUSE_BOUNDARY_RE.finditer(text[: max(0, pos)]):
        left = m.end()
    right_match = _CLAUSE_BOUNDARY_RE.search(text, max(0, pos))
    right = right_match.start() if right_match else len(text)
    return left, right


def _context_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.casefold()) if len(t) > 2}


def map_span_into_message(
    item_text: str,
    start: int,
    end: int,
    source_message: str | None,
) -> tuple[str, int, int]:
    """If the checklist row is grounded in the user message, score polarity there.

    Encoder / NER rows often drop the leading "no", which is how a denial
    becomes a false affirm. Scanning all word-bounded occurrences avoids
    anchoring a generic word (e.g. "pain" or "numb") to an earlier negated
    clause when a later clause affirms it.
    """
    if not source_message or not item_text:
        return item_text, start, end
    msg = source_message
    pat = _word_bounded_pattern(item_text)
    matches = list(pat.finditer(msg))
    if not matches:
        return item_text, start, end
    if len(matches) == 1:
        idx = matches[0].start()
        return msg, idx + start, idx + end

    # Invariant: when a checklist token (e.g. "pain" or "numbness") appears in multiple
    # clauses ("no leg pain, just severe back pain"), rank occurrences by surrounding
    # checklist-token overlap and affirmed > unknown > denied polarity rather than
    # anchoring blindly to str.find()'s first negated substring.
    extra_context = (item_text[: max(0, start)] + " " + item_text[max(0, end) :]).strip()
    want_tokens = _context_tokens(extra_context) if extra_context else set()
    polarity_rank = {
        FACTOR_STATE_AFFIRMED: 2,
        FACTOR_STATE_UNKNOWN: 1,
        FACTOR_STATE_DENIED: 0,
    }
    best_match = matches[0]
    best_key: tuple[int, int, int] | None = None
    for order, m in enumerate(matches):
        cand_start = m.start() + start
        cand_end = m.start() + end
        overlap = 0
        if want_tokens:
            c_left, c_right = _clause_bounds(msg, cand_start)
            clause_toks = _context_tokens(msg[c_left:c_right])
            overlap = len(want_tokens & clause_toks)
        pol = polarity_for_span(msg, cand_start, cand_end)
        key = (overlap, polarity_rank.get(pol, 0), order)
        if best_key is None or key > best_key:
            best_key = key
            best_match = m
    idx = best_match.start()
    return msg, idx + start, idx + end


def span_has_negation(text: str, start: int, end: int) -> bool:
    return polarity_for_span(text, start, end) == FACTOR_STATE_DENIED
