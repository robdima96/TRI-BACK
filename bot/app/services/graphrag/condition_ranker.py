"""Unranked condition collection and relationship filters for local graph segments."""

from __future__ import annotations

from collections import defaultdict

from app.services.graphrag.graph_client_protocol import PathSegment
from app.services.graphrag.schemas import ConditionRisk

# "Ask about this" edges. Keep them in traversal / coverage / neighbourhood;
# never treat them as positive clinical evidence for a condition.
NON_SCORING_RELATIONSHIPS: frozenset[str] = frozenset({"CONFIRM_AGAINST"})


def _rel_key(relationship: str) -> str:
    return relationship.strip().upper().replace(" ", "_").replace("-", "_")


def is_scoring_relationship(relationship: str) -> bool:
    """False for CONFIRM_AGAINST: a reason to ask, not positive condition evidence."""
    return _rel_key(relationship) not in NON_SCORING_RELATIONSHIPS


def scoring_segments(segments: list[PathSegment]) -> list[PathSegment]:
    """Drop CONFIRM_AGAINST (and any other non-scoring) edges."""
    return [seg for seg in segments if is_scoring_relationship(seg.relationship)]


def convergence_for_condition(
    segments: list[PathSegment],
    condition: str,
) -> tuple[list[str], list[str]]:
    """Unique clinical-factor names for ``condition``, and those with ``is_specific``.

    A direct edge and a mediated edge for the same factor count once.
    ``CONFIRM_AGAINST`` is omitted. ``is_specific`` is read from the scoring
    segment into this condition, not from an edge into a different condition.
    """
    specific_by_factor: dict[str, bool] = {}
    for seg in scoring_segments(segments):
        if seg.condition != condition or not seg.factor:
            continue
        specific_by_factor[seg.factor] = (
            specific_by_factor.get(seg.factor, False) or bool(seg.is_specific)
        )
    names = sorted(specific_by_factor)
    flagged = sorted(name for name, flag in specific_by_factor.items() if flag)
    return names, flagged


def collect_conditions(segments: list[PathSegment]) -> list[ConditionRisk]:
    """Group touched conditions alphabetically with path counts and zero heuristic score.

    CONFIRM_AGAINST segments are ignored here. They remain in traversal so
    neighbourhood / coverage still see the hop (e.g. tingling -> CES).
    """
    counts: dict[str, int] = defaultdict(int)
    for seg in scoring_segments(segments):
        if not seg.condition:
            continue
        counts[seg.condition] += 1

    return [
        ConditionRisk(
            condition=cond,
            risk_score=0.0,
            path_count=counts[cond],
        )
        for cond in sorted(counts)
    ]
