"""Pluggable structural condition inference interface for GraphRAG traversal.

``UnrankedConditionScorer`` groups touched conditions structurally without
arbitrary priority weights so AMIE Step 2 reasons directly over graph paths.
``BayesianConditionScorer`` is an optional fail-closed structural
condition-probability hook until a reviewed Bayesian network model is wired in.
"""

from __future__ import annotations

from typing import Protocol

from app.services.graphrag.graph_client_protocol import PathSegment
from app.services.graphrag.schemas import ConditionRisk


class ConditionScorer(Protocol):
    """Convert grounded path segments into condition summaries."""

    name: str

    def score(self, segments: list[PathSegment]) -> list[ConditionRisk]: ...


class _ExcludeConfirmAgainstScorer:
    """Drop CONFIRM_AGAINST before any scorer, including a future Bayesian model."""

    def __init__(self, inner: ConditionScorer) -> None:
        self._inner = inner
        self.name = inner.name

    def score(self, segments: list[PathSegment]) -> list[ConditionRisk]:
        from app.services.graphrag.condition_ranker import scoring_segments

        return self._inner.score(scoring_segments(segments))


class UnrankedConditionScorer:
    name = "unranked"

    def score(self, segments: list[PathSegment]) -> list[ConditionRisk]:
        from app.services.graphrag.condition_ranker import collect_conditions

        return collect_conditions(segments)


class BayesianNotConfiguredError(RuntimeError):
    """Raised when Bayesian inference is selected before a model exists."""


class BayesianConditionScorer:
    """Fail-closed optional structural condition-probability scorer."""

    name = "bayesian"

    def score(self, segments: list[PathSegment]) -> list[ConditionRisk]:
        _ = segments
        raise BayesianNotConfiguredError(
            "TRI_BACK_GRAPH_INFERENCE=bayesian is not configured yet. "
            "Wire a reviewed Bayesian network model before enabling structural "
            "Bayesian condition scoring."
        )


def get_condition_scorer(name: str | None = None) -> ConditionScorer:
    from app.config import settings

    selected = (name or settings.graph_inference).strip().lower()
    if selected == "unranked":
        inner: ConditionScorer = UnrankedConditionScorer()
    elif selected == "bayesian":
        inner = BayesianConditionScorer()
    else:
        raise ValueError(f"Unsupported graph inference backend: {selected!r}")
    return _ExcludeConfirmAgainstScorer(inner)
