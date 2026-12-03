"""Protocol for Bayesian question order and disposition.

The default route raises ``BayesianNotConfiguredError`` until a reviewed model
file is loaded. Tests inject a fake via ``get_bayesian_route``. Posteriors are
not written into prompts; callers store them on the trace and the brief.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from app.services.graphrag.inference import BayesianNotConfiguredError

ALLOWED_DISPOSITION_ACTIONS: frozenset[str] = frozenset(
    {"routine_care", "urgent_care", "emergency_care"}
)


@dataclass(frozen=True)
class DispositionRecommendation:
    """Action is copied onto the brief. This patch does not rename levels."""

    primary_condition: str
    action: str
    posteriors: dict[str, float]


class BayesianRoute(Protocol):
    """Evidence update, factor value-of-information, and a disposition action."""

    def update_evidence(self, factor_states: Mapping[str, str]) -> dict[str, float]:
        """Posterior per condition. Ternary factor states stay unobserved when unknown."""

    def rank_factors(
        self,
        eligible_factors: Sequence[str],
        factor_states: Mapping[str, str],
    ) -> list[str]:
        """Order eligible factor names. May return fewer once coverage is complete."""

    def recommend_disposition(
        self,
        posteriors: Mapping[str, float],
    ) -> DispositionRecommendation:
        """Primary condition, action, and the posteriors that support them."""


class UnconfiguredBayesianRoute:
    """Fail closed. Do not fall back to the ranker and label it Bayesian."""

    def _fail(self) -> None:
        raise BayesianNotConfiguredError(
            "Bayesian disposition is not configured. "
            "Set TRI_BACK_BAYESIAN_MODEL to a reviewed model file before "
            "using TRI_BACK_DISPOSITION_MODE=bayesian."
        )

    def update_evidence(self, factor_states: Mapping[str, str]) -> dict[str, float]:
        _ = factor_states
        self._fail()
        return {}

    def rank_factors(
        self,
        eligible_factors: Sequence[str],
        factor_states: Mapping[str, str],
    ) -> list[str]:
        _ = (eligible_factors, factor_states)
        self._fail()
        return []

    def recommend_disposition(
        self,
        posteriors: Mapping[str, float],
    ) -> DispositionRecommendation:
        _ = posteriors
        self._fail()
        raise AssertionError("unreachable")


def get_bayesian_route() -> BayesianRoute:
    """Return the unconfigured route until a model loader exists.

    An empty ``TRI_BACK_BAYESIAN_MODEL`` is the expected hook state. A set path
    still returns this route: the pyAgrum loader is a later patch.
    """
    from app.config import settings

    _ = (settings.bayesian_model or "").strip()
    return UnconfiguredBayesianRoute()


def require_disposition_action(action: str) -> str:
    """Copy a legal action through. Any other label is a system failure."""
    if action not in ALLOWED_DISPOSITION_ACTIONS:
        raise ValueError(
            f"Bayesian route returned unsupported disposition action: {action!r}"
        )
    return action
