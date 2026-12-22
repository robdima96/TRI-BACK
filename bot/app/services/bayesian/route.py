"""Protocol and typed seam for advisory Bayesian inference (Dec 17 design).

Under the Dec 17 architecture:
- The Bayesian network hands AMIE Step 2 each condition's probability
  (``posteriors``), the observed answers that moved it (``drivers``), and an
  optional information-gain factor hint (``suggested_factors``).
- Affirmed mechanical/default-condition evidence lowers serious-condition
  probabilities inside the BN's ``posteriors`` / ``drivers`` when wired in.
- The LLM chooses the next question and reasons with the numbers in Step 2;
  miss-cost threshold overrides and influence diagrams are parked for a later
  phase.
- Bayesian probabilities/percentages are NEVER exposed in patient-facing Step 3
  prompts or replies.

Fail-closed default: ``get_bayesian_route()`` returns
:class:`UnconfiguredBayesianRoute` (raising :class:`BayesianNotConfiguredError`)
until a reviewed model loader (e.g. ``bayesian-skeleton``) is integrated. Tests
inject a fake via ``get_bayesian_route``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.schemas import ALLOWED_DISPOSITION_ACTIONS
from app.services.graphrag.inference import BayesianNotConfiguredError


@dataclass(frozen=True)
class FactorDriver:
    """One observed factor answer that shifted a condition's posterior."""

    factor: str
    state: str
    delta: float | None = None
    direction: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "factor": str(self.factor),
            "state": str(self.state),
        }
        if self.delta is not None:
            out["delta"] = float(self.delta)
        if self.direction:
            out["direction"] = str(self.direction)
        return out


@dataclass(frozen=True)
class BayesianContext:
    """Advisory Bayesian snapshot attached to ``kg_board["bayesian_context"]``.

    Exposed ONLY to internal AMIE Step 2 reasoning and session logs—never to
    Step 3 patient-facing prompts or replies.
    """

    posteriors: dict[str, float]
    drivers: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    suggested_factors: list[str] = field(default_factory=list)
    model_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        serialized_drivers: dict[str, list[dict[str, Any]]] = {}
        for cond, rows in self.drivers.items():
            items: list[dict[str, Any]] = []
            for entry in rows:
                if isinstance(entry, FactorDriver):
                    items.append(entry.to_dict())
                elif isinstance(entry, Mapping):
                    items.append(dict(entry))
            serialized_drivers[str(cond)] = items
        return {
            "posteriors": {str(k): float(v) for k, v in self.posteriors.items()},
            "drivers": serialized_drivers,
            "suggested_factors": [str(f) for f in self.suggested_factors if str(f).strip()],
            "model_version": str(self.model_version or ""),
        }


@dataclass(frozen=True)
class DispositionRecommendation:
    """Optional recommendation payload (miss-cost threshold overrides are parked).

    Kept for backward compatibility with future decision-theoretic extensions;
    the active Dec 17 seam passes :class:`BayesianContext` to Step 2 instead of
    overriding disposition thresholds.
    """

    primary_condition: str
    action: str
    posteriors: dict[str, float]


class BayesianRoute(Protocol):
    """Advisory BN evaluation interface (posteriors, drivers, and optional hints)."""

    def evaluate(
        self,
        factor_states: Mapping[str, str],
        eligible_factors: Sequence[str] = (),
    ) -> BayesianContext:
        """Compute condition posteriors, moving-answer drivers, and optional factor hints."""

    def update_evidence(self, factor_states: Mapping[str, str]) -> dict[str, float]:
        """Posterior per condition. Ternary factor states stay unobserved when unknown."""

    def rank_factors(
        self,
        eligible_factors: Sequence[str],
        factor_states: Mapping[str, str],
    ) -> list[str]:
        """Optional information-gain ordering hint over eligible factor names."""

    def recommend_disposition(
        self,
        posteriors: Mapping[str, float],
    ) -> DispositionRecommendation:
        """Parked hook for future miss-cost / decision-theoretic recommendations."""


class UnconfiguredBayesianRoute:
    """Fail closed until a reviewed Bayesian network model is configured."""

    def _fail(self) -> None:
        raise BayesianNotConfiguredError(
            "Bayesian mode is not configured. "
            "Set TRI_BACK_BAYESIAN_MODEL to a reviewed model file before "
            "using TRI_BACK_DISPOSITION_MODE=bayesian."
        )

    def evaluate(
        self,
        factor_states: Mapping[str, str],
        eligible_factors: Sequence[str] = (),
    ) -> BayesianContext:
        _ = (factor_states, eligible_factors)
        self._fail()
        raise AssertionError("unreachable")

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


def evaluate_bayesian_context(
    route: BayesianRoute,
    factor_states: Mapping[str, str],
    eligible_factors: Sequence[str] = (),
) -> BayesianContext:
    """Evaluate a :class:`BayesianRoute` into a normalized :class:`BayesianContext`.

    Prefers ``route.evaluate(factor_states, eligible_factors)`` when defined and
    falls back cleanly to ``update_evidence`` + optional ``rank_factors`` for
    minimal route stubs.
    """
    evaluate_fn = getattr(route, "evaluate", None)
    if callable(evaluate_fn):
        result = evaluate_fn(factor_states, eligible_factors)
        if isinstance(result, BayesianContext):
            return result
        if isinstance(result, Mapping):
            raw_posteriors = result.get("posteriors") or {}
            raw_drivers = result.get("drivers") or {}
            raw_suggested = result.get("suggested_factors") or []
            return BayesianContext(
                posteriors={str(k): float(v) for k, v in raw_posteriors.items()},
                drivers={
                    str(k): [
                        d.to_dict() if isinstance(d, FactorDriver) else dict(d)
                        for d in (v or ())
                    ]
                    for k, v in raw_drivers.items()
                },
                suggested_factors=[str(f) for f in raw_suggested if str(f).strip()],
                model_version=str(result.get("model_version") or ""),
            )
    posteriors = {
        str(k): float(v)
        for k, v in route.update_evidence(factor_states).items()
    }
    suggested: list[str] = []
    if eligible_factors:
        rank_fn = getattr(route, "rank_factors", None)
        if callable(rank_fn):
            suggested = [
                str(f) for f in rank_fn(eligible_factors, factor_states) if str(f).strip()
            ]
    return BayesianContext(
        posteriors=posteriors,
        drivers={},
        suggested_factors=suggested,
    )


def get_bayesian_route() -> BayesianRoute:
    """Return the unconfigured route until a model loader is wired in.

    An empty ``TRI_BACK_BAYESIAN_MODEL`` is the expected hook state. A set path
    still returns :class:`UnconfiguredBayesianRoute` until the BN loader is
    integrated.
    """
    from app.config import settings

    _ = (settings.bayesian_model or "").strip()
    return UnconfiguredBayesianRoute()


def require_disposition_action(action: str) -> str:
    """Validate that an action is one of ``ALLOWED_DISPOSITION_ACTIONS``."""
    if action not in ALLOWED_DISPOSITION_ACTIONS:
        raise ValueError(
            f"Bayesian route returned unsupported disposition action: {action!r}"
        )
    return action
