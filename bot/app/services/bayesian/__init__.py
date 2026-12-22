"""Advisory Bayesian inference seam (Dec 17 design). Fail-closed until a model loader is integrated."""

from __future__ import annotations

__all__ = [
    "BayesianContext",
    "BayesianRoute",
    "DispositionRecommendation",
    "FactorDriver",
    "UnconfiguredBayesianRoute",
    "evaluate_bayesian_context",
    "get_bayesian_route",
]


def __getattr__(name: str):
    if name in __all__:
        from app.services.bayesian import route as route_mod

        return getattr(route_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
