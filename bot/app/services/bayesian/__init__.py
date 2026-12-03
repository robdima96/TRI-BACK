"""Bayesian disposition route (ordering and brief). No model loader in this patch."""

from __future__ import annotations

__all__ = [
    "BayesianRoute",
    "DispositionRecommendation",
    "UnconfiguredBayesianRoute",
    "get_bayesian_route",
]


def __getattr__(name: str):
    if name in __all__:
        from app.services.bayesian import route as route_mod

        return getattr(route_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
