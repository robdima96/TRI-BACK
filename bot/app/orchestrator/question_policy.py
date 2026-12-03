"""Ordered intake candidates: ranker order, or Bayesian order among factors.

The ranker still applies neighbourhood, question budget, and the coherence
guard. ``bayesian`` disposition mode reorders only the eligible factor
candidates. Floor slots keep the ranker's order. The network cannot invent
factors, and it cannot end the interview while the floor is still open.
"""

from __future__ import annotations

from dataclasses import replace

from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.relevance_ranker import (
    RankedCandidate,
    rank_question_candidates,
    remaining_floor_count,
)
from app.services.agentic_graph_rag.ontology import RedFlagOntology
from app.triage_profiles import TriageProfile


class OrderedCandidates(list):
    """Ask queue plus which orderer produced it (``heuristic`` or ``bayesian``)."""

    ordering: str

    def __init__(self, items, *, ordering: str) -> None:
        super().__init__(items)
        self.ordering = ordering


def ordered_candidates(
    coverage: CoverageReport,
    factor_states: dict[str, str] | None,
    matched_factors: list[str] | None,
    profile: TriageProfile | None,
    disposition_mode: str | None,
    *,
    ontology: RedFlagOntology | None = None,
    last_topic: str | None = None,
    last_tier: int | None = None,
    floor_only: bool = False,
) -> OrderedCandidates:
    """Return the ask queue. ``plan_next_question`` takes the first entry."""
    from app.config import _normalize_disposition_mode, settings

    ranked = rank_question_candidates(
        coverage,
        factor_states,
        matched_factors=matched_factors,
        ontology=ontology,
        last_topic=last_topic,
        last_tier=last_tier,
        floor_only=floor_only,
        profile=profile,
    )
    mode = _normalize_disposition_mode(
        disposition_mode if disposition_mode is not None else settings.disposition_mode
    )
    if mode != "bayesian":
        return OrderedCandidates(ranked, ordering="heuristic")
    items, ordering = _apply_bayesian_factor_order(
        ranked,
        factor_states,
        coverage_open=_coverage_open(coverage),
    )
    return OrderedCandidates(items, ordering=ordering)


def _coverage_open(coverage: CoverageReport) -> bool:
    """True while the floor is unfinished or coverage is not ready to advise."""
    if remaining_floor_count(coverage) > 0:
        return True
    return not bool(coverage.get("ready_for_disposition"))


def _apply_bayesian_factor_order(
    ranked: list[RankedCandidate],
    factor_states: dict[str, str] | None,
    *,
    coverage_open: bool,
) -> tuple[list[RankedCandidate], str]:
    """Reorder factor rows. A slot that already won is left untouched.

    A same-set reorder is ``bayesian``. A shorter or different set while the
    floor is open keeps the ranker list and is ``heuristic``. Once the floor
    is complete, a short or empty list may drop factors and stays ``bayesian``.
    """
    if not ranked or ranked[0].kind != "factor":
        return list(ranked), "heuristic"
    eligible = [candidate.name for candidate in ranked if candidate.kind == "factor"]
    if not eligible:
        return list(ranked), "heuristic"

    from app.services.bayesian.route import get_bayesian_route

    returned = get_bayesian_route().rank_factors(eligible, dict(factor_states or {}))
    accepted = _accepted_factor_order(returned, eligible)
    if coverage_open and (
        len(accepted) != len(eligible) or set(accepted) != set(eligible)
    ):
        # A short list would end the interview before the floor is done.
        # Do not prefix those reasons with bayesian:.
        return list(ranked), "heuristic"
    if not accepted:
        return [candidate for candidate in ranked if candidate.kind != "factor"], "bayesian"
    return _place_factors(ranked, accepted), "bayesian"


def _accepted_factor_order(returned: list[str], eligible: list[str]) -> list[str]:
    """Keep names the ranker already allowed, in the network's order."""
    allowed = set(eligible)
    out: list[str] = []
    seen: set[str] = set()
    for name in returned:
        if name in allowed and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _place_factors(
    ranked: list[RankedCandidate],
    ordered_names: list[str],
) -> list[RankedCandidate]:
    """Write the network order into the factor positions. Slots stay put."""
    by_name = {
        candidate.name: candidate
        for candidate in ranked
        if candidate.kind == "factor"
    }
    ordered = [
        replace(by_name[name], reason=f"bayesian:{by_name[name].reason}")
        for name in ordered_names
        if name in by_name
    ]
    stream = iter(ordered)
    placed: list[RankedCandidate] = []
    for candidate in ranked:
        if candidate.kind == "slot":
            placed.append(candidate)
            continue
        nxt = next(stream, None)
        if nxt is not None:
            placed.append(nxt)
    return placed
