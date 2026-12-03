"""Condition-scoped scoring maps and early_convergence_hit."""

from __future__ import annotations

from app.orchestrator.relevance_ranker import (
    EarlyConvergenceHit,
    affirmed_graph_factors,
    early_convergence_hit,
    has_unknown_time_critical,
)
from app.services.agentic_graph_rag.ontology import RedFlagOntology, load_ontology
from app.services.rag.factor_polarity import FACTOR_STATE_AFFIRMED


def _synthetic_ontology(
    *,
    factors_by_condition: dict[str, tuple[str, ...]],
    is_specific: dict[str, bool] | None = None,
    scoring_factors_by_condition: dict[str, tuple[str, ...]] | None = None,
    specific_factors_by_condition: dict[str, tuple[str, ...]] | None = None,
) -> RedFlagOntology:
    is_specific = is_specific or {}
    all_factors = tuple(
        dict.fromkeys(f for facs in factors_by_condition.values() for f in facs)
    )
    return RedFlagOntology(
        graph_version="test",
        conditions=tuple(factors_by_condition.keys()),
        factors_by_condition=factors_by_condition,
        mediators=(),
        relations=(),
        all_factors=all_factors,
        is_specific_by_factor=is_specific,
        scoring_factors_by_condition=scoring_factors_by_condition or {},
        specific_factors_by_condition=specific_factors_by_condition or {},
    )


def test_loaded_ontology_scoring_maps_exclude_confirm_against():
    ont = load_ontology()
    assert ont.scoring_factors_by_condition
    ces_all = ont.factors_by_condition["CES"]
    ces_scoring = ont.scoring_factors_for("CES")
    # Unilateral neuro rows are CONFIRM_AGAINST on CES in the ground truth.
    assert "Neuro sensory deficit" in ces_all
    assert "Neuro motor deficit" in ces_all
    assert "Neuro sensory deficit" not in ces_scoring
    assert "Neuro motor deficit" not in ces_scoring
    assert "Saddle anaesthesia" in ces_scoring
    assert "Saddle anaesthesia" in ont.specific_factors_for("CES")


def test_empty_map_fallback_uses_factors_by_condition_and_is_specific():
    ont = _synthetic_ontology(
        factors_by_condition={
            "CES": ("Alpha", "Beta", "Gamma"),
        },
        is_specific={"Alpha": True, "Beta": False, "Gamma": True},
    )
    assert ont.scoring_factors_for("CES") == ("Alpha", "Beta", "Gamma")
    assert ont.specific_factors_for("CES") == ("Alpha", "Gamma")
    assert ont.scoring_factors_for("Missing") == ()
    assert ont.specific_factors_for("Missing") == ()


def test_loaded_map_unknown_condition_returns_empty_not_fallback():
    ont = load_ontology()
    assert ont.scoring_factors_by_condition
    assert ont.scoring_factors_for("NotARealCondition") == ()
    assert ont.specific_factors_for("NotARealCondition") == ()


def test_ces_specific_factor_emergency_convergence():
    ont = load_ontology()
    hit = early_convergence_hit(
        {"Saddle anaesthesia": FACTOR_STATE_AFFIRMED},
        ontology=ont,
    )
    assert hit == EarlyConvergenceHit(
        condition="CES",
        tier="emergency_care",
        specific_factors=("Saddle anaesthesia",),
        scoring_factors=("Saddle anaesthesia",),
        force_immediate=True,
        reason="specific_factor_converged:CES",
    )


def test_non_seed_factors_count_toward_three_factor_bar():
    ont = _synthetic_ontology(
        factors_by_condition={"CES": ("A", "B", "Age over 50")},
        scoring_factors_by_condition={
            "CES": ("A", "B", "Age over 50"),
        },
    )
    affirmed = affirmed_graph_factors(
        {"Age over 50": FACTOR_STATE_AFFIRMED, "A": FACTOR_STATE_AFFIRMED, "B": FACTOR_STATE_AFFIRMED},
        ontology=ont,
    )
    assert "Age over 50" in affirmed
    hit = early_convergence_hit(
        {
            "Age over 50": FACTOR_STATE_AFFIRMED,
            "A": FACTOR_STATE_AFFIRMED,
            "B": FACTOR_STATE_AFFIRMED,
        },
        ontology=ont,
    )
    assert hit is not None
    assert hit.condition == "CES"
    assert hit.tier == "emergency_care"
    assert hit.force_immediate is True
    assert hit.reason == "time_critical_converged:CES"
    assert hit.specific_factors == ()


def test_three_scoring_without_specific_on_ces():
    ont = _synthetic_ontology(
        factors_by_condition={
            "CES": ("F1", "F2", "F3"),
        },
        scoring_factors_by_condition={
            "CES": ("F1", "F2", "F3"),
        },
    )
    states = {name: FACTOR_STATE_AFFIRMED for name in ("F1", "F2", "F3")}
    hit = early_convergence_hit(states, ontology=ont)
    assert hit is not None
    assert hit.condition == "CES"
    assert hit.reason == "time_critical_converged:CES"
    assert hit.force_immediate is True
    assert hit.specific_factors == ()


def test_two_scoring_without_specific_on_time_critical_returns_none():
    ont = load_ontology()
    hit = early_convergence_hit(
        {
            "Bilat neuro motor deficit": FACTOR_STATE_AFFIRMED,
            "Bilat neuro sensory deficit": FACTOR_STATE_AFFIRMED,
        },
        ontology=ont,
    )
    assert hit is None


def test_urgent_is_specific_when_time_critical_neighbourhood_clear():
    ont = load_ontology()
    hit = early_convergence_hit(
        {"Previous cancer": FACTOR_STATE_AFFIRMED},
        ontology=ont,
    )
    assert hit == EarlyConvergenceHit(
        condition="Malignancy",
        tier="urgent_care",
        specific_factors=("Previous cancer",),
        scoring_factors=("Previous cancer",),
        force_immediate=False,
        reason="specific_factor_converged:Malignancy",
    )


def test_urgent_blocked_while_time_critical_neighbourhood_open():
    ont = load_ontology()
    states = {
        "Neuro sensory deficit": FACTOR_STATE_AFFIRMED,
        "Previous cancer": FACTOR_STATE_AFFIRMED,
    }
    assert has_unknown_time_critical(states, ontology=ont) is True
    assert early_convergence_hit(states, ontology=ont) is None


def test_time_critical_tie_break_prefers_more_scoring_then_index():
    ont = load_ontology()
    equal_hit = early_convergence_hit(
        {
            "Saddle anaesthesia": FACTOR_STATE_AFFIRMED,
            "Family history of AAA": FACTOR_STATE_AFFIRMED,
        },
        ontology=ont,
    )
    assert equal_hit is not None
    assert equal_hit.condition == "CES"
    more_scoring_hit = early_convergence_hit(
        {
            "Saddle anaesthesia": FACTOR_STATE_AFFIRMED,
            "Family history of AAA": FACTOR_STATE_AFFIRMED,
            "Male sex": FACTOR_STATE_AFFIRMED,
            "Hypertension": FACTOR_STATE_AFFIRMED,
        },
        ontology=ont,
    )
    assert more_scoring_hit is not None
    assert more_scoring_hit.condition == "AAA"