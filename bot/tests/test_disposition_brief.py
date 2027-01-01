"""Tests for disposition evidence brief (LLM mode) and Bayesian brief preservation."""

from __future__ import annotations

import pytest

from app.services.disposition_brief import (
    MECHANICAL_CONDITION,
    _triage_rank,
    build_disposition_brief,
)


def test_llm_brief_does_not_prechoose_condition_or_floor():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "Fracture", "risk_score": 0.0, "path_count": 2},
                {"condition": "Infection", "risk_score": 0.0, "path_count": 1},
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Recent trauma", "Fever"],
    )
    assert brief["inference_mode"] == "amie_kg"
    assert brief["primary_condition"] == ""
    assert brief["minimum_triage_level"] == ""
    assert brief["graph_minimum_triage_level"] == ""
    assert brief["converged_conditions"] == []
    assert [r["condition"] for r in brief["ranked_conditions"]] == ["Fracture", "Infection"]
    assert brief["insufficient_evidence"] is False


def test_brief_honors_non_bayesian_inference_modes_and_normalizes_legacy_llm():
    legacy_brief = build_disposition_brief(
        graph_traversal={},
        factor_matching_audit=None,
        inference_mode="llm",
    )
    assert legacy_brief["inference_mode"] == "amie_kg"

    amie_llm_brief = build_disposition_brief(
        graph_traversal={},
        factor_matching_audit=None,
        inference_mode="amie_llm",
    )
    assert amie_llm_brief["inference_mode"] == "amie_llm"

    free_llm_brief = build_disposition_brief(
        graph_traversal={},
        factor_matching_audit=None,
        inference_mode="free_llm",
    )
    assert free_llm_brief["inference_mode"] == "free_llm"


def test_llm_brief_accepts_step2_concluded_decision():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "Fracture", "risk_score": 0.0, "path_count": 2},
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Recent trauma"],
        concluded_condition="Fracture",
        triage_level="urgent_care",
        graph_minimum_triage_level="urgent_care",
        agent_triage_level="urgent_care",
        agent_triage_reason="Trauma cluster warrants urgent care.",
        cited_factors=["Recent trauma"],
    )
    assert brief["primary_condition"] == "Fracture"
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["triage_level"] == "urgent_care"
    assert brief["cited_factors"] == ["Recent trauma"]
    assert brief["agent_triage_reason"] == "Trauma cluster warrants urgent care."


def test_llm_brief_does_not_force_mechanical_when_nothing_ranked():
    brief = build_disposition_brief(
        graph_traversal={},
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=[],
    )
    assert brief["inference_mode"] == "amie_kg"
    assert brief["primary_condition"] == ""
    assert brief["minimum_triage_level"] == ""
    assert brief["insufficient_evidence"] is True


def test_bayesian_brief_preserves_primary_and_action():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "CES", "risk_score": 0.0, "path_count": 1, "posterior": 0.82},
            ]
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Saddle anaesthesia"],
        inference_mode="bayesian",
        bayesian_primary="CES",
        bayesian_level="emergency_care",
    )
    assert brief["inference_mode"] == "bayesian"
    assert brief["primary_condition"] == "CES"
    assert brief["minimum_triage_level"] == "emergency_care"
    assert brief["graph_minimum_triage_level"] == "emergency_care"
    assert brief["posterior"] == pytest.approx(0.82)


def test_bayesian_brief_rejects_invalid_action():
    with pytest.raises(ValueError):
        build_disposition_brief(
            graph_traversal={},
            factor_matching_audit=None,
            inference_mode="bayesian",
            bayesian_primary=MECHANICAL_CONDITION,
            bayesian_level="self_care",
        )


def test_triage_rank_orders_canonical_levels():
    assert _triage_rank("routine_care") < _triage_rank("urgent_care") < _triage_rank("emergency_care")
    assert _triage_rank("unknown_level") == _triage_rank("needs_assessment")
