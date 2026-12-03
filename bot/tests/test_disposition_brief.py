"""Disposition brief: graph rank binding for generator."""

from __future__ import annotations

from app.services.disposition_brief import (
    build_disposition_brief,
    build_disposition_brief_from_state,
    format_brief_for_prompt,
)


def _risk(condition: str, score: float) -> dict:
    return {"condition": condition, "risk_score": score, "path_count": 1}


def _convergence(condition: str, factors: list[str], *, specific: list[str] | None = None) -> dict:
    return {
        "condition": condition,
        "scoring_factors": factors,
        "specific_factors": specific or [],
    }


def test_build_disposition_brief_one_nonspecific_factor_is_routine():
    graph = {
        "condition_risks": [
            _risk("Fracture", 8.5),
            _risk("Non-specific Mechanical Cause", 1.2),
        ],
        "condition_traversals": [
            _convergence("Fracture", ["Recent trauma"]),
        ],
    }
    audit = {
        "matched": [
            {
                "factor_name": "Recent trauma",
                "match_method": "exact",
                "match_score": 1.0,
                "checklist_item": {
                    "id": "cl_tr",
                    "text": "fell from ladder",
                    "kind": "provocative",
                    "label": "provocative",
                },
            }
        ],
        "unmatched": [],
    }
    brief = build_disposition_brief(
        graph_traversal=graph,
        factor_matching_audit=audit,
        matched_factors=["Recent trauma"],
    )
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["ranked_conditions"][0]["condition"] == "Fracture"
    assert brief["insufficient_evidence"] is False
    assert brief["evidence_factors"][0]["checklist_text"] == "fell from ladder"


def test_build_disposition_brief_flags_critical_unmatched():
    audit = {
        "matched": [],
        "unmatched": [
            {
                "checklist_item": {
                    "id": "cl_fall",
                    "text": "fell from ladder",
                    "kind": "provocative",
                    "label": "provocative",
                }
            }
        ],
    }
    brief = build_disposition_brief(
        graph_traversal=None,
        factor_matching_audit=audit,
        matched_factors=[],
    )
    assert brief["insufficient_evidence"] is True
    assert len(brief["critical_unmatched_rows"]) == 1


def test_format_brief_for_prompt_includes_authoritative_instructions():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [_risk("CES", 9.0)],
            "condition_traversals": [
                _convergence("CES", ["Saddle anesthesia"], specific=["Saddle anesthesia"]),
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Saddle anesthesia"],
    )
    text = format_brief_for_prompt(brief)
    assert brief["minimum_triage_level"] == "emergency_care"
    assert "AUTHORITATIVE" in text
    assert "Primary condition: CES" in text
    assert "Minimum triage level: emergency_care" in text
    assert "Do NOT base disposition primarily on a lower-ranked condition" in text


def test_build_disposition_brief_time_critical_unknown_is_not_self_care():
    from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON

    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "Non-specific Mechanical Cause", "risk_score": 2.0, "path_count": 1},
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Neuro sensory deficit"],
        question_reason=INSUFFICIENT_INFO_REASON,
    )
    assert brief["insufficient_evidence"] is True
    assert brief["time_critical_unknown"] is True
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"
    text = format_brief_for_prompt(brief)
    assert "Not enough information to advise" in text
    assert "Do NOT recommend self-care" in text


def test_build_disposition_brief_from_state():
    state = {
        "graph_traversal": {
            "inference": "deterministic",
            "condition_risks": [_risk("Infection", 4.0)],
            "condition_traversals": [
                _convergence("Infection", ["Fever"], specific=["Fever"]),
            ],
        },
        "factor_matching_audit": {"matched": [], "unmatched": []},
        "clinical_checklist": [],
        "candidate_conditions": ["Infection"],
        "matched_factors": ["Fever"],
    }
    brief = build_disposition_brief_from_state(state)
    assert brief["primary_condition"] == "Infection"
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["inference_mode"] == "deterministic"


def test_three_nonspecific_factors_set_urgent_care_despite_higher_mechanical_score():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                _risk("Non-specific Mechanical Cause", 20.0),
                _risk("Fracture", 4.0),
            ],
            "condition_traversals": [
                _convergence("Fracture", ["Age over 50", "Osteoporosis", "Female sex"]),
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["primary_condition"] == "Fracture"
    assert brief["ranked_conditions"][0]["condition"] == "Non-specific Mechanical Cause"


def test_one_specific_factor_sets_urgent_care_without_three_factors():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [_risk("Fracture", 3.0)],
            "condition_traversals": [
                _convergence("Fracture", ["Recent trauma"], specific=["Recent trauma"]),
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["primary_condition"] == "Fracture"


def test_factors_on_different_red_flags_do_not_add():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                _risk("Fracture", 5.0),
                _risk("Infection", 4.0),
            ],
            "condition_traversals": [
                _convergence("Fracture", ["Age over 50", "Female sex"]),
                _convergence("Infection", ["Diabetes"]),
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"


def test_factor_name_substring_does_not_override_mechanical_primary():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [_risk("Non-specific Mechanical Cause", 3.0)],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Previous DVT"],
    )
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"


def test_nothing_ranked_assumes_mechanical_routine_care():
    brief = build_disposition_brief(
        graph_traversal={"condition_risks": []},
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=[],
    )
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["ranked_conditions"] == []


def test_unrecognized_level_ranks_at_needs_assessment():
    from app.services.disposition_brief import _TRIAGE_SEVERITY_ORDER, _triage_rank

    assert _triage_rank("not_a_level") == _TRIAGE_SEVERITY_ORDER.index("needs_assessment")
    assert _triage_rank("self_care") == _TRIAGE_SEVERITY_ORDER.index("routine_care")
    assert "emergency_care" in _TRIAGE_SEVERITY_ORDER
    assert "emergency" not in _TRIAGE_SEVERITY_ORDER
    assert _triage_rank("emergency") == _triage_rank("emergency_care")
    assert _triage_rank("emergency_care") > _triage_rank("urgent_care")


def test_missing_prompt_level_stays_needs_assessment_and_empty_max_is_routine():
    from app.services.disposition_brief import _max_triage_level

    text = format_brief_for_prompt({"authoritative_summary": "No level stored."})
    assert "Minimum triage level: needs_assessment" in text
    assert _max_triage_level() == "routine_care"


def test_infection_without_convergence_detail_is_not_emergency():
    state = {
        "graph_traversal": {
            "inference": "deterministic",
            "condition_risks": [_risk("Infection", 4.0)],
        },
        "factor_matching_audit": {"matched": [], "unmatched": []},
        "candidate_conditions": ["Infection"],
        "matched_factors": ["Fever"],
    }
    brief = build_disposition_brief_from_state(state)
    assert brief["minimum_triage_level"] == "routine_care"
    assert brief["primary_condition"] == "Non-specific Mechanical Cause"
    assert brief["ranked_conditions"][0]["condition"] == "Infection"


def test_convergence_counts_unique_scoring_factors_only():
    from app.services.graphrag.condition_ranker import convergence_for_condition
    from app.services.graphrag.graph_client_protocol import PathSegment

    def segment(factor: str, relationship: str, *, specific: bool = False) -> PathSegment:
        return PathSegment(
            factor=factor,
            factor_element_id=factor,
            condition="DVT",
            condition_element_id="DVT",
            relationship=relationship,
            relationship_element_id=relationship,
            path_type="direct",
            via_mediation=relationship != "CONFIRM_AGAINST",
            is_specific=specific,
        )

    names, flagged = convergence_for_condition(
        [
            segment("Recent surgery", "RISK_FACTOR_FOR"),
            segment("Recent surgery", "SUGGESTIVE_OF"),
            segment("Calf pain", "CONFIRM_AGAINST", specific=True),
        ],
        "DVT",
    )
    assert names == ["Recent surgery"]
    assert flagged == []


def test_leading_emergency_conditions_are_emergency_care():
    for condition in ("CES", "Cauda equina syndrome", "AAA", "DVT"):
        brief = build_disposition_brief(
            graph_traversal={
                "condition_risks": [_risk(condition, 9.0)],
                "condition_traversals": [
                    _convergence(condition, ["Marker"], specific=["Marker"]),
                ],
            },
            factor_matching_audit={"matched": [], "unmatched": []},
        )
        assert brief["primary_condition"] == condition
        assert brief["minimum_triage_level"] == "emergency_care"


def test_emergency_converged_ranks_above_higher_scored_malignancy():
    graph = {
        "condition_risks": [
            _risk("Malignancy", 16.5),
            _risk("CES", 11.25),
        ],
        "condition_traversals": [
            _convergence(
                "Malignancy",
                ["Previous cancer", "Age over 50", "Unexplained weight loss", "Night pain"],
                specific=["Previous cancer"],
            ),
            _convergence(
                "CES",
                ["Saddle anaesthesia"],
                specific=["Saddle anaesthesia"],
            ),
        ],
    }
    brief = build_disposition_brief(
        graph_traversal=graph,
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert brief["primary_condition"] == "CES"
    assert brief["minimum_triage_level"] == "emergency_care"
    assert brief["graph_minimum_triage_level"] == "emergency_care"
    assert brief["converged_conditions"][0] == "CES"
    assert "Malignancy" in brief["converged_conditions"]
    assert brief["agent_triage_level"] is None
    assert brief["triage_escalated_by_agent"] is False
    assert brief["agent_below_floor_clamped"] is False


def test_bayesian_brief_includes_default_triage_audit_keys():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "CES", "risk_score": 9.0, "path_count": 1, "posterior": 0.82},
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        inference_mode="bayesian",
        bayesian_primary="CES",
        bayesian_level="emergency_care",
    )
    assert brief["converged_conditions"] == []
    assert brief["graph_minimum_triage_level"] == "emergency_care"
    assert brief["minimum_triage_level"] == "emergency_care"
    assert brief["agent_triage_level"] is None
    assert brief["agent_triage_reason"] == ""
    assert brief["triage_escalated_by_agent"] is False
    assert brief["agent_below_floor_clamped"] is False


def test_leading_malignancy_is_urgent_care():
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [_risk("Malignancy", 6.0)],
            "condition_traversals": [
                _convergence("Malignancy", ["History of cancer"], specific=["History of cancer"]),
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert brief["primary_condition"] == "Malignancy"
    assert brief["minimum_triage_level"] == "urgent_care"


def test_non_deterministic_rank_skips_the_bar_and_uses_the_split():
    fracture = build_disposition_brief(
        graph_traversal={"condition_risks": [_risk("Fracture", 4.0)]},
        factor_matching_audit={"matched": [], "unmatched": []},
        inference_mode="agentic",
    )
    assert fracture["primary_condition"] == "Fracture"
    assert fracture["minimum_triage_level"] == "urgent_care"

    ces = build_disposition_brief(
        graph_traversal={"condition_risks": [_risk("CES", 4.0)]},
        factor_matching_audit={"matched": [], "unmatched": []},
        inference_mode="agentic",
    )
    assert ces["primary_condition"] == "CES"
    assert ces["minimum_triage_level"] == "emergency_care"


def test_unknown_leading_name_is_urgent_care_and_mechanical_stays_routine():
    unknown = build_disposition_brief(
        graph_traversal={"condition_risks": [_risk("Spinal stenosis", 3.0)]},
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert unknown["primary_condition"] == "Spinal stenosis"
    assert unknown["minimum_triage_level"] == "urgent_care"

    mechanical = build_disposition_brief(
        graph_traversal={
            "condition_risks": [_risk("Non-specific Mechanical Cause", 3.0)],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
    )
    assert mechanical["primary_condition"] == "Non-specific Mechanical Cause"
    assert mechanical["minimum_triage_level"] == "routine_care"


def test_load_session_canonicalizes_stored_emergency_level(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    (tmp_path / "user_9.json").write_text(
        json.dumps(
            {
                "disposition_brief": {"minimum_triage_level": "emergency"},
                "disposition_history": [
                    {
                        "disposition_brief": {
                            "minimum_triage_level": "emergency",
                            "primary_condition": "Fracture",
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    from app.session_store import load_session

    data = load_session("user_9")
    assert data is not None
    assert data["disposition_brief"]["minimum_triage_level"] == "emergency_care"
    assert (
        data["disposition_history"][0]["disposition_brief"]["minimum_triage_level"]
        == "emergency_care"
    )
    assert data["disposition_history"][0]["disposition_brief"]["primary_condition"] == "Fracture"
