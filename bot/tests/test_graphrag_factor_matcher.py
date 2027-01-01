"""Tests for state-backed FactorMatch construction, audit, and GraphTraversalTrace (offline)."""

from __future__ import annotations

import pytest

from app.schemas import ChecklistItem
from app.services.amie_kg.kg_board import (
    build_factor_matches_from_state,
    build_factor_matching_audit,
)
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.services.graphrag.schemas import FactorMatch, GraphTraversalTrace, TraversalStep

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_build_factor_matches_from_state_emits_affirmed_and_denied_only():
    items = [
        ChecklistItem(
            text="severe pain (8/10)",
            kind="severity",
            source="llm",
            label="symptom_severity",
            kg_factors="Severe pain",
        ),
        ChecklistItem(
            text="had a recent fall last week",
            kind="symptom",
            source="llm",
            label="symptom",
            kg_factors="Recent trauma",
        ),
    ]
    matches = build_factor_matches_from_state(
        items,
        {
            "Severe pain": "affirmed",
            "Recent trauma": "affirmed",
            "Age over 50": "denied",
            "Saddle anaesthesia": "unknown",
        },
    )
    by_name = {m.factor_name: m for m in matches}
    assert set(by_name) == {"Severe pain", "Recent trauma", "Age over 50"}
    assert by_name["Severe pain"].polarity == "affirmed"
    assert by_name["Severe pain"].match_method == "llm_kg"
    assert by_name["Severe pain"].match_score == 1.0
    assert by_name["Age over 50"].polarity == "denied"
    assert "Saddle anaesthesia" not in by_name


def test_factor_matching_audit_captures_matched_denied_and_unmatched():
    matches = [
        FactorMatch(
            checklist_item={"text": "fall last week", "kind": "symptom", "label": "symptom"},
            factor_name="Recent trauma",
            match_method="llm_kg",
            match_score=1.0,
            polarity="affirmed",
        ),
        FactorMatch(
            checklist_item={"text": "mild", "kind": "severity", "label": "symptom_severity"},
            factor_name="Severe pain",
            match_method="llm_kg",
            match_score=1.0,
            polarity="denied",
        ),
        FactorMatch(
            checklist_item={"text": "unrelated xyz", "kind": "other", "label": ""},
            factor_name=None,
            match_method="none",
            match_score=0.0,
            polarity="affirmed",
        ),
    ]
    audit = build_factor_matching_audit(matches)
    assert audit["summary"]["checklist_items"] == 3
    assert audit["summary"]["matched_factors"] == ["Recent trauma"]
    assert audit["summary"]["denied_factors"] == ["Severe pain"]
    assert audit["summary"]["unmatched_count"] == 1
    assert any(g["code"] == "unmatched" for g in audit["gaps"])
    assert any(e["status"] == "denied" for e in audit["items"])


def test_traverse_offline_produces_steps_and_nsmc_surface():
    items = [
        ChecklistItem(text="male", kind="demographic", source="llm", label="sex"),
        ChecklistItem(
            text="sitting makes it worse",
            kind="provocative",
            source="llm",
            label="provocative",
        ),
        ChecklistItem(
            text="stretching helps",
            kind="palliative",
            source="llm",
            label="palliative",
        ),
    ]
    matches = build_factor_matches_from_state(
        items,
        {
            "Male sex": "affirmed",
            "Prolonged sitting aggravates": "affirmed",
            "Position change relief": "affirmed",
        },
    )
    trace = traverse_from_turn(
        checklist=items,
        factor_matches=matches,
        trace_id="test-nsmc-surface",
    )
    assert trace.trace_id == "test-nsmc-surface"
    assert trace.mode == "traversal"
    assert "Non-specific Mechanical Cause" in trace.candidate_conditions
    assert all(r.risk_score == 0.0 for r in trace.condition_risks)
    assert any(s.action == "checklist_item" for s in trace.steps)
    assert any(s.action == "match_factor" for s in trace.steps)
    assert trace.model_dump()["highlight"]["node_ids"] == trace.highlight.node_ids


def _dumped_item(*, confirmed: bool) -> dict:
    return ChecklistItem(
        text="low back pain",
        kind="symptom",
        source="llm",
        label="symptom",
        confirmed=confirmed,
    ).model_dump()


def test_factor_match_accepts_confirmed_bool():
    dumped = _dumped_item(confirmed=False)
    match = FactorMatch(checklist_item=dumped, match_method="none", match_score=0.0)
    assert match.checklist_item["confirmed"] is False

    dumped_yes = _dumped_item(confirmed=True)
    match_yes = FactorMatch(checklist_item=dumped_yes)
    assert match_yes.checklist_item["confirmed"] is True


def test_traversal_models_accept_confirmed_bool():
    dumped = _dumped_item(confirmed=False)
    step = TraversalStep(step=1, action="checklist_item", checklist_item=dumped)
    trace = GraphTraversalTrace(
        trace_id="t-confirmed",
        title="confirmed-bool",
        checklist_items=[dumped],
        unmatched_items=[dumped],
        steps=[step],
    )
    assert step.checklist_item["confirmed"] is False
    assert trace.checklist_items[0]["confirmed"] is False
    assert trace.unmatched_items[0]["confirmed"] is False
