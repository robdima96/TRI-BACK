"""Tests for traverse_from_turn fusion."""

from __future__ import annotations

import pytest

from app.schemas import ChecklistItem, ChunkMatch
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_ces_candidates_from_checklist():
    items = [
        ChecklistItem(
            text="bladder control problems",
            kind="symptom",
            source="gliner",
            label="symptom",
        ),
        ChecklistItem(
            text="saddle numbness",
            kind="symptom",
            source="gliner",
            label="symptom",
        ),
    ]
    trace = traverse_from_turn(
        checklist=items,
        chunk_matches=[],
        factor_states={
            "Bladder dysfunction": "affirmed",
            "Saddle anaesthesia": "affirmed",
        },
        trace_id="ces-test",
    )
    assert any(s.action == "match_factor" for s in trace.steps)
    assert "CES" in trace.candidate_conditions


def test_traverse_with_chunk_match():
    items = [
        ChecklistItem(
            text="severe pain",
            kind="severity",
            source="pattern",
            label="symptom_severity",
        ),
    ]
    chunks = [
        ChunkMatch(
            chunk_id="r_5",
            source="2",
            snippet="Pain severity greater than 7/10",
            score=0.9,
            sub_collection="red_flags",
        )
    ]
    trace = traverse_from_turn(
        checklist=items,
        chunk_matches=chunks,
        factor_states={"Severe pain": "affirmed"},
        trace_id="chunk-seed",
    )
    assert any(s.action == "match_chunk" for s in trace.steps)
    assert "Fracture" in trace.candidate_conditions
    assert trace.nodes
    assert trace.edges
    assert trace.condition_traversals
