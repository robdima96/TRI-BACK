"""Disposition seeds from verified factor_states (no regex rematching)."""

from __future__ import annotations

import pytest

from app.schemas import ChecklistItem
from app.services.amie_kg.kg_board import build_factor_matches_from_state
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.services.rag.fusion import build_disposition_seeds

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_palliative_exercise_leftover_does_not_become_onset():
    states = {"Improves with conservative care": "affirmed"}
    checklist = [
        ChecklistItem(
            text="exercise",
            kind="palliative",
            source="llm",
            label="palliative",
        ),
        ChecklistItem(
            text="heavy lifting at work today",
            kind="provocative",
            source="llm",
            label="provocative",
        ),
    ]
    seeds, filled, leftover = build_disposition_seeds(
        factor_states=states,
        checklist=checklist,
    )
    leftover_names = {
        m.factor_name for m in leftover if m.factor_name and m.polarity != "denied"
    }
    assert "Activity-related onset" not in leftover_names
    assert filled["Improves with conservative care"] == "affirmed"
    affirmed = {m.factor_name for m in seeds.factor_matches if m.polarity == "affirmed"}
    assert "Improves with conservative care" in affirmed
    assert "Activity-related onset" not in affirmed


def test_synth_seeds_from_states_exclude_unknown():
    matches = build_factor_matches_from_state(
        [],
        {
            "Male sex": "affirmed",
            "Severe pain": "denied",
            "Saddle anaesthesia": "unknown",
        },
    )
    by_name = {m.factor_name: m.polarity for m in matches}
    assert by_name["Male sex"] == "affirmed"
    assert by_name["Severe pain"] == "denied"
    assert "Saddle anaesthesia" not in by_name


def test_traverse_from_turn_empty_list_does_not_rematch():
    items = [
        ChecklistItem(
            text="fever",
            kind="ner_entity",
            source="test",
            label="symptom",
        )
    ]
    trace = traverse_from_turn(checklist=items, factor_matches=[])
    assert trace.matched_factors == []
