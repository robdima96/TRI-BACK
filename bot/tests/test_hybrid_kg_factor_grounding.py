"""Hybrid KG grounding: stage-1 synonyms, guarded stamps, disposition, route tools."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.orchestrator.relevance_ranker import eligible_neighbour_factors
from app.services.agentic_graph_rag.ontology import load_ontology
from app.services.agentic_graph_rag.route_chart import apply_route_chart_write
from app.services.agentic_graph_rag.route_loop import route_tool_context
from app.services.agentic_graph_rag.tools import (
    tool_get_matched_factors,
    tool_list_touched_conditions,
)
from app.services.disposition_brief import build_disposition_brief
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.rag.factor_matcher import (
    apply_neuro_entailment,
    build_factor_matching_audit,
    match_turn_to_factors,
    merge_factor_states,
)
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
)
from app.services.rag.fusion import build_disposition_seeds
from app.services.rag.llm_factor_grounder import ground_unmatched_deltas_to_kg

_CHECKLIST_MARKER = "Checklist items (id, kind, label, text only):\n"


def _coverage(**kwargs):
    base = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    base.update(kwargs)
    return base


def _row(
    row_id: str,
    text: str,
    kind: str,
    label: str,
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": row_id,
        "text": text,
        "kind": kind,
        "source": "slot_answer",
        "label": label,
    }
    row.update(extra)
    return row


def _deny_span(text: str, snippet: str, span_id: str) -> dict[str, Any]:
    start = text.index(snippet)
    return {
        "span_id": span_id,
        "text": snippet,
        "decision": "deny",
        "kind": "comorbidity",
        "label": "comorbidity",
        "source": "gliner",
        "start": start,
        "end": start + len(snippet),
        "reason": "Patient denied this finding.",
    }


def _skip_span(text: str, snippet: str, span_id: str, *, at: int | None = None) -> dict[str, Any]:
    start = at if at is not None else text.index(snippet)
    return {
        "span_id": span_id,
        "text": snippet,
        "decision": "skip",
        "kind": "symptom",
        "label": "symptom",
        "source": "gliner",
        "start": start,
        "end": start + len(snippet),
        "reason": "Covered by the wider weakness/numbness span.",
    }


def _enricher_row(
    row_id: str,
    message: str,
    snippet: str,
    kind: str,
    label: str,
) -> dict[str, Any]:
    start = message.index(snippet)
    return _row(
        row_id,
        snippet,
        kind,
        label,
        source="enricher",
        confirmed=True,
        start=start,
        end=start + len(snippet),
    )


def _prompt_rows(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    content = messages[-1]["content"]
    raw = content.split(_CHECKLIST_MARKER, 1)[1]
    rows = json.loads(raw)
    assert isinstance(rows, list)
    return rows


@contextmanager
def _patched_grounder(responder: Any):
    if callable(responder):
        mock = MagicMock(side_effect=responder)
    else:
        body = responder if isinstance(responder, str) else json.dumps(responder)
        mock = MagicMock(return_value=body)
    with (
        patch(
            "app.services.rag.llm_factor_grounder.generate_from_messages",
            mock,
        ),
        patch(
            "app.services.rag.llm_factor_grounder.generator_model_configured",
            return_value=True,
        ),
    ):
        yield mock


def _ground(
    checklist: list[dict[str, Any]],
    responder: Any,
    *,
    source_message: str | None = None,
    span_decisions: list[dict[str, Any]] | None = None,
):
    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=checklist,
        source_message=source_message,
        span_decisions=span_decisions,
    )
    with _patched_grounder(responder) as mock:
        result = ground_unmatched_deltas_to_kg(
            checklist=checklist,
            prior_checklist=[],
            turn_matches=matches,
            source_message=source_message,
            span_decisions=span_decisions,
        )
    return result, mock


def _kg(row: dict[str, Any]) -> str:
    return str(row.get("kg_factors") or "").strip()


def _states_for(checklist: list[dict[str, Any]], message: str | None = None) -> dict[str, str]:
    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=checklist,
        source_message=message,
    )
    return merge_factor_states({}, matches)


def _brief_from_checklist(
    factor_states: dict[str, str],
    checklist: list[dict[str, Any]],
):
    seeds, _filled, leftover = build_disposition_seeds(
        factor_states=factor_states,
        checklist=checklist,
    )
    audit = build_factor_matching_audit(leftover)
    trace = traverse_from_turn(
        checklist=checklist,
        factor_matches=list(seeds.factor_matches),
        chunk_matches=[],
        trace_id="hybrid-kg",
        title="hybrid kg",
    )
    brief = build_disposition_brief(
        graph_traversal=trace.model_dump(),
        factor_matching_audit=audit,
        matched_factors=list(trace.matched_factors),
    )
    return brief, trace


def _traversal(condition: str, trace):
    return next(row for row in trace.condition_traversals if row.condition == condition)


def test_pulmonary_tuberculosis_matches_without_calling_the_grounder():
    checklist = [
        _row("cl_tb", "pulmonary tuberculosis", "comorbidity", "comorbidity")
    ]
    result, mock = _ground(checklist, {"matches": []})
    # Compiled KG synonym. The grounder must not run or stamp kg_factors.
    assert mock.call_count == 0
    assert result.log["reason"] == "no_groundable_deltas"
    assert _kg(result.checklist[0]) == ""
    match = next(
        row
        for row in result.matches
        if (row.checklist_item or {}).get("id") == "cl_tb"
    )
    assert match.factor_name == "Previous infection"
    assert match.polarity == FACTOR_STATE_AFFIRMED
    assert match.match_method == "regex"
    states = merge_factor_states({}, result.matches)
    assert states["Previous infection"] == FACTOR_STATE_AFFIRMED


def test_pott_disease_stamps_previous_infection_via_llm_kg():
    checklist = [_row("cl_pott", "Pott disease", "comorbidity", "comorbidity")]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_pott",
                    "factors": ["Previous infection"],
                    "reason": "prior mycobacterial disease",
                }
            ]
        },
    )
    assert mock.call_count == 1
    assert result.checklist[0]["kg_factors"] == "Previous infection"
    match = next(
        row
        for row in result.matches
        if (row.checklist_item or {}).get("id") == "cl_pott"
    )
    assert match.factor_name == "Previous infection"
    assert match.polarity == FACTOR_STATE_AFFIRMED
    assert match.match_method == "llm_kg"
    states = merge_factor_states({}, result.matches)
    assert states["Previous infection"] == FACTOR_STATE_AFFIRMED


def test_previous_infection_disposition_is_urgent_care():
    checklist = [
        _row("cl_tb", "pulmonary tuberculosis", "comorbidity", "comorbidity")
    ]
    states = _states_for(checklist)
    assert states["Previous infection"] == FACTOR_STATE_AFFIRMED
    brief, trace = _brief_from_checklist(states, checklist)
    infection = _traversal("Infection", trace)
    assert "Previous infection" in infection.specific_factors
    assert brief["primary_condition"] == "Infection"
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["unmatched_checklist_rows"] == []
    assert brief["insufficient_evidence"] is False


def test_common_cold_does_not_affirm_previous_infection():
    checklist = [
        _row("cl_cold", "common cold last week", "comorbidity", "comorbidity")
    ]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_cold",
                    "factors": [],
                    "reason": "ordinary viral illness",
                }
            ]
        },
    )
    assert mock.call_count == 1
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    assert states.get("Previous infection") != FACTOR_STATE_AFFIRMED
    assert "Previous infection" not in states


@pytest.mark.parametrize(
    ("text", "kind", "label", "affirmed_factor"),
    [
        ("36", "demographic", "age", None),
        ("female", "demographic", "sex", None),
        ("5/10", "severity", "symptom_severity", None),
        ("8/10", "severity", "symptom_severity", None),
        ("2 months", "duration", "duration", None),
        ("N/A", "comorbidity", "comorbidity", None),
        ("weakness in both legs", "symptom", "symptom", "Bilat neuro motor deficit"),
    ],
)
def test_stage1_or_filtered_rows_do_not_call_the_grounder(
    text: str,
    kind: str,
    label: str,
    affirmed_factor: str | None,
):
    checklist = [_row("cl_row", text, kind, label)]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_row",
                    "factors": ["Previous infection"],
                    "reason": "should not be asked",
                }
            ]
        },
    )
    assert mock.call_count == 0
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    if affirmed_factor:
        assert states[affirmed_factor] == FACTOR_STATE_AFFIRMED
        assert result.matches[0].factor_name == affirmed_factor
        assert result.matches[0].match_method == "regex"


def test_unknown_factor_name_is_not_stamped():
    checklist = [_row("cl_pott", "Pott disease", "comorbidity", "comorbidity")]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_pott",
                    "factors": ["Spinal TB"],
                    "reason": "not a catalog name",
                }
            ]
        },
    )
    assert mock.call_count == 1
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    assert "Spinal TB" not in states
    assert states.get("Previous infection") != FACTOR_STATE_AFFIRMED


def test_age_threshold_name_on_comorbidity_row_is_not_stamped():
    checklist = [_row("cl_pott", "Pott disease", "comorbidity", "comorbidity")]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_pott",
                    "factors": ["Age over 50"],
                    "reason": "threshold name",
                }
            ]
        },
    )
    assert mock.call_count == 1
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    assert states.get("Age over 50") != FACTOR_STATE_AFFIRMED
    assert "Age over 50" not in states


def test_provocative_row_cannot_stamp_pain_relieved_by_rest():
    checklist = [
        _row(
            "cl_prov",
            "Lying down on a flat surface",
            "provocative",
            "provocative",
        )
    ]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_prov",
                    "factors": ["Pain relieved by rest"],
                    "reason": "relief factor on a provocative row",
                }
            ]
        },
    )
    assert mock.call_count == 1
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    assert states.get("Pain relieved by rest") != FACTOR_STATE_AFFIRMED
    assert "Pain relieved by rest" not in states


def test_denied_tuberculosis_history_stores_denied_polarity():
    message = "no history of tuberculosis"
    checklist = [
        _row("cl_tb", "history of tuberculosis", "comorbidity", "comorbidity")
    ]
    result, mock = _ground(checklist, {"matches": []}, source_message=message)
    assert mock.call_count == 0
    assert _kg(result.checklist[0]) == ""
    match = next(
        row
        for row in result.matches
        if (row.checklist_item or {}).get("id") == "cl_tb"
    )
    assert match.factor_name == "Previous infection"
    assert match.polarity == FACTOR_STATE_DENIED
    states = merge_factor_states({}, result.matches)
    assert states["Previous infection"] == FACTOR_STATE_DENIED


def test_enricher_confirmed_not_dropped_by_subspan_skip():
    message = (
        "I have weakness in both of my legs, especially the left one, "
        "and numbness between my legs."
    )
    weak = "weakness in both of my legs, especially the left one"
    numb = "numbness between my legs"
    checklist = [
        _enricher_row("cl_weak", message, weak, "symptom", "symptom"),
        _enricher_row("cl_numb", message, numb, "symptom", "symptom"),
    ]
    legs_at = message.index("legs")
    decisions = [
        _skip_span(message, "legs", "sp_legs", at=legs_at),
        _skip_span(message, "left one", "sp_left"),
    ]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_weak",
                    "factors": ["Bilat neuro motor deficit"],
                    "reason": "bilateral leg weakness",
                },
                {
                    "checklist_id": "cl_numb",
                    "factors": ["Saddle anaesthesia"],
                    "reason": "saddle distribution numbness",
                },
            ]
        },
        source_message=message,
        span_decisions=decisions,
    )
    assert mock.call_count == 1
    skip_drops = [
        row for row in result.log["dropped"] if row.get("reason") == "span_skip"
    ]
    assert skip_drops == []
    accepted_ids = {row["checklist_id"] for row in result.log["accepted"]}
    assert accepted_ids == {"cl_weak", "cl_numb"}
    by_id = {str((m.checklist_item or {}).get("id")): m for m in result.matches}
    assert by_id["cl_weak"].factor_name == "Bilat neuro motor deficit"
    assert by_id["cl_numb"].factor_name == "Saddle anaesthesia"


def test_span_deny_drops_previous_infection_mapping():
    message = "I have tuberculosis and Pott disease"
    checklist = [_row("cl_pott", "Pott disease", "comorbidity", "comorbidity")]
    decisions = [_deny_span(message, "tuberculosis", "sp_tb")]
    result, mock = _ground(
        checklist,
        {
            "matches": [
                {
                    "checklist_id": "cl_pott",
                    "factors": ["Previous infection"],
                    "reason": "prior mycobacterial disease",
                }
            ]
        },
        source_message=message,
        span_decisions=decisions,
    )
    assert mock.call_count == 1
    assert result.log["accepted"] == []
    assert _kg(result.checklist[0]) == ""
    states = merge_factor_states({}, result.matches)
    assert states.get("Previous infection") == FACTOR_STATE_DENIED


def test_lower_extremity_weakness_entails_neuro_motor_deficit():
    checklist = [
        _row("cl_weak", "lower extremity weakness", "symptom", "symptom")
    ]
    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=checklist,
        source_message="lower extremity weakness",
    )
    named = {
        mention.factor_name
        for match in matches
        for mention in match.mentions
        if mention.factor_name
    }
    named.update(match.factor_name for match in matches if match.factor_name)
    assert "Bilat neuro motor deficit" in named
    assert "Neuro motor deficit" not in named
    entailed = apply_neuro_entailment(
        {"Bilat neuro motor deficit": FACTOR_STATE_AFFIRMED}
    )
    assert entailed["Neuro motor deficit"] == FACTOR_STATE_AFFIRMED
    states = merge_factor_states({}, matches)
    assert states["Bilat neuro motor deficit"] == FACTOR_STATE_AFFIRMED
    assert states["Neuro motor deficit"] == FACTOR_STATE_AFFIRMED


def test_bilateral_and_unilateral_motor_score_separate_conditions():
    states = {
        "Bilat neuro motor deficit": FACTOR_STATE_AFFIRMED,
        "Neuro motor deficit": FACTOR_STATE_AFFIRMED,
    }
    _brief, trace = _brief_from_checklist(states, [])
    ces = _traversal("CES", trace)
    assert "Bilat neuro motor deficit" in ces.scoring_factors
    assert "Neuro motor deficit" not in ces.scoring_factors
    for condition in ("Infection", "Malignancy", "Fracture"):
        row = _traversal(condition, trace)
        assert "Neuro motor deficit" in row.scoring_factors
        assert "Bilat neuro motor deficit" not in row.scoring_factors


def test_bilateral_motor_opens_ces_neighbourhood_questions():
    ontology = load_ontology()
    neighbours = eligible_neighbour_factors(
        {"Bilat neuro motor deficit": FACTOR_STATE_AFFIRMED},
        ontology=ontology,
    )
    ces_factors = set(ontology.factors_by_condition["CES"])
    for name in ("Saddle anaesthesia", "Bladder dysfunction", "Bowel dysfunction"):
        assert name in neighbours
        assert name in ces_factors


def test_denied_ces_specifics_leave_infection_urgent():
    checklist = [
        _row("cl_tb", "pulmonary tuberculosis", "comorbidity", "comorbidity"),
        _row("cl_weak", "lower extremity weakness", "symptom", "symptom"),
    ]
    states = _states_for(checklist)
    assert states["Previous infection"] == FACTOR_STATE_AFFIRMED
    assert states["Bilat neuro motor deficit"] == FACTOR_STATE_AFFIRMED
    assert states["Neuro motor deficit"] == FACTOR_STATE_AFFIRMED
    states["Saddle anaesthesia"] = FACTOR_STATE_DENIED
    states["Bladder dysfunction"] = FACTOR_STATE_DENIED
    states["Bowel dysfunction"] = FACTOR_STATE_DENIED
    brief, trace = _brief_from_checklist(states, checklist)
    infection = _traversal("Infection", trace)
    ces = _traversal("CES", trace)
    assert "Previous infection" in infection.specific_factors
    assert ces.specific_factors == []
    assert "Bilat neuro motor deficit" in ces.scoring_factors
    assert brief["primary_condition"] == "Infection"
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["unmatched_checklist_rows"] == []


def test_route_tools_read_affirmed_factor_states():
    state = {
        "message": "prior infection and leg weakness",
        "clinical_checklist": [],
        "matched_factors": [],
        "factor_states": {
            "Previous infection": FACTOR_STATE_AFFIRMED,
            "Neuro motor deficit": FACTOR_STATE_AFFIRMED,
        },
    }
    ctx = route_tool_context(state)
    matched = tool_get_matched_factors(ctx)
    touched = tool_list_touched_conditions(ctx)
    assert state["matched_factors"] == []
    assert set(matched.factors) == {"Previous infection", "Neuro motor deficit"}
    assert "Infection" in touched.conditions


def test_chart_write_lying_down_affirms_pain_relieved_by_rest():
    seen_ids: list[str] = []

    def respond(messages, **_kwargs):
        rows = _prompt_rows(messages)
        seen_ids.extend(str(row.get("id") or "") for row in rows)
        return json.dumps(
            {
                "matches": [
                    {
                        "checklist_id": row["id"],
                        "factors": ["Pain relieved by rest"],
                        "reason": "rest posture",
                    }
                    for row in rows
                    if row.get("text") == "Lying down on a flat surface" and row.get("id")
                ]
            }
        )

    state = {
        "message": "Lying down on a flat surface",
        "message_normalized": "Lying down on a flat surface",
        "clinical_checklist": [],
        "factor_states": {},
        "matched_factors": [],
        "coverage": _coverage(),
    }
    with _patched_grounder(respond) as mock:
        written = apply_route_chart_write(
            state,
            [
                {
                    "op": "add",
                    "kind": "palliative",
                    "label": "palliative",
                    "text": "Lying down on a flat surface",
                    "reason": "pain eases when lying flat",
                }
            ],
        )
    assert written["accepted"] == 1
    added = [
        row
        for row in state["clinical_checklist"]
        if row.get("text") == "Lying down on a flat surface"
    ]
    assert len(added) == 1
    row = added[0]
    assert row["source"] == "llm"
    assert row["id"]
    assert state["factor_states"]["Pain relieved by rest"] == FACTOR_STATE_AFFIRMED
    if mock.call_count == 0:
        assert _kg(row) == ""
    else:
        assert mock.call_count == 1
        assert row["id"] in seen_ids
        assert row["kg_factors"] == "Pain relieved by rest"
