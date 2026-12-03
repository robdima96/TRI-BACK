"""Read-only checklist notes packet and grounding helpers."""

from __future__ import annotations

import json

from app.config import settings
from app.orchestrator.coverage import evaluate_checklist_coverage


def _row(text: str, kind: str, label: str, source: str = "pattern") -> dict[str, str]:
    return {"text": text, "kind": kind, "source": source, "label": label}


def _symptom_checklist() -> list[dict[str, str]]:
    return [_row("low back pain", "ner_entity", "symptom", "gliner")]


def test_formatter_lists_open_floor_and_unknown_neighbour():
    from app.services.checklist_notes import format_checklist_notes

    coverage, _, _ = evaluate_checklist_coverage(checklist=_symptom_checklist())
    coverage = dict(coverage)
    coverage["primary_score"] = 0.82
    coverage["posterior"] = 0.4
    packet = format_checklist_notes(
        coverage=coverage,
        factor_states={
            "Neuro sensory deficit": "affirmed",
            "Bowel dysfunction": "denied",
        },
        last_asked_slot="symptom_duration",
    )
    assert "coverage.ready_for_disposition: false" in packet
    assert "symptom_anchor: satisfied" in packet
    assert "open slot: duration" in packet
    assert "unknown: Saddle anaesthesia" in packet
    assert "affirmed: Neuro sensory deficit" in packet
    assert "denied: Bowel dysfunction" in packet
    assert "last asked slot: duration" in packet
    assert "high-priority neighbourhood: open" in packet
    assert "posterior" not in packet.casefold()
    assert "0.82" not in packet
    assert "0.4" not in packet
    assert "rank:" not in packet
    assert "{" not in packet
    assert "CES" not in packet


def test_empty_chart_leaves_the_anchor_open():
    from app.services.checklist_notes import format_checklist_notes

    coverage, _, _ = evaluate_checklist_coverage(checklist=[])
    packet = format_checklist_notes(coverage=coverage, factor_states={})
    assert "symptom_anchor: open" in packet
    assert "open slot: duration" not in packet
    assert "coverage.ready_for_disposition: false" in packet
    assert "high-priority neighbourhood: closed" in packet


def test_recorded_unknown_is_not_listed_twice():
    from app.services.checklist_notes import format_checklist_notes

    coverage, _, _ = evaluate_checklist_coverage(checklist=_symptom_checklist())
    packet = format_checklist_notes(
        coverage=coverage,
        factor_states={
            "Neuro sensory deficit": "affirmed",
            "Saddle anaesthesia": "unknown",
        },
    )
    assert packet.count("unknown: Saddle anaesthesia") == 1
    assert "unknown: Bladder dysfunction" in packet
    assert "high-priority neighbourhood: open" in packet


def test_evaluate_coverage_replaces_a_stored_packet():
    from app.orchestrator.nodes import evaluate_coverage_node

    state = evaluate_coverage_node(
        {
            "clinical_checklist": _symptom_checklist(),
            "checklist_notes": "STALE PACKET",
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "comorbidities_acknowledged": False,
        }
    )
    packet = state["checklist_notes"]
    assert "STALE" not in packet
    assert "unknown: Saddle anaesthesia" in packet
    assert "open slot: duration" in packet


def test_orchestrator_snapshot_stores_the_packet():
    from app.session_enrichment import build_orchestrator_snapshot

    snap = build_orchestrator_snapshot(
        {"checklist_notes": "symptom_anchor: open\nopen slot: duration"},
        turn_index=1,
    )
    assert snap["checklist_notes"] == "symptom_anchor: open\nopen slot: duration"


def test_resume_seeds_symptom_ids_and_drops_the_stored_packet():
    from app.orchestrator.session_resume import resume_values_from_session

    checklist = _symptom_checklist()
    patch = resume_values_from_session(
        {
            "session_id": "s-notes",
            "clinical_checklist": checklist,
            "session_phase": "intake",
            "checklist_notes": "STALE PACKET",
            "orchestrator": {
                "checklist_notes": "STALE PACKET",
                "coverage": {
                    "symptom_instances": [
                        {"symptom_id": "s2", "display_name": "low back pain"}
                    ]
                },
            },
        }
    )
    assert "checklist_notes" not in patch
    assert patch["symptom_instances"][0]["symptom_id"] == "s2"
    report, _, _ = evaluate_checklist_coverage(
        checklist=checklist,
        symptom_instances=patch["symptom_instances"],
    )
    assert report["symptom_instances"][0]["symptom_id"] == "s2"
    fresh, _, _ = evaluate_checklist_coverage(checklist=checklist)
    assert fresh["symptom_instances"][0]["symptom_id"] == "s1"


def test_resume_prefers_a_dedicated_symptom_field():
    from app.orchestrator.session_resume import resume_values_from_session

    patch = resume_values_from_session(
        {
            "session_id": "s-notes-dedicated",
            "clinical_checklist": _symptom_checklist(),
            "session_phase": "intake",
            "symptom_instances": [
                {
                    "symptom_id": "s3",
                    "display_name": "low back pain",
                    "checklist_keys": [],
                }
            ],
            "orchestrator": {
                "coverage": {
                    "symptom_instances": [
                        {"symptom_id": "s2", "display_name": "low back pain"}
                    ]
                }
            },
        }
    )
    assert patch["symptom_instances"][0]["symptom_id"] == "s3"


def test_notes_prompt_block_and_grounding_are_unconditional():
    from app.services.checklist_notes import notes_for_grounding, notes_prompt_block

    chart = "symptom_anchor: open\nopen slot: duration\nunknown: Saddle anaesthesia"
    block = notes_prompt_block(chart)
    assert "Chart notes (read-only)" in block
    assert "do not select the next question" in block
    assert "open slot: duration" in block
    assert "unknown: Saddle anaesthesia" in block
    assert notes_prompt_block("") == ""
    assert notes_prompt_block(None) == ""
    assert notes_for_grounding(chart) == chart
    assert notes_for_grounding("") is None
    assert notes_for_grounding(None) is None


def test_route_opening_prompt_includes_checklist_notes(monkeypatch):
    from app.services.agentic_graph_rag.route_loop import run_route_turn

    monkeypatch.setattr(settings, "graphrag_load", False)
    seen_prompts: list[str] = []
    replies = [
        json.dumps({"question_mode": True, "slot_being_asked": "age"}),
        json.dumps(
            {
                "patient_response": "I appreciate you sharing that. How old are you in years?",
                "named_factors": [],
                "named_conditions": [],
                "cited_chunk_ids": [],
            }
        ),
    ]

    def _model(messages):
        seen_prompts.append(messages[-1]["content"])
        return replies.pop(0)

    out = run_route_turn(
        {
            "session_phase": "intake",
            "questions_asked": 1,
            "clinical_checklist": [],
            "factor_states": {},
            "matched_factors": [],
            "messages": [{"role": "user", "content": "back pain"}],
            "message": "back pain",
            "message_normalized": "back pain",
            "coverage": {
                "session_complete": False,
                "symptoms_complete": False,
                "ready_for_disposition": False,
                "missing_slots": [{"slot": "age", "satisfied": False}],
                "active_symptom_id": "s1",
                "symptom_instances": [
                    {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
                ],
            },
            "checklist_notes": "symptom_anchor: satisfied\nopen slot: age",
            "disposition_mode": "deterministic",
            "risk_hits": [],
        },
        model=_model,
    )
    assert "Checklist notes:" in seen_prompts[0]
    assert "open slot: age" in seen_prompts[0]
    assert out["draft_response"] == "I appreciate you sharing that. How old are you in years?"
    assert out["slot_being_asked"] == "age"


def test_chart_notes_ground_a_factor_name():
    from app.services.wording_checks import advice_failures

    brief = {
        "minimum_triage_level": "routine_care",
        "primary_condition": "Non-specific Mechanical Cause",
        "matched_factors": [],
    }
    text = "Saddle anaesthesia was denied. This fits routine care."
    named = advice_failures(text, brief=brief, intake_summary="back pain for a week")
    assert any(item == "ungrounded:Saddle anaesthesia" for item in named)
    allowed = advice_failures(
        text,
        brief=brief,
        intake_summary="back pain for a week",
        checklist_notes="denied: Saddle anaesthesia",
    )
    assert not any(item.startswith("ungrounded:") for item in allowed)
