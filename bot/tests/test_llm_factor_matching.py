"""Per-turn deterministic matcher owns factor_states; enricher does not emit Factors."""

from __future__ import annotations

import json
from unittest.mock import patch

from app.orchestrator.nodes import enrich_checklist_node
from app.orchestrator.relevance_ranker import eligible_neighbour_factors
from app.schemas import ChecklistItem
from app.services.agentic_graph_rag.ontology import load_ontology
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.graphrag.schemas import FactorMatch
from app.services.intake_enricher import (
    IntakeEnrichmentResult,
    propose_checklist_enrichment,
)
from app.services.rag.factor_matcher import (
    affirmed_factor_names,
    checklist_row_deltas,
    drop_denied_factor_matches,
    match_checklist_to_factors,
    match_turn_to_factors,
    merge_factor_states,
)


def _coverage_for_planner():
    return {
        "session_complete": True,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [
            {"slot": "provocative", "satisfied": False, "symptom_id": "s1"},
            {"slot": "palliative", "satisfied": False, "symptom_id": "s1"},
        ],
        "active_symptom_id": "s1",
        "symptom_instances": [
            {"symptom_id": "s1", "display_name": "back pain", "checklist_keys": []}
        ],
    }


def test_credit_unknown_does_not_clear_sticky_denied():
    from app.orchestrator.factor_answers import credit_asked_factor_answer

    prior = {"Saddle anaesthesia": "denied"}
    out = credit_asked_factor_answer(
        message="not sure",
        asked_factor="Saddle anaesthesia",
        factor_states=prior,
    )
    assert out["Saddle anaesthesia"] == "denied"


def test_denied_factor_not_in_matched_factors():
    matches = [
        FactorMatch(
            checklist_item={"text": "tingling", "kind": "symptom", "source": "x", "label": "symptom"},
            factor_name="Neuro sensory deficit",
            match_method="pattern",
            match_score=1.0,
            polarity="affirmed",
        ),
        FactorMatch(
            checklist_item={"text": "weak", "kind": "symptom", "source": "x", "label": "symptom"},
            factor_name="Neuro motor deficit",
            match_method="pattern",
            match_score=1.0,
            polarity="affirmed",
        ),
    ]
    states = {
        "Neuro motor deficit": "affirmed",
        "Neuro sensory deficit": "denied",
    }
    kept = drop_denied_factor_matches(matches, states)
    names = affirmed_factor_names(kept)
    assert "Neuro sensory deficit" not in names
    assert "Neuro motor deficit" in names


def test_checklist_row_deltas_by_id_and_signature():
    prior = [
        {"id": "cl_1", "text": "improved by", "kind": "palliative", "label": "palliative"},
        {"id": "cl_2", "text": "70", "kind": "demographic", "label": "age"},
    ]
    current = [
        {"id": "cl_1", "text": "Exercise helps", "kind": "palliative", "label": "palliative"},
        {"id": "cl_2", "text": "70", "kind": "demographic", "label": "age"},
        {"id": "cl_3", "text": "dull", "kind": "symptom_quality", "label": "symptom_quality"},
    ]
    deltas = checklist_row_deltas(prior, current)
    texts = {row["text"] for row in deltas}
    assert texts == {"Exercise helps", "dull"}


def test_enrich_node_runs_matcher_when_enricher_json_parsed():
    state = {
        "session_id": "sess-matcher-always",
        "message": "exercise",
        "message_normalized": "exercise",
        "turn_start_checklist": [],
        "clinical_checklist": [
            {
                "id": "cl_ex",
                "text": "exercise",
                "kind": "palliative",
                "source": "slot_answer",
                "label": "palliative",
            }
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": None,
        "last_asked_slot": "palliative",
        "factor_states": {},
        "comorbidities_acknowledged": False,
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="no_changes",
            summary_reason="Palliative already on the checklist.",
        ),
    ):
        out = enrich_checklist_node(state)
    assert out["factor_states"].get("Improves with conservative care") == "affirmed"
    log = out["extraction_history"][0].get("factor_matching") or []
    assert any(row.get("factor_name") == "Improves with conservative care" for row in log)


def test_enrich_node_bare_no_denies_asked_factor_when_matcher_empty():
    asked = {
        "session_id": "sess-bare-no",
        "message": "no",
        "message_normalized": "no",
        "turn_start_checklist": [],
        "clinical_checklist": [],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": "Saddle anaesthesia",
        "last_asked_slot": None,
        "factor_states": {},
        "comorbidities_acknowledged": False,
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="no_changes",
            summary_reason="Nothing to add.",
        ),
    ):
        out = enrich_checklist_node(asked)
    assert out["factor_states"]["Saddle anaesthesia"] == "denied"
    assert not any(row.get("kind") == "palliative" for row in out["clinical_checklist"])


def test_enrich_node_falls_back_to_credit_when_enricher_unavailable():
    asked = {
        "session_id": "sess-fallback",
        "message": "no",
        "message_normalized": "no",
        "turn_start_checklist": [],
        "clinical_checklist": [],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": "Saddle anaesthesia",
        "last_asked_slot": None,
        "factor_states": {},
        "comorbidities_acknowledged": False,
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="unavailable",
            summary_reason="skipped",
        ),
    ):
        out = enrich_checklist_node(asked)
    assert out["factor_states"]["Saddle anaesthesia"] == "denied"


def test_denied_neighbours_skipped_after_matcher_and_credit():
    state = {
        "session_id": "sess-llm-factors",
        "message": "no but my legs are weak",
        "message_normalized": "no but my legs are weak",
        "turn_start_checklist": [],
        "clinical_checklist": [
            {
                "text": "weak",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            }
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": "Neuro sensory deficit",
        "last_asked_slot": None,
        "factor_states": {},
        "comorbidities_acknowledged": True,
    }
    motor = FactorMatch(
        checklist_item={
            "text": "weak",
            "kind": "ner_entity",
            "source": "gliner",
            "label": "symptom",
        },
        factor_name="Neuro motor deficit",
        match_method="regex",
        match_score=0.9,
        polarity="affirmed",
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="applied",
            summary_reason="Kept weakness row.",
        ),
    ), patch(
        "app.services.rag.factor_matcher.match_turn_to_factors",
        return_value=[motor],
    ):
        out = enrich_checklist_node(state)

    states = out["factor_states"]
    assert states["Neuro motor deficit"] == "affirmed"
    assert states["Neuro sensory deficit"] == "denied"

    neighbours = eligible_neighbour_factors(states, ontology=load_ontology())
    assert "Neuro sensory deficit" not in neighbours

    decision = supervise_commit(
        {
            "coverage": _coverage_for_planner(),
            "questions_asked": 5,
            "comorbidities_acknowledged": True,
            "factor_states": states,
            "matched_factors": ["Neuro motor deficit"],
        },
        {"question_mode": False},
    )
    assert decision.asked_factor != "Neuro sensory deficit"


def test_enrich_node_fills_provocative_na_from_llm_ops():
    state = {
        "session_id": "sess-na-slot",
        "message": "nothing",
        "message_normalized": "nothing",
        "turn_start_checklist": [],
        "clinical_checklist": [
            {
                "text": "low back pain",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            }
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": None,
        "last_asked_slot": "provocative",
        "factor_states": {},
        "comorbidities_acknowledged": True,
    }
    enrichment = IntakeEnrichmentResult(
        status="applied",
        summary_reason="Nothing aggravates the pain.",
        resulting_checklist=[
            {
                "text": "low back pain",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            },
            {
                "text": "N/A",
                "kind": "provocative",
                "source": "llm",
                "label": "provocative",
            },
        ],
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        out = enrich_checklist_node(state)
    rows = [(row.get("kind"), row.get("text")) for row in out["clinical_checklist"]]
    assert ("provocative", "N/A") in rows


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_enrichment_prompt_omits_factor_inventory(mock_cfg, mock_gen):
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "No checklist changes.",
            "comorbidities_acknowledged": False,
            "checklist_operations": [],
        }
    )
    result = propose_checklist_enrichment(
        checklist=[
            {
                "text": "weak",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            }
        ],
        latest_user_message="my legs are weak but I don't have any tingling",
        last_asked_factor="Neuro sensory deficit",
    )
    assert result.llm_ran is True
    prompt = mock_gen.call_args[0][0][0]["content"]
    assert "factor_matches" not in prompt
    assert "Inventory Factors" not in prompt
    assert "Do not match findings to graph Factors" in prompt
    assert "Last graph factor asked" in prompt
    assert "N/A" in prompt
    assert "Do not add a row for a denied finding" in prompt


def test_palliative_exercise_maps_to_conservative_care():
    items = [
        ChecklistItem(
            text="exercise",
            kind="palliative",
            source="slot_answer",
            label="palliative",
        )
    ]
    matches = match_checklist_to_factors(items)
    assert matches[0].factor_name == "Improves with conservative care"


def test_provocative_exercise_does_not_map_to_conservative_care():
    items = [
        ChecklistItem(
            text="exercise",
            kind="provocative",
            source="slot_answer",
            label="provocative",
        )
    ]
    matches = match_checklist_to_factors(items)
    assert matches[0].factor_name != "Improves with conservative care"


def _deny_span(text: str, snippet: str, span_id: str) -> dict:
    start = text.index(snippet)
    return {
        "span_id": span_id,
        "text": snippet,
        "decision": "deny",
        "kind": "ner_entity",
        "label": "symptom",
        "source": "gliner",
        "start": start,
        "end": start + len(snippet),
        "reason": "Patient said they have not noticed this.",
    }


def test_denied_spans_do_not_affirm_fever_or_leg_weakness():
    text = (
        "I haven't noticed numbness, leg weakness, fever, bowel or bladder changes, "
        "or pain traveling down my leg."
    )
    decisions = [
        _deny_span(text, "numbness", "sp_1"),
        _deny_span(text, "leg weakness", "sp_2"),
        _deny_span(text, "fever", "sp_3"),
        _deny_span(text, "bowel or bladder changes", "sp_4"),
        _deny_span(text, "pain traveling down my leg", "sp_5"),
    ]
    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=[],
        source_message=text,
        span_decisions=decisions,
    )
    states = merge_factor_states({}, matches)
    affirmed = affirmed_factor_names(matches)
    assert states.get("Fever") == "denied"
    assert states.get("Neuro motor deficit") == "denied"
    assert "Fever" not in affirmed
    assert "Neuro motor deficit" not in affirmed


def test_enrich_node_denied_spans_do_not_open_ces():
    text = (
        "I haven't noticed numbness, leg weakness, fever, bowel or bladder changes, "
        "or pain traveling down my leg."
    )
    decisions = [
        _deny_span(text, "numbness", "sp_1"),
        _deny_span(text, "leg weakness", "sp_2"),
        _deny_span(text, "fever", "sp_3"),
    ]
    state = {
        "session_id": "span-deny-ces",
        "message": text,
        "message_normalized": text,
        "turn_start_checklist": [],
        "turn_start_factor_states": {},
        "clinical_checklist": [],
        "suggested_spans": decisions,
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": None,
        "last_asked_slot": None,
        "factor_states": {},
        "comorbidities_acknowledged": True,
        "triage_profile_id": "low_back",
        "bundle_red_flag_neighbourhoods": True,
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="no_changes",
            summary_reason="Those findings were denied.",
            span_decisions=decisions,
        ),
    ):
        out = enrich_checklist_node(state)
    assert "fever" not in {row.get("text") for row in out["clinical_checklist"]}
    assert out["factor_states"].get("Fever") == "denied"
    assert out["factor_states"].get("Neuro motor deficit") == "denied"
    pending = out.get("pending_condition_bundles") or {}
    assert pending.get("CES") != "Neuro motor deficit"
    assert "CES" not in pending
    logged = out["extraction_history"][-1]["llm_enrichment"]["span_decisions"]
    assert any(row["text"] == "fever" and row["decision"] == "deny" for row in logged)


def test_unavailable_enricher_keeps_only_locally_affirmed_gliner():
    message = "I have muscle spasms but I haven't noticed fever."
    spasms = "muscle spasms"
    fever = "fever"
    state = {
        "session_id": "span-offline",
        "message": message,
        "message_normalized": message,
        "turn_start_checklist": [],
        "turn_start_factor_states": {},
        "clinical_checklist": [],
        "suggested_spans": [
            {
                "text": spasms,
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
                "start": message.index(spasms),
                "end": message.index(spasms) + len(spasms),
            },
            {
                "text": fever,
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
                "start": message.index(fever),
                "end": message.index(fever) + len(fever),
            },
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": None,
        "last_asked_slot": None,
        "factor_states": {},
        "comorbidities_acknowledged": True,
        "triage_profile_id": "low_back",
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(
            status="unavailable",
            summary_reason="Generator LLM not configured; skipped checklist enrichment.",
        ),
    ):
        out = enrich_checklist_node(state)
    texts = [row.get("text") for row in out["clinical_checklist"]]
    assert spasms in texts
    assert fever not in texts
