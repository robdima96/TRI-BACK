"""Conversational intake: fast-path polarity, graph-guarded question answers, and route wording checks."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from app.orchestrator.nodes import (
    enrich_checklist_node,
    evaluate_coverage_node,
)
from app.schemas import ChecklistItem
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.intake_enricher import IntakeEnrichmentResult, UNUSABLE_REPLY_PREFIX
from app.services.question_brief import (
    CANNED_QUESTION_BRIEF,
    answer_patient_question,
    build_question_graph_packet,
)
from app.services.utterance_spans import UtteranceAnalysis


@pytest.fixture(autouse=True)
def _no_live_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)


def _asked_state(message: str, **overrides):
    state = {
        "session_id": "sess-conv",
        "message": message,
        "message_normalized": message,
        "turn_start_checklist": [],
        "clinical_checklist": [],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "asked_factor": "Point tenderness",
        "last_asked_slot": None,
        "factor_states": {"Recent trauma": "affirmed"},
        "comorbidities_acknowledged": True,
        "coverage": {
            "session_complete": False,
            "symptoms_complete": False,
            "ready_for_disposition": False,
            "missing_slots": [{"slot": "age", "satisfied": False}],
            "active_symptom_id": None,
            "symptom_instances": [],
        },
        "risk_hits": [],
        "questions_asked": 3,
    }
    state.update(overrides)
    return state


def _script(*items: dict):
    queue = [json.dumps(item) for item in items]
    return lambda _msgs: queue.pop(0) if queue else ""


def _fallback_echo_model(messages: list[dict[str, str]]) -> str:
    last = messages[-1]["content"] if messages else ""
    if "Write the reply" in last:
        # Return empty patient_response so route_loop falls back to _fallback_question!
        return json.dumps({"patient_response": "What medications are you taking?"})
    return json.dumps({"question_mode": False})


def test_press_on_it_is_question_only_and_reasks_point_tenderness():
    state = _asked_state(
        "should I press on it?",
        last_rank_topic="Fracture",
        last_rank_tier=1,
    )
    qa = (
        "You don't need to press on your back for this chat. I only need to know "
        "if you already notice a small spot on your spine that is distinctly sore."
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
    ) as enricher, patch(
        "app.orchestrator.nodes.answer_patient_question",
        return_value=qa,
    ) as mocked_qa:
        out = enrich_checklist_node(state)
        assert enricher.call_count == 0
        assert mocked_qa.call_count == 1
        assert mocked_qa.call_args.kwargs.get("asked_factor") == "Point tenderness"

    assert (out.get("factor_states") or {}).get("Point tenderness") != "affirmed"
    assert "Point tenderness" not in (out.get("factor_states") or {})
    from app.orchestrator.relevance_ranker import eligible_neighbour_factors

    assert "Point tenderness" in eligible_neighbour_factors(out.get("factor_states"))
    brief = out.get("patient_question_brief") or ""
    assert brief == qa
    assert not brief.startswith(CANNED_QUESTION_BRIEF)

    out["force_factor_ask"] = "Point tenderness"
    routed = run_route_turn(out, model=_fallback_echo_model)
    text = routed["draft_response"]
    assert routed["asked_factor"] == "Point tenderness"
    assert "tender" in text.casefold() or "press" in text.casefold() or "spot" in text.casefold()


def test_enrich_state_records_unusable_and_patient_question_precedence():
    """enrich_checklist_node sets slot_reply, keeps intake_ack None (route Step 2 owns acks), and records patient_question_brief."""
    state_with_qa = _asked_state(
        "it's dull. is it dangerous?",
        asked_factor=None,
        last_asked_slot="symptom_quality",
        factor_states={},
    )
    enrichment_qa = IntakeEnrichmentResult(
        status="no_changes",
        summary_reason="recorded dull",
        slot_reply="accepted",
        intake_ack="Thanks — I've noted a dull ache.",
        patient_answer="I can only use the screening topics in this tool.",
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment_qa,
    ):
        out_qa = enrich_checklist_node(state_with_qa)
    assert out_qa["patient_question_brief"] == "I can only use the screening topics in this tool."
    assert out_qa["intake_ack"] is None

    state_ack = _asked_state(
        "47",
        asked_factor=None,
        last_asked_slot="age",
        factor_states={},
    )
    enrichment_ack = IntakeEnrichmentResult(
        status="no_changes",
        summary_reason="recorded age",
        slot_reply="accepted",
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment_ack,
    ):
        out_ack = enrich_checklist_node(state_ack)
    assert out_ack["patient_question_brief"] is None
    assert out_ack["intake_ack"] is None
    assert out_ack["enricher_ran"] is True
    assert UNUSABLE_REPLY_PREFIX.startswith("Sorry")


def test_mixed_severity_and_danger_question_captures_and_prefixes():
    enrichment = IntakeEnrichmentResult(
        status="applied",
        summary_reason="Recorded severe pain.",
        applied=[
            ChecklistItem(
                text="severe",
                kind="severity",
                source="enricher",
                label="symptom_severity",
            )
        ],
        resulting_checklist=[
            {
                "text": "low back pain",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            },
            {
                "text": "severe",
                "kind": "severity",
                "source": "enricher",
                "label": "symptom_severity",
            },
        ],
        asked_factor_reply="not_answered",
        patient_answer=(
            "Severe pain is one of the screening topics on this graph; "
            "I am not giving a triage recommendation."
        ),
    )
    state = _asked_state(
        "my pain is severe. is my back pain dangerous?",
        asked_factor=None,
        last_asked_slot="symptom_quality",
        clinical_checklist=[
            {
                "text": "low back pain",
                "kind": "ner_entity",
                "source": "gliner",
                "label": "symptom",
            }
        ],
        factor_states={},
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked, patch(
        "app.orchestrator.nodes.answer_patient_question",
    ) as qa:
        out = enrich_checklist_node(state)
        assert mocked.call_count == 1
        assert qa.call_count == 0
        assert "dangerous" not in mocked.call_args.kwargs["latest_user_message"].casefold()
        assert mocked.call_args.kwargs.get("question_spans")
        assert mocked.call_args.kwargs.get("graph_packet")

    assert any(row.get("kind") == "severity" for row in out["clinical_checklist"])
    brief = out.get("patient_question_brief") or ""
    assert brief == enrichment.patient_answer
    assert not brief.startswith(CANNED_QUESTION_BRIEF)
    assert "see a surgeon" not in brief.casefold()

    covered = evaluate_coverage_node(out)
    routed = run_route_turn(covered, model=_fallback_echo_model)
    text = routed["draft_response"]
    assert routed.get("slot_being_asked") != "symptom_severity"
    assert "how severe" not in text.casefold()
    assert out.get("intake_ack") is None
    assert routed.get("intake_ack") is None


def test_unpunctuated_oa_mixed_runs_enricher_on_statement_span():
    analysis = UtteranceAnalysis(
        polarity_spans=["yes"],
        statement_spans=["I do have osteoarthritis"],
        question_spans=["what does that have to do with my back pain"],
        raw_spans=[
            "yes, I do have osteoarthritis",
            "what does that have to do with my back pain",
        ],
    )
    enrichment = IntakeEnrichmentResult(
        status="applied",
        summary_reason="Recorded osteoarthritis.",
        applied=[
            ChecklistItem(
                text="osteoarthritis",
                kind="comorbidity",
                source="enricher",
                label="comorbidity",
            )
        ],
        resulting_checklist=[
            {
                "text": "osteoarthritis",
                "kind": "comorbidity",
                "source": "enricher",
                "label": "comorbidity",
            }
        ],
        asked_factor_reply="affirmed",
        patient_answer=(
            "Osteoarthritis is one of the screening topics on this graph; "
            "it can relate to bone health when we ask about your back."
        ),
    )
    state = _asked_state(
        "yes, I do have osteoarthritis but what does that have to do with my back pain",
        asked_factor="Osteoarthritis",
        factor_states={},
    )
    with patch(
        "app.orchestrator.nodes.classify_utterance",
        return_value=analysis,
    ), patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked, patch(
        "app.orchestrator.nodes.answer_patient_question",
    ) as qa:
        out = enrich_checklist_node(state)
        assert mocked.call_count == 1
        assert qa.call_count == 0
        passed = mocked.call_args.kwargs["latest_user_message"]
        assert "osteoarthritis" in passed.casefold()
        assert "what does that" not in passed.casefold()

    assert out["factor_states"].get("Osteoarthritis") == "affirmed"
    assert any("osteoarthritis" in (row.get("text") or "").casefold() for row in out["clinical_checklist"])
    assert out.get("patient_question_brief") == enrichment.patient_answer


def test_bare_polarity_runs_enricher_and_credits_factor():
    for token in ("no", "yes", "idk"):
        state = _asked_state(token, asked_factor="Saddle anaesthesia", factor_states={})
        enrichment = IntakeEnrichmentResult(
            status="no_changes",
            summary_reason="polarity",
            slot_reply="not_applicable",
        )
        with patch(
            "app.orchestrator.nodes.propose_checklist_enrichment",
            return_value=enrichment,
        ) as mocked, patch(
            "app.orchestrator.nodes.answer_patient_question",
        ) as qa:
            out = enrich_checklist_node(state)
            assert mocked.call_count == 1, token
            assert qa.call_count == 0, token
        polarity = (out.get("factor_states") or {}).get("Saddle anaesthesia")
        if token == "idk":
            assert polarity == "unknown"
        elif token == "yes":
            assert polarity == "affirmed"
        else:
            assert polarity == "denied"


def test_if_i_stay_still_is_a_statement_and_runs_enricher():
    state = _asked_state(
        "if I stay still",
        asked_factor=None,
        last_asked_slot="palliative",
        factor_states={},
    )
    enrichment = IntakeEnrichmentResult(status="no_changes", summary_reason="kept")
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked:
        enrich_checklist_node(state)
        assert mocked.call_count == 1


def test_steroids_statement_uses_enricher_polarity_not_six_word_rule():
    analysis = UtteranceAnalysis(
        statement_spans=["I take prednisone daily"],
        raw_spans=["I take prednisone daily"],
    )
    enrichment = IntakeEnrichmentResult(
        status="no_changes",
        summary_reason="steroids acknowledged",
        asked_factor_reply="affirmed",
    )
    state = _asked_state(
        "I take prednisone daily",
        asked_factor="Corticosteroids",
        factor_states={},
    )
    with patch(
        "app.orchestrator.nodes.classify_utterance",
        return_value=analysis,
    ), patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked:
        out = enrich_checklist_node(state)
        assert mocked.call_count == 1
    assert out["factor_states"]["Corticosteroids"] == "affirmed"


def test_enricher_not_answered_does_not_get_heuristic_overwrite():
    analysis = UtteranceAnalysis(
        statement_spans=["I take prednisone daily"],
        raw_spans=["I take prednisone daily"],
    )
    enrichment = IntakeEnrichmentResult(
        status="no_changes",
        summary_reason="did not answer the asked factor",
        asked_factor_reply="not_answered",
    )
    state = _asked_state(
        "I take prednisone daily",
        asked_factor="Point tenderness",
        factor_states={},
    )
    with patch(
        "app.orchestrator.nodes.classify_utterance",
        return_value=analysis,
    ), patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ):
        out = enrich_checklist_node(state)
    assert "Point tenderness" not in (out.get("factor_states") or {})


def test_yes_plus_question_credits_and_prefixes():
    state = _asked_state(
        "yes. is that bad?",
        asked_factor="Point tenderness",
        factor_states={},
    )
    enrichment = IntakeEnrichmentResult(
        status="no_changes",
        summary_reason="affirmed factor",
        asked_factor_reply="affirmed",
        slot_reply="not_applicable",
        patient_answer="That factor is a small spot on the spine that is sore to press.",
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=enrichment,
    ) as mocked, patch(
        "app.orchestrator.nodes.answer_patient_question",
    ) as qa:
        out = enrich_checklist_node(state)
        assert mocked.call_count == 1
        assert qa.call_count == 0
    assert out["factor_states"]["Point tenderness"] == "affirmed"
    assert out.get("patient_question_brief") == enrichment.patient_answer
    assert out.get("intake_ack") is None


def test_like_what_after_comorbidities_calls_qa_not_enricher():
    qa = (
        "Things like diabetes, steroid tablets, or previous cancer — "
        "those are the health conditions this screen asks about."
    )
    from app.config import settings

    state = _asked_state(
        "like what?",
        asked_factor=None,
        last_asked_slot="comorbidities",
        comorbidities_acknowledged=False,
        factor_states={},
        questions_asked=max(0, settings.max_questions - 1),
        coverage={
            "session_complete": False,
            "symptoms_complete": False,
            "ready_for_disposition": False,
            "missing_slots": [{"slot": "comorbidities", "satisfied": False}],
            "active_symptom_id": None,
            "symptom_instances": [],
        },
    )
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
    ) as enricher, patch(
        "app.orchestrator.nodes.answer_patient_question",
        return_value=qa,
    ) as mocked_qa:
        out = enrich_checklist_node(state)
        assert enricher.call_count == 0
        assert mocked_qa.call_count == 1
        assert mocked_qa.call_args.kwargs.get("last_asked_slot") == "comorbidities"

    brief = out.get("patient_question_brief") or ""
    assert brief == qa
    assert not brief.startswith(CANNED_QUESTION_BRIEF)
    assert "diabetes" in brief.casefold()
    routed = run_route_turn(out, model=_fallback_echo_model)
    assert routed.get("slot_being_asked") == "comorbidities"
    assert routed["draft_response"]


def test_question_packet_includes_point_tenderness_and_comorbidities_slot():
    factor_packet = build_question_graph_packet(
        ["should I press on it?"],
        asked_factor="Point tenderness",
    )
    assert "Point tenderness" in factor_packet
    assert "spot" in factor_packet.casefold() or "press" in factor_packet.casefold()

    slot_packet = build_question_graph_packet(
        ["like what?"],
        last_asked_slot="comorbidities",
    )
    assert "comorbidities" in slot_packet.casefold()
    assert "Diabetes" in slot_packet or "diabetes" in slot_packet.casefold()


@patch("app.services.question_brief.generate_from_messages")
@patch("app.services.question_brief.generator_model_configured", return_value=True)
def test_answer_patient_question_parses_json(mock_cfg, mock_gen):
    mock_gen.return_value = '{"answer": "Diabetes, steroid tablets, or previous cancer."}'
    answer = answer_patient_question(
        ["like what?"],
        last_asked_slot="comorbidities",
    )
    assert "diabetes" in answer.casefold()
    assert not answer.startswith(CANNED_QUESTION_BRIEF)
    prompt = mock_gen.call_args[0][0][0]["content"]
    assert "like what?" in prompt.casefold()
    assert "Diabetes" in prompt or "diabetes" in prompt.casefold()


@patch("app.services.question_brief.generator_model_configured", return_value=False)
def test_question_brief_canned_when_generator_down(mock_cfg):
    brief = answer_patient_question(["what colour is the sky?"], asked_factor=None)
    assert brief == CANNED_QUESTION_BRIEF


def test_slot_templates_match_intent_keywords():
    from app.orchestrator.intake_models import SlotName
    from app.orchestrator.intake_slots import question_template
    from app.services.intake_llm import _question_matches_slot

    slots: tuple[SlotName, ...] = (
        "age",
        "sex",
        "comorbidities",
        "symptom_anchor",
        "symptom_quality",
        "symptom_severity",
        "symptom_duration",
        "provocative",
        "palliative",
    )
    for slot in slots:
        assert _question_matches_slot(
            question_template(slot, display_name="low back pain"),
            slot,
        )


def test_factor_match_allows_a_sentence_after_the_question():
    from app.orchestrator.question_planner import _question_matches_factor
    from app.services.agentic_graph_rag.ontology import get_factor_question_spec

    spec = get_factor_question_spec("Saddle anaesthesia")
    assert spec is not None
    composed = f"{spec.fallback} Thanks for telling me."
    assert _question_matches_factor(composed, spec)
    assert not _question_matches_factor("Thanks for telling me.", spec)


def test_route_question_uses_on_topic_reply_and_rejects_care_or_kg_leak():
    from app.orchestrator.intake_slots import question_template

    state = _asked_state(
        "47",
        asked_factor=None,
        slot_reply="accepted",
        intake_ack="Thanks — I've noted you're 47.",
        questions_asked=1,
    )
    good = "I appreciate you sharing that. How old are you in years?"
    accepted = run_route_turn(
        dict(state),
        model=_script(
            {"question_mode": True, "slot_being_asked": "age"},
            {"patient_response": good},
        ),
    )
    assert accepted["draft_response"] == good
    assert accepted["last_asked_slot"] == "age"
    assert accepted["questions_asked"] == 2

    # Off-topic question falls back to planned question template.
    off_topic = run_route_turn(
        dict(state),
        model=_script(
            {"question_mode": True, "slot_being_asked": "age"},
            {"patient_response": "What medications are you taking?"},
        ),
    )
    assert off_topic["draft_response"] == question_template("age")
    assert "medication" not in off_topic["draft_response"].casefold()

    # Affirmative care sentence and knowledge-graph jargon are rejected by wording checks.
    for bad in (
        "How old are you? Please go to the emergency department.",
        "How old are you? I checked the knowledge graph.",
    ):
        blocked = run_route_turn(
            dict(state),
            model=_script(
                {"question_mode": True, "slot_being_asked": "age"},
                {"patient_response": bad},
            ),
        )
        assert blocked["generator_failed"] is True
        assert "emergency department" not in (blocked.get("draft_response") or "").casefold()
        assert "knowledge graph" not in (blocked.get("draft_response") or "").casefold()
