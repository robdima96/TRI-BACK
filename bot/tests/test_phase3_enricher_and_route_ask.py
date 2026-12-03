"""Phase 3 regressions: LT-01, OR-03, LT-03, RT-02, and Plans/relax_constraints.md."""

from __future__ import annotations

import json
from unittest.mock import patch

from langchain_core.messages import HumanMessage

from app.config import settings
from app.orchestrator.coverage import evaluate_checklist_coverage
from app.orchestrator.intake_slots import floor_slot_definition, question_template
from app.orchestrator.nodes import encode_input_node, enrich_checklist_node
from app.services import utterance_spans
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.intake_enricher import (
    ENRICHMENT_RESPONSE_SCHEMA,
    UNUSABLE_REPLY_PREFIX,
    IntakeEnrichmentResult,
    propose_checklist_enrichment,
)


def test_lt01_single_utterance_classification_pass_across_encode_and_enrich(monkeypatch):
    monkeypatch.setattr(settings, "ner_load", False)
    monkeypatch.setattr(settings, "gliner_load", False)

    state = {
        "session_id": "sess-lt01",
        "messages": [HumanMessage(content="My back has been aching for 3 days.")],
        "message": "My back has been aching for 3 days.",
        "message_normalized": "My back has been aching for 3 days.",
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "extraction_history": [],
        "last_asked_slot": "symptom_duration",
        "comorbidities_acknowledged": True,
    }
    with patch(
        "app.orchestrator.nodes.classify_utterance",
        wraps=utterance_spans.classify_utterance,
    ) as spy_classify, patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(status="no_changes", summary_reason="ok"),
    ):
        encoded = encode_input_node(state)
        assert spy_classify.call_count == 1
        enrich_checklist_node(encoded)
        assert spy_classify.call_count == 1


def test_or03_pre_enricher_skips_whole_message_stuffing_and_keeps_offline_fallback():
    captured_checklists: list[list[dict]] = []

    def _fake_enricher(**kwargs):
        captured_checklists.append([dict(r) for r in kwargs["checklist"]])
        return IntakeEnrichmentResult(status="no_changes", summary_reason="none")

    state = {
        "session_id": "sess-or03-no-stuff",
        "message": "its always the same level of pain",
        "message_normalized": "its always the same level of pain",
        "turn_start_checklist": [
            {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "clinical_checklist": [
            {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "last_asked_slot": "provocative",
        "asked_factor": None,
        "comorbidities_acknowledged": True,
    }
    with patch("app.orchestrator.nodes.propose_checklist_enrichment", side_effect=_fake_enricher):
        out = enrich_checklist_node(state)

    assert len(captured_checklists) == 1
    assert not any(r.get("kind") == "provocative" for r in captured_checklists[0])
    assert not any(r.get("kind") == "provocative" for r in out["clinical_checklist"])

    # Offline fallback: when enrichment.status == "unavailable", credit_asked_slot_answer runs post-enricher.
    offline_state = {
        "session_id": "sess-or03-offline",
        "message": "Exercise",
        "message_normalized": "Exercise",
        "turn_start_checklist": [
            {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "clinical_checklist": [
            {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "last_asked_slot": "palliative",
        "asked_factor": None,
        "comorbidities_acknowledged": True,
    }
    with patch(
        "app.orchestrator.nodes.propose_checklist_enrichment",
        return_value=IntakeEnrichmentResult(status="unavailable", summary_reason="offline"),
    ):
        offline_out = enrich_checklist_node(offline_state)

    palliative_rows = [r for r in offline_out["clinical_checklist"] if r.get("kind") == "palliative"]
    assert len(palliative_rows) == 1
    assert palliative_rows[0]["text"] == "Exercise"


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_lt03_reuses_precomputed_coverage_when_checklist_unchanged(mock_cfg, mock_gen):
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Closed provocative and palliative.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [],
            "slot_updates": [
                {"slot": "provocative", "status": "empty", "text": "N/A"},
                {"slot": "palliative", "status": "empty", "text": "N/A"},
            ],
            "intake_ack": None,
            "chart_text": None,
        }
    )
    checklist = [
        {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"},
        {"id": "cl_age", "text": "40", "kind": "demographic", "source": "pattern", "label": "age"},
        {"id": "cl_sex", "text": "male", "kind": "demographic", "source": "pattern", "label": "sex"},
    ]
    pre_cov, assignments, _ = evaluate_checklist_coverage(
        checklist=checklist,
        comorbidities_acknowledged=True,
    )
    state = {
        "session_id": "sess-lt03",
        "message": "its kinda always the same",
        "message_normalized": "its kinda always the same",
        "turn_start_checklist": [dict(r) for r in checklist],
        "clinical_checklist": [dict(r) for r in checklist],
        "encoder_turn_items": [],
        "extraction_history": [],
        "messages": [],
        "last_asked_slot": "provocative",
        "asked_factor": None,
        "comorbidities_acknowledged": True,
        "coverage": pre_cov,
        "symptom_instances": pre_cov["symptom_instances"],
        "symptom_slot_assignments": assignments,
    }
    with patch(
        "app.services.intake_enricher.evaluate_checklist_coverage",
        wraps=evaluate_checklist_coverage,
    ) as spy_cov:
        enrich_checklist_node(state)
        assert spy_cov.call_count == 0


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_or03_open_slot_card_and_admin51_unchanging_pain_closes_both_slots(mock_cfg, mock_gen):
    for slot in (
        "age",
        "sex",
        "comorbidities",
        "symptom_anchor",
        "symptom_duration",
        "symptom_severity",
        "symptom_quality",
        "provocative",
        "palliative",
    ):
        defn = floor_slot_definition(slot, display_name="low back pain")  # type: ignore[arg-type]
        assert isinstance(defn, str) and len(defn) > 10

    assert "slot_updates" in ENRICHMENT_RESPONSE_SCHEMA["properties"]

    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Pain stays at the same level; nothing makes it worse or better.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [],
            "slot_updates": [
                {"slot": "provocative", "status": "empty", "text": "N/A"},
                {"slot": "palliative", "status": "empty", "text": "N/A"},
            ],
            "asked_factor_reply": "not_answered",
            "intake_ack": None,
            "chart_text": None,
        }
    )
    base_checklist = [
        {"id": "cl_age", "text": "45", "kind": "demographic", "source": "pattern", "label": "age"},
        {"id": "cl_sex", "text": "male", "kind": "demographic", "source": "pattern", "label": "sex"},
        {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"},
        {"id": "cl_q", "text": "aching", "kind": "symptom_quality", "source": "pattern", "label": "symptom_quality"},
        {"id": "cl_sev", "text": "5/10", "kind": "severity", "source": "pattern", "label": "symptom_severity"},
        {"id": "cl_dur", "text": "2 weeks", "kind": "duration", "source": "pattern", "label": "duration"},
    ]
    result = propose_checklist_enrichment(
        checklist=base_checklist,
        conversation_history=[
            {"role": "assistant", "content": "Is there anything that makes your low back pain worse?"}
        ],
        latest_user_message="its kinda always the same",
        last_asked_slot="provocative",
        last_asked_factor="Point tenderness",
        comorbidities_acknowledged=True,
    )

    prompt = mock_gen.call_args[0][0][0]["content"]
    assert "provocative:" in prompt
    assert "palliative:" in prompt
    assert "always the same" in prompt
    assert "Point tenderness" in prompt
    assert "not_answered" in prompt
    assert "Is there anything that makes your low back pain worse?" in prompt

    assert result.status == "applied"
    assert result.slot_reply == "empty"
    assert result.intake_ack is None
    assert result.resulting_checklist is not None
    by_kind = {row["kind"]: row for row in result.resulting_checklist}
    assert by_kind["provocative"]["text"] == "N/A"
    assert by_kind["provocative"]["source"] == "enricher"
    assert by_kind["palliative"]["text"] == "N/A"
    assert by_kind["palliative"]["source"] == "enricher"

    cov, _, _ = evaluate_checklist_coverage(
        checklist=result.resulting_checklist,
        comorbidities_acknowledged=True,
    )
    missing = {m["slot"] for m in cov["missing_slots"]}
    assert "provocative" not in missing
    assert "palliative" not in missing
    assert cov["ready_for_disposition"] is True


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_or03_partial_reply_closes_provocative_na_and_keeps_palliative_fact(mock_cfg, mock_gen):
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Nothing worsens the pain; lying down relieves it.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [
                {
                    "op": "add",
                    "text": "lying down",
                    "kind": "palliative",
                    "label": "palliative",
                    "reason": "Patient stated lying down helps.",
                }
            ],
            "slot_updates": [
                {"slot": "provocative", "status": "empty", "text": "N/A"},
                {"slot": "palliative", "status": "accepted", "text": "lying down"},
            ],
            "intake_ack": "Thanks — I've noted nothing makes it worse and lying down helps.",
            "chart_text": None,
        }
    )
    checklist = [
        {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"},
    ]
    result = propose_checklist_enrichment(
        checklist=checklist,
        latest_user_message="Nothing makes it worse, but lying down helps",
        last_asked_slot="provocative",
        comorbidities_acknowledged=True,
    )
    assert result.resulting_checklist is not None
    provoc = [r for r in result.resulting_checklist if r["kind"] == "provocative"]
    pall = [r for r in result.resulting_checklist if r["kind"] == "palliative"]
    assert len(provoc) == 1 and provoc[0]["text"] == "N/A"
    assert len(pall) == 1 and pall[0]["text"] == "lying down"
    assert result.slot_reply == "empty"
    assert result.intake_ack is None

    # Empty on an already-filled slot is ignored and never overwrites N/A with chart_text prose.
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Already filled.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [],
            "slot_updates": [
                {"slot": "palliative", "status": "empty", "text": "N/A"},
                {"slot": "provocative", "status": "empty", "text": "N/A"},
            ],
            "intake_ack": None,
            "chart_text": "Nothing worsens pain",
        }
    )
    second = propose_checklist_enrichment(
        checklist=result.resulting_checklist,
        latest_user_message="nothing",
        last_asked_slot="palliative",
        comorbidities_acknowledged=True,
    )
    assert second.status == "no_changes"
    assert second.resulting_checklist is None


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_or03_admin51_accepted_without_row_drops_ack_and_ungrounded_chart_text_rejected(
    mock_cfg, mock_gen
):
    # Case 1: admin_51 exact failure (accepted with zero checklist_operations + invented activity ack/chart_text)
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Patient says pain stays constant.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [],
            "slot_updates": [
                {
                    "slot": "provocative",
                    "status": "accepted",
                    "text": "Pain intensity remains constant regardless of activity",
                }
            ],
            "intake_ack": "Thank you, I have recorded how your pain responds to activity.",
            "chart_text": "Pain intensity remains constant regardless of activity.",
        }
    )
    checklist = [
        {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"},
    ]
    res_no_ops = propose_checklist_enrichment(
        checklist=checklist,
        latest_user_message="its kinda always the same",
        last_asked_slot="provocative",
        comorbidities_acknowledged=True,
    )
    assert res_no_ops.status == "no_changes"
    assert res_no_ops.slot_reply != "accepted"
    assert res_no_ops.intake_ack is None
    assert res_no_ops.resulting_checklist is None

    # Case 2: Even if checklist_operations adds "always the same", ungrounded chart_text & activity ack are rejected
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Added raw text.",
            "comorbidities_acknowledged": True,
            "checklist_operations": [
                {
                    "op": "add",
                    "text": "always the same",
                    "kind": "provocative",
                    "label": "provocative",
                    "reason": "Patient stated unchanging pain.",
                }
            ],
            "slot_updates": [
                {"slot": "provocative", "status": "accepted", "text": "always the same"}
            ],
            "intake_ack": "Thank you, I have recorded how your pain responds to activity.",
            "chart_text": "Pain intensity remains constant regardless of activity",
        }
    )
    res_ungrounded = propose_checklist_enrichment(
        checklist=checklist,
        latest_user_message="its kinda always the same",
        last_asked_slot="provocative",
        comorbidities_acknowledged=True,
    )
    assert res_ungrounded.resulting_checklist is not None
    provoc = [r for r in res_ungrounded.resulting_checklist if r["kind"] == "provocative"]
    assert len(provoc) == 1
    assert provoc[0]["text"] == "always the same"
    assert "activity" not in provoc[0]["text"].casefold()
    assert res_ungrounded.intake_ack is None


def test_rt02_route_ask_includes_patient_question_brief_unusable_and_ack(monkeypatch):
    monkeypatch.setattr(settings, "graphrag_load", False)

    seen_prompts: list[str] = []

    def _make_script(commit_obj: dict, reply_text: str):
        queue = [
            json.dumps(commit_obj),
            json.dumps(
                {
                    "patient_response": reply_text,
                    "named_factors": [],
                    "named_conditions": [],
                    "cited_chunk_ids": [],
                }
            ),
        ]

        def _call(messages: list[dict[str, str]]) -> str:
            seen_prompts.append(messages[-1]["content"])
            return queue.pop(0) if queue else ""

        return _call

    # 1. patient_question_brief (including factor name "Point tenderness") + template fallback
    brief = (
        "Point tenderness means one small spot on your spine hurts when touched; "
        "you do not need to press on your back right now."
    )
    qa_state = {
        "session_phase": "intake",
        "questions_asked": 2,
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "factor_states": {"Recent trauma": "affirmed"},
        "matched_factors": ["Recent trauma"],
        "messages": [{"role": "user", "content": "should I press on it?"}],
        "message": "should I press on it?",
        "message_normalized": "should I press on it?",
        "coverage": {
            "session_complete": True,
            "symptoms_complete": True,
            "ready_for_disposition": True,
            "missing_slots": [],
            "active_symptom_id": "s1",
            "symptom_instances": [
                {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
            ],
        },
        "force_factor_ask": "Point tenderness",
        "patient_question_brief": brief,
        "intake_ack": "Stale ack that must be cleared.",
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    seen_prompts.clear()
    out_qa = run_route_turn(
        qa_state,
        model=_make_script(
            {"question_mode": True, "asked_factor": "Point tenderness"},
            "What medications are you taking?",
        ),
    )
    assert out_qa["generator_failed"] is False
    assert out_qa["intake_ack"] is None
    assert out_qa.get("patient_question_brief") is None
    assert any("Clarification to include before the question:" in p for p in seen_prompts)
    assert out_qa["draft_response"].startswith(brief)
    assert "spot" in out_qa["draft_response"].casefold()

    # 2. slot_reply == "unusable" ("148" on age) + template fallback
    unusable_state = {
        "session_phase": "intake",
        "questions_asked": 1,
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        "factor_states": {},
        "matched_factors": [],
        "messages": [{"role": "user", "content": "148"}],
        "message": "148",
        "message_normalized": "148",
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
        "slot_reply": "unusable",
        "intake_ack": "Stale ack.",
        "disposition_mode": "deterministic",
        "risk_hits": [],
    }
    seen_prompts.clear()
    out_unusable = run_route_turn(
        unusable_state,
        model=_make_script(
            {"question_mode": True, "slot_being_asked": "age"},
            "What medications are you taking?",
        ),
    )
    assert out_unusable["generator_failed"] is False
    assert out_unusable["intake_ack"] is None
    assert any("Polite notice to include before re-asking:" in p for p in seen_prompts)
    assert out_unusable["draft_response"] == f"{UNUSABLE_REPLY_PREFIX} {question_template('age')}"

    # 3. Normal ask turn passes Target topic + Chart summary (no pre-baked intake_ack)
    ack_state = {
        **unusable_state,
        "slot_reply": "accepted",
        "intake_ack": "Legacy stale ack.",
        "checklist_notes": "coverage.ready_for_disposition: false\nrecorded age: 47\nopen slot: sex",
        "coverage": {
            "session_complete": False,
            "symptoms_complete": False,
            "ready_for_disposition": False,
            "missing_slots": [{"slot": "sex", "satisfied": False}],
            "active_symptom_id": "s1",
            "symptom_instances": [
                {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
            ],
        },
    }
    seen_prompts.clear()
    out_ack = run_route_turn(
        ack_state,
        model=_make_script(
            {"question_mode": True, "slot_being_asked": "sex"},
            f"Thanks — I've noted you're 47. {question_template('sex')}",
        ),
    )
    assert out_ack["generator_failed"] is False
    assert any("Target topic:" in p and "Chart summary:" in p for p in seen_prompts)
    assert not any("Brief acknowledgement to include before the question:" in p for p in seen_prompts)
    assert out_ack["intake_ack"] is None
    assert out_ack["draft_response"].startswith("Thanks — I've noted you're 47.")


def test_diurnal_morning_pain_extracts_provocative_palliative_and_fluctuating():
    from app.orchestrator.coverage import evaluate_checklist_coverage
    from app.services.encoder import build_clinical_checklist
    from app.services.rag.factor_matcher import match_turn_to_factors, merge_factor_states

    msg = "It's really severe in the morning and gets better throughout the day"
    cl = build_clinical_checklist(msg)
    items = [it.model_dump() for it in cl.items]
    kinds = {it["kind"] for it in items}
    assert "severity" in kinds
    assert "provocative" in kinds
    assert "palliative" in kinds

    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=items,
        source_message=msg,
    )
    states = merge_factor_states({}, matches)
    assert states.get("Severe pain") == "affirmed"
    assert states.get("Fluctuating pain") == "affirmed"

    checklist = [
        {"text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom", "confirmed": True},
        *items,
    ]
    report, _, _ = evaluate_checklist_coverage(
        checklist=checklist,
        comorbidities_acknowledged=True,
        require_confirmed_gliner=True,
    )
    missing = {m["slot"] for m in report["missing_slots"]}
    assert "palliative" not in missing
    assert "provocative" not in missing
    assert "symptom_severity" not in missing
    assert "symptom_quality" in missing


@patch("app.services.intake_enricher.generate_from_messages")
@patch("app.services.intake_enricher.generator_model_configured", return_value=True)
def test_free_text_movement_reply_affirms_movement_related_pain_factor(mock_cfg, mock_gen):
    from app.services.rag.factor_matcher import match_turn_to_factors, merge_factor_states

    msg = "it's better once I get moving"
    mock_gen.return_value = json.dumps(
        {
            "summary_reason": "Patient stated movement helps their pain.",
            "comorbidities_acknowledged": False,
            "checklist_operations": [
                {
                    "op": "add",
                    "text": "better once I get moving",
                    "kind": "palliative",
                    "label": "palliative",
                    "reason": "Movement relieves pain.",
                }
            ],
            "slot_updates": [],
            "asked_factor_reply": None,
            "chart_text": None,
        }
    )
    res = propose_checklist_enrichment(
        checklist=[
            {"id": "cl_sx", "text": "low back pain", "kind": "ner_entity", "source": "profile", "label": "symptom"}
        ],
        latest_user_message=msg,
        last_asked_factor="Movement-related pain",
    )
    assert res.asked_factor_reply == "affirmed"

    matches = match_turn_to_factors(
        prior_checklist=[],
        current_checklist=res.resulting_checklist or [],
        source_message=msg,
    )
    states = merge_factor_states({}, matches)
    assert states.get("Movement-related pain") == "affirmed"


def test_route_step1_documents_update_checklist_and_mechanical_confirmation(monkeypatch):
    from app.services.checklist_notes import format_checklist_notes

    monkeypatch.setattr(settings, "graphrag_load", False)
    coverage = {
        "session_complete": True,
        "symptoms_complete": True,
        "ready_for_disposition": True,
        "missing_slots": [],
        "active_symptom_id": "s1",
        "symptom_instances": [
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
    }
    notes = format_checklist_notes(
        coverage=coverage,
        factor_states={"Male sex": "affirmed", "Severe pain": "affirmed"},
        clinical_checklist=[
            {"text": "30", "kind": "demographic", "source": "pattern", "label": "age"},
            {"text": "severe", "kind": "severity", "source": "pattern", "label": "symptom_severity"},
        ],
        disposition_mode="deterministic",
        require_confirmed_gliner=True,
    )
    assert "mechanical confirmation: open" in notes
    assert "recorded age: 30" in notes
    assert "recorded severity: severe" in notes

    seen_prompts: list[str] = []
    replies = [
        json.dumps({"question_mode": True, "asked_factor": "Osteoarthritis"}),
        json.dumps(
            {
                "patient_response": "Have you been told you have osteoarthritis in your spine?",
                "named_factors": [],
                "named_conditions": [],
                "cited_chunk_ids": [],
            }
        ),
    ]

    def _capture(messages):
        seen_prompts.append(messages[-1]["content"])
        return replies.pop(0)

    out = run_route_turn(
        {
            "session_phase": "intake",
            "questions_asked": 3,
            "clinical_checklist": [],
            "factor_states": {"Male sex": "affirmed", "Severe pain": "affirmed"},
            "matched_factors": [],
            "messages": [{"role": "user", "content": "I have type 1 diabetes"}],
            "message": "I have type 1 diabetes",
            "message_normalized": "I have type 1 diabetes",
            "coverage": coverage,
            "checklist_notes": notes,
            "disposition_mode": "deterministic",
            "risk_hits": [],
        },
        model=_capture,
    )
    assert out["generator_failed"] is False
    step1 = seen_prompts[0]
    assert "reply" not in step1.casefold()
    assert '"op": "add"' in step1
    assert '"set_polarity"' in step1
    assert "mechanical confirmation: open" in step1

