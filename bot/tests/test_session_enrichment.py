"""Session enrichment helpers."""

from app.orchestrator.checklist import merge_checklist_items
from app.schemas import ChecklistItem
from app.session_enrichment import (
    build_disposition_record,
    build_intake_record,
    build_orchestrator_snapshot,
    compact_graph_for_session,
    default_engagement,
    default_session_fields,
    engagement_from_messages,
    exposed_chat_graph,
    hide_participant_graphs,
    is_disposition_turn,
    new_items_added,
    skip_disposition_record,
    slim_factor_matching_audit,
)
from app.session_store import (
    is_study_session_id,
    merge_messages_preserving_study,
    merge_session_fields,
    session_file_path,
)


def test_new_items_added_tracks_incremental_checklist_changes():
    prior = [
        {"text": "70", "kind": "age", "source": "llm", "label": "age"},
    ]
    current = [
        ChecklistItem(text="70", kind="age", source="llm", label="age"),
        ChecklistItem(text="pain", kind="symptom", source="llm", label="symptom"),
    ]
    merged = merge_checklist_items(prior, current)
    added = new_items_added(prior, merged)
    assert len(added) == 1
    assert added[0]["text"] == "pain"


def test_engagement_from_messages_counts_user_turns():
    messages = [
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "knee pain"},
    ]
    engagement = engagement_from_messages(messages, existing=default_engagement())
    assert len(engagement["turns"]) == 2
    assert engagement["total_user_words"] == 4


def test_study_session_filenames_are_literal(tmp_path):
    assert is_study_session_id("admin_15")
    assert is_study_session_id("user_55")
    assert is_study_session_id("425_1")
    assert not is_study_session_id("sess-multi-1")
    assert session_file_path("admin_15", root=tmp_path).name == "admin_15.json"
    assert session_file_path("ad-hoc", root=tmp_path).name.startswith("sess_")


def test_compact_graph_strips_duplicated_fields():
    compact = compact_graph_for_session(
        {
            "trace_id": "t1",
            "checklist_items": [{"text": "x"}],
            "matched_factors": ["Age over 50"],
            "candidate_conditions": ["Fracture"],
            "factor_matching": {"summary": {}},
            "agent_trace": {"status": "ok"},
            "steps": [{"title": "seed"}],
        }
    )
    assert compact is not None
    assert compact["trace_id"] == "t1"
    assert compact["steps"]
    assert "checklist_items" not in compact
    assert "matched_factors" not in compact
    assert "candidate_conditions" not in compact
    assert "factor_matching" not in compact
    assert "agent_trace" not in compact


def test_slim_factor_audit_drops_partitions():
    slim = slim_factor_matching_audit(
        {
            "summary": {"matched_count": 1},
            "items": [{"status": "matched"}],
            "gaps": [],
            "matched": [{"status": "matched"}],
            "unmatched": [],
        }
    )
    assert slim is not None
    assert "matched" not in slim
    assert "unmatched" not in slim
    assert slim["items"]


def test_orchestrator_snapshot_includes_safety_fields_and_does_not_duplicate_kg_board():
    board = {"consultation_phase": "intake", "budget": {"questions_asked": 2}}
    snap = build_orchestrator_snapshot(
        {
            "risk_hits": ["cancer_history"],
            "escalated": True,
            "safety_reason": "risk_policy",
            "question_mode": False,
            "questions_asked": 2,
            "coverage": {"ready_for_disposition": True, "missing_slots": []},
            "generator_failed": False,
            "generator_failure_kind": None,
            "kg_board": board,
            "agent_trace": {"mode": "amie_kg", "status": "ok", "steps": []},
        },
        turn_index=3,
    )
    assert snap["risk_hits"] == ["cancer_history"]
    assert snap["escalated"] is True
    assert snap["safety_reason"] == "risk_policy"
    assert snap["coverage_ready"] is True
    assert snap["factor_states"] == {}
    assert snap["generator_failed"] is False
    assert snap["generator_failure_kind"] is None
    assert "kg_board" not in snap
    assert "kg_board" not in (snap["agent_trace"] or {})

    intake = build_intake_record(
        {
            "question_mode": True,
            "slots_being_asked": ["age"],
            "asked_factors": [],
            "kg_board": board,
            "agent_trace": {"mode": "amie_kg", "status": "ok", "steps": []},
        },
        turn_index=1,
    )
    assert intake is not None
    assert "kg_board" not in intake
    assert "kg_board" not in (intake["agent_trace"] or {})

    disp = build_disposition_record(
        {
            "question_mode": False,
            "final_response": "Please arrange routine care.",
            "kg_board": board,
            "agent_trace": {"mode": "amie_kg", "status": "ok", "steps": []},
        },
        turn_index=2,
    )
    assert disp is not None
    assert "kg_board" not in disp
    assert "kg_board" not in (disp["agent_trace"] or {})


def test_orchestrator_snapshot_tracks_plural_ask_targets():
    snap = build_orchestrator_snapshot(
        {
            "question_mode": True,
            "slots_being_asked": ["age", "sex"],
            "asked_factors": ["Saddle anaesthesia"],
        },
        turn_index=2,
    )
    assert snap["slots_being_asked"] == ["age", "sex"]
    assert snap["asked_factors"] == ["Saddle anaesthesia"]
    assert "slot_being_asked" not in snap
    assert "asked_factor" not in snap
    assert "slot_reply" not in snap
    assert "intake_ack" not in snap


def test_orchestrator_snapshot_includes_generator_failure_kind():
    snap = build_orchestrator_snapshot(
        {
            "escalated": False,
            "safety_reason": "system_failure:generator_unavailable",
            "generator_failed": True,
            "generator_failure_kind": "empty",
        },
        turn_index=8,
    )
    assert snap["escalated"] is False
    assert snap["generator_failed"] is True
    assert snap["generator_failure_kind"] == "empty"


def test_orchestrator_snapshot_includes_factor_states():
    snap = build_orchestrator_snapshot(
        {
            "question_mode": True,
            "factor_states": {"Bladder dysfunction": "denied"},
        },
        turn_index=2,
    )
    assert snap["factor_states"] == {"Bladder dysfunction": "denied"}


def test_disposition_turn_is_advice_only():
    advice = {
        "question_mode": False,
        "canned_dormant": False,
        "generator_failed": False,
        "escalated": False,
        "session_phase": "dormant",
    }
    assert is_disposition_turn(advice)
    assert is_disposition_turn(dict(advice))
    assert not is_disposition_turn({**advice, "question_mode": True})
    assert not is_disposition_turn({**advice, "escalated": True})
    assert not is_disposition_turn({**advice, "canned_dormant": True})
    assert not is_disposition_turn({**advice, "closing_prompt": True})
    assert not is_disposition_turn(
        {**advice, "generator_failed": True, "session_phase": "intake"}
    )
    assert not is_disposition_turn({**advice, "session_phase": "intake"})


def test_disposition_skipped_on_question_mode():
    assert (
        build_disposition_record(
            {"question_mode": True, "matched_factors": ["Age over 50"]},
            turn_index=1,
        )
        is None
    )


def test_disposition_skipped_on_canned_dormant_kept_on_generator_failure():
    assert skip_disposition_record({"canned_dormant": True, "question_mode": False})
    assert not skip_disposition_record(
        {"generator_failed": True, "question_mode": False, "canned_dormant": False}
    )
    assert (
        build_disposition_record(
            {
                "canned_dormant": True,
                "question_mode": False,
                "final_response": "Have your symptoms changed?",
                "graph_traversal": {"trace_id": "old"},
            },
            turn_index=4,
        )
        is None
    )
    rec = build_disposition_record(
        {
            "generator_failed": True,
            "question_mode": False,
            "canned_dormant": False,
            "final_response": "I'm temporarily unable to generate a recommendation",
            "escalated": False,
            "safety_reason": "system_failure:generator_unavailable",
        },
        turn_index=3,
    )
    assert rec is not None
    assert rec["safety_reason"] == "system_failure:generator_unavailable"


def test_merge_preserves_disposition_after_question_turn():
    existing = {
        "session_id": "s1",
        "disposition_history": [
            {
                "turn_index": 2,
                "matched_factors": ["Age over 50"],
                "candidate_conditions": ["Fracture"],
            }
        ],
        "matched_factors": ["Age over 50"],
        "candidate_conditions": ["Fracture"],
        "graph_traversal": {"trace_id": "keep-me"},
        "agent_trace": {"status": "ok"},
    }
    merged = merge_session_fields(
        existing,
        {
            "clinical_checklist": [{"text": "pain", "kind": "symptom", "source": "llm", "label": "symptom"}],
            "orchestrator": {
                "turn_index": 3,
                "question_mode": True,
                "escalated": False,
                "risk_hits": [],
                "safety_reason": None,
            },
            # Accidental empties from a question turn must not wipe.
            "matched_factors": [],
            "candidate_conditions": [],
            "graph_traversal": None,
            "agent_trace": None,
        },
    )
    assert merged["matched_factors"] == ["Age over 50"]
    assert merged["candidate_conditions"] == ["Fracture"]
    assert merged["graph_traversal"]["trace_id"] == "keep-me"
    assert merged["agent_trace"]["status"] == "ok"
    assert len(merged["disposition_history"]) == 1
    assert merged["orchestrator"]["question_mode"] is True
    assert len(merged["orchestrator_history"]) == 1


def test_merge_appends_disposition_history():
    existing = {
        "session_id": "s1",
        "disposition_history": [],
        "orchestrator_history": [],
    }
    merged = merge_session_fields(
        existing,
        {
            "disposition": {
                "turn_index": 4,
                "matched_factors": ["Diabetes"],
                "candidate_conditions": ["Infection"],
                "graph_traversal": {"trace_id": "d1"},
                "factor_matching_audit": {"summary": {}},
                "agent_trace": None,
                "traversed_chunk_ids": ["c1"],
            }
        },
    )
    assert len(merged["disposition_history"]) == 1
    assert merged["matched_factors"] == ["Diabetes"]
    assert merged["graph_traversal"]["trace_id"] == "d1"


def test_intake_stamp_uses_paired_assistant_id_not_turn_index():
    merged = merge_session_fields(
        {"session_id": "s1", "intake_history": [], "messages": []},
        {
            "messages": [
                {"role": "assistant", "content": "Welcome."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
            ],
            "orchestrator": {"question_mode": True, "questions_asked": 1},
            "intake": {
                "turn_index": 1,
                "slots_being_asked": ["age"],
                "asked_factors": [],
                "question_reason": "amie_kg:ask_slot",
            },
        },
    )
    assert merged["messages"][0].get("message_id") in (None, "")
    assert merged["messages"][1]["message_id"] == "msg_000_u"
    assert merged["messages"][2]["message_id"] == "msg_000"
    assert merged["intake_history"][0]["message_id"] == "msg_000"
    assert merged["intake_history"][0]["slots_being_asked"] == ["age"]

    later = merge_session_fields(
        merged,
        {
            "messages": [
                {"role": "assistant", "content": "Welcome."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
                {"role": "user", "content": "47"},
                {"role": "assistant", "content": "What sex were you assigned at birth?"},
            ],
            "intake": {
                "turn_index": 2,
                "slots_being_asked": ["sex"],
                "asked_factors": [],
            },
        },
    )
    assert later["intake_history"][0]["message_id"] == "msg_000"
    assert later["intake_history"][0]["slots_being_asked"] == ["age"]
    assert later["messages"][4]["message_id"] == "msg_001"
    assert later["intake_history"][1]["message_id"] == "msg_001"
    assert later["intake_history"][1]["slots_being_asked"] == ["sex"]


def test_merge_appends_intake_history_and_preserves_on_disposition():
    existing = {
        "session_id": "s1",
        "intake_history": [],
        "orchestrator_history": [],
        "factor_states": {"Neuro sensory deficit": "affirmed"},
    }
    merged = merge_session_fields(
        existing,
        {
            "intake": {
                "turn_index": 2,
                "asked_factors": ["Saddle anaesthesia"],
                "question_reason": "amie_kg:ask_factor",
                "factor_states": {"Neuro sensory deficit": "affirmed"},
            }
        },
    )
    assert len(merged["intake_history"]) == 1

    later = merge_session_fields(
        merged,
        {
            "disposition": {
                "turn_index": 4,
                "matched_factors": ["Neuro sensory deficit"],
                "graph_traversal": {"trace_id": "d1"},
            },
        },
    )
    assert later["graph_traversal"]["trace_id"] == "d1"
    assert len(later["intake_history"]) == 1
    assert later["factor_states"]["Neuro sensory deficit"] == "affirmed"


def test_exposed_chat_graph_hidden_on_question_turns():
    graph = exposed_chat_graph(
        {
            "question_mode": True,
            "graph_traversal": {"trace_id": "g1"},
        }
    )
    assert graph is None


def test_exposed_chat_graph_on_disposition():
    graph = exposed_chat_graph(
        {
            "question_mode": False,
            "graph_traversal": {"trace_id": "g1"},
        }
    )
    assert graph == {"trace_id": "g1"}


def test_exposed_chat_graph_hidden_on_canned_and_generator_failure():
    payload = {
        "question_mode": False,
        "graph_traversal": {"trace_id": "g1"},
    }
    assert hide_participant_graphs({**payload, "canned_dormant": True})
    assert exposed_chat_graph({**payload, "canned_dormant": True}) is None
    assert hide_participant_graphs({**payload, "generator_failed": True})
    assert exposed_chat_graph({**payload, "generator_failed": True}) is None
    assert hide_participant_graphs({**payload, "closing_prompt": True})
    assert exposed_chat_graph({**payload, "closing_prompt": True}) is None


def test_merge_messages_preserves_feedback_and_message_id():
    existing = [
        {"role": "user", "content": "hi", "message_id": "msg_000"},
        {
            "role": "assistant",
            "content": "How old are you?",
            "message_id": "msg_001",
            "feedback": {"rating": "up", "rated_at": "2026-08-05T12:00:00+00:00"},
        },
    ]
    incoming = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "How old are you?"},
        {"role": "user", "content": "50"},
        {"role": "assistant", "content": "What sex?"},
    ]
    merged = merge_messages_preserving_study(existing, incoming)
    assert merged[1]["feedback"]["rating"] == "up"
    assert merged[1]["message_id"] == "msg_001"
    assert merged[3]["content"] == "What sex?"


def test_merge_messages_keeps_study_intro_prefix_and_feedback():
    existing = [
        {
            "role": "assistant",
            "content": "Welcome to TRI-BACK.",
            "message_id": "msg_intro",
            "feedback": {"rating": "up", "rated_at": "t0"},
        },
        {"role": "user", "content": "low back pain", "message_id": "msg_000_u"},
        {
            "role": "assistant",
            "content": "How old are you?",
            "message_id": "msg_000",
            "feedback": {"rating": "down", "rated_at": "t1"},
        },
    ]
    incoming = [
        {"role": "user", "content": "low back pain"},
        {"role": "assistant", "content": "How old are you?"},
    ]
    merged = merge_messages_preserving_study(existing, incoming)
    assert merged[0]["message_id"] == "msg_intro"
    assert merged[0]["feedback"]["rating"] == "up"
    assert merged[1]["content"] == "low back pain"
    assert merged[2]["feedback"]["rating"] == "down"
    assert merged[2]["message_id"] == "msg_000"


def test_fill_keeps_study_ids_and_assigns_when_absent():
    kept = merge_session_fields(
        {
            "messages": [
                {"role": "user", "content": "hi", "message_id": "msg_000_u"},
                {
                    "role": "assistant",
                    "content": "How old are you?",
                    "message_id": "msg_000",
                },
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
            ],
            "orchestrator": {"question_mode": True, "questions_asked": 1},
        },
    )
    assert kept["messages"][0]["message_id"] == "msg_000_u"
    assert kept["messages"][1]["message_id"] == "msg_000"

    fresh = merge_session_fields(
        {"messages": []},
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
            ],
            "orchestrator": {"question_mode": True},
        },
    )
    assert fresh["messages"][0]["message_id"] == "msg_000_u"
    assert fresh["messages"][1]["message_id"] == "msg_000"
    assert fresh["messages"][1]["question_mode"] is True

    with_intro = merge_session_fields(
        {"messages": []},
        {
            "messages": [
                {"role": "assistant", "content": "Welcome.", "message_id": "msg_intro"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
            ]
        },
    )
    assert with_intro["messages"][0]["message_id"] == "msg_intro"
    assert with_intro["messages"][1]["message_id"] == "msg_000_u"
    assert with_intro["messages"][2]["message_id"] == "msg_000"

    unlabeled_intro = merge_session_fields(
        {"messages": []},
        {
            "messages": [
                {"role": "assistant", "content": "Welcome."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "How old are you?"},
            ]
        },
    )
    assert unlabeled_intro["messages"][0].get("message_id") in (None, "")
    assert unlabeled_intro["messages"][2]["message_id"] == "msg_000"


def test_merge_session_fields_keeps_feedback_when_bot_rewrites_messages():
    existing = {
        "session_id": "admin_1",
        "messages": [
            {"role": "user", "content": "hello", "message_id": "msg_000"},
            {
                "role": "assistant",
                "content": "How old are you?",
                "message_id": "msg_001",
                "feedback": {"rating": "down", "rated_at": "t0"},
            },
        ],
        "engagement": {"feedback_up_count": 0, "feedback_down_count": 1, "turns": []},
    }
    merged = merge_session_fields(
        existing,
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "How old are you?"},
                {"role": "user", "content": "50"},
                {"role": "assistant", "content": "Next?"},
            ],
        },
    )
    assert merged["messages"][1]["feedback"]["rating"] == "down"
    assert merged["messages"][1]["message_id"] == "msg_001"


def test_engagement_from_messages_counts_feedback_ratings():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "a", "feedback": {"rating": "up"}},
        {"role": "user", "content": "more"},
        {"role": "assistant", "content": "b", "feedback": {"rating": "down"}},
    ]
    engagement = engagement_from_messages(messages, existing=default_engagement())
    assert engagement["feedback_up_count"] == 1
    assert engagement["feedback_down_count"] == 1


def test_default_session_fields_include_generator_provenance_and_escalation():
    from app.config import settings

    fields = default_session_fields("425_1")
    assert fields["generator_backend"] == settings.generator_backend
    assert fields["generator_model"] == settings.generator_model
    assert fields["escalated"] is False
    assert fields["safety_reason"] is None
    assert "checklist_notes" not in fields


def test_extract_bot_turn_interventions_covers_all_canonical_keys_in_order():
    from app.session_enrichment import (
        CANONICAL_BOT_INTERVENTION_KEYS,
        extract_bot_turn_interventions,
    )

    state = {
        "escalated": True,
        "generator_failed": True,
        "agent_trace": {
            "agent_below_floor_clamped": True,
            "notes": [
                "rail_override:triage_floor_clamped:urgent_care->emergency_care",
                "rail_fallback:top_kg_gap",
                "rail_fallback:top_hpi_slot",
                "rail_override:no_remaining_targets",
                "rail_override:force_advise",
                "step2_retry:malformed_json",
                "free_llm_retry",
                "step3_retry",
                "step3_wording_repair:1",
                "rail_fallback:top_kg_gap",  # duplicate must be deduplicated
            ],
        },
    }
    turn_ext = {
        "llm_attempts": 2,
        "retried": True,
        "retry_reasons": ["empty_extraction"],
        "rejected_factors": [
            {"factor": "Age over 50", "reason": "threshold_gate_override_to_denied"},
            {"factor": "Severe pain", "reason": "threshold_gate_failed"},
            {"factor": "Fever", "reason": "bare_reply_override"},
            {"factor": "Chills", "reason": "negated_evidence_span"},
        ],
        "accepted_factors": [
            {"factor": "Night sweats", "source": "bare_reply_backfill"},
        ],
    }
    tags = extract_bot_turn_interventions(state, turn_ext)
    assert tags == list(CANONICAL_BOT_INTERVENTION_KEYS)


def test_extract_bot_turn_interventions_does_not_leak_previous_turn_extraction():
    from app.session_enrichment import (
        build_orchestrator_snapshot,
        current_turn_extraction,
        extract_bot_turn_interventions,
    )

    prev_ext = {
        "turn_index": 1,
        "user_message": "I am 35 with back pain",
        "llm_attempts": 2,
        "retried": True,
        "rejected_factors": [{"factor": "Age over 50", "reason": "threshold_gate_failed"}],
    }

    # Turn 2 escalated: Step 1 did not run; must NOT attribute Turn 1's extraction
    escalated_state = {
        "escalated": True,
        "extraction_history": [prev_ext],
        "messages": [
            {"role": "user", "content": "I am 35 with back pain"},
            {"role": "assistant", "content": "Tell me more."},
            {"role": "user", "content": "I have chest pain"},
        ],
        "message": "I have chest pain",
    }
    assert current_turn_extraction(escalated_state, turn_index=2) is None
    snap = build_orchestrator_snapshot(escalated_state, turn_index=2)
    assert snap["turn_interventions"] == ["policy_override"]

    # Turn 2 with explicit turn_extraction=None (cleared in preprocess) must not fall back
    cleared_state = {
        "turn_extraction": None,
        "extraction_history": [prev_ext],
        "generator_failed": True,
        "agent_trace": {"notes": ["step1_retry:malformed_json"]},
    }
    assert current_turn_extraction(cleared_state, turn_index=2) is None
    assert extract_bot_turn_interventions(cleared_state) == [
        "step1_retry",
        "system_failure",
    ]

    # Turn 2 non-escalated with stale turn_index=1 in extraction_history
    stale_state = {
        "extraction_history": [prev_ext],
        "messages": [
            {"role": "user", "content": "I am 35 with back pain"},
            {"role": "assistant", "content": "How severe is it?"},
            {"role": "user", "content": "okay thanks"},
        ],
        "message": "okay thanks",
    }
    assert current_turn_extraction(stale_state, turn_index=2) is None
    assert build_orchestrator_snapshot(stale_state, turn_index=2)["turn_interventions"] == []

    # Matching turn_index=1 extracts cleanly
    matching_state = {
        "extraction_history": [prev_ext],
        "messages": [{"role": "user", "content": "I am 35 with back pain"}],
        "message": "I am 35 with back pain",
    }
    assert current_turn_extraction(matching_state, turn_index=1) == prev_ext
    assert build_orchestrator_snapshot(matching_state, turn_index=1)["turn_interventions"] == [
        "threshold_gate_failed",
        "step1_retry",
    ]


def test_critique_thought_extraction_and_standardized_vs_legacy_retry_tags():
    from app.session_enrichment import extract_bot_turn_interventions

    # 1. amie_kg Step 3 critique step extracted uniformly on snapshot, intake, and disposition traces
    kg_trace = {
        "mode": "amie_kg",
        "status": "ok",
        "notes": ["step3_retry"],
        "steps": [
            {"step": 1, "status": "analyze", "thought": "Step 1 grounding summary."},
            {"step": 2, "status": "decide", "thought": "Step 2 decision to advise urgent care."},
            {
                "step": 3,
                "status": "critique",
                "thought": "Draft is clear, empathetic, and states urgent care clearly.",
                "action": {"name": "critique_and_refine", "arguments": {"decision": "advise"}},
                "raw": '{"critique": "Draft is clear, empathetic, and states urgent care clearly."}',
            },
        ],
    }
    kg_state = {
        "disposition_mode": "amie_kg",
        "question_mode": False,
        "final_response": "Please arrange urgent care today.",
        "agent_trace": kg_trace,
    }
    snap = build_orchestrator_snapshot(kg_state, turn_index=3)
    assert snap["analyze_thought"] == "Step 1 grounding summary."
    assert snap["decide_thought"] == "Step 2 decision to advise urgent care."
    assert snap["critique_thought"] == "Draft is clear, empathetic, and states urgent care clearly."
    assert (
        snap["agent_trace"]["critique_thought"]
        == "Draft is clear, empathetic, and states urgent care clearly."
    )
    assert snap["turn_interventions"] == ["step3_retry"]

    disp = build_disposition_record(kg_state, turn_index=3)
    assert disp is not None
    assert (
        disp["agent_trace"]["critique_thought"]
        == "Draft is clear, empathetic, and states urgent care clearly."
    )

    intake = build_intake_record(
        {
            "disposition_mode": "amie_kg",
            "question_mode": True,
            "asked_factors": ["Saddle anaesthesia"],
            "agent_trace": kg_trace,
        },
        turn_index=2,
    )
    assert intake is not None
    assert (
        intake["agent_trace"]["critique_thought"]
        == "Draft is clear, empathetic, and states urgent care clearly."
    )

    # 2. amie_llm Step 3 critique step extracted uniformly alongside standardized retries
    amie_llm_state = {
        "disposition_mode": "amie_llm",
        "question_mode": False,
        "agent_trace": {
            "mode": "amie_llm",
            "status": "ok",
            "notes": ["step1_retry", "step2_retry", "step3_retry", "step3_wording_repair:1"],
            "steps": [
                {"step": 1, "status": "analyze", "thought": "AMIE LLM clinical summary."},
                {"step": 2, "status": "decide", "thought": "AMIE LLM decision thought."},
                {
                    "step": 3,
                    "status": "critique",
                    "thought": "AMIE LLM self-critique note.",
                    "action": {"name": "critique_and_refine", "arguments": {"decision": "advise"}},
                },
            ],
        },
    }
    amie_snap = build_orchestrator_snapshot(amie_llm_state, turn_index=2)
    assert amie_snap["critique_thought"] == "AMIE LLM self-critique note."
    assert amie_snap["agent_trace"]["critique_thought"] == "AMIE LLM self-critique note."
    assert amie_snap["turn_interventions"] == [
        "step1_retry",
        "step2_retry",
        "step3_retry",
        "step3_wording_repair",
    ]

    # 3. Legacy retry tags remain recognized for archived sessions
    assert extract_bot_turn_interventions(
        {"agent_trace": {"notes": ["free_llm_retry"]}},
        None,
    ) == ["step2_retry"]
    assert extract_bot_turn_interventions(
        {"agent_trace": {"notes": ["amie_llm_retry:step1", "amie_llm_retry:step3"]}},
        None,
    ) == ["step2_retry"]
    assert extract_bot_turn_interventions(
        {"agent_trace": {"notes": ["step3_retry:malformed_json"]}},
        None,
    ) == ["step3_retry"]


