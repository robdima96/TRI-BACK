"""Shared session snapshot helpers (extraction history, engagement, disposition)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.config import _normalize_ablation_toggles, default_ablation_toggles, settings
from app.domains.registry import DEFAULT_DOMAIN_ID
from app.orchestrator.checklist import checklist_row_key
from app.orchestrator.messages import user_message_count
from app.schemas import Evidence

# Ordered canonical per-turn intervention / retry keys aligned with Evaluation's
# INTERVENTION_SPEC audit catalog.
CANONICAL_BOT_INTERVENTION_KEYS: tuple[str, ...] = (
    "triage_floor_clamped",
    "policy_override",
    "rail_fallback:top_kg_gap",
    "rail_fallback:top_hpi_slot",
    "rail_override:no_remaining_targets",
    "rail_override:force_advise",
    "threshold_gate_override_to_denied",
    "threshold_gate_failed",
    "bare_reply_override",
    "bare_reply_backfill",
    "negated_evidence_span",
    "step1_retry",
    "step2_retry",
    "step3_retry",
    "step3_wording_repair",
    "system_failure",
)

# Top-level keys that hold the latest disposition snapshot. Never wipe these
# when a later turn is question-mode / empty.
DISPOSITION_SNAPSHOT_KEYS: tuple[str, ...] = (
    "matched_factors",
    "candidate_conditions",
    "traversed_chunk_ids",
    "factor_matching_audit",
    "agent_trace",
    "graph_traversal",
    "reasoning_steps",
)

PRESERVE_IF_EMPTY_KEYS: tuple[str, ...] = (
    DISPOSITION_SNAPSHOT_KEYS + ("clinical_checklist",)
)


def hide_participant_graphs(state: dict[str, Any]) -> bool:
    """True when this turn must not show graph / factor lists to the client."""
    return bool(
        state.get("question_mode")
        or state.get("canned_dormant")
        or state.get("closing_prompt")
        or state.get("generator_failed")
    )


def skip_disposition_record(state: dict[str, Any]) -> bool:
    """True when this turn must not append disposition_history.

    Failed generate still writes an audit row; canned dormant and questions do not.
    """
    return bool(
        state.get("question_mode")
        or state.get("canned_dormant")
        or state.get("closing_prompt")
    )


def is_disposition_turn(state: dict[str, Any]) -> bool:
    """True when this turn is the clinical advice itself.

    Hard-risk escalation, intake questions, the post-advice canned reply, and
    generator-failure stubs are not advice turns. ``session_phase`` is dormant
    on the advice turn; ``escalated`` keeps a hard-risk turn out.
    """
    if (
        state.get("question_mode")
        or state.get("canned_dormant")
        or state.get("closing_prompt")
        or state.get("generator_failed")
        or state.get("escalated")
    ):
        return False
    return (state.get("session_phase") or "") == "dormant"


def exposed_chat_graph(state: dict[str, Any]) -> dict[str, Any] | None:
    """Participant-facing graph payload. Hidden on question, canned, or failed-generate turns."""
    if hide_participant_graphs(state):
        return None
    graph = state.get("graph_traversal")
    return graph if isinstance(graph, dict) else None


def _clean_slot_names(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item and item not in out:
            out.append(item)
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def new_items_added(
    prior: list[dict[str, Any]],
    merged: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen = {checklist_row_key(i) for i in prior}
    return [dict(x) for x in merged if checklist_row_key(x) not in seen]


def append_turn_extraction(
    history: list[dict[str, Any]] | None,
    turn_record: dict[str, Any],
) -> list[dict[str, Any]]:
    out = list(history or [])
    out.append(turn_record)
    return out


def default_engagement() -> dict[str, Any]:
    return {
        "turns": [],
        "total_user_words": 0,
        "total_user_chars": 0,
        "mean_round_trip_ms": 0.0,
        "median_round_trip_ms": 0.0,
        "session_duration_sec": 0.0,
        "feedback_up_count": 0,
        "feedback_down_count": 0,
    }


def _word_char_counts(text: str) -> tuple[int, int]:
    words = [w for w in text.split() if w.strip()]
    return len(words), len(text)


def engagement_from_messages(
    messages: list[dict[str, str]],
    *,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Server-side engagement rollup from flat user/assistant transcript."""
    prior = dict(existing or default_engagement())
    engagement = dict(prior)
    turns: list[dict[str, Any]] = []
    turn_index = 0
    for msg in messages:
        if msg.get("role") != "user":
            continue
        turn_index += 1
        content = str(msg.get("content") or "")
        words, chars = _word_char_counts(content)
        turns.append(
            {
                "turn_index": turn_index,
                "timestamp": msg.get("timestamp") or _now_iso(),
                "user_word_count": words,
                "user_char_count": chars,
                "composer_to_send_ms": 0.0,
                "round_trip_ms": 0.0,
                "idle_before_turn_sec": 0.0,
            }
        )
    # Prefer richer study-app turn timing when lengths still match.
    prior_turns = prior.get("turns") or []
    if isinstance(prior_turns, list) and len(prior_turns) == len(turns):
        for i, turn in enumerate(turns):
            prev = prior_turns[i] if isinstance(prior_turns[i], dict) else {}
            for key in (
                "composer_to_send_ms",
                "round_trip_ms",
                "idle_before_turn_sec",
                "timestamp",
            ):
                if prev.get(key) not in (None, "", 0, 0.0):
                    turn[key] = prev[key]
    engagement["turns"] = turns
    engagement["total_user_words"] = sum(t["user_word_count"] for t in turns)
    engagement["total_user_chars"] = sum(t["user_char_count"] for t in turns)

    up = down = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        fb = msg.get("feedback") if isinstance(msg, dict) else None
        rating = fb.get("rating") if isinstance(fb, dict) else None
        if rating == "up":
            up += 1
        elif rating == "down":
            down += 1
    engagement["feedback_up_count"] = up
    engagement["feedback_down_count"] = down

    for key in (
        "mean_round_trip_ms",
        "median_round_trip_ms",
        "session_duration_sec",
    ):
        if prior.get(key) not in (None, ""):
            engagement[key] = prior[key]
    return engagement


def slim_coverage(coverage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compact coverage report for session JSON."""
    if not coverage:
        return None
    return {
        "ready_for_disposition": bool(coverage.get("ready_for_disposition")),
        "missing_slots": list(coverage.get("missing_slots") or []),
    }


def _extract_step_thought(agent_trace: Any, status_name: str) -> str:
    if not isinstance(agent_trace, dict):
        return ""
    for step in agent_trace.get("steps") or []:
        if isinstance(step, dict) and str(step.get("status") or "") == status_name:
            thought = str(step.get("thought") or "").strip()
            if thought:
                return thought
    return ""


def _enriched_agent_trace(state: dict[str, Any]) -> dict[str, Any] | None:
    raw = state.get("agent_trace")
    if not isinstance(raw, dict):
        return raw
    kg_board = state.get("kg_board")
    consult_phase = state.get("consultation_phase") or (
        kg_board.get("consultation_phase") if isinstance(kg_board, dict) else None
    )
    analyze_thought = str(state.get("analyze_thought") or "").strip() or _extract_step_thought(
        raw, "analyze"
    )
    decide_thought = _extract_step_thought(raw, "decide")
    critique_thought = (
        str(state.get("critique_thought") or "").strip()
        or _extract_step_thought(raw, "critique")
    )
    if not any((consult_phase, analyze_thought, decide_thought, critique_thought)):
        return raw
    enriched = dict(raw)
    if consult_phase:
        enriched["consultation_phase"] = str(consult_phase)
    if analyze_thought:
        enriched["analyze_thought"] = analyze_thought
    if decide_thought:
        enriched["decide_thought"] = decide_thought
    if critique_thought:
        enriched["critique_thought"] = critique_thought
    return enriched


def _note_matches(note: str, prefix: str) -> bool:
    return note == prefix or note.startswith(f"{prefix}:")


def current_turn_extraction(
    state: Mapping[str, Any],
    *,
    turn_index: int | None = None,
) -> dict[str, Any] | None:
    """Return the Step 1 extraction dict for the current turn only, or ``None``.

    Avoids attributing a previous turn's ``extraction_history[-1]`` entry onto a
    later turn where Step 1 did not run (e.g. hard-risk escalation, dormant
    canned reply, ``free_llm``, or fail-closed Step 1).
    """
    if "turn_extraction" in state:
        explicit = state.get("turn_extraction")
        return dict(explicit) if isinstance(explicit, Mapping) else None

    if (
        state.get("escalated")
        or state.get("canned_dormant")
        or str(state.get("disposition_mode") or "").strip().casefold()
        in {"free_llm", "amie_llm"}
    ):
        return None

    history = state.get("extraction_history")
    if not isinstance(history, list) or not history:
        return None
    candidate = history[-1]
    if not isinstance(candidate, Mapping):
        return None

    expected_turn = turn_index
    if expected_turn is None:
        raw_msgs = state.get("messages")
        if isinstance(raw_msgs, list) and raw_msgs:
            expected_turn = user_message_count(raw_msgs) or None

    cand_turn = candidate.get("turn_index")
    if expected_turn is not None and cand_turn is not None:
        try:
            if int(cand_turn) != int(expected_turn):
                return None
        except (TypeError, ValueError):
            pass

    cand_msg = str(candidate.get("user_message") or "").strip()
    cur_msg = str(state.get("message_normalized") or state.get("message") or "").strip()
    if cand_msg and cur_msg and cand_msg != cur_msg:
        return None

    return dict(candidate)


def extract_bot_turn_interventions(
    state: Mapping[str, Any],
    turn_extraction: Mapping[str, Any] | None = None,
    *,
    turn_index: int | None = None,
) -> list[str]:
    """Collect deduplicated canonical intervention/retry tags for the current turn."""
    ext = (
        dict(turn_extraction)
        if isinstance(turn_extraction, Mapping)
        else current_turn_extraction(state, turn_index=turn_index)
    )
    trace = state.get("agent_trace")
    trace_map = trace if isinstance(trace, Mapping) else {}
    raw_notes = trace_map.get("notes")
    notes = [
        str(n).strip()
        for n in (raw_notes if isinstance(raw_notes, (list, tuple)) else ())
        if str(n).strip()
    ]

    brief = state.get("disposition_brief")
    brief_active = isinstance(brief, Mapping) and not (
        state.get("question_mode")
        or state.get("canned_dormant")
        or state.get("closing_prompt")
        or state.get("escalated")
        or state.get("generator_failed")
    )

    rejected_reasons: set[str] = set()
    accepted_sources: set[str] = set()
    if isinstance(ext, Mapping):
        for row in ext.get("rejected_factors") or ():
            if isinstance(row, Mapping):
                reason = str(row.get("reason") or "").strip()
                if reason:
                    rejected_reasons.add(reason)
        for row in ext.get("accepted_factors") or ():
            if isinstance(row, Mapping):
                source = str(row.get("source") or "").strip()
                if source:
                    accepted_sources.add(source)

    found: set[str] = set()

    if (
        (brief_active and bool(brief.get("agent_below_floor_clamped")))
        or bool(trace_map.get("agent_below_floor_clamped"))
        or any(_note_matches(n, "rail_override:triage_floor_clamped") for n in notes)
    ):
        found.add("triage_floor_clamped")

    if bool(state.get("escalated")):
        found.add("policy_override")

    for note_key in (
        "rail_fallback:top_kg_gap",
        "rail_fallback:top_hpi_slot",
        "rail_override:no_remaining_targets",
        "rail_override:force_advise",
    ):
        if any(_note_matches(n, note_key) for n in notes):
            found.add(note_key)

    if (
        "threshold_gate_override_to_denied" in rejected_reasons
        or "threshold_gate_override_to_denied" in accepted_sources
    ):
        found.add("threshold_gate_override_to_denied")

    if (
        "threshold_gate_failed" in rejected_reasons
        or "threshold_gate_contradicts_denial" in rejected_reasons
    ):
        found.add("threshold_gate_failed")

    if (
        "bare_reply_override" in rejected_reasons
        or "bare_reply_override" in accepted_sources
    ):
        found.add("bare_reply_override")

    if (
        "bare_reply_backfill" in accepted_sources
        or "bare_reply_backfill" in rejected_reasons
    ):
        found.add("bare_reply_backfill")

    if "negated_evidence_span" in rejected_reasons:
        found.add("negated_evidence_span")

    ext_attempts = 0
    if isinstance(ext, Mapping):
        try:
            ext_attempts = int(ext.get("llm_attempts") or 0)
        except (TypeError, ValueError):
            ext_attempts = 0
    if (
        (
            isinstance(ext, Mapping)
            and (
                bool(ext.get("retried"))
                or ext_attempts > 1
                or bool(ext.get("retry_reasons"))
            )
        )
        or any(_note_matches(n, "step1_retry") for n in notes)
    ):
        found.add("step1_retry")

    if any(
        _note_matches(n, "step2_retry")
        or _note_matches(n, "free_llm_retry")
        or _note_matches(n, "amie_llm_retry")
        for n in notes
    ):
        found.add("step2_retry")

    if any(_note_matches(n, "step3_retry") for n in notes):
        found.add("step3_retry")

    if (
        any(_note_matches(n, "step3_wording_repair") for n in notes)
        or str(trace_map.get("status") or "").strip() == "recovered_after_repair"
    ):
        found.add("step3_wording_repair")

    if bool(state.get("generator_failed")):
        found.add("system_failure")

    return [key for key in CANONICAL_BOT_INTERVENTION_KEYS if key in found]


def build_orchestrator_snapshot(
    state: dict[str, Any],
    *,
    turn_index: int,
    turn_extraction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Orchestrator outcome fields for the current turn (always logged).

    ``kg_board`` is stored once at session root rather than duplicated inside
    each per-turn orchestrator snapshot.
    """
    coverage = state.get("coverage") or {}
    kg_board = state.get("kg_board") if isinstance(state.get("kg_board"), dict) else None
    consult_phase = (
        str(state.get("consultation_phase") or "").strip()
        or (str(kg_board.get("consultation_phase") or "").strip() if kg_board else "")
        or None
    )
    trace = _enriched_agent_trace(state)
    analyze_thought = str(state.get("analyze_thought") or "").strip() or _extract_step_thought(
        trace, "analyze"
    )
    decide_thought = _extract_step_thought(trace, "decide")
    critique_thought = (
        str(state.get("critique_thought") or "").strip()
        or (str(trace.get("critique_thought") or "").strip() if isinstance(trace, dict) else "")
        or _extract_step_thought(trace, "critique")
    )
    turn_interventions = extract_bot_turn_interventions(
        state,
        turn_extraction,
        turn_index=turn_index,
    )
    return {
        "turn_index": turn_index,
        "timestamp": _now_iso(),
        "risk_hits": list(state.get("risk_hits") or []),
        "escalated": bool(state.get("escalated")),
        "safety_reason": state.get("safety_reason"),
        "question_mode": bool(state.get("question_mode")),
        "questions_asked": int(state.get("questions_asked") or 0),
        "question_reason": state.get("question_reason"),
        "slots_being_asked": _clean_slot_names(state.get("slots_being_asked")),
        "asked_factors": _clean_slot_names(state.get("asked_factors")),
        "asked_bundle_condition": state.get("asked_bundle_condition"),
        "bundle_red_flag_neighbourhoods": (
            state.get("bundle_red_flag_neighbourhoods")
            if isinstance(state.get("bundle_red_flag_neighbourhoods"), bool)
            else bool(settings.bundle_red_flag_neighbourhoods)
        ),
        "ablation_toggles": _normalize_ablation_toggles(state.get("ablation_toggles")),
        "coverage_ready": bool(coverage.get("ready_for_disposition")),
        "coverage": slim_coverage(coverage if isinstance(coverage, dict) else None),
        "generator_failed": bool(state.get("generator_failed")),
        "generator_failure_kind": state.get("generator_failure_kind"),
        "wording_check": state.get("wording_check"),
        "session_phase": state.get("session_phase") or "intake",
        "consultation_phase": consult_phase,
        "closing_prompt": bool(state.get("closing_prompt")),
        "closing_prompt_offered": bool(state.get("closing_prompt_offered")),
        "awaiting_closing_symptoms": bool(state.get("awaiting_closing_symptoms")),
        "pending_disposition": (
            dict(state["pending_disposition"])
            if isinstance(state.get("pending_disposition"), dict)
            else None
        ),
        "patient_question": str(state.get("patient_question") or ""),
        "triage_profile_id": state.get("triage_profile_id") or DEFAULT_DOMAIN_ID,
        "disposition_mode": state.get("disposition_mode") or settings.disposition_mode,
        "factor_states": dict(state.get("factor_states") or {}),
        "opened_neighborhoods": _clean_slot_names(state.get("opened_neighborhoods")),
        "analyze_thought": analyze_thought,
        "decide_thought": decide_thought,
        "critique_thought": critique_thought,
        "turn_interventions": turn_interventions,
        "agent_trace": trace,
    }


def slim_factor_matching_audit(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep summary + items + gaps; drop matched/unmatched partitions."""
    if not audit:
        return None
    return {
        "summary": audit.get("summary") or {},
        "items": list(audit.get("items") or []),
        "gaps": list(audit.get("gaps") or []),
    }


def compact_graph_for_session(graph_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip fields stored once elsewhere in the disposition record."""
    if not graph_payload:
        return None
    out = dict(graph_payload)
    for key in (
        "checklist_items",
        "matched_factors",
        "candidate_conditions",
        "factor_matching",
        "agent_trace",
    ):
        out.pop(key, None)
    return out


def _evidence_rows(evidence: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in evidence or []:
        if isinstance(item, Evidence):
            rows.append(item.model_dump())
        elif isinstance(item, dict):
            rows.append(dict(item))
    return rows


def build_disposition_record(
    state: dict[str, Any],
    *,
    turn_index: int,
) -> dict[str, Any] | None:
    """Append-only disposition artifact when this turn left question mode.

    Factor / condition lists and audits are stored once here (not also nested
    under ``graph_traversal``); ``kg_board`` lives at session root.
    """
    if skip_disposition_record(state):
        return None

    graph = state.get("graph_traversal")
    matched = list(state.get("matched_factors") or [])
    conditions = list(state.get("candidate_conditions") or [])
    chunks = list(state.get("traversed_chunk_ids") or [])
    audit = slim_factor_matching_audit(state.get("factor_matching_audit"))
    agent = _enriched_agent_trace(state)
    evidence = _evidence_rows(state.get("evidence"))

    # Risk-escalation / policy turns still count as disposition even without graph.
    if not any((graph, matched, conditions, chunks, audit, agent, evidence, state.get("escalated"))):
        # Non-question path with empty retrieval (e.g. GraphRAG off) — still log.
        if not (state.get("final_response") or state.get("draft_response")):
            return None

    record: dict[str, Any] = {
        "turn_index": turn_index,
        "timestamp": _now_iso(),
        "matched_factors": matched,
        "candidate_conditions": conditions,
        "traversed_chunk_ids": chunks,
        "factor_matching_audit": audit,
        "agent_trace": agent,
        "disposition_brief": state.get("disposition_brief"),
        "wording_check": state.get("wording_check"),
        "graph_traversal": compact_graph_for_session(graph if isinstance(graph, dict) else None),
        "reasoning_steps": list(state.get("reasoning_steps") or []),
        "evidence": evidence,
        "final_response": state.get("final_response"),
        "escalated": bool(state.get("escalated")),
        "safety_reason": state.get("safety_reason"),
        "risk_hits": list(state.get("risk_hits") or []),
        "question_reason": state.get("question_reason"),
    }
    if state.get("consultation_phase"):
        record["consultation_phase"] = str(state.get("consultation_phase"))
    return record


def build_intake_record(
    state: dict[str, Any],
    *,
    turn_index: int,
) -> dict[str, Any] | None:
    """Append-only planner slice when this turn asked a question."""
    if not bool(state.get("question_mode")):
        return None
    if not (
        state.get("asked_factors")
        or state.get("slots_being_asked")
        or state.get("question_reason")
    ):
        return None
    record: dict[str, Any] = {
        "turn_index": turn_index,
        "timestamp": _now_iso(),
        "question_reason": state.get("question_reason"),
        "asked_factors": _clean_slot_names(state.get("asked_factors")),
        "asked_bundle_condition": state.get("asked_bundle_condition"),
        "slots_being_asked": _clean_slot_names(state.get("slots_being_asked")),
        "agent_trace": _enriched_agent_trace(state),
        "factor_states": dict(state.get("factor_states") or {}),
        "opened_neighborhoods": _clean_slot_names(state.get("opened_neighborhoods")),
    }
    if state.get("consultation_phase"):
        record["consultation_phase"] = str(state.get("consultation_phase"))
    return record


def default_session_fields(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "next_turn_id_seq": 0,
        "clinical_checklist": [],
        "messages": [],
        "extraction_history": [],
        "engagement": default_engagement(),
        "orchestrator": None,
        "orchestrator_history": [],
        "disposition_history": [],
        "intake_history": [],
        "matched_factors": [],
        "factor_states": {},
        "opened_neighborhoods": [],
        "kg_board": None,
        "consultation_phase": "intake",
        "escalated": False,
        "safety_reason": None,
        "candidate_conditions": [],
        "traversed_chunk_ids": [],
        "factor_matching_audit": None,
        "agent_trace": None,
        "graph_traversal": None,
        "reasoning_steps": [],
        "session_phase": "intake",
        "triage_profile_id": DEFAULT_DOMAIN_ID,
        "ablation_toggles": default_ablation_toggles(),
        "generator_backend": settings.generator_backend,
        "generator_model": settings.generator_model,
    }
