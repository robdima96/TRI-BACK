"""LangGraph node implementations surrounding ``route_conversation``.

Turn execution flows through these nodes in order:
1. ``preprocess_input_node`` — normalizes user text and clears transient per-turn state
   so prior checkpoint artifacts never leak across turns.
2. ``ingest_input_node`` — stamps sticky session settings (``triage_profile``,
   ``disposition_mode``, and seeded profile symptom) on turn 1.
3. ``encode_input_node`` — runs deterministic/NER extraction, hard-risk scanning,
   dormancy symptom-change detection, and the single per-turn ``SaT`` + ``miniBERT``
   utterance analysis pass.
4. ``enrich_checklist_node`` — applies volunteered regex slot credit, runs one LLM
   checklist-enrichment pass (or a standalone question-clarification call on
   question-only turns), updates deterministic ``factor_states``, and logs turn audit.
5. ``evaluate_coverage_node`` — consolidates symptom instances, computes HPI floor
   coverage once, detects newly elicited symptoms for 3-slot bundling, and builds
   ``checklist_notes``.
6. ``policy_gate_node`` / ``dormant_reply_node`` — enforces hard-risk escalation,
   generator-failure retry semantics, and post-disposition dormancy transitions.
7. ``finalize_response_node`` — emits the assistant ``AIMessage`` and participant-safe
   graph payloads.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage

from app.schemas import ChecklistItem
from app.orchestrator.checklist import (
    content_dedupe_key,
    ensure_checklist_ids,
    merge_checklist_items,
)
from app.orchestrator.coverage import evaluate_checklist_coverage
from app.orchestrator.dormant import (
    DORMANT_PHASE,
    INTAKE_PHASE,
    detect_symptom_change,
    is_dormant_phase,
)
from app.orchestrator.factor_answers import (
    _BARE_NO,
    apply_asked_factor_reply,
    credit_asked_factor_answer,
    credit_asked_factor_bundle,
    credit_comorbidity_denial,
)
from app.orchestrator.messages import conversation_history_before_last_user, user_message_count
from app.orchestrator.slot_answers import (
    credit_asked_slot_answer,
    credit_volunteered_slots,
    drop_this_turn_rows_for_slot,
    is_na_slot_text,
)
from app.orchestrator.state import ChatState
from app.services.encoder import encode_user_message, locally_affirmed_spans
from app.services.intake_enricher import (
    SLOT_REPLY_EMPTY,
    SLOT_REPLY_UNUSABLE,
    IntakeEnrichmentResult,
    propose_checklist_enrichment,
)
from app.services.policy import apply_policy, hits_for_clinical_path
from app.services.preprocess import normalize_user_text
from app.services.question_brief import (
    CANNED_QUESTION_BRIEF,
    answer_patient_question,
    build_question_graph_packet,
)
from app.services.utterance_spans import (
    UtteranceAnalysis,
    analysis_from_dict,
    classify_utterance,
)
from app.session_enrichment import (
    append_turn_extraction,
    build_turn_extraction_record,
    hide_participant_graphs,
)
from app.triage_profiles import profile_from_state

_log = logging.getLogger(__name__)


# grab the most recent user message text
def _latest_user_text(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            c = m.content
            return c if isinstance(c, str) else str(c)
    return ""


# preprocess the input message with normalize_user_text
def preprocess_input_node(state: ChatState) -> ChatState:
    msgs = state.get("messages") or []
    text = _latest_user_text(msgs)
    state["message"] = text
    state["message_normalized"] = normalize_user_text(text)
    # Invariant: clear transient per-turn outputs up front; LangGraph checkpoints
    # persist all ChatState keys across turns unless explicitly reset.
    state["wording_check"] = None
    state["checklist_notes"] = None
    state["utterance_analysis"] = {}
    state["patient_question_brief"] = None
    state["suggested_spans"] = []
    state["turn_start_factor_states"] = dict(state.get("factor_states") or {})
    return state


def ingest_input_node(state: ChatState) -> ChatState:
    """Bind the session profile, disposition mode, and assumed chief complaint.

    Invariant: ``triage_profile`` and ``disposition_mode`` are stamped on the first
    turn and stay immutable for the remainder of the session.
    """
    from app.config import bind_bundle_red_flag_neighbourhoods, bind_disposition_mode
    from app.triage_profiles import bind_triage_profile, seed_profile_symptom

    bind_triage_profile(state)
    bind_disposition_mode(state)
    bind_bundle_red_flag_neighbourhoods(state)
    seed_profile_symptom(state)
    return state


def encode_input_node(state: ChatState) -> ChatState:
    enc = encode_user_message(state["message_normalized"])
    prior = state.get("clinical_checklist") or []
    # GliNER spans stay off the checklist until the enricher accepts them.
    # encoder_turn_items still keeps every raw span for the extraction log.
    committed = [item for item in enc.checklist.items if item.source != "gliner"]
    suggested = [item for item in enc.checklist.items if item.source == "gliner"]
    merged = merge_checklist_items(prior, committed)
    state["clinical_checklist"] = merged
    state["turn_start_checklist"] = [dict(x) for x in prior]
    state["encoder_turn_items"] = [
        item.model_dump(exclude_none=True) for item in enc.checklist.items
    ]
    state["suggested_spans"] = [
        item.model_dump(exclude_none=True) for item in suggested
    ]
    state["risk_hits"] = hits_for_clinical_path(
        enc.checklist, state["message_normalized"]
    )
    state["encoder_entities"] = [e.model_dump() for e in enc.entities]
    state["encoder_pooled_embedding"] = enc.pooled_embedding

    message = state.get("message_normalized") or ""
    symptom_view = merge_checklist_items(
        merged, locally_affirmed_spans(suggested, message)
    )
    changed = detect_symptom_change(
        message=state.get("message") or "",
        prior_checklist=prior,
        merged_checklist=symptom_view,
    )
    state["symptoms_changed"] = changed
    if changed and is_dormant_phase(state):
        state["session_phase"] = INTAKE_PHASE
    # A new symptom reopens intake before the close-versus-ask decision, so the
    # prompt can be offered again the next time a close is chosen.
    if changed:
        state["awaiting_closing_symptoms"] = False

    utterance_text = state.get("message") or state.get("message_normalized") or ""
    analysis = classify_utterance(utterance_text)
    state["utterance_analysis"] = {**analysis.to_dict(), "source_text": utterance_text}
    # Per-turn flags; must not stick in the checkpoint from a prior canned reply.
    state["canned_dormant"] = False
    state["closing_prompt"] = False

    return state


def _utterance_analysis(state: ChatState) -> UtteranceAnalysis:
    """Reuse ``encode_input_node``'s ``SaT`` + ``miniBERT`` pass; recompute only in isolated node tests."""
    utterance_text = state.get("message") or state.get("message_normalized") or ""
    raw = state.get("utterance_analysis")
    if isinstance(raw, dict) and raw:
        if "source_text" not in raw or raw.get("source_text") == utterance_text:
            hydrated = analysis_from_dict(raw)
            if hydrated is not None:
                return hydrated
    analysis = classify_utterance(utterance_text)
    state["utterance_analysis"] = {**analysis.to_dict(), "source_text": utterance_text}
    return analysis


def _has_positive_comorbidity_row(checklist: list[dict]) -> bool:
    for row in checklist:
        if str(row.get("kind") or "") != "comorbidity":
            continue
        text = str(row.get("text") or "").strip()
        if not text or is_na_slot_text(text):
            continue
        if text.casefold() in {"none", "no", "nothing", "nil", "n/a", "na"}:
            continue
        return True
    return False


def _mark_bundle_condition_resolved(state: ChatState, condition: str | None) -> None:
    cond = (condition or "").strip()
    if not cond:
        return
    pending = dict(state.get("pending_condition_bundles") or {})
    pending.pop(cond, None)
    state["pending_condition_bundles"] = pending
    bundled = [
        str(c).strip()
        for c in (state.get("bundled_conditions") or [])
        if str(c or "").strip()
    ]
    if cond not in bundled:
        bundled.append(cond)
    state["bundled_conditions"] = bundled


def enrich_checklist_node(state: ChatState) -> ChatState:
    state.setdefault("turn_start_factor_states", dict(state.get("factor_states") or {}))
    prior_turn = [dict(x) for x in (state.get("turn_start_checklist") or [])]
    encoder_merged = state.get("clinical_checklist") or []
    msgs = state.get("messages") or []
    history = conversation_history_before_last_user(msgs)
    extraction_history = state.get("extraction_history") or []
    turn_index = user_message_count(msgs) or (len(extraction_history) + 1)
    latest_message = state.get("message_normalized", "") or state.get("message", "")
    last_asked = state.get("last_asked_slot")
    asked_factor = state.get("asked_factor")
    asked_factors = [
        str(f).strip()
        for f in (state.get("asked_factors") or [])
        if isinstance(f, str) and str(f).strip()
    ]
    if asked_factor and not asked_factors:
        asked_factors = [asked_factor]
    elif not asked_factor and asked_factors:
        asked_factor = asked_factors[0]
    asked_bundle_condition = (
        str(state.get("asked_bundle_condition") or "").strip() or None
    )
    prior_comorb_ack = bool(state.get("comorbidities_acknowledged"))
    analysis = _utterance_analysis(state)
    topic_slot = last_asked

    # Deterministic credit for the prior question. Factor answers must not
    # fall through to slot credit (a bare "no" would otherwise fill palliative).
    # Question-only turns also skip slot credit so "should I press on it?"
    # does not fill the parked HPI slot.
    if asked_factor or analysis.question_only:
        last_asked = None
    else:
        slot_credit = credit_volunteered_slots(
            message=latest_message,
            last_asked_slot=last_asked,
            checklist=encoder_merged,
            last_asked_slots=state.get("last_asked_slots"),
        )
        if slot_credit:
            encoder_merged = merge_checklist_items(encoder_merged, slot_credit)
            state["clinical_checklist"] = encoder_merged

    packet = None
    if analysis.has_question:
        packet = build_question_graph_packet(
            analysis.question_spans,
            asked_factor=asked_factor,
            asked_factors=asked_factors,
            last_asked_slot=None if asked_factor else topic_slot,
            query_embedding=state.get("encoder_pooled_embedding"),
        )

    run_enricher = analysis.has_statement or analysis.has_polarity
    if run_enricher:
        statement_text = " ".join(analysis.statement_spans).strip()
        if not statement_text:
            statement_text = " ".join(analysis.polarity_spans).strip() or latest_message
        existing_cov = state.get("coverage")
        checklist_unchanged = [content_dedupe_key(r) for r in encoder_merged] == [
            content_dedupe_key(r) for r in prior_turn
        ]
        comorb_pending = last_asked == "comorbidities" and not bool(
            state.get("comorbidities_acknowledged")
        )
        precomputed_cov = (
            existing_cov
            if isinstance(existing_cov, dict)
            and existing_cov
            and checklist_unchanged
            and not comorb_pending
            else None
        )
        enrichment = propose_checklist_enrichment(
            checklist=encoder_merged,
            conversation_history=history,
            latest_user_message=statement_text,
            last_asked_slot=last_asked,
            last_asked_factor=asked_factor,
            last_asked_factors=asked_factors,
            comorbidities_acknowledged=bool(state.get("comorbidities_acknowledged")),
            session_id=state.get("session_id", ""),
            turn_index=turn_index,
            factor_states=state.get("factor_states"),
            profile=profile_from_state(state),
            question_spans=analysis.question_spans if analysis.has_question else None,
            graph_packet=packet,
            prior_checklist=prior_turn,
            prior_symptom_instances=state.get("symptom_instances"),
            active_symptom_id=(
                existing_cov.get("active_symptom_id")
                if isinstance(existing_cov, dict)
                else None
            ),
            symptom_slot_assignments=state.get("symptom_slot_assignments"),
            precomputed_coverage=precomputed_cov,
            suggested_spans=list(state.get("suggested_spans") or []),
            span_message=latest_message,
        )
    else:
        reason = (
            "question_only"
            if analysis.question_only
            else "fast_path_polarity"
            if analysis.has_polarity
            else "no_statement"
        )
        enrichment = IntakeEnrichmentResult(
            status="skipped",
            summary_reason=reason,
        )

    if analysis.has_question and run_enricher:
        state["patient_question_brief"] = (
            (enrichment.patient_answer or "").strip() or CANNED_QUESTION_BRIEF
        )
    elif analysis.has_question:
        state["patient_question_brief"] = answer_patient_question(
            analysis.question_spans,
            asked_factor=asked_factor,
            asked_factors=asked_factors,
            last_asked_slot=None if asked_factor else topic_slot,
            query_embedding=state.get("encoder_pooled_embedding"),
            packet=packet,
        )
    else:
        state["patient_question_brief"] = None

    state["slot_reply"] = enrichment.slot_reply
    state["intake_ack"] = None
    if enrichment.llm_ran:
        state["enricher_ran"] = True

    final_checklist = ensure_checklist_ids([dict(x) for x in encoder_merged])
    if enrichment.resulting_checklist is not None:
        # Trusted post-filter snapshot (adds / modifies / deletes already validated).
        final_checklist = ensure_checklist_ids(
            [dict(x) for x in enrichment.resulting_checklist]
        )
        state["clinical_checklist"] = final_checklist
    elif enrichment.applied_items:
        # Backward-compatible path if only additions were returned.
        final_checklist = merge_checklist_items(encoder_merged, enrichment.applied_items)
        state["clinical_checklist"] = final_checklist
    else:
        state["clinical_checklist"] = final_checklist

    # Invariant: if the enricher rejected the reply as unusable (e.g. age 205),
    # purge any regex/NER rows extracted for that slot on this turn so coverage
    # cannot close the slot from raw pattern hits, and suppress intake_ack.
    if (
        enrichment.llm_ran
        and enrichment.slot_reply == SLOT_REPLY_UNUSABLE
        and topic_slot
        and not asked_factor
    ):
        final_checklist = drop_this_turn_rows_for_slot(
            final_checklist,
            prior_checklist=prior_turn,
            slot=topic_slot,
        )
        state["clinical_checklist"] = final_checklist
        state["intake_ack"] = None

    # Invariant: whole-utterance fallback onto last_asked_slot runs ONLY when the
    # enricher LLM is unavailable and at most one slot was asked. Running it before
    # enrichment or on multi-slot bundles pollutes slots with unchanging-pain or
    # off-topic remarks.
    asked_slots = [
        s for s in (state.get("last_asked_slots") or []) if isinstance(s, str) and s
    ]
    if (
        enrichment.status == "unavailable"
        and last_asked
        and not analysis.question_only
        and not asked_factor
        and len(asked_slots) <= 1
    ):
        fallback_credit = credit_asked_slot_answer(
            message=latest_message,
            last_asked_slot=last_asked,
            checklist=final_checklist,
        )
        if fallback_credit:
            final_checklist = merge_checklist_items(final_checklist, fallback_credit)
            state["clinical_checklist"] = final_checklist

    if enrichment.status == "unavailable":
        # Enricher did not review GliNER spans. Keep only locally affirmed ones.
        affirmed = locally_affirmed_spans(
            [
                ChecklistItem.model_validate(row)
                for row in (state.get("suggested_spans") or [])
                if isinstance(row, dict)
            ],
            latest_message,
        )
        if affirmed:
            final_checklist = merge_checklist_items(final_checklist, affirmed)

    state["clinical_checklist"] = final_checklist

    if enrichment.comorbidities_acknowledged:
        state["comorbidities_acknowledged"] = True

    from app.services.rag.factor_matcher import (
        apply_factor_states,
        compact_factor_matching_log,
        match_turn_to_factors,
    )
    from app.services.rag.llm_factor_grounder import ground_unmatched_deltas_to_kg

    turn_matches = []
    capture_text = latest_message
    span_decisions = list(enrichment.span_decisions or [])
    llm_factor_grounding = None
    if run_enricher:
        capture_text = " ".join(
            analysis.polarity_spans + analysis.statement_spans
        ).strip() or latest_message
        # Span offsets are indexes into the full message, so score that text
        # once the enricher has judged spans.
        match_text = latest_message if span_decisions else capture_text
        turn_matches = match_turn_to_factors(
            prior_checklist=prior_turn,
            current_checklist=final_checklist,
            source_message=match_text or None,
            span_decisions=span_decisions or None,
        )
        # Ground unmatched checklist deltas before factor state is applied, so
        # llm_kg hits exist for evaluate_coverage_node. Question-only turns skip.
        if not analysis.question_only:
            grounding = ground_unmatched_deltas_to_kg(
                checklist=final_checklist,
                prior_checklist=prior_turn,
                turn_matches=turn_matches,
                source_message=match_text or None,
                span_decisions=span_decisions or None,
            )
            final_checklist = grounding.checklist
            state["clinical_checklist"] = final_checklist
            turn_matches = grounding.matches
            llm_factor_grounding = grounding.log
        apply_factor_states(state, turn_matches)

    comorb_empty_update = any(
        u.get("slot") == "comorbidities" and u.get("status") == SLOT_REPLY_EMPTY
        for u in (enrichment.slot_updates or [])
    )
    if (
        not analysis.question_only
        and not _has_positive_comorbidity_row(final_checklist)
        and (
            (not prior_comorb_ack and enrichment.comorbidities_acknowledged)
            or comorb_empty_update
            or (
                not enrichment.llm_ran
                and topic_slot == "comorbidities"
                and not asked_factor
                and bool(_BARE_NO.match(latest_message))
            )
        )
    ):
        state["factor_states"] = credit_comorbidity_denial(state.get("factor_states"))

    if analysis.question_only:
        pass
    elif len(asked_factors) > 1:
        state["factor_states"] = credit_asked_factor_bundle(
            message=capture_text or latest_message,
            asked_factors=asked_factors,
            llm_ran=enrichment.llm_ran,
            turn_matches=turn_matches,
            enricher_affirmed=enrichment.affirmed_asked_factors,
            factor_states=state.get("factor_states"),
        )
        _mark_bundle_condition_resolved(state, asked_bundle_condition)
    elif asked_factor and enrichment.asked_factor_reply:
        state["factor_states"] = apply_asked_factor_reply(
            asked_factor=asked_factor,
            reply=enrichment.asked_factor_reply,
            factor_states=state.get("factor_states"),
        )
        if asked_bundle_condition and asked_factor in (state.get("factor_states") or {}):
            _mark_bundle_condition_resolved(state, asked_bundle_condition)
    elif asked_factor and analysis.has_polarity:
        polarity_text = " ".join(analysis.polarity_spans).strip() or latest_message
        state["factor_states"] = credit_asked_factor_answer(
            message=polarity_text,
            asked_factor=asked_factor,
            factor_states=state.get("factor_states"),
        )
        if asked_bundle_condition and asked_factor in (state.get("factor_states") or {}):
            _mark_bundle_condition_resolved(state, asked_bundle_condition)
    elif asked_factor and asked_factor not in (state.get("factor_states") or {}):
        from app.orchestrator.factor_answers import _synonym_span
        from app.services.agentic_graph_rag.ontology import get_factor_question_spec

        spec = get_factor_question_spec(asked_factor)
        if spec is not None and _synonym_span(latest_message, spec) is not None:
            state["factor_states"] = credit_asked_factor_answer(
                message=latest_message,
                asked_factor=asked_factor,
                factor_states=state.get("factor_states"),
            )
            if asked_bundle_condition and asked_factor in (
                state.get("factor_states") or {}
            ):
                _mark_bundle_condition_resolved(state, asked_bundle_condition)

    encoder_items = state.get("encoder_turn_items") or []
    state["extraction_history"] = append_turn_extraction(
        extraction_history,
        build_turn_extraction_record(
            turn_index=turn_index,
            user_message=state.get("message") or state.get("message_normalized") or "",
            turn_items=encoder_items,
            prior_checklist=prior_turn,
            merged_checklist=final_checklist,
            llm_enrichment=enrichment.to_log_dict(),
            factor_matching=compact_factor_matching_log(turn_matches),
            llm_factor_grounding=llm_factor_grounding,
        ),
    )

    return state


# rebuild symptom instances and coverage report from merged checklist
def evaluate_coverage_node(state: ChatState) -> ChatState:
    profile = profile_from_state(state)
    prior_instances = state.get("symptom_instances")
    coverage, assignments, ack = evaluate_checklist_coverage(
        checklist=state.get("clinical_checklist") or [],
        comorbidities_acknowledged=state.get("comorbidities_acknowledged", False),
        symptom_instances=prior_instances,
        active_symptom_id=(state.get("coverage") or {}).get("active_symptom_id"),
        last_asked_slot=state.get("last_asked_slot"),
        latest_user_message=state.get("message_normalized", ""),
        symptom_slot_assignments=state.get("symptom_slot_assignments"),
        preferred_body_parts=profile.preferred_body_parts,
        require_confirmed_gliner=bool(state.get("enricher_ran")),
    )
    state["coverage"] = coverage
    state["symptom_instances"] = coverage.get("symptom_instances") or []
    state["symptom_slot_assignments"] = assignments
    state["comorbidities_acknowledged"] = ack

    from app.orchestrator.topic_choice import (
        newly_elicited_symptom_id,
        update_pending_condition_bundles,
    )

    state["newly_elicited_symptom_id"] = newly_elicited_symptom_id(
        prior_instances if isinstance(prior_instances, list) else None,
        coverage,
    )
    update_pending_condition_bundles(state, profile=profile)

    from app.services.checklist_notes import attach_checklist_notes

    attach_checklist_notes(state)
    return state


# apply policy to draft response; RISK_CATALOG hits override with escalation copy
def policy_gate_node(state: ChatState) -> ChatState:
    if state.get("closing_prompt") and not state.get("risk_hits"):
        from app.orchestrator.closing_prompt import CLOSING_PROMPT_TEXT
        from app.services.checklist_notes import attach_checklist_notes

        text = (state.get("final_response") or "").strip() or CLOSING_PROMPT_TEXT
        state["final_response"] = text
        state["draft_response"] = text
        state["escalated"] = False
        state["safety_reason"] = None
        state["question_mode"] = False
        state["session_phase"] = INTAKE_PHASE
        state["generator_failed"] = False
        state["generator_failure_kind"] = None
        attach_checklist_notes(state)
        return state

    escalated, reason, final_response = apply_policy(
        state.get("draft_response", ""),
        state.get("risk_hits") or [],
        generator_failed=bool(state.get("generator_failed")),
    )
    state["escalated"] = escalated
    state["safety_reason"] = reason

    if escalated:
        from app.services.locked_voice import hard_risk_patient_text

        final_response = hard_risk_patient_text(final_response)

    state["final_response"] = final_response

    from app.services.checklist_notes import attach_checklist_notes

    attach_checklist_notes(state)

    # Invariant: completed dispositions and hard-risk turns lock session_phase to
    # dormant, whereas generator_failed keeps session_phase in intake (with
    # escalated=False) so the participant can retry without triggering the ED banner.
    if state.get("risk_hits") or (
        not state.get("question_mode") and not state.get("generator_failed")
    ):
        state["question_mode"] = False
        state["session_phase"] = DORMANT_PHASE
        from app.orchestrator.closing_prompt import release_closing_wait

        release_closing_wait(state)
    elif state.get("generator_failed"):
        state["session_phase"] = INTAKE_PHASE

    return state


def dormant_reply_node(state: ChatState) -> ChatState:
    """Post-disposition reply; skip enricher / route / RAG / generator."""
    from app.services.locked_voice import dormant_patient_text

    reply = dormant_patient_text()
    from app.services.checklist_notes import attach_checklist_notes

    attach_checklist_notes(state)
    state["session_phase"] = DORMANT_PHASE
    state["canned_dormant"] = True
    state["question_mode"] = False
    state["final_response"] = reply
    state["draft_response"] = reply
    state["escalated"] = False
    state["safety_reason"] = None
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["evidence"] = []
    state["next_question"] = None
    state["slot_being_asked"] = None
    state["asked_factor"] = None
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    return state


# return final response as AI message for LangGraph output
def finalize_response_node(state: ChatState) -> dict:
    out: dict = {"messages": [AIMessage(content=state["final_response"])]}
    if not hide_participant_graphs(state):
        from app.config import settings

        if settings.graphrag_load:
            from app.services.graphrag.intake_traversal import final_intake_trace_from_state

            out["intake_traversal"] = final_intake_trace_from_state(state).model_dump()
    return out
