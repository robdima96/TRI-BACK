"""LangGraph node implementations for the 9-node TRI-BACK pipeline.

Turn execution flows through these registered nodes:
1. ``preprocess_and_safety_node`` — normalizes user text, binds sticky session
   profile/mode/bundling/seed symptom, checks dormant reopen & pre-LLM
   ``RISK_CATALOG`` hard-risk hits, and clears per-turn transient flags while
   preserving prior ask targets (``asked_factors``, ``slots_being_asked``) and
   sticky chart state.
2. ``analyze_and_ground_node`` — AMIE Step 1 (:func:`analyze_and_ground_turn`),
   with optional config-toggled advisory local encoder hints and deterministic
   verification gate; fails closed cleanly on ``AnalyzeFailedError``.
3. ``build_kg_board_node`` — builds the deterministic persistent ``kg_board``,
   ``consultation_phase``, and lightweight ``coverage`` view.
4. ``reason_and_reply_node`` — AMIE Steps 2 & 3 (:func:`reason_and_reply`).
5. ``amie_llm_reply_node`` / ``free_llm_reply_node`` — KG-free baseline
   branches for ``amie_llm`` and ``free_llm`` disposition modes.
6. ``policy_gate_node`` / ``dormant_reply_node`` — deterministic static canned
   copy for hard-risk escalation and post-disposition dormancy (0 LLM calls),
   plus phase transitions.
7. ``finalize_response_node`` — appends assistant ``AIMessage`` to ``messages``
   and updates ``intake_history`` / ``disposition_history``.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from app.config import (
    bind_ablation_toggles,
    bind_bundle_red_flag_neighbourhoods,
    bind_disposition_mode,
    settings,
)
from app.domains import (
    bind_domain_pack,
    load_ontology_for_pack,
    pack_from_state,
    seed_profile_symptom,
)
from app.orchestrator.closing_prompt import (
    CLOSING_PROMPT_TEXT,
    clear_pending_disposition,
    release_closing_wait,
)
from app.orchestrator.dormant import (
    DORMANT_PHASE,
    DORMANT_REPLY,
    INTAKE_PHASE,
    detect_grounded_change,
    detect_symptom_change,
    is_dormant_phase,
    red_flag_scoring_factors,
)
from app.orchestrator.messages import user_message_count
from app.orchestrator.state import ChatState
from app.schemas import ClinicalChecklist
from app.services.amie_kg.analyzer import (
    AnalyzeFailedError,
    analyze_and_ground_turn,
)
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.reasoner import reason_and_reply
from app.services.amie_llm import run_amie_llm_turn
from app.services.free_llm import run_free_llm_turn
from app.services.generator import (
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
)
from app.services.policy import apply_policy, hits_for_clinical_path
from app.services.preprocess import normalize_user_text
from app.session_enrichment import (
    _now_iso,
    append_turn_extraction,
    build_disposition_record,
    build_intake_record,
    new_items_added,
)

_log = logging.getLogger(__name__)


def _latest_user_text(messages: list[Any], fallback: str = "") -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            c = m.content
            return c if isinstance(c, str) else str(c)
        if isinstance(m, dict) and str(m.get("role") or "").casefold() == "user":
            c = m.get("content")
            return c if isinstance(c, str) else str(c or "")
    return fallback


def _clear_ask_targets(state: ChatState) -> None:
    state["slots_being_asked"] = []
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None


def preprocess_and_safety_node(state: ChatState) -> ChatState:
    """Normalize input, bind sticky session metadata, check dormancy & hard risks.

    Invariant: preserves prior turn's ``asked_factors``, ``slots_being_asked``,
    ``factor_states``, and ``clinical_checklist`` so ``analyze_and_ground``
    resolves bare replies unambiguously.
    """
    msgs = state.get("messages") or []
    text = _latest_user_text(msgs, fallback=str(state.get("message") or ""))
    normalized = normalize_user_text(text)
    state["message"] = text
    state["message_normalized"] = normalized

    # Stamp sticky session settings on first turn; later turns preserve them.
    pack = bind_domain_pack(state)
    mode = bind_disposition_mode(state)
    bind_bundle_red_flag_neighbourhoods(state)
    ablation_toggles = bind_ablation_toggles(state)
    state["ablation_toggles"] = ablation_toggles
    if mode not in ("free_llm", "amie_llm"):
        seed_profile_symptom(state)

    prior_checklist = [dict(x) for x in (state.get("clinical_checklist") or [])]
    state["clinical_checklist"] = prior_checklist
    state["turn_start_checklist"] = [dict(x) for x in prior_checklist]
    state["turn_start_factor_states"] = dict(state.get("factor_states") or {})

    # Clear per-turn transient outputs so checkpointed flags never leak.
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["safety_reason"] = None
    state["canned_dormant"] = False
    state["escalated"] = False
    state["closing_prompt"] = False
    state["patient_question"] = ""
    state["symptoms_changed"] = False
    state["analyze_thought"] = ""
    state["turn_extraction"] = None
    state["agent_trace"] = None
    state["disposition_brief"] = None
    state["suggested_spans"] = []
    state["utterance_analysis"] = {}
    state["wording_check"] = None
    state["reasoning_steps"] = []
    state["draft_response"] = ""
    state["final_response"] = ""

    # Pre-LLM RISK_CATALOG hard-risk scan (negation-aware via policy.py).
    state["risk_hits"] = hits_for_clinical_path(ClinicalChecklist(), normalized)

    # Pre-LLM dormant reopen & closing-wait check.
    changed = detect_symptom_change(
        message=text,
        prior_checklist=prior_checklist,
        merged_checklist=prior_checklist,
        pack=pack,
    )
    state["symptoms_changed"] = changed
    if changed and is_dormant_phase(state):
        state["session_phase"] = INTAKE_PHASE
    if changed:
        state["awaiting_closing_symptoms"] = False
        clear_pending_disposition(state)

    return state


def analyze_and_ground_node(state: ChatState) -> ChatState:
    """AMIE Step 1: ground patient message into HPI chart updates and KG factor states."""
    pack = pack_from_state(state)
    ontology = load_ontology_for_pack(pack)
    prior_checklist = [
        dict(x)
        for x in (
            state.get("turn_start_checklist")
            if state.get("turn_start_checklist") is not None
            else (state.get("clinical_checklist") or [])
        )
    ]

    try:
        result = analyze_and_ground_turn(state, ontology=ontology, pack=pack)
    except AnalyzeFailedError as exc:
        _log.warning("analyze_and_ground failed closed: %s", exc)
        state["draft_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
        state["final_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
        state["generator_failed"] = True
        state["generator_failure_kind"] = "analyze_failed"
        state["safety_reason"] = GENERATOR_SYSTEM_FAILURE_REASON
        state["escalated"] = False
        state["question_mode"] = False
        state["closing_prompt"] = False
        state["session_phase"] = INTAKE_PHASE
        state["evidence"] = []
        state["reasoning_steps"] = []
        fail_notes: list[str] = [f"step1_retry:{reason}" for reason in exc.retry_reasons]
        if exc.attempts > 1 and not fail_notes:
            fail_notes.append("step1_retry:unknown")
        fail_notes.append(str(exc)[:500])
        state["agent_trace"] = {
            "mode": "amie_kg",
            "status": "error",
            "stop_reason": "analyze_failed",
            "disposition_mode": str(
                state.get("disposition_mode") or settings.disposition_mode
            ),
            "notes": fail_notes,
            "steps": [],
        }
        return state

    state["clinical_checklist"] = result.clinical_checklist
    state["factor_states"] = result.factor_states
    state["matched_factors"] = result.matched_factors

    grounded_changed = detect_grounded_change(
        prior_checklist=prior_checklist,
        merged_checklist=result.clinical_checklist,
        prior_factor_states=state.get("turn_start_factor_states") or {},
        merged_factor_states=result.factor_states,
        red_flag_factors=red_flag_scoring_factors(
            ontology,
            default_condition=pack.default_condition,
        ),
    )
    combined_changed = (
        bool(state.get("symptoms_changed"))
        or bool(result.symptoms_changed)
        or grounded_changed
    )
    state["symptoms_changed"] = combined_changed
    if combined_changed:
        state["awaiting_closing_symptoms"] = False
        clear_pending_disposition(state)
        if is_dormant_phase(state):
            state["session_phase"] = INTAKE_PHASE

    state["patient_question"] = result.patient_question
    state["analyze_thought"] = result.thought
    state["suggested_spans"] = list(result.suggested_spans)
    state["utterance_analysis"] = dict(result.utterance_hints)

    extraction_history = list(state.get("extraction_history") or [])
    turn_index = user_message_count(state.get("messages") or []) or (
        len(extraction_history) + 1
    )
    entry = dict(result.extraction_entry)
    entry.setdefault("turn_index", turn_index)
    entry.setdefault("timestamp", _now_iso())
    entry.setdefault(
        "new_items",
        new_items_added(prior_checklist, result.clinical_checklist),
    )
    entry["symptoms_changed"] = combined_changed
    state["turn_extraction"] = entry
    state["extraction_history"] = append_turn_extraction(extraction_history, entry)
    return state


def build_kg_board_node(state: ChatState) -> ChatState:
    """Build deterministic ``kg_board``, ``consultation_phase``, and ``coverage``."""
    pack = pack_from_state(state)
    ontology = load_ontology_for_pack(pack)
    effective_max_questions = int(settings.max_questions)
    board = build_kg_board(
        state,
        pack=pack,
        ontology=ontology,
        max_questions=effective_max_questions,
    )
    state["kg_board"] = board
    state["consultation_phase"] = str(board.get("consultation_phase") or "intake")

    open_hpi_slots = list(board.get("open_hpi_slots") or [])
    ready = (not open_hpi_slots) and (not bool(board.get("time_critical_open")))
    state["coverage"] = {
        "ready_for_disposition": ready,
        "missing_slots": open_hpi_slots,
    }
    return state


def reason_and_reply_node(state: ChatState) -> ChatState:
    """AMIE Steps 2 & 3: KG-bounded decide, deterministic safety rails, draft & verify."""
    pack = pack_from_state(state)
    ontology = load_ontology_for_pack(pack)
    out = reason_and_reply(state, pack=pack, ontology=ontology)
    if out.get("closing_prompt"):
        out["closing_prompt_offered"] = True
    return out


def _load_ontology_for_non_kg(pack: Any, *, mode_label: str = "non_kg") -> Any:
    """Best-effort condition-label loader for KG-free modes without touching RAG/GraphRAG runtime."""
    try:
        return load_ontology_for_pack(pack)
    except Exception as exc:  # noqa: BLE001 — KG-free modes can run without graph files
        _log.info(
            "%s: ontology unavailable (%s); continuing without condition enum",
            mode_label,
            exc,
        )
        return None


def _load_ontology_for_free_llm(pack: Any) -> Any:
    """Best-effort condition-label loader for ``free_llm`` without touching RAG/GraphRAG runtime."""
    return _load_ontology_for_non_kg(pack, mode_label="free_llm")


def free_llm_reply_node(state: ChatState) -> ChatState:
    """KG-free baseline turn: single structured LLM call with shared non-KG rails."""
    pack = pack_from_state(state)
    ontology = _load_ontology_for_free_llm(pack)
    out = run_free_llm_turn(state, pack=pack, ontology=ontology)
    if out.get("closing_prompt"):
        out["closing_prompt_offered"] = True
    return out


def amie_llm_reply_node(state: ChatState) -> ChatState:
    """Standalone Google-AMIE 3-step turn with zero KG/HPI/ontology factors."""
    pack = pack_from_state(state)
    ontology = _load_ontology_for_non_kg(pack, mode_label="amie_llm")
    out = run_amie_llm_turn(state, pack=pack, ontology=ontology)
    if out.get("closing_prompt"):
        out["closing_prompt_offered"] = True
    return out


def policy_gate_node(state: ChatState) -> ChatState:
    """Apply deterministic hard-risk escalation and phase transitions (0 LLM calls)."""
    if state.get("closing_prompt") and not state.get("risk_hits"):
        text = (state.get("final_response") or "").strip() or CLOSING_PROMPT_TEXT
        state["final_response"] = text
        state["draft_response"] = text
        state["closing_prompt_offered"] = True
        state["escalated"] = False
        state["safety_reason"] = None
        state["question_mode"] = False
        state["session_phase"] = INTAKE_PHASE
        state["generator_failed"] = False
        state["generator_failure_kind"] = None
        return state

    escalated, reason, final_response = apply_policy(
        state.get("draft_response", ""),
        state.get("risk_hits") or [],
        generator_failed=bool(state.get("generator_failed")),
    )
    state["escalated"] = escalated
    state["safety_reason"] = reason
    state["final_response"] = final_response

    if state.get("risk_hits"):
        state["question_mode"] = False
        state["closing_prompt"] = False
        state["session_phase"] = DORMANT_PHASE
        release_closing_wait(state)
        clear_pending_disposition(state)
        _clear_ask_targets(state)
    elif not state.get("question_mode") and not state.get("generator_failed"):
        state["question_mode"] = False
        state["session_phase"] = DORMANT_PHASE
        release_closing_wait(state)
    elif state.get("generator_failed"):
        state["question_mode"] = False
        state["session_phase"] = INTAKE_PHASE

    return state


def dormant_reply_node(state: ChatState) -> ChatState:
    """Static canned post-disposition reply (0 LLM calls)."""
    state["session_phase"] = DORMANT_PHASE
    state["canned_dormant"] = True
    state["question_mode"] = False
    state["closing_prompt"] = False
    state["final_response"] = DORMANT_REPLY
    state["draft_response"] = DORMANT_REPLY
    state["escalated"] = False
    state["safety_reason"] = None
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["evidence"] = []
    state["reasoning_steps"] = []
    _clear_ask_targets(state)
    return state


def finalize_response_node(state: ChatState) -> dict[str, Any]:
    """Append assistant ``AIMessage`` and record ``intake_history`` / ``disposition_history``."""
    response_text = str(state.get("final_response") or "")
    updates: dict[str, Any] = {
        "messages": [AIMessage(content=response_text)],
    }

    turn_index = user_message_count(state.get("messages") or []) or 1
    intake_rec = build_intake_record(state, turn_index=turn_index)
    if intake_rec is not None:
        intake_row = dict(intake_rec)
        intake_row.setdefault("message_id", f"msg_{max(0, turn_index - 1):03d}")
        intake_hist = list(state.get("intake_history") or [])
        intake_hist.append(intake_row)
        updates["intake_history"] = intake_hist

    disp_rec = build_disposition_record(state, turn_index=turn_index)
    if disp_rec is not None:
        disp_hist = list(state.get("disposition_history") or [])
        disp_hist.append(disp_rec)
        updates["disposition_history"] = disp_hist

    return updates
