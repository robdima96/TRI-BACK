"""KG-free baseline LLM turn runner (``disposition_mode="free_llm"``).

Provides a clean single-call inline chain-of-thought baseline (5-field JSON with
``thought`` first) with zero knowledge-graph board, zero factor ontology edges,
zero HPI slot board, zero clinical reasoning framework injection, zero RAG
retrieval, and zero local encoder hints, while sharing the exact applicable
operational and safety rails (``closing_prompt``, ``triage_floor_clamp``, and
deterministic patient wording verification/repair) via
:mod:`app.services.clinical_rails`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.config import settings
from app.domains import DomainPack, pack_from_state
from app.orchestrator.closing_prompt import (
    apply_closing_prompt,
    clear_pending_disposition,
    offer_closing_prompt,
    pending_disposition_from_state,
    release_closing_wait,
)
from app.orchestrator.dormant import DORMANT_PHASE, INTAKE_PHASE
from app.orchestrator.messages import conversation_turns_from_state
from app.schemas import ALLOWED_DISPOSITION_ACTIONS
from app.services.amie_kg.llm_adapter import invoke_structured_json
from app.services.amie_kg.trace_schemas import AgentStep, AgentTrace, ToolCall
from app.services.clinical_rails import (
    apply_fail_closed_state,
    apply_triage_floor_rail,
    build_minimal_disposition_brief,
    build_wording_check_dict,
    clean_conditions,
    clear_turn_artifacts,
    condition_minimum_triage_level,
    max_reply_chars,
    repair_patient_wording,
    resolve_non_kg_closing_confirmation,
)
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    generate_from_messages,
)

FREE_LLM_MAX_NEW_TOKENS = DISPOSITION_MAX_NEW_TOKENS
_MAX_ATTEMPTS = 2


def build_free_llm_schema(conditions: Sequence[str] = ()) -> dict[str, Any]:
    """Build the minimal 5-field JSON schema (inline CoT ``thought`` first) for the KG-free baseline.

    ``concluded_condition`` is kept as a plain string (matching ``amie_kg``'s
    ``DECIDE_SCHEMA``) because Vertex AI rejects empty strings in ``enum`` lists
    and omitting the enum preserves cross-arm out-of-ontology condition auditing.
    The ``conditions`` parameter is retained for caller compatibility.
    """
    _ = conditions
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "decision": {
                "type": "string",
                "enum": ["ask", "advise"],
            },
            "patient_response": {"type": "string"},
            "concluded_condition": {"type": "string"},
            "triage_level": {
                "type": "string",
                "enum": ["routine_care", "urgent_care", "emergency_care", "none"],
            },
        },
        "required": [
            "thought",
            "decision",
            "patient_response",
            "concluded_condition",
            "triage_level",
        ],
    }


def build_free_llm_messages(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    conditions: Sequence[str],
    max_questions: int,
    force_advise: bool = False,
) -> list[dict[str, str]]:
    """Build system prompt (shared system instruction + JSON/budget contract) and raw history."""
    base_instruction = (pack.load_system_instruction() or "").strip()
    cleaned = clean_conditions(conditions)
    questions_asked = int(state.get("questions_asked") or 0)
    questions_remaining = max(0, int(max_questions) - questions_asked)
    max_chars = max_reply_chars(decision="advise")

    lines = [
        "STRUCTURED OUTPUT CONTRACT:",
        "Return ONLY one valid JSON object with keys: "
        '"thought", "decision", "patient_response", "concluded_condition", "triage_level".',
        '- "thought": concise internal clinical reasoning (never shown to the patient) '
        "weighing how the patient's symptoms and risk factors connect—considering serious "
        "vs. non-specific mechanical causes—and why you chose to ask this follow-up "
        "question or advise this triage level.",
        '- "decision": "ask" to ask a follow-up question, or "advise" to give a final triage recommendation.',
        f'- "patient_response": your concise plain-language message to the patient (under {max_chars} characters).',
        '- When decision="ask": set concluded_condition="" and triage_level="none".',
        '- When decision="advise": set triage_level to one of '
        '"routine_care", "urgent_care", or "emergency_care", and set concluded_condition to the single best label.',
    ]
    if cleaned:
        lines.append(
            "Valid concluded_condition labels (for structured scoring when advising): "
            + ", ".join(cleaned)
            + "."
        )
    lines.append(
        f"QUESTION BUDGET: asked={questions_asked}, max={int(max_questions)}, "
        f"remaining={questions_remaining}."
    )
    if questions_remaining <= 0:
        lines.append(
            'Question budget is exhausted. You MUST choose decision="advise" '
            '(do NOT choose "ask") and provide your triage recommendation now.'
        )
    elif force_advise:
        lines.append(
            "The patient has confirmed they have no additional symptoms to share. "
            'You MUST choose decision="advise" (do NOT choose "ask") and provide '
            "your triage recommendation now."
        )

    contract = "\n".join(lines)
    system_content = f"{base_instruction}\n\n{contract}" if base_instruction else contract
    return [
        {"role": "system", "content": system_content},
        *conversation_turns_from_state(state, ensure_trailing_user=True),
    ]


def _validate_free_llm_payload(
    parsed: Any,
    *,
    cond_by_cf: Mapping[str, str],
    force_advise: bool,
) -> tuple[bool, tuple[str, str, str, str, str] | str]:
    """Return ``(True, (decision, thought, patient_response, canon_cond, triage_level))`` or ``(False, err)``."""
    if not isinstance(parsed, dict):
        return False, "malformed_json"

    decision = str(parsed.get("decision") or "").strip().casefold()
    if decision not in {"ask", "advise"}:
        return False, f"invalid_decision:{decision!r}"
    if force_advise and decision != "advise":
        return False, "force_advise_violation"

    raw_thought = parsed.get("thought")
    thought = raw_thought.strip() if isinstance(raw_thought, str) else ""
    if not thought:
        return False, "empty_thought"

    raw_reply = parsed.get("patient_response")
    patient_response = raw_reply.strip() if isinstance(raw_reply, str) else ""
    if not patient_response:
        return False, "empty_patient_response"

    if decision == "ask":
        return True, ("ask", thought, patient_response, "", "none")

    raw_cond = str(parsed.get("concluded_condition") or "").strip()
    if cond_by_cf:
        canon_cond = cond_by_cf.get(raw_cond.casefold())
        if canon_cond is None:
            return False, f"invalid_concluded_condition:{raw_cond!r}"
    else:
        canon_cond = raw_cond

    triage_level = str(parsed.get("triage_level") or "").strip().casefold()
    if triage_level not in ALLOWED_DISPOSITION_ACTIONS:
        return False, f"invalid_triage_level:{triage_level!r}"

    return True, ("advise", thought, patient_response, canon_cond, triage_level)


def _build_free_llm_reasoning_steps(thought: str) -> list[dict[str, str]]:
    cleaned = thought.strip()
    if not cleaned:
        return []
    return [{"title": "Decision", "summary": cleaned}]


def _triage_floor_override_note(
    *,
    concluded_condition: str,
    agent_level: str,
    effective_level: str,
) -> str:
    return (
        f"Triage floor rail clamped the recommended acuity for {concluded_condition} "
        f"from {agent_level} up to {effective_level}. Write a fresh patient_response "
        f"aligned strictly with triage_level={effective_level}."
    )


def _with_rail_override_system(
    messages: Sequence[Mapping[str, str]],
    rail_override_note: str,
) -> list[dict[str, str]]:
    copied = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in messages
    ]
    note = (rail_override_note or "").strip()
    if not note:
        return copied
    block = f"RAIL OVERRIDE: {note}"
    if copied and copied[0]["role"] == "system":
        existing = copied[0]["content"].strip()
        copied[0]["content"] = f"{existing}\n\n{block}" if existing else block
    else:
        copied.insert(0, {"role": "system", "content": block})
    return copied


def run_free_llm_turn(
    state: dict[str, Any],
    *,
    pack: DomainPack | None = None,
    ontology: Any = None,
    model: Any = None,
) -> dict[str, Any]:
    """Execute one KG-free baseline LLM turn (single call + shared clinical rails)."""
    if state.get("risk_hits"):
        return state

    active_pack = pack if pack is not None else pack_from_state(state)
    conditions = clean_conditions(
        getattr(ontology, "conditions", ()) if ontology is not None else ()
    )
    cond_by_cf = {c.casefold(): c for c in conditions}

    questions_asked = int(state.get("questions_asked") or 0)
    max_questions = int(state.get("max_questions") or settings.max_questions)
    questions_remaining = max(0, max_questions - questions_asked)
    max_steps = _MAX_ATTEMPTS + max(0, int(settings.route_max_repair_calls))

    closing_confirmed = resolve_non_kg_closing_confirmation(state)

    # Fast path: patient confirmed closing prompt -> verify saved reply
    # (0 LLM calls when already valid, or targeted repair if floor-clamped / invalid).
    pending = pending_disposition_from_state(state) if closing_confirmed else None
    if pending is not None:
        canon_cond = pending["concluded_condition"]
        effective_level = pending["triage_level"]
        floor_level = pending["graph_minimum_triage_level"] or condition_minimum_triage_level(
            canon_cond, active_pack
        )
        agent_level = pending["agent_triage_level"] or effective_level
        clamped = bool(pending.get("agent_below_floor_clamped", False))
        escalated = bool(pending.get("triage_escalated_by_agent", False))
        locked_thought = str(pending.get("thought") or "").strip()
        rail_override_note = str(pending.get("rail_override_note") or "").strip()
        if clamped:
            saved_reply = ""
            if not rail_override_note:
                rail_override_note = _triage_floor_override_note(
                    concluded_condition=canon_cond,
                    agent_level=agent_level,
                    effective_level=effective_level,
                )
        else:
            saved_reply = str(pending.get("draft_response") or "").strip()

        base_step = AgentStep(
            step=1,
            thought=locked_thought or None,
            action=ToolCall(
                name="advise",
                arguments={
                    "concluded_condition": canon_cond,
                    "triage_level": effective_level,
                },
            ),
            status="decide",
        )
        base_instruction = (active_pack.load_system_instruction() or "").strip()
        fast_prior = _with_rail_override_system(
            (
                ([{"role": "system", "content": base_instruction}] if base_instruction else [])
                + conversation_turns_from_state(state, ensure_trailing_user=True)
            ),
            rail_override_note,
        )
        wording_res = repair_patient_wording(
            saved_reply,
            decision="advise",
            triage_level=effective_level,
            pack=active_pack,
            max_chars=max_reply_chars(decision="advise"),
            extra_checker=None,
            expect_chunk_ids=False,
            prior_messages=fast_prior,
            model=model,
            generate_fn=generate_from_messages,
            system_instruction="",
            max_new_tokens=FREE_LLM_MAX_NEW_TOKENS,
            temperature=0.2,
            step_offset=1,
        )
        steps = [base_step, *wording_res.steps]
        notes = ["closing_prompt:locked_pending", *wording_res.notes]
        state["wording_check"] = build_wording_check_dict(wording_res)
        if not wording_res.ok:
            return apply_fail_closed_state(
                state,
                mode="free_llm",
                max_steps=max_steps,
                steps_taken=wording_res.repair_attempts,
                steps=steps,
                notes=notes,
                detail="",
                failure_kind="free_llm_wording_failed",
                trace_status=wording_res.status,
                concluded_condition=canon_cond,
                floor_level=floor_level,
                agent_level=agent_level,
                effective_level=effective_level,
                escalated=escalated,
                clamped=clamped,
                agent_triage_reason=locked_thought,
            )

        release_closing_wait(state)
        clear_pending_disposition(state)
        clear_turn_artifacts(state, clear_reasoning_steps=True)
        state["draft_response"] = wording_res.text
        state["final_response"] = wording_res.text
        state["generator_failed"] = False
        state["generator_failure_kind"] = None
        state["safety_reason"] = None
        state["escalated"] = False
        state["closing_prompt"] = False
        state["disposition_brief"] = build_minimal_disposition_brief(
            inference_mode="free_llm",
            concluded_condition=canon_cond,
            effective_level=effective_level,
            floor_level=floor_level,
            agent_level=agent_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=locked_thought,
        )
        state["reasoning_steps"] = _build_free_llm_reasoning_steps(locked_thought)
        state["question_mode"] = False
        state["question_reason"] = "free_llm:advise"
        state["session_phase"] = DORMANT_PHASE

        trace = AgentTrace(
            mode="free_llm",
            status=wording_res.status,  # type: ignore[arg-type]
            stop_reason="advise",
            disposition_mode="free_llm",
            max_steps=max_steps,
            steps_taken=wording_res.repair_attempts,
            steps=steps,
            notes=notes,
            concluded_condition=canon_cond,
            graph_minimum_triage_level=floor_level,
            agent_triage_level=agent_level,
            final_triage_level=effective_level,
            triage_escalated_by_agent=escalated,
            agent_below_floor_clamped=clamped,
            agent_triage_reason=locked_thought,
            out_of_ontology_events=[],
        )
        state["agent_trace"] = trace.model_dump()
        return state

    force_advise = (questions_remaining <= 0) or closing_confirmed

    schema = build_free_llm_schema(conditions)
    messages = build_free_llm_messages(
        state,
        pack=active_pack,
        conditions=conditions,
        max_questions=max_questions,
        force_advise=force_advise,
    )

    steps: list[AgentStep] = []
    notes: list[str] = []
    out_of_ontology_events: list[dict[str, Any]] = []

    def _record_ooo(attempt: int, err_tag: str, parsed: dict[str, Any] | None) -> None:
        if isinstance(parsed, dict) and err_tag.startswith("invalid_concluded_condition:"):
            raw_cond = str(parsed.get("concluded_condition") or "").strip()
            if raw_cond:
                out_of_ontology_events.append(
                    {
                        "stage": "free_llm_concluded_condition",
                        "name": raw_cond,
                        "attempt": attempt,
                    }
                )

    cond_clause = (
        f'concluded_condition MUST be one of: {", ".join(conditions)}, and '
        if conditions
        else ""
    )
    budget_clause = 'You MUST choose decision="advise". ' if force_advise else ""
    invalid_retry = (
        f"{budget_clause}Return ONLY one valid JSON object with thought, decision, "
        "patient_response, concluded_condition, and triage_level. "
        f'When decision="advise", {cond_clause}'
        'triage_level MUST be "routine_care", "urgent_care", or "emergency_care".'
    )

    json_res = invoke_structured_json(
        messages,
        schema=schema,
        validator=lambda parsed: _validate_free_llm_payload(
            parsed,
            cond_by_cf=cond_by_cf,
            force_advise=force_advise,
        ),
        model=model,
        generate_fn=generate_from_messages,
        max_new_tokens=FREE_LLM_MAX_NEW_TOKENS,
        temperature=0.2,
        system_instruction="",
        max_attempts=_MAX_ATTEMPTS,
        empty_retry_prompt=(
            "Your previous response was empty or truncated. "
            "Return ONLY one concise valid JSON object with thought, "
            "decision, patient_response, concluded_condition, and "
            "triage_level."
        ),
        invalid_retry_prompt=invalid_retry,
        on_invalid=_record_ooo,
        steps=steps,
        notes=notes,
        retry_note="free_llm_retry",
        step_label="free_llm",
    )

    if not json_res.ok or not isinstance(json_res.value, tuple):
        return apply_fail_closed_state(
            state,
            mode="free_llm",
            max_steps=max_steps,
            steps_taken=json_res.attempts,
            steps=steps,
            notes=notes,
            detail=json_res.error or "free_llm_failed",
            failure_kind="free_llm_failed",
            out_of_ontology_events=out_of_ontology_events,
        )

    decision, thought, patient_response, canon_cond, raw_triage_level = json_res.value

    rail_override_note = ""
    if decision == "advise":
        floor_result = apply_triage_floor_rail(
            state,
            concluded_condition=canon_cond,
            raw_triage_level=raw_triage_level,
            pack=active_pack,
        )
        effective_level = floor_result.effective_level
        floor_level = floor_result.floor_level
        agent_level = floor_result.agent_level
        clamped = floor_result.clamped
        escalated = floor_result.escalated
        if floor_result.note:
            notes.append(floor_result.note)
        if clamped:
            rail_override_note = _triage_floor_override_note(
                concluded_condition=canon_cond,
                agent_level=agent_level,
                effective_level=effective_level,
            )
    else:
        effective_level = ""
        floor_level = ""
        agent_level = ""
        clamped = False
        escalated = False

    steps.append(
        AgentStep(
            step=len(steps) + 1,
            thought=thought,
            action=ToolCall(
                name=decision,
                arguments=(
                    {"concluded_condition": canon_cond, "triage_level": effective_level}
                    if decision == "advise"
                    else {}
                ),
            ),
            raw=json_res.raw,
            status="decide",
        )
    )

    # Closing prompt rail: intercept BEFORE repair_patient_wording on advise so we
    # never spend a repair call on a turn replaced by the canned closing prompt.
    if decision == "advise" and offer_closing_prompt(state):
        apply_closing_prompt(
            state,
            pending={
                "concluded_condition": canon_cond,
                "triage_level": effective_level,
                "graph_minimum_triage_level": floor_level,
                "agent_triage_level": agent_level,
                "agent_below_floor_clamped": clamped,
                "triage_escalated_by_agent": escalated,
                "thought": thought,
                "draft_response": "" if clamped else patient_response,
                "rail_override_note": rail_override_note,
            },
        )
        notes.append("closing_prompt:offered")
        clear_turn_artifacts(state, clear_reasoning_steps=True)
        trace = AgentTrace(
            mode="free_llm",
            status="ok",
            stop_reason="closing_prompt",
            disposition_mode="free_llm",
            max_steps=max_steps,
            steps_taken=json_res.attempts,
            steps=steps,
            notes=notes,
            concluded_condition=canon_cond,
            graph_minimum_triage_level=floor_level,
            agent_triage_level=agent_level,
            final_triage_level=effective_level,
            triage_escalated_by_agent=escalated,
            agent_below_floor_clamped=clamped,
            agent_triage_reason=thought,
            out_of_ontology_events=out_of_ontology_events,
        )
        state["agent_trace"] = trace.model_dump()
        return state

    # Discard stale pre-clamp prose so repair writes fresh for the clamped acuity.
    candidate_reply = "" if (decision == "advise" and clamped) else patient_response
    repair_prior = _with_rail_override_system(json_res.messages, rail_override_note)

    wording_res = repair_patient_wording(
        candidate_reply,
        decision=decision,
        triage_level=effective_level if decision == "advise" else "",
        pack=active_pack,
        max_chars=max_reply_chars(decision=decision),
        extra_checker=None,
        expect_chunk_ids=False,
        prior_messages=repair_prior,
        model=model,
        generate_fn=generate_from_messages,
        system_instruction="",
        max_new_tokens=FREE_LLM_MAX_NEW_TOKENS,
        temperature=0.2,
        step_offset=len(steps),
    )
    steps.extend(wording_res.steps)
    notes.extend(wording_res.notes)
    total_steps_taken = json_res.attempts + wording_res.repair_attempts
    state["wording_check"] = build_wording_check_dict(wording_res)

    if not wording_res.ok:
        return apply_fail_closed_state(
            state,
            mode="free_llm",
            max_steps=max_steps,
            steps_taken=total_steps_taken,
            steps=steps,
            notes=notes,
            detail="",
            failure_kind="free_llm_wording_failed",
            trace_status=wording_res.status,
            out_of_ontology_events=out_of_ontology_events,
            concluded_condition=canon_cond if decision == "advise" else "",
            floor_level=floor_level,
            agent_level=agent_level,
            effective_level=effective_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=thought if decision == "advise" else "",
        )

    verified_text = wording_res.text

    clear_turn_artifacts(state, clear_reasoning_steps=True)
    state["draft_response"] = verified_text
    state["final_response"] = verified_text
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["safety_reason"] = None
    state["escalated"] = False
    state["closing_prompt"] = False
    state["reasoning_steps"] = _build_free_llm_reasoning_steps(thought)

    if decision == "ask":
        release_closing_wait(state)
        state["question_mode"] = True
        state["questions_asked"] = questions_asked + 1
        state["question_reason"] = "free_llm:ask"
        state["session_phase"] = INTAKE_PHASE
    else:
        release_closing_wait(state)
        clear_pending_disposition(state)
        state["disposition_brief"] = build_minimal_disposition_brief(
            inference_mode="free_llm",
            concluded_condition=canon_cond,
            effective_level=effective_level,
            floor_level=floor_level,
            agent_level=agent_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=thought,
        )
        state["question_mode"] = False
        state["question_reason"] = "free_llm:advise"
        state["session_phase"] = DORMANT_PHASE

    trace = AgentTrace(
        mode="free_llm",
        status=wording_res.status,  # type: ignore[arg-type]
        stop_reason=decision,
        disposition_mode="free_llm",
        max_steps=max_steps,
        steps_taken=total_steps_taken,
        steps=steps,
        notes=notes,
        concluded_condition=canon_cond if decision == "advise" else "",
        graph_minimum_triage_level=floor_level,
        agent_triage_level=agent_level,
        final_triage_level=effective_level,
        triage_escalated_by_agent=escalated,
        agent_below_floor_clamped=clamped,
        agent_triage_reason=thought if decision == "advise" else "",
        out_of_ontology_events=out_of_ontology_events,
    )
    state["agent_trace"] = trace.model_dump()
    return state


__all__ = [
    "FREE_LLM_MAX_NEW_TOKENS",
    "build_free_llm_messages",
    "build_free_llm_schema",
    "run_free_llm_turn",
]
