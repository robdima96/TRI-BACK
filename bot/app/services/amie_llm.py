"""Standalone Google-AMIE-style 3-step inference-time chain-of-reasoning mode (``disposition_mode="amie_llm"``).

Mirrors Google's original AMIE 3-step chain over raw conversation history only:

1. **Step 1 — Analyze**: Synthesize the conversation into a ``clinical_summary``,
   working ``differential_diagnosis`` (free-text hypotheses), and
   ``missing_information`` needed to narrow the differential and assess urgency.
2. **Step 2 — Formulate & Decide**: Choose ``"ask"`` vs. ``"advise"`` (respecting
   question budget and closing-prompt confirmation) and write an initial
   ``draft_response``, plus canonical ``concluded_condition`` and ``triage_level``
   when advising.
3. **Step 3 — Critique & Refine**: Self-critique the draft response against
   shared clinical communication and safety criteria via
   :mod:`app.services.amie_critique`, produce the refined ``patient_response``,
   and run shared deterministic wording verification and targeted repair via
   :mod:`app.services.clinical_rails`.

**Strict isolation guarantee**: This module never reads ``clinical_checklist``,
``LOW_BACK_HPI_SLOTS``, ``kg_board``, ontology factors/edges,
``clinical_reasoning_framework.md``, threshold/entailment rules, RAG chunks, or
local encoder hints. It uses only ``pack.load_system_instruction()``, the raw
``messages`` history, the ``questions_asked`` / ``max_questions`` budget, and
(only for structured disposition scoring on ``"advise"``) the canonical
condition labels and 3 triage levels.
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
from app.services.amie_critique import (
    AMIE_CRITIQUE_SCHEMA,
    build_critique_review_lines,
    build_draft_section,
    run_critique_and_verify,
)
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
    resolve_non_kg_closing_confirmation,
    str_list,
)
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    generate_from_messages,
)

AMIE_LLM_MAX_NEW_TOKENS = DISPOSITION_MAX_NEW_TOKENS
_MAX_ATTEMPTS = 2

AMIE_ANALYZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "clinical_summary": {"type": "string"},
        "differential_diagnosis": {
            "type": "array",
            "items": {"type": "string"},
        },
        "missing_information": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "clinical_summary",
        "differential_diagnosis",
        "missing_information",
    ],
}


def build_amie_decide_schema(conditions: Sequence[str] = ()) -> dict[str, Any]:
    """Build the Step 2 (Formulate & Decide) structured JSON schema.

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
            "draft_response": {"type": "string"},
            "concluded_condition": {"type": "string"},
            "triage_level": {
                "type": "string",
                "enum": ["routine_care", "urgent_care", "emergency_care", "none"],
            },
        },
        "required": [
            "thought",
            "decision",
            "draft_response",
            "concluded_condition",
            "triage_level",
        ],
    }


def build_amie_analyze_messages(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
) -> list[dict[str, str]]:
    """Build Step 1 (Analyze — DDx & Missing Information) prompt from raw history only."""
    base_instruction = (pack.load_system_instruction() or "").strip()
    contract = "\n".join(
        [
            "STEP 1 — CLINICAL ANALYSIS (INTERNAL REASONING):",
            "Review ONLY the conversation history below and synthesize the patient's presentation.",
            "Do NOT write a direct message to the patient in this step.",
            'Return ONLY one valid JSON object with keys: "clinical_summary", '
            '"differential_diagnosis", "missing_information".',
            '- "clinical_summary": concise summary grounded strictly in what the patient has stated.',
            '- "differential_diagnosis": list of working clinical hypotheses / possible causes to consider.',
            '- "missing_information": list of the most important clinical questions or gaps needed '
            "to narrow the differential and assess urgency/safety.",
        ]
    )
    system_content = f"{base_instruction}\n\n{contract}" if base_instruction else contract
    return [
        {"role": "system", "content": system_content},
        *conversation_turns_from_state(state, ensure_trailing_user=True),
    ]


def build_amie_decide_messages(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    analysis: Mapping[str, Any],
    conditions: Sequence[str],
    max_questions: int,
    force_advise: bool = False,
) -> list[dict[str, str]]:
    """Build Step 2 (Formulate & Decide) prompt from raw history + Step 1 analysis + budget."""
    base_instruction = (pack.load_system_instruction() or "").strip()
    cleaned = clean_conditions(conditions)
    questions_asked = int(state.get("questions_asked") or 0)
    questions_remaining = max(0, int(max_questions) - questions_asked)
    max_chars = max_reply_chars(decision="advise")

    summary = str(analysis.get("clinical_summary") or "").strip()
    ddx = str_list(analysis.get("differential_diagnosis"))
    missing = str_list(analysis.get("missing_information"))

    lines = [
        "STEP 2 — FORMULATE & DECIDE:",
        "Use the conversation history and your Step 1 clinical analysis below to decide "
        'whether to ask a focused follow-up question ("ask") or deliver a triage '
        'recommendation ("advise"), and write an initial draft response for the patient.',
        "",
        "STEP 1 CLINICAL ANALYSIS:",
        f"- Clinical summary: {summary or '(none)'}",
        f"- Working differential diagnosis: {', '.join(ddx) if ddx else '(none listed)'}",
        f"- Missing information: {', '.join(missing) if missing else '(none listed)'}",
        "",
        "STRUCTURED OUTPUT CONTRACT:",
        'Return ONLY one valid JSON object with keys: "thought", "decision", '
        '"draft_response", "concluded_condition", "triage_level".',
        '- "thought": brief clinical reasoning for why you chose to ask or advise.',
        '- "decision": "ask" to ask a focused follow-up question, or "advise" to give a final triage recommendation.',
        f'- "draft_response": your initial concise plain-language message to the patient (under {max_chars} characters).',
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


def build_amie_critique_messages(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    decision: str,
    draft_response: str,
    triage_level: str = "",
    rail_override_note: str = "",
) -> list[dict[str, str]]:
    """Build Step 3 (Critique & Refine) prompt over raw history + Step 2 draft."""
    base_instruction = (pack.load_system_instruction() or "").strip()
    norm_decision = (decision or "").strip().casefold()
    max_chars = max_reply_chars(decision=norm_decision)

    lines = [
        "STEP 3 — CRITIQUE & REFINE:",
        "Critically review the draft patient response below against clinical communication "
        "and safety standards, then produce a polished final message for the patient.",
        "",
        "REVIEW CRITERIA:",
        *build_critique_review_lines(
            decision=norm_decision,
            triage_level=triage_level,
            max_chars=max_chars,
        ),
        "",
        f"EFFECTIVE DECISION: {norm_decision}"
        + (
            f" (triage_level={triage_level})"
            if norm_decision == "advise" and triage_level
            else ""
        ),
        build_draft_section(
            draft_response=draft_response,
            rail_override_note=rail_override_note,
        ),
        "",
        "STRUCTURED OUTPUT CONTRACT:",
        'Return ONLY one valid JSON object with keys: "critique", "patient_response".',
        '- "critique": brief self-critique noting what to keep or improve in the draft.',
        '- "patient_response": the refined final plain-language message for the patient.',
    ]

    contract = "\n".join(lines)
    system_content = f"{base_instruction}\n\n{contract}" if base_instruction else contract
    return [
        {"role": "system", "content": system_content},
        *conversation_turns_from_state(state, ensure_trailing_user=True),
    ]


def _validate_analyze_payload(parsed: Any) -> tuple[bool, dict[str, Any] | str]:
    if not isinstance(parsed, dict):
        return False, "malformed_json"
    raw_summary = parsed.get("clinical_summary")
    summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
    if not summary:
        return False, "empty_clinical_summary"
    raw_ddx = parsed.get("differential_diagnosis")
    raw_missing = parsed.get("missing_information")
    if not isinstance(raw_ddx, list):
        return False, "invalid_differential_diagnosis"
    if not isinstance(raw_missing, list):
        return False, "invalid_missing_information"
    return True, {
        "clinical_summary": summary,
        "differential_diagnosis": str_list(raw_ddx),
        "missing_information": str_list(raw_missing),
    }


def _validate_decide_payload(
    parsed: Any,
    *,
    cond_by_cf: Mapping[str, str],
    force_advise: bool,
) -> tuple[bool, tuple[str, str, str, str, str] | str]:
    """Return ``(True, (decision, thought, draft_response, canon_cond, triage_level))`` or ``(False, err)``."""
    if not isinstance(parsed, dict):
        return False, "malformed_json"

    decision = str(parsed.get("decision") or "").strip().casefold()
    if decision not in {"ask", "advise"}:
        return False, f"invalid_decision:{decision!r}"
    if force_advise and decision != "advise":
        return False, "force_advise_violation"

    raw_thought = parsed.get("thought")
    thought = raw_thought.strip() if isinstance(raw_thought, str) else ""

    raw_draft = parsed.get("draft_response")
    draft_response = raw_draft.strip() if isinstance(raw_draft, str) else ""
    if not draft_response:
        return False, "empty_draft_response"

    if decision == "ask":
        return True, ("ask", thought, draft_response, "", "none")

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

    return True, ("advise", thought, draft_response, canon_cond, triage_level)


def _format_analyze_thought(analysis: Mapping[str, Any]) -> str:
    parts: list[str] = []
    summary = str(analysis.get("clinical_summary") or "").strip()
    if summary:
        parts.append(summary)
    ddx = str_list(analysis.get("differential_diagnosis"))
    if ddx:
        parts.append("Differential: " + ", ".join(ddx) + ".")
    missing = str_list(analysis.get("missing_information"))
    if missing:
        parts.append("Missing info: " + "; ".join(missing) + ".")
    return " ".join(parts).strip()


def _build_amie_llm_reasoning_steps(
    *,
    analyze_thought: str = "",
    decide_thought: str = "",
    critique_thought: str = "",
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if analyze_thought.strip():
        out.append({"title": "Clinical analysis", "summary": analyze_thought.strip()})
    if decide_thought.strip():
        out.append({"title": "Decision", "summary": decide_thought.strip()})
    if critique_thought.strip():
        out.append({"title": "Self-critique", "summary": critique_thought.strip()})
    return out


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


def _run_step1_analyze(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    model: Any,
    steps: list[AgentStep],
    notes: list[str],
) -> tuple[dict[str, Any] | None, int, str]:
    """Run Step 1 (Analyze) with up to 1 retry on empty/malformed JSON."""
    messages = build_amie_analyze_messages(state, pack=pack)
    res = invoke_structured_json(
        messages,
        schema=AMIE_ANALYZE_SCHEMA,
        validator=_validate_analyze_payload,
        model=model,
        generate_fn=generate_from_messages,
        max_new_tokens=AMIE_LLM_MAX_NEW_TOKENS,
        temperature=0.1,
        system_instruction="",
        max_attempts=_MAX_ATTEMPTS,
        empty_retry_prompt=(
            "Your previous analysis was empty or truncated. Return ONLY one "
            "concise valid JSON object with clinical_summary, "
            "differential_diagnosis, and missing_information."
        ),
        invalid_retry_prompt=(
            "Return ONLY one valid JSON object with keys clinical_summary "
            "(non-empty string), differential_diagnosis (array of strings), "
            "and missing_information (array of strings)."
        ),
        steps=steps,
        notes=notes,
        retry_note="step1_retry",
        step_label="step1",
    )
    if not res.ok or not isinstance(res.value, dict):
        return None, res.attempts, f"amie_llm_{res.error or 'step1_failed'}"

    validated = res.value
    step1_thought = _format_analyze_thought(validated)
    steps.append(
        AgentStep(
            step=len(steps) + 1,
            thought=step1_thought or None,
            action=ToolCall(
                name="analyze",
                arguments={
                    "differential_diagnosis": list(validated["differential_diagnosis"]),
                    "missing_information": list(validated["missing_information"]),
                },
            ),
            raw=res.raw,
            status="analyze",
        )
    )
    return validated, res.attempts, ""


def _run_step2_decide(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    analysis: Mapping[str, Any],
    conditions: Sequence[str],
    cond_by_cf: Mapping[str, str],
    max_questions: int,
    force_advise: bool,
    model: Any,
    steps: list[AgentStep],
    notes: list[str],
    out_of_ontology_events: list[dict[str, Any]],
) -> tuple[tuple[str, str, str, str, str] | None, int, str, str]:
    """Run Step 2 (Formulate & Decide) with up to 1 retry; returns ``(validated, calls, raw, error)``."""
    schema = build_amie_decide_schema(conditions)
    messages = build_amie_decide_messages(
        state,
        pack=pack,
        analysis=analysis,
        conditions=conditions,
        max_questions=max_questions,
        force_advise=force_advise,
    )

    def _record_ooo(attempt: int, err_tag: str, parsed: dict[str, Any] | None) -> None:
        if isinstance(parsed, dict) and err_tag.startswith("invalid_concluded_condition:"):
            raw_cond = str(parsed.get("concluded_condition") or "").strip()
            if raw_cond:
                out_of_ontology_events.append(
                    {
                        "stage": "amie_llm_concluded_condition",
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
        "draft_response, concluded_condition, and triage_level. "
        f'When decision="advise", {cond_clause}'
        'triage_level MUST be "routine_care", "urgent_care", or "emergency_care".'
    )

    res = invoke_structured_json(
        messages,
        schema=schema,
        validator=lambda parsed: _validate_decide_payload(
            parsed,
            cond_by_cf=cond_by_cf,
            force_advise=force_advise,
        ),
        model=model,
        generate_fn=generate_from_messages,
        max_new_tokens=AMIE_LLM_MAX_NEW_TOKENS,
        temperature=0.1,
        system_instruction="",
        max_attempts=_MAX_ATTEMPTS,
        empty_retry_prompt=(
            "Your previous decision was empty or truncated. Return ONLY one "
            "concise valid JSON object with thought, decision, draft_response, "
            "concluded_condition, and triage_level."
        ),
        invalid_retry_prompt=invalid_retry,
        on_invalid=_record_ooo,
        steps=steps,
        notes=notes,
        retry_note="step2_retry",
        step_label="step2",
    )
    if not res.ok or not isinstance(res.value, tuple):
        return None, res.attempts, res.raw, f"amie_llm_{res.error or 'step2_failed'}"

    return res.value, res.attempts, res.raw, ""


def _run_step3_critique_and_repair(
    state: dict[str, Any],
    *,
    pack: DomainPack,
    decision: str,
    draft_response: str,
    effective_level: str,
    rail_override_note: str = "",
    model: Any,
    steps: list[AgentStep],
    notes: list[str],
) -> tuple[bool, str, str, str, int, str]:
    """Run Step 3 (Critique & Refine) + shared deterministic wording check/repair.

    Returns ``(ok, final_text, critique, status, llm_calls, failure_kind_or_detail)``.
    """
    critique_messages = build_amie_critique_messages(
        state,
        pack=pack,
        decision=decision,
        draft_response=draft_response,
        triage_level=effective_level if decision == "advise" else "",
        rail_override_note=rail_override_note,
    )
    critique_res = run_critique_and_verify(
        critique_messages,
        decision=decision,
        triage_level=effective_level if decision == "advise" else "",
        pack=pack,
        max_chars=max_reply_chars(decision=decision),
        extra_checker=None,
        expect_chunk_ids=False,
        model=model,
        generate_fn=generate_from_messages,
        system_instruction="",
        max_new_tokens=AMIE_LLM_MAX_NEW_TOKENS,
        temperature=0.2,
        retry_note="step3_retry",
        step_label="step3",
        steps=steps,
        notes=notes,
    )
    if critique_res.wording_result is not None:
        state["wording_check"] = build_wording_check_dict(critique_res.wording_result)

    if not critique_res.ok:
        if critique_res.failure_kind == "wording_failed":
            return (
                False,
                "",
                critique_res.critique,
                critique_res.status,
                critique_res.llm_calls,
                "amie_llm_wording_failed",
            )
        return (
            False,
            "",
            "",
            "error",
            critique_res.llm_calls,
            f"amie_llm_failed:{critique_res.detail or 'step3_failed'}",
        )

    return (
        True,
        critique_res.patient_response,
        critique_res.critique,
        critique_res.status,
        critique_res.llm_calls,
        "",
    )


def run_amie_llm_turn(
    state: dict[str, Any],
    *,
    pack: DomainPack | None = None,
    ontology: Any = None,
    model: Any = None,
) -> dict[str, Any]:
    """Execute one Google-AMIE-style 3-step turn with zero KG/HPI/ontology factors."""
    if state.get("risk_hits"):
        return state

    active_pack = pack if pack is not None else pack_from_state(state)
    # Use ONLY canonical condition labels for structured disposition scoring.
    conditions = clean_conditions(
        getattr(ontology, "conditions", ()) if ontology is not None else ()
    )
    cond_by_cf = {c.casefold(): c for c in conditions}

    questions_asked = int(state.get("questions_asked") or 0)
    max_questions = int(state.get("max_questions") or settings.max_questions)
    questions_remaining = max(0, max_questions - questions_asked)
    max_steps = 3 * _MAX_ATTEMPTS + max(0, int(settings.route_max_repair_calls))

    closing_confirmed = resolve_non_kg_closing_confirmation(state)

    steps: list[AgentStep] = []
    notes: list[str] = []
    out_of_ontology_events: list[dict[str, Any]] = []

    # Closing-prompt confirmation fast-path: skip Steps 1 & 2 (0 LLM calls) and
    # proceed directly to Step 3 (Critique & Refine + wording verification/repair)
    # for the locked post-clamp disposition.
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
            draft_response = ""
            if not rail_override_note:
                rail_override_note = _triage_floor_override_note(
                    concluded_condition=canon_cond,
                    agent_level=agent_level,
                    effective_level=effective_level,
                )
        else:
            draft_response = str(pending.get("draft_response") or "").strip()

        notes.append("closing_prompt:locked_pending")
        steps.append(
            AgentStep(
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
        )

        ok, final_text, critique_text, step3_status, step3_calls, failure_info = (
            _run_step3_critique_and_repair(
                state,
                pack=active_pack,
                decision="advise",
                draft_response=draft_response,
                effective_level=effective_level,
                rail_override_note=rail_override_note,
                model=model,
                steps=steps,
                notes=notes,
            )
        )
        if not ok:
            is_wording = failure_info == "amie_llm_wording_failed"
            return apply_fail_closed_state(
                state,
                mode="amie_llm",
                max_steps=max_steps,
                steps_taken=step3_calls,
                steps=steps,
                notes=notes,
                detail="" if is_wording else failure_info,
                failure_kind="amie_llm_wording_failed" if is_wording else "amie_llm_failed",
                trace_status=step3_status,
                out_of_ontology_events=out_of_ontology_events,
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
        state["draft_response"] = final_text
        state["final_response"] = final_text
        state["generator_failed"] = False
        state["generator_failure_kind"] = None
        state["safety_reason"] = None
        state["escalated"] = False
        state["closing_prompt"] = False
        state["disposition_brief"] = build_minimal_disposition_brief(
            inference_mode="amie_llm",
            concluded_condition=canon_cond,
            effective_level=effective_level,
            floor_level=floor_level,
            agent_level=agent_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=locked_thought,
        )
        state["question_mode"] = False
        state["question_reason"] = "amie_llm:advise"
        state["session_phase"] = DORMANT_PHASE
        state["reasoning_steps"] = _build_amie_llm_reasoning_steps(
            decide_thought=locked_thought,
            critique_thought=critique_text,
        )

        trace = AgentTrace(
            mode="amie_llm",
            status=step3_status,  # type: ignore[arg-type]
            stop_reason="advise",
            disposition_mode="amie_llm",
            max_steps=max_steps,
            steps_taken=step3_calls,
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

    # --- Step 1: Analyze (DDx & Missing Information) ---
    analysis, step1_calls, step1_err = _run_step1_analyze(
        state,
        pack=active_pack,
        model=model,
        steps=steps,
        notes=notes,
    )
    if analysis is None:
        return apply_fail_closed_state(
            state,
            mode="amie_llm",
            max_steps=max_steps,
            steps_taken=step1_calls,
            steps=steps,
            notes=notes,
            detail=step1_err,
            failure_kind="amie_llm_failed",
            out_of_ontology_events=out_of_ontology_events,
        )
    analyze_thought = _format_analyze_thought(analysis)

    # --- Step 2: Formulate & Decide ---
    force_advise = (questions_remaining <= 0) or closing_confirmed
    decide_res, step2_calls, step2_raw, step2_err = _run_step2_decide(
        state,
        pack=active_pack,
        analysis=analysis,
        conditions=conditions,
        cond_by_cf=cond_by_cf,
        max_questions=max_questions,
        force_advise=force_advise,
        model=model,
        steps=steps,
        notes=notes,
        out_of_ontology_events=out_of_ontology_events,
    )
    if decide_res is None:
        return apply_fail_closed_state(
            state,
            mode="amie_llm",
            max_steps=max_steps,
            steps_taken=step1_calls + step2_calls,
            steps=steps,
            notes=notes,
            detail=step2_err,
            failure_kind="amie_llm_failed",
            out_of_ontology_events=out_of_ontology_events,
        )

    decision, decide_thought, draft_response, canon_cond, raw_triage_level = decide_res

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
            # Discard stale pre-clamp draft so Step 3 writes fresh for the clamped acuity.
            draft_response = ""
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
            thought=decide_thought or None,
            action=ToolCall(
                name=decision,
                arguments=(
                    {
                        "concluded_condition": canon_cond,
                        "triage_level": effective_level,
                    }
                    if decision == "advise"
                    else {}
                ),
            ),
            raw=step2_raw,
            status="decide",
        )
    )

    # Closing prompt rail: intercept before Step 3 so we do not spend a critique
    # call on a turn replaced by the canned closing prompt (matching amie_kg).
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
                "thought": decide_thought,
                "draft_response": draft_response,
                "rail_override_note": rail_override_note,
            },
        )
        notes.append("closing_prompt:offered")
        clear_turn_artifacts(state, clear_reasoning_steps=True)
        trace = AgentTrace(
            mode="amie_llm",
            status="ok",
            stop_reason="closing_prompt",
            disposition_mode="amie_llm",
            max_steps=max_steps,
            steps_taken=step1_calls + step2_calls,
            steps=steps,
            notes=notes,
            concluded_condition=canon_cond,
            graph_minimum_triage_level=floor_level,
            agent_triage_level=agent_level,
            final_triage_level=effective_level,
            triage_escalated_by_agent=escalated,
            agent_below_floor_clamped=clamped,
            agent_triage_reason=decide_thought,
            out_of_ontology_events=out_of_ontology_events,
        )
        state["agent_trace"] = trace.model_dump()
        return state

    # --- Step 3: Critique & Refine + Shared Wording Check/Repair ---
    ok, final_text, critique_text, step3_status, step3_calls, failure_info = (
        _run_step3_critique_and_repair(
            state,
            pack=active_pack,
            decision=decision,
            draft_response=draft_response,
            effective_level=effective_level,
            rail_override_note=rail_override_note,
            model=model,
            steps=steps,
            notes=notes,
        )
    )
    total_calls = step1_calls + step2_calls + step3_calls
    if not ok:
        is_wording = failure_info == "amie_llm_wording_failed"
        return apply_fail_closed_state(
            state,
            mode="amie_llm",
            max_steps=max_steps,
            steps_taken=total_calls,
            steps=steps,
            notes=notes,
            detail="" if is_wording else failure_info,
            failure_kind="amie_llm_wording_failed" if is_wording else "amie_llm_failed",
            trace_status=step3_status,
            out_of_ontology_events=out_of_ontology_events,
            concluded_condition=canon_cond if decision == "advise" else "",
            floor_level=floor_level,
            agent_level=agent_level,
            effective_level=effective_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=decide_thought if decision == "advise" else "",
        )

    clear_turn_artifacts(state, clear_reasoning_steps=True)
    state["draft_response"] = final_text
    state["final_response"] = final_text
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["safety_reason"] = None
    state["escalated"] = False
    state["closing_prompt"] = False
    state["reasoning_steps"] = _build_amie_llm_reasoning_steps(
        analyze_thought=analyze_thought,
        decide_thought=decide_thought,
        critique_thought=critique_text,
    )

    if decision == "ask":
        release_closing_wait(state)
        state["question_mode"] = True
        state["questions_asked"] = questions_asked + 1
        state["question_reason"] = "amie_llm:ask"
        state["session_phase"] = INTAKE_PHASE
    else:
        release_closing_wait(state)
        clear_pending_disposition(state)
        state["disposition_brief"] = build_minimal_disposition_brief(
            inference_mode="amie_llm",
            concluded_condition=canon_cond,
            effective_level=effective_level,
            floor_level=floor_level,
            agent_level=agent_level,
            escalated=escalated,
            clamped=clamped,
            agent_triage_reason=decide_thought,
        )
        state["question_mode"] = False
        state["question_reason"] = "amie_llm:advise"
        state["session_phase"] = DORMANT_PHASE

    trace = AgentTrace(
        mode="amie_llm",
        status=step3_status,  # type: ignore[arg-type]
        stop_reason=decision,
        disposition_mode="amie_llm",
        max_steps=max_steps,
        steps_taken=total_calls,
        steps=steps,
        notes=notes,
        concluded_condition=canon_cond if decision == "advise" else "",
        graph_minimum_triage_level=floor_level,
        agent_triage_level=agent_level,
        final_triage_level=effective_level,
        triage_escalated_by_agent=escalated,
        agent_below_floor_clamped=clamped,
        agent_triage_reason=decide_thought if decision == "advise" else "",
        out_of_ontology_events=out_of_ontology_events,
    )
    state["agent_trace"] = trace.model_dump()
    return state


__all__ = [
    "AMIE_ANALYZE_SCHEMA",
    "AMIE_CRITIQUE_SCHEMA",
    "AMIE_LLM_MAX_NEW_TOKENS",
    "build_amie_analyze_messages",
    "build_amie_critique_messages",
    "build_amie_decide_messages",
    "build_amie_decide_schema",
    "run_amie_llm_turn",
]
