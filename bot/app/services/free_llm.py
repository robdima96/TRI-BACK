"""KG-free baseline LLM turn runner (``disposition_mode="free_llm"``).

Provides a clean single-call baseline with zero knowledge-graph board, zero
factor ontology edges, zero clinical reasoning framework, zero RAG retrieval,
zero local encoder hints, and zero post-processing (no triage floor clamp, no
closing prompt, no Step 3 wording repair). Only the shared domain system
instruction, raw conversation history, minimal 4-field structured JSON
contract, and question budget enforcement are sent to the model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from app.config import settings
from app.domains import DomainPack, pack_from_state
from app.orchestrator.dormant import DORMANT_PHASE, INTAKE_PHASE
from app.orchestrator.messages import transcript_from_messages
from app.schemas import ALLOWED_DISPOSITION_ACTIONS
from app.services.amie_kg.json_utils import _first_json_object
from app.services.amie_kg.llm_adapter import call_llm_model
from app.services.amie_kg.trace_schemas import AgentStep, AgentTrace, ToolCall
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
    generate_from_messages,
)
from app.services.generator_backends import GenerationEmptyError
from app.services.graphrag.ontology import RedFlagOntology

_log = logging.getLogger(__name__)

FREE_LLM_MAX_NEW_TOKENS = DISPOSITION_MAX_NEW_TOKENS
_MAX_ATTEMPTS = 2


def _clean_conditions(conditions: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(c).strip() for c in conditions if str(c).strip()))


def build_free_llm_schema(conditions: Sequence[str]) -> dict[str, Any]:
    """Build the minimal 4-field JSON schema for the KG-free baseline."""
    cleaned = _clean_conditions(conditions)
    concluded_schema: dict[str, Any] = (
        {"type": "string", "enum": [*cleaned, ""]}
        if cleaned
        else {"type": "string"}
    )
    return {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["ask", "advise"],
            },
            "patient_response": {"type": "string"},
            "concluded_condition": concluded_schema,
            "triage_level": {
                "type": "string",
                "enum": ["routine_care", "urgent_care", "emergency_care", "none"],
            },
        },
        "required": [
            "decision",
            "patient_response",
            "concluded_condition",
            "triage_level",
        ],
    }


def _conversation_turns_from_state(state: Mapping[str, Any]) -> list[dict[str, str]]:
    """Extract full raw user/assistant history and guarantee a trailing user turn."""
    raw_msgs = state.get("messages") or ()
    turns: list[dict[str, str]] = []
    for item in raw_msgs:
        if isinstance(item, Mapping):
            role = str(item.get("role") or "").strip().casefold()
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            if role in {"user", "human"}:
                turns.append({"role": "user", "content": content})
            elif role in {"assistant", "ai"}:
                turns.append({"role": "assistant", "content": content})
        else:
            for flattened in transcript_from_messages([item]):
                content = (flattened.get("content") or "").strip()
                if content:
                    turns.append({"role": flattened["role"], "content": content})

    fallback_user = str(
        state.get("message") or state.get("message_normalized") or ""
    ).strip()
    if not turns:
        turns.append({"role": "user", "content": fallback_user or "(no message)"})
    elif turns[-1]["role"] != "user":
        turns.append({"role": "user", "content": fallback_user or "Please continue."})
    return turns


def build_free_llm_messages(
    state: Mapping[str, Any],
    *,
    pack: DomainPack,
    conditions: Sequence[str],
    max_questions: int,
) -> list[dict[str, str]]:
    """Build system prompt (shared system instruction + JSON/budget contract) and raw history."""
    base_instruction = (pack.load_system_instruction() or "").strip()
    cleaned = _clean_conditions(conditions)
    questions_asked = int(state.get("questions_asked") or 0)
    questions_remaining = max(0, int(max_questions) - questions_asked)

    lines = [
        "STRUCTURED OUTPUT CONTRACT:",
        "Return ONLY one valid JSON object with keys: "
        '"decision", "patient_response", "concluded_condition", "triage_level".',
        '- "decision": "ask" to ask a follow-up question, or "advise" to give a final triage recommendation.',
        '- "patient_response": your plain-language message to the patient.',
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

    contract = "\n".join(lines)
    system_content = f"{base_instruction}\n\n{contract}" if base_instruction else contract
    return [{"role": "system", "content": system_content}, *_conversation_turns_from_state(state)]


def _validate_free_llm_payload(
    parsed: Any,
    *,
    cond_by_cf: Mapping[str, str],
    force_advise: bool,
) -> tuple[str, str, str, str] | str:
    """Return ``(decision, patient_response, canon_cond, triage_level)`` or an error tag."""
    if not isinstance(parsed, dict):
        return "malformed_json"

    decision = str(parsed.get("decision") or "").strip().casefold()
    if decision not in {"ask", "advise"}:
        return f"invalid_decision:{decision!r}"
    if force_advise and decision != "advise":
        return "force_advise_violation"

    raw_reply = parsed.get("patient_response")
    patient_response = raw_reply.strip() if isinstance(raw_reply, str) else ""
    if not patient_response:
        return "empty_patient_response"

    if decision == "ask":
        return "ask", patient_response, "", "none"

    raw_cond = str(parsed.get("concluded_condition") or "").strip()
    if cond_by_cf:
        canon_cond = cond_by_cf.get(raw_cond.casefold())
        if canon_cond is None:
            return f"invalid_concluded_condition:{raw_cond!r}"
    else:
        canon_cond = raw_cond

    triage_level = str(parsed.get("triage_level") or "").strip().casefold()
    if triage_level not in ALLOWED_DISPOSITION_ACTIONS:
        return f"invalid_triage_level:{triage_level!r}"

    return "advise", patient_response, canon_cond, triage_level


def _fail_closed_free_llm(
    state: dict[str, Any],
    *,
    attempts: int,
    steps: list[AgentStep],
    notes: list[str],
    detail: str,
) -> dict[str, Any]:
    all_notes = [*notes]
    if detail:
        all_notes.append(detail[:1000])
    trace = AgentTrace(
        mode="free_llm",
        status="error",
        stop_reason="free_llm_failed",
        disposition_mode="free_llm",
        max_steps=_MAX_ATTEMPTS,
        steps_taken=attempts,
        steps=steps,
        notes=all_notes,
    )
    state["draft_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["final_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["generator_failed"] = True
    state["generator_failure_kind"] = "free_llm_failed"
    state["safety_reason"] = GENERATOR_SYSTEM_FAILURE_REASON
    state["escalated"] = False
    state["question_mode"] = False
    state["closing_prompt"] = False
    state["session_phase"] = INTAKE_PHASE
    state["slots_being_asked"] = []
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["evidence"] = []
    state["reasoning_steps"] = []
    state["graph_traversal"] = None
    state["traversed_chunk_ids"] = []
    state["factor_matching_audit"] = None
    state["agent_trace"] = trace.model_dump()
    return state


def run_free_llm_turn(
    state: dict[str, Any],
    *,
    pack: DomainPack | None = None,
    ontology: RedFlagOntology | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Execute one KG-free baseline LLM turn (single call + at most 1 retry)."""
    if state.get("risk_hits"):
        return state

    active_pack = pack if pack is not None else pack_from_state(state)
    conditions = _clean_conditions(ontology.conditions if ontology is not None else ())
    cond_by_cf = {c.casefold(): c for c in conditions}

    questions_asked = int(state.get("questions_asked") or 0)
    max_questions = int(state.get("max_questions") or settings.max_questions)
    questions_remaining = max(0, max_questions - questions_asked)
    force_advise = questions_remaining <= 0

    schema = build_free_llm_schema(conditions)
    messages = build_free_llm_messages(
        state,
        pack=active_pack,
        conditions=conditions,
        max_questions=max_questions,
    )

    attempts = 0
    steps: list[AgentStep] = []
    notes: list[str] = []
    last_error = ""
    last_raw = ""
    validated: tuple[str, str, str, str] | None = None

    while attempts < _MAX_ATTEMPTS:
        attempts += 1
        if attempts > 1:
            notes.append("free_llm_retry")
        try:
            last_raw = call_llm_model(
                messages,
                schema=schema,
                model=model,
                generate_fn=generate_from_messages,
                unconfigured_error=lambda: RuntimeError("generator_not_configured"),
                max_new_tokens=FREE_LLM_MAX_NEW_TOKENS,
                temperature=0.2,
                system_instruction="",
            )
        except GenerationEmptyError as exc:
            last_error = f"generation_empty:{exc}"
            steps.append(AgentStep(step=attempts, raw=last_raw, status="error", thought=str(exc)[:200]))
            if attempts < _MAX_ATTEMPTS:
                _log.warning("free_llm empty/truncated generation on attempt %d; retrying once: %s", attempts, exc)
                messages = [
                    *messages,
                    {"role": "assistant", "content": "(truncated)"},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty or truncated. "
                            "Return ONLY one concise valid JSON object with decision, "
                            "patient_response, concluded_condition, and triage_level."
                        ),
                    },
                ]
                continue
            return _fail_closed_free_llm(
                state, attempts=attempts, steps=steps, notes=notes, detail=last_error
            )
        except Exception as exc:  # noqa: BLE001 — fail closed on any transport/backend error
            _log.warning("free_llm model call failed on attempt %d: %s", attempts, exc)
            steps.append(AgentStep(step=attempts, raw=last_raw, status="error", thought=str(exc)[:200]))
            return _fail_closed_free_llm(
                state,
                attempts=attempts,
                steps=steps,
                notes=notes,
                detail=f"free_llm_error:{exc}",
            )

        parsed = _first_json_object(last_raw or "")
        result = _validate_free_llm_payload(
            parsed,
            cond_by_cf=cond_by_cf,
            force_advise=force_advise,
        )
        if isinstance(result, tuple):
            validated = result
            decision, _reply, canon_cond, triage_level = validated
            action_args: dict[str, Any] = (
                {"concluded_condition": canon_cond, "triage_level": triage_level}
                if decision == "advise"
                else {}
            )
            steps.append(
                AgentStep(
                    step=attempts,
                    action=ToolCall(name=decision, arguments=action_args),
                    raw=last_raw,
                    status="ok",
                )
            )
            break

        last_error = result
        steps.append(AgentStep(step=attempts, raw=last_raw, status="invalid", thought=last_error))
        if attempts < _MAX_ATTEMPTS:
            _log.info("free_llm invalid (%s) on attempt %d; retrying once", last_error, attempts)
            cond_clause = (
                f'concluded_condition MUST be one of: {", ".join(conditions)}, and '
                if conditions
                else ""
            )
            budget_clause = 'You MUST choose decision="advise". ' if force_advise else ""
            retry_prompt = (
                f"Your previous reply was invalid ({last_error}). {budget_clause}"
                "Return ONLY one valid JSON object with decision, patient_response, "
                "concluded_condition, and triage_level. "
                f'When decision="advise", {cond_clause}'
                'triage_level MUST be "routine_care", "urgent_care", or "emergency_care".'
            )
            messages = [
                *messages,
                {"role": "assistant", "content": last_raw[:600] if last_raw else "(empty)"},
                {"role": "user", "content": retry_prompt},
            ]

    if validated is None:
        return _fail_closed_free_llm(
            state,
            attempts=attempts,
            steps=steps,
            notes=notes,
            detail=f"free_llm_failed:{last_error}",
        )

    decision, patient_response, canon_cond, triage_level = validated

    state["draft_response"] = patient_response
    state["final_response"] = patient_response
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["safety_reason"] = None
    state["escalated"] = False
    state["closing_prompt"] = False
    state["slots_being_asked"] = []
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["evidence"] = []
    state["reasoning_steps"] = []
    state["graph_traversal"] = None
    state["traversed_chunk_ids"] = []
    state["factor_matching_audit"] = None

    if decision == "ask":
        state["question_mode"] = True
        state["questions_asked"] = questions_asked + 1
        state["question_reason"] = "free_llm:ask"
        state["session_phase"] = INTAKE_PHASE
    else:
        state["disposition_brief"] = {
            "inference_mode": "free_llm",
            "primary_condition": canon_cond,
            "minimum_triage_level": triage_level,
            "triage_level": triage_level,
            "graph_minimum_triage_level": "",
            "agent_triage_level": triage_level,
            "triage_escalated_by_agent": False,
            "agent_below_floor_clamped": False,
        }
        state["question_mode"] = False
        state["question_reason"] = "free_llm:advise"
        state["session_phase"] = DORMANT_PHASE

    trace = AgentTrace(
        mode="free_llm",
        status="ok",
        stop_reason=decision,
        disposition_mode="free_llm",
        max_steps=_MAX_ATTEMPTS,
        steps_taken=attempts,
        steps=steps,
        notes=notes,
        concluded_condition=canon_cond if decision == "advise" else "",
        graph_minimum_triage_level="",
        agent_triage_level=triage_level if decision == "advise" else "",
        final_triage_level=triage_level if decision == "advise" else "",
        triage_escalated_by_agent=False,
    )
    state["agent_trace"] = trace.model_dump()
    return state


__all__ = [
    "FREE_LLM_MAX_NEW_TOKENS",
    "build_free_llm_messages",
    "build_free_llm_schema",
    "run_free_llm_turn",
]
