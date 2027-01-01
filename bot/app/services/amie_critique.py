"""Shared AMIE Step 3 (Critique & Refine) core across ``amie_llm`` and ``amie_kg``.

Strictly KG-free: never imports from ``amie_kg.analyzer``, ``amie_kg.reasoner``,
``amie_kg.kg_board``, ontology modules, or ``clinical_reasoning_framework.md``.
KG-aware arms inject their extra review criteria, provenance checker, and
``include_chunk_ids=True`` / ``expect_chunk_ids=True`` flags via parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.domains.base import DomainPack
from app.services.amie_kg.llm_adapter import invoke_structured_json
from app.services.amie_kg.trace_schemas import AgentStep, ToolCall
from app.services.clinical_rails import (
    WordingRepairResult,
    acuity_wording_rules,
    repair_patient_wording,
    str_list,
)
from app.services.generator import DISPOSITION_MAX_NEW_TOKENS, generate_from_messages

AMIE_CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "critique": {"type": "string"},
        "patient_response": {"type": "string"},
    },
    "required": [
        "critique",
        "patient_response",
    ],
}


@dataclass(frozen=True)
class CritiquePayload:
    """Validated JSON payload emitted by AMIE Step 3 (Critique & Refine)."""

    critique: str
    patient_response: str
    cited_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class CritiqueVerifyResult:
    """Combined outcome of AMIE Step 3 critique and deterministic wording verification."""

    ok: bool
    patient_response: str = ""
    critique: str = ""
    cited_chunk_ids: list[str] = field(default_factory=list)
    status: str = "ok"
    llm_calls: int = 0
    critique_attempts: int = 0
    repair_attempts: int = 0
    wording_result: WordingRepairResult | None = None
    steps: list[AgentStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    failure_kind: str = ""
    detail: str = ""
    raw_response: str = ""


def build_critique_schema(*, include_chunk_ids: bool = False) -> dict[str, Any]:
    """Return the structured JSON schema for AMIE Step 3 (Critique & Refine)."""
    properties: dict[str, Any] = {
        "critique": {"type": "string"},
        "patient_response": {"type": "string"},
    }
    required = ["critique", "patient_response"]
    if include_chunk_ids:
        properties["cited_chunk_ids"] = {
            "type": "array",
            "items": {"type": "string"},
        }
        required.append("cited_chunk_ids")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def build_critique_review_lines(
    *,
    decision: str,
    triage_level: str = "",
    max_chars: int,
    extra_criteria: Sequence[str] = (),
) -> list[str]:
    """Build the 5 shared AMIE Step 3 review criteria plus any caller-supplied extras."""
    norm_decision = (decision or "").strip().casefold()
    lines = [
        "1. Clarity and empathy: use warm, clear, plain patient-friendly language.",
        "2. Factual fidelity: do not contradict or misstate anything the patient said.",
        "3. Scope and safety: do not give a formal diagnosis or prescribe medication; "
        "avoid medical jargon, clinical abbreviations, and numerical probabilities/percentages.",
        f"4. Conciseness: keep the final response concise (under {int(max_chars)} characters).",
    ]
    if norm_decision == "ask":
        lines.append(
            "5. Ask-turn alignment: ask a focused follow-up question to gather "
            "the most important missing information. Do NOT recommend emergency care, "
            "urgent care, routine care, or self-care on an intake question turn."
        )
    else:
        lines.append(
            f"5. Triage alignment: deliver a clear recommendation matching triage_level={triage_level}."
        )
        rules = acuity_wording_rules(triage_level)
        if rules:
            lines.append(rules)

    next_idx = 6
    for criterion in extra_criteria:
        cleaned = str(criterion or "").strip()
        if not cleaned:
            continue
        if cleaned[0].isdigit() or cleaned.startswith(("-", "*")):
            lines.append(cleaned)
        else:
            lines.append(f"{next_idx}. {cleaned}")
            next_idx += 1
    return lines


def build_draft_section(
    *,
    draft_response: str,
    rail_override_note: str = "",
) -> str:
    """Render the Step 3 draft section, discarding stale drafts on rail overrides."""
    override = (rail_override_note or "").strip()
    if override:
        return (
            "RAIL OVERRIDE — WRITE FRESH:\n"
            f"{override}\n"
            "The earlier Step 2 draft was discarded because a deterministic safety rail "
            "overrode the Step 2 decision or triage level. Write a completely fresh "
            "patient_response directly from the post-rail state and effective decision "
            "above, and emit valid JSON with your critique noting the rail override and "
            "your new patient_response."
        )

    draft = (draft_response or "").strip()
    if draft:
        return f"DRAFT RESPONSE TO CRITIQUE:\n{draft}"

    return (
        "NO PRIOR DRAFT AVAILABLE — WRITE DIRECTLY:\n"
        "Write a fresh patient_response directly from the effective decision and "
        "clinical state above, and emit valid JSON with your critique and patient_response."
    )


def validate_critique_payload(
    parsed: Any,
    *,
    expect_chunk_ids: bool = False,
) -> tuple[bool, CritiquePayload | str]:
    """Validate Step 3 JSON payload; returns ``(True, CritiquePayload)`` or ``(False, error_tag)``."""
    if not isinstance(parsed, dict):
        return False, "malformed_json"

    raw_critique = parsed.get("critique")
    critique = raw_critique.strip() if isinstance(raw_critique, str) else ""

    raw_reply = parsed.get("patient_response")
    patient_response = raw_reply.strip() if isinstance(raw_reply, str) else ""
    if not patient_response:
        return False, "empty_patient_response"

    cited_chunks: list[str] = []
    if expect_chunk_ids:
        raw_chunks = parsed.get("cited_chunk_ids")
        if raw_chunks is not None and not isinstance(raw_chunks, list):
            return False, "invalid_cited_chunk_ids"
        cited_chunks = str_list(raw_chunks) if isinstance(raw_chunks, list) else []

    return True, CritiquePayload(
        critique=critique,
        patient_response=patient_response,
        cited_chunk_ids=cited_chunks,
    )


def run_critique_and_verify(
    messages: Sequence[Mapping[str, str]],
    *,
    decision: str,
    triage_level: str = "",
    pack: DomainPack | None = None,
    max_chars: int | None = None,
    extra_checker: Callable[[str, Sequence[str]], Sequence[str]] | None = None,
    expect_chunk_ids: bool = False,
    valid_chunk_ids: Sequence[str] = (),
    action_arguments: Mapping[str, Any] | None = None,
    model: Any = None,
    generate_fn: Callable[..., str] | None = None,
    unconfigured_error: Callable[[], Exception] | None = None,
    system_instruction: str | None = "",
    max_new_tokens: int = DISPOSITION_MAX_NEW_TOKENS,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    retry_note: str = "step3_retry",
    step_label: str = "step3",
    steps: list[AgentStep] | None = None,
    notes: list[str] | None = None,
    passthrough_exceptions: tuple[type[BaseException], ...] = (),
) -> CritiqueVerifyResult:
    """Invoke AMIE Step 3 (Critique & Refine) at ``temperature=0.2`` and run wording repair.

    Records the canonical ``AgentStep(status="critique", thought=critique,
    action=ToolCall(name="critique_and_refine", ...))`` and delegates
    post-critique verification and targeted repair to
    :func:`app.services.clinical_rails.repair_patient_wording`.
    """
    active_steps = steps if steps is not None else []
    active_notes = notes if notes is not None else []
    start_steps = len(active_steps)
    start_notes = len(active_notes)
    active_generate = generate_fn if generate_fn is not None else generate_from_messages
    norm_decision = (decision or "").strip().casefold()

    schema = build_critique_schema(include_chunk_ids=expect_chunk_ids)
    if expect_chunk_ids:
        empty_retry = (
            "Your previous critique was empty or truncated. Return ONLY one concise "
            'valid JSON object: {"critique": "...", "patient_response": "...", '
            '"cited_chunk_ids": []}.'
        )
        invalid_retry = (
            'Return ONLY one valid JSON object: {"critique": "...", '
            '"patient_response": "...", "cited_chunk_ids": []} with a non-empty '
            "patient_response."
        )
    else:
        empty_retry = (
            "Your previous critique was empty or truncated. Return ONLY one concise "
            'valid JSON object: {"critique": "...", "patient_response": "..."}.'
        )
        invalid_retry = (
            'Return ONLY one valid JSON object: {"critique": "...", '
            '"patient_response": "..."} with a non-empty patient_response.'
        )

    json_res = invoke_structured_json(
        messages,
        schema=schema,
        validator=lambda parsed: validate_critique_payload(
            parsed, expect_chunk_ids=expect_chunk_ids
        ),
        model=model,
        generate_fn=active_generate,
        unconfigured_error=unconfigured_error,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        system_instruction=system_instruction,
        max_attempts=2,
        empty_retry_prompt=empty_retry,
        invalid_retry_prompt=invalid_retry,
        steps=active_steps,
        notes=active_notes,
        retry_note=retry_note,
        step_label=step_label,
        passthrough_exceptions=passthrough_exceptions,
    )

    if not json_res.ok or not isinstance(json_res.value, CritiquePayload):
        return CritiqueVerifyResult(
            ok=False,
            patient_response="",
            critique="",
            cited_chunk_ids=[],
            status="error",
            llm_calls=json_res.attempts,
            critique_attempts=json_res.attempts,
            repair_attempts=0,
            wording_result=None,
            steps=list(active_steps[start_steps:]),
            notes=list(active_notes[start_notes:]),
            failure_kind="critique_failed",
            detail=json_res.error,
            raw_response=json_res.raw,
        )

    payload: CritiquePayload = json_res.value
    step_args: dict[str, Any] = {"decision": norm_decision}
    if action_arguments:
        step_args.update(dict(action_arguments))
    if expect_chunk_ids and payload.cited_chunk_ids:
        step_args.setdefault("cited_chunk_ids", list(payload.cited_chunk_ids))

    active_steps.append(
        AgentStep(
            step=len(active_steps) + 1,
            thought=payload.critique or None,
            action=ToolCall(name="critique_and_refine", arguments=step_args),
            raw=json_res.raw,
            status="critique",
        )
    )

    wording_res = repair_patient_wording(
        payload.patient_response,
        decision=decision,
        triage_level=triage_level if norm_decision == "advise" else "",
        pack=pack,
        max_chars=max_chars,
        extra_checker=extra_checker,
        expect_chunk_ids=expect_chunk_ids,
        initial_cited_chunk_ids=payload.cited_chunk_ids,
        valid_chunk_ids=valid_chunk_ids,
        prior_messages=json_res.messages,
        model=model,
        generate_fn=active_generate,
        unconfigured_error=unconfigured_error,
        system_instruction=system_instruction,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        thinking_level=thinking_level,
        step_offset=len(active_steps),
    )
    active_steps.extend(wording_res.steps)
    active_notes.extend(wording_res.notes)

    total_calls = json_res.attempts + wording_res.repair_attempts
    if not wording_res.ok:
        return CritiqueVerifyResult(
            ok=False,
            patient_response="",
            critique=payload.critique,
            cited_chunk_ids=[],
            status=wording_res.status,
            llm_calls=total_calls,
            critique_attempts=json_res.attempts,
            repair_attempts=wording_res.repair_attempts,
            wording_result=wording_res,
            steps=list(active_steps[start_steps:]),
            notes=list(active_notes[start_notes:]),
            failure_kind="wording_failed",
            detail="",
            raw_response=json_res.raw,
        )

    return CritiqueVerifyResult(
        ok=True,
        patient_response=wording_res.text,
        critique=payload.critique,
        cited_chunk_ids=list(wording_res.cited_chunk_ids),
        status=wording_res.status,
        llm_calls=total_calls,
        critique_attempts=json_res.attempts,
        repair_attempts=wording_res.repair_attempts,
        wording_result=wording_res,
        steps=list(active_steps[start_steps:]),
        notes=list(active_notes[start_notes:]),
        failure_kind="",
        detail="",
        raw_response=json_res.raw,
    )


__all__ = [
    "AMIE_CRITIQUE_SCHEMA",
    "CritiquePayload",
    "CritiqueVerifyResult",
    "build_critique_review_lines",
    "build_critique_schema",
    "build_draft_section",
    "run_critique_and_verify",
    "validate_critique_payload",
]
