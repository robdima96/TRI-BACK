"""Shared clinical operational and safety rails across TRI-BACK modes.

Strictly KG-free: never imports from ``amie_kg.analyzer``, ``amie_kg.reasoner``,
``amie_kg.kg_board``, ontology modules, or ``clinical_reasoning_framework.md``.
KG-aware arms (``amie_kg``) layer their ontology provenance and chunk checks on
top via the ``extra_checker`` and ``expect_chunk_ids`` hooks while sharing the
exact same triage floor clamp, acuity wording rules, reply-length scaling,
wording repair loop, and trace/state helpers:

- :func:`condition_minimum_triage_level` & :func:`apply_triage_floor_rail`:
  deterministic condition minimum acuity floor clamp (with optional
  ``triage_floor_clamp`` override), emitting ``rail_override:triage_floor_clamped:...``
  and ``ablation:triage_floor_clamp_bypassed:...`` trace notes.
- :func:`max_reply_chars`: dynamic character ceiling (scales for multi-target
  ask turns up to 3200 chars; uses ``settings.route_max_reply_chars`` otherwise).
- :func:`verify_patient_wording`, :func:`explain_wording_failures`, and
  :func:`repair_patient_wording`: deterministic length, banned-phrase/jargon,
  ask-turn care-recommendation, and advise-turn acuity wording verification
  with optional ``extra_checker`` and ``expect_chunk_ids`` hooks.
- :func:`build_wording_check_dict`: structured ``state["wording_check"]``
  snapshot compatible with all modes and Session Lab audits.
- :func:`resolve_non_kg_closing_confirmation`: fail-safe closing-prompt
  confirmation gate for KG-free modes (``free_llm``, ``amie_llm``) that bypass
  Step 1 grounding.
- Shared lightweight state/trace utilities: :func:`clean_conditions`,
  :func:`str_list`, :func:`clear_turn_artifacts`,
  :func:`build_minimal_disposition_brief`, :func:`apply_fail_closed_state`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage

from app.config import settings, triage_floor_clamp_enabled
from app.domains.base import DomainPack
from app.orchestrator.closing_prompt import (
    clear_pending_disposition,
    release_closing_wait,
)
from app.orchestrator.dormant import INTAKE_PHASE, is_closing_confirmation_reply
from app.services.amie_kg.json_utils import _first_json_object
from app.services.amie_kg.llm_adapter import call_llm_model
from app.services.amie_kg.trace_schemas import AgentStep, AgentTrace
from app.services.disposition_brief import _triage_rank
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
    generate_from_messages,
)
from app.services.generator_backends import GenerationEmptyError
from app.services.wording_checks import (
    advice_failures,
    explain_advice_failures,
    patient_text_banned,
    phrase_is_affirmative,
    question_recommends_care,
)

_log = logging.getLogger(__name__)

_ASK_URGENT_PHRASES: tuple[str, ...] = (
    "urgent care",
    "urgent care clinic",
    "same-day appointment",
)

WORDING_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient_response": {"type": "string"},
    },
    "required": ["patient_response"],
}

WORDING_REPAIR_WITH_CHUNKS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient_response": {"type": "string"},
        "cited_chunk_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["patient_response", "cited_chunk_ids"],
}


def build_wording_repair_schema(*, expect_chunk_ids: bool = False) -> dict[str, Any]:
    """Return the structured JSON schema for wording repair turns."""
    if expect_chunk_ids:
        return {
            "type": "object",
            "properties": {
                "patient_response": {"type": "string"},
                "cited_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["patient_response", "cited_chunk_ids"],
        }
    return {
        "type": "object",
        "properties": {
            "patient_response": {"type": "string"},
        },
        "required": ["patient_response"],
    }


@dataclass(frozen=True)
class TriageFloorResult:
    """Result of applying the condition minimum triage floor rail."""

    effective_level: str
    floor_level: str
    agent_level: str
    clamped: bool
    escalated: bool
    note: str = ""


@dataclass
class WordingRepairResult:
    """Result of deterministic wording verification and targeted repair."""

    ok: bool
    text: str
    status: str = "ok"
    repair_attempts: int = 0
    initial_failures: list[str] = field(default_factory=list)
    final_failures: list[str] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)


def clean_conditions(conditions: Sequence[str]) -> list[str]:
    """Deduplicate and strip canonical condition labels while preserving order."""
    return list(dict.fromkeys(str(c).strip() for c in conditions if str(c).strip()))


def str_list(value: Any) -> list[str]:
    """Normalize a list/tuple/set into a deduplicated list of non-empty strings."""
    if not isinstance(value, (list, tuple, set)):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def clear_turn_artifacts(
    state: dict[str, Any],
    *,
    clear_reasoning_steps: bool = True,
) -> None:
    """Clear KG / retrieval / slot artifacts consistently across non-KG arms."""
    state["kg_board"] = None
    state["slots_being_asked"] = []
    state["asked_factors"] = []
    state["asked_bundle_condition"] = None
    state["evidence"] = []
    if clear_reasoning_steps:
        state["reasoning_steps"] = []
    state["graph_traversal"] = None
    state["traversed_chunk_ids"] = []
    state["factor_matching_audit"] = None


def build_minimal_disposition_brief(
    *,
    inference_mode: str,
    concluded_condition: str,
    effective_level: str,
    floor_level: str,
    agent_level: str,
    escalated: bool,
    clamped: bool,
    agent_triage_reason: str = "",
) -> dict[str, Any]:
    """Build the minimal ``disposition_brief`` payload shared by KG-free arms."""
    brief: dict[str, Any] = {
        "inference_mode": inference_mode,
        "primary_condition": concluded_condition,
        "minimum_triage_level": effective_level,
        "triage_level": effective_level,
        "graph_minimum_triage_level": floor_level,
        "agent_triage_level": agent_level,
        "triage_escalated_by_agent": bool(escalated),
        "agent_below_floor_clamped": bool(clamped),
    }
    if agent_triage_reason.strip():
        brief["agent_triage_reason"] = agent_triage_reason.strip()
    return brief


def apply_fail_closed_state(
    state: dict[str, Any],
    *,
    mode: str,
    max_steps: int,
    steps_taken: int,
    steps: Sequence[AgentStep],
    notes: Sequence[str],
    detail: str = "",
    failure_kind: str = "generator_failed",
    trace_status: str = "error",
    disposition_mode: str = "",
    out_of_ontology_events: Sequence[Mapping[str, Any]] = (),
    concluded_condition: str = "",
    floor_level: str = "",
    agent_level: str = "",
    effective_level: str = "",
    escalated: bool = False,
    clamped: bool = False,
    agent_triage_reason: str = "",
    clear_artifacts: bool = True,
) -> dict[str, Any]:
    """Populate fail-closed response fields and ``AgentTrace`` on ``state``."""
    all_notes = list(notes)
    if detail:
        all_notes.append(detail[:1000])
    trace = AgentTrace(
        mode=mode,  # type: ignore[arg-type]
        status=trace_status,  # type: ignore[arg-type]
        stop_reason=failure_kind,
        disposition_mode=disposition_mode or mode,
        max_steps=int(max_steps),
        steps_taken=int(steps_taken),
        steps=list(steps),
        notes=all_notes,
        concluded_condition=concluded_condition,
        graph_minimum_triage_level=floor_level,
        agent_triage_level=agent_level,
        final_triage_level=effective_level,
        triage_escalated_by_agent=bool(escalated),
        agent_below_floor_clamped=bool(clamped),
        agent_triage_reason=agent_triage_reason,
        out_of_ontology_events=[dict(ev) for ev in out_of_ontology_events],
    )
    state["draft_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["final_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["generator_failed"] = True
    state["generator_failure_kind"] = failure_kind
    state["safety_reason"] = GENERATOR_SYSTEM_FAILURE_REASON
    state["escalated"] = False
    state["question_mode"] = False
    state["closing_prompt"] = False
    state["session_phase"] = INTAKE_PHASE
    if clear_artifacts:
        clear_turn_artifacts(state, clear_reasoning_steps=True)
    state["agent_trace"] = trace.model_dump()
    return state


def condition_minimum_triage_level(
    condition: str,
    pack: DomainPack,
) -> str:
    """Return the minimum safe acuity floor for a canonical condition."""
    cond_cf = (condition or "").strip().casefold()
    if any(c.casefold() == cond_cf for c in pack.time_critical_conditions):
        return "emergency_care"
    if any(c.casefold() == cond_cf for c in pack.other_high_acuity_conditions):
        return "urgent_care"
    return "routine_care"


def apply_triage_floor_rail(
    state: Mapping[str, Any] | None,
    *,
    concluded_condition: str,
    raw_triage_level: str,
    pack: DomainPack,
    triage_floor_clamp: bool | None = None,
) -> TriageFloorResult:
    """Enforce or audit the condition minimum acuity floor across all modes."""
    floor_level = condition_minimum_triage_level(concluded_condition, pack)
    clamp_enabled = (
        triage_floor_clamp_enabled(state)
        if triage_floor_clamp is None
        else bool(triage_floor_clamp)
    )
    below_floor = _triage_rank(raw_triage_level) < _triage_rank(floor_level)

    if below_floor and clamp_enabled:
        return TriageFloorResult(
            effective_level=floor_level,
            floor_level=floor_level,
            agent_level=raw_triage_level,
            clamped=True,
            escalated=False,
            note=f"rail_override:triage_floor_clamped:{raw_triage_level}->{floor_level}",
        )
    if below_floor:
        return TriageFloorResult(
            effective_level=raw_triage_level,
            floor_level=floor_level,
            agent_level=raw_triage_level,
            clamped=False,
            escalated=False,
            note=f"ablation:triage_floor_clamp_bypassed:{raw_triage_level}<{floor_level}",
        )
    return TriageFloorResult(
        effective_level=raw_triage_level,
        floor_level=floor_level,
        agent_level=raw_triage_level,
        clamped=False,
        escalated=_triage_rank(raw_triage_level) > _triage_rank(floor_level),
        note="",
    )


def max_reply_chars(*, decision: str, num_targets: int = 0) -> int:
    """Return effective patient-reply character ceiling.

    Scales linearly up to 3200 chars for multi-target ``"ask"`` turns;
    single-target ``"ask"`` turns and all ``"advise"`` turns use
    ``int(settings.route_max_reply_chars)`` (default 1200).
    """
    base = int(settings.route_max_reply_chars)
    norm_decision = (decision or "").strip().casefold()
    n = int(num_targets)
    if norm_decision == "ask" and n > 1:
        return min(3200, max(base, 600 + 160 * n))
    return base


def ask_recommends_urgent(text: str) -> bool:
    """True when an ask-turn message affirmatively recommends urgent/same-day care."""
    return any(phrase_is_affirmative(text, phrase) for phrase in _ASK_URGENT_PHRASES)


_ask_recommends_urgent = ask_recommends_urgent


def verify_patient_wording(
    text: str,
    *,
    decision: str,
    triage_level: str = "",
    pack: DomainPack | None = None,
    max_chars: int | None = None,
    cited_chunk_ids: Sequence[str] = (),
    extra_checker: Callable[[str, Sequence[str]], Sequence[str]] | None = None,
) -> list[str]:
    """Run deterministic patient-wording checks plus optional ``extra_checker``."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ["missing_patient_response"]

    failures: list[str] = []
    effective_max_chars = (
        int(max_chars) if max_chars is not None else int(settings.route_max_reply_chars)
    )
    if len(cleaned) > effective_max_chars:
        failures.append(f"too_long:{effective_max_chars}")

    if patient_text_banned(cleaned, pack=pack):
        failures.append("banned_patient_phrase")

    norm_decision = (decision or "").strip().casefold()
    if norm_decision == "ask":
        if question_recommends_care(cleaned, pack=pack) or ask_recommends_urgent(cleaned):
            failures.append("ask_recommends_care")
    elif norm_decision == "advise":
        failures.extend(
            advice_failures(
                cleaned,
                triage_level=triage_level,
                ontology=None,
                pack=pack,
                check_provenance=False,
            )
        )

    if extra_checker is not None:
        extra_failures = extra_checker(cleaned, list(cited_chunk_ids))
        if extra_failures:
            failures.extend(str(f) for f in extra_failures if str(f).strip())

    return list(dict.fromkeys(failures))


def acuity_wording_rules(triage_level: str) -> str:
    """Return mandatory acuity wording obligations for an ``advise`` turn."""
    level = (triage_level or "").strip().casefold()
    if level == "emergency_care":
        return (
            "Acuity wording (MANDATORY for emergency_care): direct the patient to go to "
            "the emergency department or call emergency services, and explicitly include "
            "the word 'now', 'immediately', or 'right away'. Do NOT recommend urgent care, "
            "routine care, or self-care."
        )
    if level == "urgent_care":
        return (
            "Acuity wording (MANDATORY for urgent_care): in the main recommendation, "
            "explicitly say 'urgent care', 'urgent care clinic', or 'same-day appointment' "
            "AND explicitly say 'today' or 'same day' (writing only 'urgent in-person care' "
            "is NOT sufficient). Do NOT make routine care or self-care the main "
            "recommendation. Mention the emergency department ONLY in a later conditional "
            "safety-net sentence introduced by 'If', 'Unless', or 'Should you develop'."
        )
    if level == "routine_care":
        return (
            "Acuity wording (MANDATORY for routine_care): in the main recommendation, "
            "explicitly include the words 'routine care', followed by a conditional "
            "'If ...' safety-net sentence describing warning signs that should prompt "
            "urgent or emergency evaluation. Do NOT recommend urgent care or the emergency "
            "department outside a conditional 'If ...' safety-net sentence."
        )
    return ""


def explain_wording_failures(
    failures: Sequence[str],
    *,
    valid_chunk_ids: Sequence[str] = (),
    pack: DomainPack | None = None,
    expect_chunk_ids: bool = False,
) -> str:
    """Render human-readable LLM repair instructions for wording/provenance failures."""
    extra_lines: list[str] = []
    standard: list[str] = []
    for item in failures:
        if item == "ask_recommends_care":
            extra_lines.append(
                "- Do NOT recommend emergency department, urgent care, routine care, "
                "or self-care on an intake question turn."
            )
        elif item == "missing_patient_response":
            extra_lines.append("- Provide a non-empty patient_response string inside the JSON.")
        elif item == "invalid_json":
            if expect_chunk_ids:
                extra_lines.append(
                    '- Return ONLY one valid JSON object: {"patient_response": "...", "cited_chunk_ids": []}.'
                )
            else:
                extra_lines.append(
                    '- Return ONLY one valid JSON object: {"patient_response": "..."}.'
                )
        elif item.startswith("invalid_chunk_id:"):
            bad = item.split(":", 1)[1]
            allowed = ", ".join(valid_chunk_ids) if valid_chunk_ids else "(none available)"
            extra_lines.append(
                f"- Remove ungrounded chunk_id {bad!r} from cited_chunk_ids "
                f"(allowed chunk_ids: {allowed})."
            )
        else:
            standard.append(item)

    parts: list[str] = []
    if standard:
        explained = explain_advice_failures(standard, pack=pack)
        if explained.strip():
            parts.append(explained)
    parts.extend(extra_lines)
    return "\n".join(parts) if parts else "\n".join(f"- {f}" for f in failures)


def _build_repair_messages(
    prior_messages: Sequence[Mapping[str, str]],
    *,
    previous_reply: str,
    failures: Sequence[str],
    decision: str,
    triage_level: str = "",
    effective_max_chars: int = 1200,
    expect_chunk_ids: bool = False,
    valid_chunk_ids: Sequence[str] = (),
    pack: DomainPack | None = None,
) -> list[dict[str, str]]:
    explained = explain_wording_failures(
        failures,
        valid_chunk_ids=valid_chunk_ids,
        pack=pack,
        expect_chunk_ids=expect_chunk_ids,
    )
    acuity_block = ""
    if (decision or "").strip().casefold() == "advise" and triage_level:
        rules = acuity_wording_rules(triage_level)
        if rules:
            acuity_block = f"\nTarget triage level: {triage_level}\n{rules}"

    if expect_chunk_ids:
        contract = (
            'Return ONLY valid JSON: {"patient_response": "...", "cited_chunk_ids": []}.'
        )
    else:
        contract = 'Return ONLY valid JSON: {"patient_response": "..."}.'

    repair_prompt = (
        "Your previous patient reply failed deterministic clinical wording checks. "
        "Rewrite ONLY the patient-facing message to fix EVERY issue below:\n"
        f"{explained}{acuity_block}\n"
        f"Keep patient_response under {effective_max_chars} characters.\n"
        f"{contract}"
    )
    if prior_messages:
        out = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in prior_messages
        ]
        out.append({"role": "assistant", "content": previous_reply or "(empty)"})
        out.append({"role": "user", "content": repair_prompt})
        return out
    return [
        {
            "role": "user",
            "content": (
                f"Previous patient reply:\n{previous_reply or '(empty)'}\n\n"
                f"{repair_prompt}"
            ),
        }
    ]


def repair_patient_wording(
    text: str,
    *,
    decision: str,
    triage_level: str = "",
    pack: DomainPack | None = None,
    max_chars: int | None = None,
    extra_checker: Callable[[str, Sequence[str]], Sequence[str]] | None = None,
    expect_chunk_ids: bool = False,
    initial_cited_chunk_ids: Sequence[str] = (),
    valid_chunk_ids: Sequence[str] = (),
    prior_messages: Sequence[Mapping[str, str]] = (),
    model: Any = None,
    generate_fn: Callable[..., str] | None = None,
    unconfigured_error: Callable[[], Exception] | None = None,
    system_instruction: str | None = "",
    max_new_tokens: int = DISPOSITION_MAX_NEW_TOKENS,
    temperature: float = 0.2,
    thinking_level: str | None = None,
    step_offset: int = 0,
) -> WordingRepairResult:
    """Verify patient reply wording and run targeted repair calls if needed.

    When ``text`` (and ``initial_cited_chunk_ids``, if ``expect_chunk_ids=True``)
    passes on attempt 0, returns immediately with 0 extra LLM calls.
    """
    cleaned = (text or "").strip()
    effective_max_chars = (
        int(max_chars) if max_chars is not None else int(settings.route_max_reply_chars)
    )
    valid_chunk_list = str_list(valid_chunk_ids)
    valid_chunk_set = set(valid_chunk_list)
    initial_chunks = str_list(initial_cited_chunk_ids) if expect_chunk_ids else []

    def _run_checks(candidate_text: str, candidate_chunks: list[str]) -> list[str]:
        failures = verify_patient_wording(
            candidate_text,
            decision=decision,
            triage_level=triage_level,
            pack=pack,
            max_chars=effective_max_chars,
            cited_chunk_ids=candidate_chunks,
            extra_checker=extra_checker,
        )
        if expect_chunk_ids:
            for cid in candidate_chunks:
                if cid not in valid_chunk_set:
                    failures.append(f"invalid_chunk_id:{cid}")
        return list(dict.fromkeys(failures))

    initial_failures = _run_checks(cleaned, initial_chunks)
    if not initial_failures:
        return WordingRepairResult(
            ok=True,
            text=cleaned,
            status="ok",
            repair_attempts=0,
            initial_failures=[],
            final_failures=[],
            steps=[],
            notes=[],
            cited_chunk_ids=initial_chunks,
        )

    max_repairs = max(0, int(settings.route_max_repair_calls))
    repair_schema = build_wording_repair_schema(expect_chunk_ids=expect_chunk_ids)
    steps: list[AgentStep] = []
    current_failures = list(initial_failures)
    previous_reply = cleaned
    active_generate = generate_fn if generate_fn is not None else generate_from_messages
    conversation: list[dict[str, str]] = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in prior_messages
    ]

    for attempt in range(1, max_repairs + 1):
        repair_messages = _build_repair_messages(
            conversation,
            previous_reply=previous_reply[:800],
            failures=current_failures,
            decision=decision,
            triage_level=triage_level,
            effective_max_chars=effective_max_chars,
            expect_chunk_ids=expect_chunk_ids,
            valid_chunk_ids=valid_chunk_list,
            pack=pack,
        )
        raw = ""
        try:
            raw = call_llm_model(
                repair_messages,
                schema=repair_schema,
                model=model,
                generate_fn=active_generate,
                unconfigured_error=(
                    unconfigured_error
                    if unconfigured_error is not None
                    else (lambda: RuntimeError("generator_not_configured"))
                ),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                thinking_level=thinking_level,
                system_instruction=system_instruction,
            )
        except GenerationEmptyError as exc:
            _log.warning(
                "wording repair empty/truncated on attempt %d: %s", attempt, exc
            )
            current_failures = ["invalid_json"]
            previous_reply = "(truncated)"
            conversation = repair_messages
            steps.append(
                AgentStep(
                    step=step_offset + attempt,
                    raw=raw,
                    status=("wording_failed" if attempt == max_repairs else "repair"),
                    thought=str(exc)[:200],
                )
            )
            continue
        except Exception as exc:  # noqa: BLE001 — fail closed on transport/backend error
            _log.warning("wording repair failed on attempt %d: %s", attempt, exc)
            err_tag = f"repair_llm_error:{exc}"
            steps.append(
                AgentStep(
                    step=step_offset + attempt,
                    raw=raw,
                    status="error",
                    thought=str(exc)[:200],
                )
            )
            notes = [
                f"step3_wording_repair:{attempt}",
                "wording_failed:" + ",".join(initial_failures),
                f"repair_failed:{err_tag}",
            ]
            return WordingRepairResult(
                ok=False,
                text="",
                status="error",
                repair_attempts=attempt,
                initial_failures=initial_failures,
                final_failures=[err_tag],
                steps=steps,
                notes=notes,
                cited_chunk_ids=[],
            )

        parsed = _first_json_object(raw or "")
        if not isinstance(parsed, dict):
            failures = ["invalid_json"]
            candidate = ""
            candidate_chunks: list[str] = []
        else:
            raw_reply = parsed.get("patient_response")
            candidate = raw_reply.strip() if isinstance(raw_reply, str) else ""
            candidate_chunks = (
                str_list(parsed.get("cited_chunk_ids")) if expect_chunk_ids else []
            )
            failures = _run_checks(candidate, candidate_chunks)

        step_status = (
            "recovered_after_repair"
            if not failures
            else ("wording_failed" if attempt == max_repairs else "repair")
        )
        steps.append(
            AgentStep(
                step=step_offset + attempt,
                raw=raw,
                status=step_status,
                thought=("; ".join(failures) if failures else None),
            )
        )

        if not failures:
            notes = [
                f"step3_wording_repair:{attempt}",
                "wording_failed:" + ",".join(initial_failures),
            ]
            return WordingRepairResult(
                ok=True,
                text=candidate,
                status="recovered_after_repair",
                repair_attempts=attempt,
                initial_failures=initial_failures,
                final_failures=[],
                steps=steps,
                notes=notes,
                cited_chunk_ids=candidate_chunks,
            )

        current_failures = list(failures)
        previous_reply = raw[:800] if raw else "(empty)"
        conversation = repair_messages

    final_status = (
        "invalid_reply" if current_failures == ["invalid_json"] else "wording_failed"
    )
    notes: list[str] = []
    if max_repairs > 0:
        notes.append(f"step3_wording_repair:{max_repairs}")
    notes.append("wording_failed:" + ",".join(initial_failures))
    if current_failures:
        notes.append("repair_failed:" + ",".join(current_failures))
    return WordingRepairResult(
        ok=False,
        text="",
        status=final_status,
        repair_attempts=max_repairs,
        initial_failures=initial_failures,
        final_failures=current_failures,
        steps=steps,
        notes=notes,
        cited_chunk_ids=[],
    )


def _latest_user_message_text(state: Mapping[str, Any]) -> str:
    direct = str(state.get("message") or "").strip()
    if direct:
        return direct
    for item in reversed(state.get("messages") or ()):
        if isinstance(item, HumanMessage):
            content = item.content if isinstance(item.content, str) else str(item.content)
            cleaned = content.strip()
            if cleaned:
                return cleaned
        elif isinstance(item, Mapping):
            role = str(item.get("role") or "").strip().casefold()
            if role in {"user", "human"}:
                cleaned = str(item.get("content") or "").strip()
                if cleaned:
                    return cleaned
    return str(state.get("message_normalized") or "").strip()


def resolve_non_kg_closing_confirmation(state: dict[str, Any]) -> bool:
    """Return True only when a closing prompt is explicitly confirmed with no new info.

    For KG-free modes (``free_llm`` and ``amie_llm``) that bypass Step 1
    grounding, trusting ``not state["symptoms_changed"]`` alone risks silently
    dropping uncatalogued symptoms or history on the ``closing_prompt:locked_pending``
    fast path. Require an explicit content-free confirmation reply; otherwise
    mark ``symptoms_changed=True``, release the closing wait, and clear
    ``pending_disposition`` so the LLM evaluates the patient's full reply.
    """
    if state.get("symptoms_changed"):
        release_closing_wait(state)
        clear_pending_disposition(state)
        return False

    if not state.get("awaiting_closing_symptoms"):
        return False

    if is_closing_confirmation_reply(_latest_user_message_text(state)):
        return True

    state["closing_prompt_offered"] = True
    state["symptoms_changed"] = True
    release_closing_wait(state)
    clear_pending_disposition(state)
    return False


def build_wording_check_dict(result: WordingRepairResult) -> dict[str, Any]:
    """Build ``state["wording_check"]`` compatible with all modes and Session Lab."""
    return {
        "passed": bool(result.ok),
        "failures": list(result.initial_failures if result.ok else result.final_failures),
        "fallback": False,
        "status": str(result.status),
        "initial_failures": list(result.initial_failures),
        "final_failures": list(result.final_failures),
        "repair_attempts": int(result.repair_attempts),
    }


__all__ = [
    "TriageFloorResult",
    "WORDING_REPAIR_SCHEMA",
    "WORDING_REPAIR_WITH_CHUNKS_SCHEMA",
    "WordingRepairResult",
    "_ASK_URGENT_PHRASES",
    "acuity_wording_rules",
    "apply_fail_closed_state",
    "apply_triage_floor_rail",
    "ask_recommends_urgent",
    "build_minimal_disposition_brief",
    "build_wording_check_dict",
    "build_wording_repair_schema",
    "clean_conditions",
    "clear_turn_artifacts",
    "condition_minimum_triage_level",
    "explain_wording_failures",
    "max_reply_chars",
    "repair_patient_wording",
    "resolve_non_kg_closing_confirmation",
    "str_list",
    "verify_patient_wording",
]
