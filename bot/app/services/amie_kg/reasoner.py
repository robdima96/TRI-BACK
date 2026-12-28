"""AMIE Steps 2 & 3 — KG-Bounded Decide, Deterministic Safety Rails, Draft & Verify.

Executes over the persistent ``kg_board`` produced by :mod:`app.services.amie_kg.kg_board`:

- **Step 2 (`decide_next_action`)**:
  - Budget/closing check setting ``force_advise=True`` when
    ``questions_remaining <= 0`` or when the closing symptom prompt was
    confirmed without new symptoms.
  - Single structured LLM call (`DECIDE_SCHEMA`, 1 retry on malformed JSON or
    invalid condition/level; fail closed if still invalid).
  - Pure-Python ``enforce_safety_rails`` (validated ask targets & combined
    bundling limit, validated advise provenance & condition minimum triage
    floor, plus fail-closed advisory Bayesian context attachment in
    ``bayesian`` mode).
  - Pre-disposition fixed ``closing_prompt`` check on ``advise``.
- **Step 3 (`draft_and_verify_reply`)**:
  - On ``ask``: drafts JSON (`DRAFT_ASK_SCHEMA`) with optional KG Clarification
    Packet when ``patient_question`` is non-empty, checks via ``wording_checks``,
    repairs up to ``settings.route_max_repair_calls``, fails closed otherwise.
  - On ``advise``: optional Chroma RAG retrieval when ``settings.rag_load``,
    structural + concluded-condition ``GraphTraversalTrace`` (Arm 2 & Arm 3),
    grounded ``disposition_brief``, drafts JSON (`DRAFT_ADVISE_SCHEMA`), verifies
    acuity + provenance + chunk IDs via ``wording_checks``, repairs or fails
    closed.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.config import (
    _normalize_disposition_mode,
    settings,
    triage_floor_clamp_enabled,
)
from app.domains import (
    DomainPack,
    get_domain_pack,
    graph_client_for_pack,
    pack_from_state,
)
from app.orchestrator.closing_prompt import (
    CLOSING_SYMPTOM_PROMPT,
    apply_closing_prompt,
    clear_pending_disposition,
    offer_closing_prompt,
    pending_disposition_from_state,
    release_closing_wait,
    snapshot_pending_disposition,
)
from app.orchestrator.dormant import DORMANT_PHASE, INTAKE_PHASE
from app.schemas import ChunkMatch
from app.services.amie_kg.json_utils import _first_json_object
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.llm_adapter import call_llm_model
from app.services.amie_kg.prompts import (
    build_decide_messages,
    build_draft_advise_messages,
    build_draft_ask_messages,
    build_kg_clarification_packet,
    build_repair_messages,
)
from app.services.amie_kg.trace_schemas import AgentStep, AgentTrace, GraphHop, ToolCall
from app.services.disposition_brief import (
    _triage_rank,
    build_disposition_brief,
)
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
    generate_from_messages,
)
from app.services.generator_backends import GenerationEmptyError
from app.services.graphrag.condition_traversals import build_concluded_condition_trace
from app.services.graphrag.inference import (
    BayesianNotConfiguredError,
    get_condition_scorer,
)
from app.services.graphrag.ontology import RedFlagOntology
from app.services.graphrag.orchestrator import attach_structural_trace
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
)
from app.services.wording_checks import (
    VALID_ADVICE_LEVELS,
    advice_failures,
    intake_provenance_failures,
    patient_text_banned,
    phrase_is_affirmative,
    question_recommends_care,
)

_log = logging.getLogger(__name__)

DECIDE_MAX_NEW_TOKENS = 4096
DRAFT_MAX_NEW_TOKENS = DISPOSITION_MAX_NEW_TOKENS

_ASK_URGENT_PHRASES: tuple[str, ...] = (
    "urgent care",
    "urgent care clinic",
    "same-day appointment",
)
_BULLET_LINE_RE = re.compile(r"^\s*[-*•]\s+")

DECIDE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "decision": {
            "type": "string",
            "enum": ["ask", "advise"],
        },
        "target_conditions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "target_factors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "target_slots": {
            "type": "array",
            "items": {"type": "string"},
        },
        "concluded_condition": {"type": "string"},
        "triage_level": {
            "type": "string",
            "enum": ["routine_care", "urgent_care", "emergency_care", "none"],
        },
        "cited_factors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "rationale": {"type": "string"},
    },
    "required": [
        "thought",
        "decision",
        "target_conditions",
        "target_factors",
        "target_slots",
        "concluded_condition",
        "triage_level",
        "cited_factors",
        "rationale",
    ],
}

DRAFT_ASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient_response": {"type": "string"},
        "named_factors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "named_conditions": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "patient_response",
        "named_factors",
        "named_conditions",
    ],
}

DRAFT_ADVISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "patient_response": {"type": "string"},
        "named_factors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "named_conditions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "cited_chunk_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "patient_response",
        "named_factors",
        "named_conditions",
        "cited_chunk_ids",
    ],
}


class InvalidDecisionError(ValueError):
    """Raised when Step 2 returns an invalid ontology condition or triage level."""


class ReasonerFailedError(RuntimeError):
    """Raised when Step 2 or Step 3 cannot produce a valid grounded output."""

    def __init__(
        self,
        status: str,
        message: str = "",
        *,
        raw_response: str = "",
        attempts: int = 0,
        retry_reasons: Sequence[str] = (),
    ) -> None:
        super().__init__(message or status)
        self.status = status
        self.raw_response = raw_response
        self.attempts = attempts
        self.retry_reasons = list(retry_reasons)


@dataclass
class DecideOutcome:
    """Validated output of AMIE Step 2 (``decide_next_action`` + ``enforce_safety_rails``)."""

    decision: Literal["ask", "advise", "closing_prompt"]
    thought: str = ""
    target_conditions: list[str] = field(default_factory=list)
    newly_opened_conditions: list[str] = field(default_factory=list)
    target_factors: list[str] = field(default_factory=list)
    target_slots: list[str] = field(default_factory=list)
    bundle_condition: str | None = None
    concluded_condition: str = ""
    triage_level: str = ""
    graph_minimum_triage_level: str = ""
    agent_triage_level: str = ""
    triage_escalated_by_agent: bool = False
    agent_below_floor_clamped: bool = False
    cited_factors: list[str] = field(default_factory=list)
    rationale: str = ""
    question_reason: str = ""
    notes: list[str] = field(default_factory=list)
    posteriors: dict[str, float] | None = None
    bayesian_drivers: dict[str, list[dict[str, Any]]] | None = None
    raw_response: str = ""
    llm_calls: int = 0


@dataclass
class DraftResult:
    """Verified output of AMIE Step 3 (``draft_and_verify_reply``)."""

    ok: bool
    patient_response: str
    status: str = "ok"
    named_factors: list[str] = field(default_factory=list)
    named_conditions: list[str] = field(default_factory=list)
    cited_chunk_ids: list[str] = field(default_factory=list)
    initial_failures: list[str] = field(default_factory=list)
    final_failures: list[str] = field(default_factory=list)
    repair_attempts: int = 0
    steps: list[AgentStep] = field(default_factory=list)
    llm_calls: int = 0
    raw_response: str = ""


# ---------------------------------------------------------------------------
# Model invocation helpers
# ---------------------------------------------------------------------------


def _call_model(
    messages: list[dict[str, str]],
    *,
    schema: dict[str, Any],
    model: Any = None,
    max_new_tokens: int = DECIDE_MAX_NEW_TOKENS,
    temperature: float = 0.1,
    system_instruction: str | None = None,
) -> str:
    """Invoke injected ``model`` callable/object or default ``generate_from_messages``."""
    return call_llm_model(
        messages,
        schema=schema,
        model=model,
        generate_fn=generate_from_messages,
        unconfigured_error=lambda: ReasonerFailedError("error", "generator_not_configured"),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        system_instruction=system_instruction,
    )


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


# ---------------------------------------------------------------------------
# Pure-Python Safety Rails (~90 lines)
# ---------------------------------------------------------------------------


def condition_minimum_triage_level(
    condition: str,
    pack: DomainPack,
) -> str:
    """Return the minimum safe acuity floor for a canonical ontology condition."""
    cond_cf = (condition or "").strip().casefold()
    if any(c.casefold() == cond_cf for c in pack.time_critical_conditions):
        return "emergency_care"
    if any(c.casefold() == cond_cf for c in pack.other_high_acuity_conditions):
        return "urgent_care"
    return "routine_care"


def _reconstruct_factor_states(
    kg_board: Mapping[str, Any],
    factor_states: Mapping[str, str] | None,
) -> dict[str, str]:
    if factor_states:
        return {str(k): str(v) for k, v in factor_states.items() if str(k).strip()}
    out: dict[str, str] = {}
    for f in kg_board.get("confirmed_factors") or ():
        out[str(f)] = FACTOR_STATE_AFFIRMED
    for f in kg_board.get("denied_factors") or ():
        out[str(f)] = FACTOR_STATE_DENIED
    for f in kg_board.get("unknown_factors") or ():
        out[str(f)] = FACTOR_STATE_UNKNOWN
    return out


def _resolve_bayesian_payload(
    kg_board: Mapping[str, Any],
    factor_states: Mapping[str, str] | None,
    kg_gaps: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float] | None, dict[str, list[dict[str, Any]]] | None]:
    """Return ``(posteriors, drivers)`` for ``bayesian`` mode, failing closed if unconfigured."""
    ctx_mapping = kg_board.get("bayesian_context")
    if not isinstance(ctx_mapping, Mapping) or not ctx_mapping:
        from app.services.bayesian import route as bayesian_route_mod

        b_route = bayesian_route_mod.get_bayesian_route()
        effective_states = _reconstruct_factor_states(kg_board, factor_states)
        eligible = [
            str(g.get("factor") or "").strip()
            for g in kg_gaps
            if str(g.get("factor") or "").strip()
        ]
        ctx_mapping = bayesian_route_mod.evaluate_bayesian_context(
            b_route,
            effective_states,
            eligible,
        ).to_dict()

    raw_posteriors = ctx_mapping.get("posteriors")
    posteriors = (
        {str(k): float(v) for k, v in raw_posteriors.items()}
        if isinstance(raw_posteriors, Mapping)
        else None
    )
    raw_drivers = ctx_mapping.get("drivers")
    drivers = (
        {
            str(cond): [dict(entry) for entry in rows if isinstance(entry, Mapping)]
            for cond, rows in raw_drivers.items()
            if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes))
        }
        if isinstance(raw_drivers, Mapping) and raw_drivers
        else None
    )
    return posteriors, drivers


def enforce_safety_rails(
    raw_decision: Mapping[str, Any],
    *,
    kg_board: Mapping[str, Any],
    pack: DomainPack | None = None,
    ontology: RedFlagOntology,
    disposition_mode: str = "llm",
    factor_states: Mapping[str, str] | None = None,
    force_advise: bool = False,
    triage_floor_clamp: bool | None = None,
) -> DecideOutcome:
    """Thin deterministic safety and KG-provenance rails over Step 2 output."""
    active_pack = pack if pack is not None else get_domain_pack()
    mode = _normalize_disposition_mode(disposition_mode)
    clamp_enabled = (
        bool(settings.triage_floor_clamp)
        if triage_floor_clamp is None
        else bool(triage_floor_clamp)
    )
    bundling_allowed = bool(kg_board.get("bundling_allowed", True))
    kg_gaps = [g for g in (kg_board.get("kg_gaps") or ()) if isinstance(g, Mapping)]
    open_hpi_slots = [str(s) for s in (kg_board.get("open_hpi_slots") or ()) if str(s).strip()]

    bayesian_posteriors: dict[str, float] | None = None
    bayesian_drivers: dict[str, list[dict[str, Any]]] | None = None
    if mode == "bayesian":
        bayesian_posteriors, bayesian_drivers = _resolve_bayesian_payload(
            kg_board,
            factor_states,
            kg_gaps,
        )

    known_by_cf: dict[str, str] = {}
    for fac in (*(kg_board.get("confirmed_factors") or ()), *(kg_board.get("denied_factors") or ())):
        text = str(fac or "").strip()
        if text:
            known_by_cf[text.casefold()] = text

    cited_factors: list[str] = []
    for raw_fac in _str_list(raw_decision.get("cited_factors")):
        canon = known_by_cf.get(raw_fac.casefold())
        if canon and canon not in cited_factors:
            cited_factors.append(canon)

    thought = str(raw_decision.get("thought") or "").strip()
    rationale = str(raw_decision.get("rationale") or "").strip()
    decision = str(raw_decision.get("decision") or "").strip().casefold()
    notes: list[str] = []
    auto_converted_from_ask = False

    if decision not in {"ask", "advise"}:
        raise InvalidDecisionError(f"invalid_decision:{decision!r}")
    if force_advise and decision != "advise":
        decision = "advise"
        notes.append("rail_override:force_advise")

    cond_by_cf = {c.casefold(): c for c in ontology.condition_set()}

    # Rail 2: Validate ask targets against unasked askable ontology factors,
    # open_hpi_slots, and combined bundling cap; compute auditable neighborhood state.
    if decision == "ask":
        recorded_cf = {
            str(f or "").strip().casefold()
            for f in (
                *(kg_board.get("confirmed_factors") or ()),
                *(kg_board.get("denied_factors") or ()),
                *(kg_board.get("unknown_factors") or ()),
            )
            if str(f or "").strip()
        }
        askable_by_cf: dict[str, str] = {}
        for fac in ontology.all_factors:
            fac_cf = fac.casefold()
            if fac_cf in recorded_cf:
                continue
            spec = ontology.get_factor_question_spec(fac)
            if spec is not None and not spec.askable:
                continue
            askable_by_cf[fac_cf] = fac

        slot_by_cf = {s.casefold(): s for s in open_hpi_slots}
        max_targets = 3 if bundling_allowed else 1

        valid_factors: list[str] = []
        for raw_fac in _str_list(raw_decision.get("target_factors")):
            canon = askable_by_cf.get(raw_fac.casefold())
            if canon and canon not in valid_factors:
                valid_factors.append(canon)
        if len(valid_factors) > max_targets:
            valid_factors = valid_factors[:max_targets]
            if not bundling_allowed:
                notes.append("rail_clamp:single_factor")

        valid_slots: list[str] = []
        for raw_slot in _str_list(raw_decision.get("target_slots")):
            canon_slot = slot_by_cf.get(raw_slot.casefold())
            if canon_slot and canon_slot not in valid_slots:
                valid_slots.append(canon_slot)
        remaining_slots = max(0, max_targets - len(valid_factors))
        if len(valid_slots) > remaining_slots:
            valid_slots = valid_slots[:remaining_slots]

        if not valid_factors and not valid_slots:
            fallback_gap = next(
                (
                    askable_by_cf[str(g.get("factor") or "").strip().casefold()]
                    for g in kg_gaps
                    if str(g.get("factor") or "").strip().casefold() in askable_by_cf
                ),
                None,
            )
            if fallback_gap is not None:
                valid_factors = [fallback_gap]
                notes.append("rail_fallback:top_kg_gap")
            elif open_hpi_slots:
                valid_slots = [open_hpi_slots[0]]
                notes.append("rail_fallback:top_hpi_slot")
            else:
                decision = "advise"
                auto_converted_from_ask = True
                notes.append("rail_override:no_remaining_targets")

        if decision == "ask":
            factor_to_conditions: dict[str, list[str]] = {}
            for cond in ontology.conditions:
                for fac in ontology.factors_by_condition.get(cond, ()):
                    bucket = factor_to_conditions.setdefault(fac.casefold(), [])
                    if cond not in bucket:
                        bucket.append(cond)

            prior_opened_cf = {
                str(row.get("condition") or "").strip().casefold()
                for row in (kg_board.get("opened_conditions") or ())
                if isinstance(row, Mapping) and str(row.get("condition") or "").strip()
            }
            if not prior_opened_cf:
                prior_opened_cf = {
                    str(row.get("condition") or "").strip().casefold()
                    for row in (kg_board.get("working_ddx") or ())
                    if isinstance(row, Mapping) and str(row.get("condition") or "").strip()
                }

            valid_conditions: list[str] = []
            for raw_cond in _str_list(raw_decision.get("target_conditions")):
                canon_c = cond_by_cf.get(raw_cond.casefold())
                if canon_c and canon_c not in valid_conditions:
                    valid_conditions.append(canon_c)

            # Union uniquely implied condition neighborhoods from validated factors
            # so audit trails never drop a neighborhood opening.
            for fac in valid_factors:
                conds_for_fac = factor_to_conditions.get(fac.casefold(), ())
                if len(conds_for_fac) == 1 and conds_for_fac[0] not in valid_conditions:
                    valid_conditions.append(conds_for_fac[0])
            if not valid_conditions and valid_factors:
                for fac in valid_factors:
                    conds_for_fac = factor_to_conditions.get(fac.casefold(), ())
                    if not conds_for_fac:
                        continue
                    opened_match = next(
                        (c for c in conds_for_fac if c.casefold() in prior_opened_cf),
                        conds_for_fac[0],
                    )
                    if opened_match not in valid_conditions:
                        valid_conditions.append(opened_match)

            newly_opened = [
                c for c in valid_conditions if c.casefold() not in prior_opened_cf
            ]

            bundle_cond: str | None = None
            if len(valid_factors) > 1:
                cond_sets = [
                    set(factor_to_conditions.get(f.casefold(), ()))
                    for f in valid_factors
                    if factor_to_conditions.get(f.casefold())
                ]
                shared = set.intersection(*cond_sets) if cond_sets else set()
                if shared:
                    explicit_shared = [c for c in valid_conditions if c in shared]
                    bundle_cond = (
                        explicit_shared[0] if explicit_shared else sorted(shared)[0]
                    )
            if len(valid_factors) > 1:
                q_reason = "amie_kg:ask_bundle"
            elif valid_factors:
                q_reason = "amie_kg:ask_factor"
            else:
                q_reason = "amie_kg:ask_slot"
            return DecideOutcome(
                decision="ask",
                thought=thought,
                target_conditions=valid_conditions,
                newly_opened_conditions=newly_opened,
                target_factors=valid_factors,
                target_slots=valid_slots,
                bundle_condition=bundle_cond,
                cited_factors=cited_factors,
                rationale=rationale,
                question_reason=q_reason,
                notes=notes,
                posteriors=bayesian_posteriors,
                bayesian_drivers=bayesian_drivers,
            )

    # Rail 3: Validate advise provenance and condition minimum triage floor.
    # In Bayesian mode (Dec 17 design), the LLM reasons with advisory posteriors/drivers
    # in Step 2 rather than being overridden by miss-cost thresholds; posteriors and
    # drivers are preserved on the outcome for audit/session logging only.
    raw_level = str(raw_decision.get("triage_level") or "").strip()
    if raw_level.casefold() == "none":
        raw_level = ""
    raw_cond = str(raw_decision.get("concluded_condition") or "").strip()
    canon_cond = cond_by_cf.get(raw_cond.casefold())
    if canon_cond is None:
        if auto_converted_from_ask:
            ddx = kg_board.get("working_ddx") or ()
            fallback_cond = (
                str(ddx[0].get("condition") or "").strip()
                if ddx and isinstance(ddx[0], Mapping)
                else active_pack.default_condition
            )
            canon_cond = cond_by_cf.get(fallback_cond.casefold(), active_pack.default_condition)
        else:
            raise InvalidDecisionError(f"invalid_concluded_condition:{raw_cond!r}")

    if raw_level not in VALID_ADVICE_LEVELS:
        if auto_converted_from_ask:
            raw_level = condition_minimum_triage_level(canon_cond, active_pack)
        else:
            raise InvalidDecisionError(f"invalid_triage_level:{raw_level!r}")

    floor_level = condition_minimum_triage_level(canon_cond, active_pack)
    below_floor = _triage_rank(raw_level) < _triage_rank(floor_level)
    if below_floor and clamp_enabled:
        clamped = True
        effective_level = floor_level
        escalated = False
        notes.append(f"rail_override:triage_floor_clamped:{raw_level}->{floor_level}")
    elif below_floor:
        clamped = False
        effective_level = raw_level
        escalated = False
        notes.append(f"ablation:triage_floor_clamp_bypassed:{raw_level}<{floor_level}")
    else:
        clamped = False
        effective_level = raw_level
        escalated = _triage_rank(raw_level) > _triage_rank(floor_level)

    return DecideOutcome(
        decision="advise",
        thought=thought,
        concluded_condition=canon_cond,
        triage_level=effective_level,
        graph_minimum_triage_level=floor_level,
        agent_triage_level=raw_level,
        triage_escalated_by_agent=escalated,
        agent_below_floor_clamped=clamped,
        cited_factors=cited_factors,
        rationale=rationale,
        question_reason="amie_kg:advise_bayesian" if mode == "bayesian" else "amie_kg:advise",
        notes=notes,
        posteriors=bayesian_posteriors,
        bayesian_drivers=bayesian_drivers,
    )


# ---------------------------------------------------------------------------
# AMIE Step 2 — Decide
# ---------------------------------------------------------------------------


def decide_next_action(
    state: dict[str, Any],
    *,
    kg_board: Mapping[str, Any],
    pack: DomainPack | None = None,
    ontology: RedFlagOntology,
    model: Any = None,
) -> DecideOutcome:
    """Run pre-LLM budget checks, Step 2 LLM decide (1 retry), safety rails, and closing prompt.

    When the patient confirms the closing prompt and a saved close is present,
    skip Step 2 and return that locked advise so Step 3 can word it.
    """
    active_pack = pack if pack is not None else pack_from_state(state)
    system_instruction = active_pack.load_system_instruction()
    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )
    budget = kg_board.get("budget") if isinstance(kg_board.get("budget"), Mapping) else {}
    questions_remaining = max(0, int(budget.get("questions_remaining") or 0))
    closing_confirmed = (
        bool(state.get("awaiting_closing_symptoms"))
        and not bool(state.get("symptoms_changed"))
    )
    pending = pending_disposition_from_state(state) if closing_confirmed else None
    if pending is not None:
        return DecideOutcome(
            decision="advise",
            thought=pending["thought"],
            concluded_condition=pending["concluded_condition"],
            triage_level=pending["triage_level"],
            graph_minimum_triage_level=pending["graph_minimum_triage_level"],
            agent_triage_level=pending["agent_triage_level"],
            cited_factors=list(pending["cited_factors"]),
            rationale=pending["rationale"],
            question_reason=(
                "amie_kg:advise_bayesian" if mode == "bayesian" else "amie_kg:advise"
            ),
            notes=["closing_prompt:locked_pending"],
            llm_calls=0,
        )

    force_advise = (questions_remaining <= 0) or closing_confirmed

    messages = build_decide_messages(
        state,
        kg_board=kg_board,
        ontology=ontology,
        pack=active_pack,
        force_advise=force_advise,
    )

    last_raw = ""
    last_error = ""
    outcome: DecideOutcome | None = None
    attempts = 0
    max_attempts = 2
    decide_retry_reasons: list[str] = []

    while attempts < max_attempts:
        attempts += 1
        try:
            last_raw = _call_model(
                messages,
                schema=DECIDE_SCHEMA,
                model=model,
                max_new_tokens=DECIDE_MAX_NEW_TOKENS,
                temperature=0.1,
                system_instruction=system_instruction,
            )
        except ReasonerFailedError:
            raise
        except GenerationEmptyError as exc:
            if attempts < max_attempts:
                _log.warning(
                    "amie_kg decide empty/truncated generation on attempt %d; retrying once: %s",
                    attempts,
                    exc,
                )
                last_error = "generation_empty_or_truncated"
                decide_retry_reasons.append(last_error)
                messages = [
                    *messages,
                    {"role": "assistant", "content": "(truncated)"},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty or hit the output token limit. "
                            "Return ONLY one concise valid JSON object matching DECIDE_SCHEMA "
                            "with a 1-2 sentence thought."
                        ),
                    },
                ]
                continue
            raise ReasonerFailedError(
                "error",
                f"decide_llm_error: {exc}",
                raw_response=last_raw[:500],
                attempts=attempts,
                retry_reasons=decide_retry_reasons,
            ) from exc
        except Exception as exc:
            _log.warning("amie_kg decide model call failed (attempt %d): %s", attempts, exc)
            raise ReasonerFailedError(
                "error",
                f"decide_llm_error: {exc}",
                raw_response=last_raw[:500],
                attempts=attempts,
                retry_reasons=decide_retry_reasons,
            ) from exc

        parsed = _first_json_object(last_raw or "")
        if not isinstance(parsed, dict):
            last_error = "malformed_json"
        else:
            try:
                outcome = enforce_safety_rails(
                    parsed,
                    kg_board=kg_board,
                    pack=active_pack,
                    ontology=ontology,
                    disposition_mode=mode,
                    factor_states=state.get("factor_states"),
                    force_advise=force_advise,
                    triage_floor_clamp=triage_floor_clamp_enabled(state),
                )
                outcome.raw_response = last_raw
                outcome.llm_calls = attempts
                break
            except BayesianNotConfiguredError:
                raise
            except InvalidDecisionError as exc:
                last_error = str(exc)

        if attempts < max_attempts:
            decide_retry_reasons.append(last_error)
            _log.info("amie_kg decide invalid (%s) on attempt %d; retrying once", last_error, attempts)
            valid_conds = ", ".join(ontology.conditions)
            retry_msg = (
                f"Your previous reply was invalid ({last_error}). "
                "Return ONLY one valid JSON object matching DECIDE_SCHEMA. "
                f'When decision="advise", concluded_condition MUST be one of: {valid_conds}, '
                'and triage_level MUST be "routine_care", "urgent_care", or "emergency_care".'
            )
            messages = [
                *messages,
                {"role": "assistant", "content": (last_raw[:600] if last_raw else "(empty)")},
                {"role": "user", "content": retry_msg},
            ]

    if outcome is None:
        raise ReasonerFailedError(
            "invalid_commit",
            f"decide_failed:{last_error}",
            raw_response=last_raw[:500],
            attempts=attempts,
            retry_reasons=decide_retry_reasons,
        )

    for reason in decide_retry_reasons:
        outcome.notes.append(f"step2_retry:{reason}")

    if outcome.decision == "advise" and offer_closing_prompt(state):
        apply_closing_prompt(state, pending=snapshot_pending_disposition(outcome))
        return DecideOutcome(
            decision="closing_prompt",
            thought=outcome.thought,
            concluded_condition=outcome.concluded_condition,
            triage_level=outcome.triage_level,
            graph_minimum_triage_level=outcome.graph_minimum_triage_level,
            agent_triage_level=outcome.agent_triage_level,
            triage_escalated_by_agent=outcome.triage_escalated_by_agent,
            agent_below_floor_clamped=outcome.agent_below_floor_clamped,
            cited_factors=list(outcome.cited_factors),
            rationale=outcome.rationale,
            question_reason=CLOSING_SYMPTOM_PROMPT,
            notes=[*outcome.notes, "closing_prompt:offered"],
            posteriors=outcome.posteriors,
            bayesian_drivers=outcome.bayesian_drivers,
            raw_response=outcome.raw_response,
            llm_calls=outcome.llm_calls,
        )

    return outcome


# ---------------------------------------------------------------------------
# Grounding, RAG, Trace & Disposition Brief helpers for Step 3
# ---------------------------------------------------------------------------


def _max_reply_chars(*, is_ask: bool, num_factors: int = 0) -> int:
    base = int(settings.route_max_reply_chars)
    if is_ask and num_factors > 1:
        return min(3200, max(base, 600 + 160 * num_factors))
    return base


def _sanitize_checklist_text_for_grounding(
    raw: str,
    ontology: RedFlagOntology,
    *,
    pack: DomainPack | None = None,
) -> str:
    cleaned = " ".join(str(raw or "").split()).strip()
    if not cleaned:
        return ""
    active_pack = pack if pack is not None else get_domain_pack()
    for abbrev in active_pack.banned_abbreviations:
        if abbrev:
            cleaned = re.sub(rf"\b{re.escape(abbrev)}\b", "", cleaned, flags=re.I).strip()
    for cond in ontology.conditions:
        if cond and re.search(rf"(?<!\w){re.escape(cond)}(?!\w)", cleaned, re.I):
            return ""
    return cleaned[:160]


def _build_grounding_notes(
    state: Mapping[str, Any],
    kg_board: Mapping[str, Any],
    ontology: RedFlagOntology,
    *,
    pack: DomainPack | None = None,
) -> str:
    """Build sanitized chart grounding notes for ``wording_checks``."""
    lines: list[str] = []
    for row in state.get("clinical_checklist") or ():
        if not isinstance(row, Mapping):
            continue
        safe = _sanitize_checklist_text_for_grounding(
            str(row.get("text") or ""),
            ontology,
            pack=pack,
        )
        if safe:
            lines.append(f"recorded: {safe}")
    for fac in kg_board.get("confirmed_factors") or ():
        lines.append(f"affirmed: {fac}")
    for fac in kg_board.get("denied_factors") or ():
        lines.append(f"denied: {fac}")
    return "\n".join(dict.fromkeys(lines))


def _working_ddx_path_lines(kg_board: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for row in kg_board.get("working_ddx") or ():
        if not isinstance(row, Mapping):
            continue
        for p in row.get("paths") or ():
            text = str(p or "").strip()
            if text and text not in seen:
                seen.add(text)
                lines.append(text)
    return lines


def _explored_gap_factors(kg_board: Mapping[str, Any]) -> list[str]:
    recorded = {
        str(f).casefold()
        for f in (
            *(kg_board.get("confirmed_factors") or ()),
            *(kg_board.get("denied_factors") or ()),
        )
    }
    explored: list[str] = []
    for gap in kg_board.get("kg_gaps") or ():
        if not isinstance(gap, Mapping):
            continue
        fac = str(gap.get("factor") or "").strip()
        if fac and fac.casefold() not in recorded and fac not in explored:
            explored.append(fac)
    return explored


def _ask_recommends_urgent(text: str) -> bool:
    return any(phrase_is_affirmative(text, phrase) for phrase in _ASK_URGENT_PHRASES)


def _verify_ask_draft(
    text: str,
    *,
    outcome: DecideOutcome,
    kg_board: Mapping[str, Any],
    grounding_notes: str,
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
    clarification_packet: str = "",
) -> list[str]:
    if not (text or "").strip():
        return ["missing_patient_response"]
    failures: list[str] = []
    max_chars = _max_reply_chars(is_ask=True, num_factors=len(outcome.target_factors))
    if len(text) > max_chars:
        failures.append(f"too_long:{max_chars}")
    if patient_text_banned(text, pack=pack):
        failures.append("banned_patient_phrase")
    if question_recommends_care(text, pack=pack) or _ask_recommends_urgent(text):
        failures.append("ask_recommends_care")

    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ())]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ())]
    explored = list(dict.fromkeys([*_explored_gap_factors(kg_board), *outcome.target_factors]))
    ask_paths = [*_working_ddx_path_lines(kg_board), *outcome.target_factors]
    if clarification_packet:
        ask_paths.append(clarification_packet)

    provenance_text = text
    if len(outcome.target_factors) > 1:
        provenance_text = "\n".join(
            line for line in text.splitlines() if not _BULLET_LINE_RE.match(line)
        )
    failures.extend(
        intake_provenance_failures(
            provenance_text,
            observed_factors=confirmed,
            denied_factors=denied,
            explored_factors=explored,
            path_lines=ask_paths,
            checklist_notes=grounding_notes,
            ontology=ontology,
            pack=pack,
        )
    )
    return list(dict.fromkeys(failures))


def _join_and_labels(items: Sequence[str]) -> str:
    cleaned = [str(item or "").strip() for item in items if str(item or "").strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


def _extract_intake_decide_thought(entry: Mapping[str, Any]) -> str:
    direct = str(entry.get("decide_thought") or "").strip()
    if direct:
        return direct
    agent_trace = entry.get("agent_trace")
    if isinstance(agent_trace, Mapping):
        nested = str(agent_trace.get("decide_thought") or "").strip()
        if nested:
            return nested
        for step in agent_trace.get("steps") or ():
            if isinstance(step, Mapping) and str(step.get("status") or "") == "decide":
                thought = str(step.get("thought") or "").strip()
                if thought:
                    return thought
    return ""


def build_decide_reasoning_steps(
    intake_history: Sequence[Mapping[str, Any]] | None,
    *,
    final_thought: str = "",
    final_rationale: str = "",
) -> list[dict[str, str]]:
    """Build Arm 2 stepwise cards directly from verbatim Step 2 ``decide_thought`` outputs."""
    steps: list[dict[str, str]] = []
    seen_summaries: set[str] = set()

    for entry in intake_history or ():
        if not isinstance(entry, Mapping):
            continue
        thought = " ".join(_extract_intake_decide_thought(entry).split()).strip()
        if not thought:
            continue
        key = thought.casefold()
        if key in seen_summaries:
            continue
        seen_summaries.add(key)

        asked_factors = [
            str(f).strip() for f in (entry.get("asked_factors") or ()) if str(f).strip()
        ]
        asked_slots = [
            str(s).strip().replace("_", " ")
            for s in (entry.get("slots_being_asked") or ())
            if str(s).strip()
        ]
        if asked_factors:
            title = f"Checking {_join_and_labels(asked_factors)}"
        elif asked_slots:
            title = f"Clarifying {_join_and_labels(asked_slots)}"
        else:
            title = f"Step {len(steps) + 1}"
        steps.append({"title": title, "summary": thought})

    final_text = " ".join((final_thought or "").split()).strip()
    if not final_text:
        final_text = " ".join((final_rationale or "").split()).strip()
    if final_text and final_text.casefold() not in seen_summaries:
        steps.append({"title": "Final assessment", "summary": final_text})

    return steps


def _verify_advise_draft(
    text: str,
    *,
    brief: dict[str, Any],
    kg_board: Mapping[str, Any],
    grounding_notes: str,
    cited_chunk_ids: Sequence[str],
    valid_chunk_ids: frozenset[str],
    ontology: RedFlagOntology | None = None,
    pack: DomainPack | None = None,
) -> list[str]:
    if not (text or "").strip():
        return ["missing_patient_response"]
    failures = advice_failures(
        text,
        brief=brief,
        checklist_notes=grounding_notes,
        ontology=ontology,
        pack=pack,
    )
    max_chars = _max_reply_chars(is_ask=False)
    if len(text) > max_chars:
        failures.append(f"too_long:{max_chars}")

    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ())]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ())]
    explored = _explored_gap_factors(kg_board)
    ground_paths = [
        *_working_ddx_path_lines(kg_board),
        str(brief.get("primary_condition") or ""),
        *confirmed,
    ]
    failures.extend(
        intake_provenance_failures(
            text,
            observed_factors=confirmed,
            denied_factors=denied,
            explored_factors=explored,
            path_lines=ground_paths,
            checklist_notes=grounding_notes,
            ontology=ontology,
            pack=pack,
        )
    )
    for cid in cited_chunk_ids:
        if cid not in valid_chunk_ids:
            failures.append(f"invalid_chunk_id:{cid}")
    return list(dict.fromkeys(failures))


def _write_posteriors_on_graph(
    payload: dict[str, Any],
    posteriors: Mapping[str, float],
) -> None:
    risks = list(payload.get("condition_risks") or [])
    seen: set[str] = set()
    updated: list[dict[str, Any]] = []
    for item in risks:
        if not isinstance(item, Mapping):
            continue
        row = dict(item)
        name = str(row.get("condition") or "").strip()
        if name in posteriors:
            row["posterior"] = float(posteriors[name])
            seen.add(name)
        updated.append(row)
    for name, value in posteriors.items():
        if name in seen:
            continue
        updated.append(
            {
                "condition": name,
                "risk_score": 0.0,
                "path_count": 0,
                "posterior": float(value),
            }
        )
    payload["condition_risks"] = updated


def _build_rag_query(
    state: Mapping[str, Any],
    kg_board: Mapping[str, Any],
    outcome: DecideOutcome,
) -> str:
    msg = str(state.get("message_normalized") or state.get("message") or "").strip()
    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ()) if str(f).strip()]
    parts: list[str] = []
    if msg and len(msg.split()) > 2:
        parts.append(msg)
    if confirmed:
        parts.append(", ".join(confirmed))
    if outcome.concluded_condition:
        parts.append(outcome.concluded_condition)
    if not parts and msg:
        parts.append(msg)
    return " | ".join(parts)


def _prepare_advise_artifacts(
    state: dict[str, Any],
    *,
    kg_board: Mapping[str, Any],
    outcome: DecideOutcome,
    pack: DomainPack,
    ontology: RedFlagOntology,
) -> tuple[dict[str, Any], list[ChunkMatch], frozenset[str]]:
    """Populate optional Chroma chunks, GraphTraversalTrace (Arm 2/3), evidence, and disposition_brief."""
    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )

    chunk_matches: list[ChunkMatch] = []
    if settings.rag_load:
        from app.services.rag.chunk_retrieval import (
            chunk_matches_to_evidence,
            retrieve_rag_chunk_matches,
        )

        rag_query = _build_rag_query(state, kg_board, outcome)
        chunk_matches = retrieve_rag_chunk_matches(
            rag_query,
            None,
            state.get("clinical_checklist") or [],
            pack=pack,
        )
        state["chunk_matches"] = [m.model_dump() for m in chunk_matches]
    else:
        state["chunk_matches"] = []

    structural_trace = None
    if settings.graphrag_load:
        structural_trace = attach_structural_trace(
            state,
            scorer=get_condition_scorer("unranked"),
        )

    if settings.rag_load and not settings.graphrag_load:
        from app.services.rag.chunk_retrieval import chunk_matches_to_evidence

        state["evidence"] = chunk_matches_to_evidence(chunk_matches)
    elif structural_trace is not None or settings.rag_load:
        from app.services.rag.evidence_builder import build_generator_evidence

        state["evidence"] = build_generator_evidence(
            trace=structural_trace,
            chunk_matches=chunk_matches if settings.rag_load else None,
        )
    else:
        state["evidence"] = []

    # Finalize concluded-condition GraphTraversalTrace so Arm 2 (reasoning_text)
    # and Arm 3 (arm3_graph_json) render the exact concluded condition with
    # affirmed / denied / mediator polarity annotations.
    if settings.graphrag_load and outcome.concluded_condition:
        concluded_trace = build_concluded_condition_trace(
            concluded_condition=outcome.concluded_condition,
            factor_states=state.get("factor_states"),
            graph_client=graph_client_for_pack(pack),
            ontology=ontology,
            scoring_trace=structural_trace,
            title=f"Chat turn: {state.get('session_id', '')}",
            intake_history=list(state.get("intake_history") or []),
            extraction_history=list(state.get("extraction_history") or []),
        )
        payload = concluded_trace.model_dump()
        if state.get("factor_matching_audit") is not None:
            payload["factor_matching"] = state["factor_matching_audit"]
        if mode == "bayesian":
            if outcome.posteriors is not None:
                _write_posteriors_on_graph(payload, outcome.posteriors)
                payload["posteriors"] = dict(outcome.posteriors)
            if outcome.bayesian_drivers:
                payload["bayesian_drivers"] = dict(outcome.bayesian_drivers)
            payload["inference"] = "bayesian"
            payload["bayesian_primary_condition"] = outcome.concluded_condition
            payload["bayesian_triage_level"] = outcome.triage_level
        else:
            payload["inference"] = "llm"
        state["graph_traversal"] = payload
        state["candidate_conditions"] = list(concluded_trace.candidate_conditions)
        state["matched_factors"] = list(concluded_trace.matched_factors)
    elif isinstance(state.get("graph_traversal"), dict):
        graph_copy = dict(state["graph_traversal"])
        graph_copy["concluded_condition"] = outcome.concluded_condition
        graph_copy["inference"] = mode
        if mode == "bayesian":
            if outcome.posteriors is not None:
                _write_posteriors_on_graph(graph_copy, outcome.posteriors)
                graph_copy["posteriors"] = dict(outcome.posteriors)
            if outcome.bayesian_drivers:
                graph_copy["bayesian_drivers"] = dict(outcome.bayesian_drivers)
            graph_copy["bayesian_primary_condition"] = outcome.concluded_condition
            graph_copy["bayesian_triage_level"] = outcome.triage_level
        state["graph_traversal"] = graph_copy

    confirmed_factors = list(kg_board.get("confirmed_factors") or [])
    brief = build_disposition_brief(
        graph_traversal=state.get("graph_traversal")
        if isinstance(state.get("graph_traversal"), dict)
        else None,
        factor_matching_audit=state.get("factor_matching_audit")
        if isinstance(state.get("factor_matching_audit"), dict)
        else None,
        clinical_checklist=list(state.get("clinical_checklist") or []),
        candidate_conditions=list(state.get("candidate_conditions") or []),
        matched_factors=confirmed_factors,
        inference_mode=mode,
        question_reason=outcome.question_reason,
        bayesian_primary=outcome.concluded_condition if mode == "bayesian" else None,
        bayesian_level=outcome.triage_level if mode == "bayesian" else None,
        concluded_condition=outcome.concluded_condition,
        triage_level=outcome.triage_level,
        graph_minimum_triage_level=outcome.graph_minimum_triage_level,
        agent_triage_level=outcome.agent_triage_level or outcome.triage_level,
        triage_escalated_by_agent=bool(outcome.triage_escalated_by_agent),
        agent_below_floor_clamped=bool(outcome.agent_below_floor_clamped),
        agent_triage_reason=outcome.rationale,
        cited_factors=outcome.cited_factors,
        posteriors=outcome.posteriors if mode == "bayesian" else None,
        bayesian_drivers=outcome.bayesian_drivers if mode == "bayesian" else None,
    )
    state["disposition_brief"] = brief

    valid_chunks: set[str] = {m.chunk_id for m in chunk_matches if m.chunk_id}
    for cid in state.get("traversed_chunk_ids") or ():
        if str(cid).strip():
            valid_chunks.add(str(cid).strip())
    return brief, chunk_matches, frozenset(valid_chunks)


# ---------------------------------------------------------------------------
# AMIE Step 3 — Draft & Verify
# ---------------------------------------------------------------------------


def draft_and_verify_reply(
    state: dict[str, Any],
    *,
    kg_board: Mapping[str, Any],
    outcome: DecideOutcome,
    pack: DomainPack | None = None,
    ontology: RedFlagOntology,
    brief: dict[str, Any] | None = None,
    chunk_matches: Sequence[ChunkMatch] = (),
    valid_chunk_ids: frozenset[str] = frozenset(),
    model: Any = None,
) -> DraftResult:
    """Draft the Step 3 JSON reply and verify/repair with ``wording_checks``."""
    active_pack = pack if pack is not None else pack_from_state(state)
    system_instruction = active_pack.load_system_instruction()
    is_advise = outcome.decision == "advise"
    schema = DRAFT_ADVISE_SCHEMA if is_advise else DRAFT_ASK_SCHEMA
    grounding_notes = _build_grounding_notes(
        state,
        kg_board,
        ontology,
        pack=active_pack,
    )
    clarification_packet = ""

    if is_advise:
        assert brief is not None
        messages = build_draft_advise_messages(
            state,
            kg_board=kg_board,
            concluded_condition=outcome.concluded_condition,
            triage_level=outcome.triage_level,
            cited_factors=outcome.cited_factors,
            rationale=outcome.rationale,
            pack=active_pack,
            chunk_matches=chunk_matches,
        )
    else:
        patient_q = str(state.get("patient_question") or "").strip()
        graph_client = graph_client_for_pack(active_pack)
        if patient_q:
            prior_asked = [
                str(f)
                for f in (state.get("asked_factors") or ())
                if isinstance(f, str) and f.strip()
            ]
            clarification_packet = build_kg_clarification_packet(
                patient_q,
                ontology=ontology,
                pack=active_pack,
                graph_client=graph_client,
                asked_factors=prior_asked,
                target_factors=outcome.target_factors,
            )
        messages = build_draft_ask_messages(
            state,
            kg_board=kg_board,
            target_factors=outcome.target_factors,
            target_slots=outcome.target_slots,
            ontology=ontology,
            pack=active_pack,
            patient_question=patient_q,
            clarification_packet=clarification_packet,
            graph_client=graph_client,
        )

    max_repairs = max(0, int(settings.route_max_repair_calls))
    max_attempts = 1 + max_repairs
    steps: list[AgentStep] = []
    initial_failures: list[str] = []
    last_failures: list[str] = []
    last_raw = ""
    llm_calls = 0

    for attempt in range(max_attempts):
        llm_calls += 1
        try:
            last_raw = _call_model(
                messages,
                schema=schema,
                model=model,
                max_new_tokens=DRAFT_MAX_NEW_TOKENS,
                temperature=0.2 if is_advise else 0.4,
                system_instruction=system_instruction,
            )
        except ReasonerFailedError:
            raise
        except GenerationEmptyError as exc:
            failures = ["invalid_json"]
            if attempt == 0:
                initial_failures = list(failures)
            last_failures = list(failures)
            steps.append(
                AgentStep(
                    step=attempt + 1,
                    raw=last_raw,
                    status=("wording_failed" if attempt == max_attempts - 1 else "repair"),
                    thought=str(exc)[:200],
                )
            )
            if attempt + 1 < max_attempts:
                messages = build_repair_messages(
                    messages,
                    previous_raw="(truncated)",
                    failures=["invalid_json"],
                    mode="advise" if is_advise else "ask",
                    triage_level=outcome.triage_level if is_advise else "",
                    valid_chunk_ids=sorted(valid_chunk_ids),
                    pack=active_pack,
                )
                continue
            return DraftResult(
                ok=False,
                patient_response="",
                status="error",
                initial_failures=initial_failures,
                final_failures=[f"draft_llm_error:{exc}"],
                repair_attempts=attempt,
                steps=steps,
                llm_calls=llm_calls,
                raw_response=last_raw,
            )
        except Exception as exc:
            _log.warning("amie_kg draft model call failed (attempt %d): %s", attempt + 1, exc)
            return DraftResult(
                ok=False,
                patient_response="",
                status="error",
                initial_failures=initial_failures,
                final_failures=[f"draft_llm_error:{exc}"],
                repair_attempts=attempt,
                steps=steps,
                llm_calls=llm_calls,
                raw_response=last_raw,
            )

        parsed = _first_json_object(last_raw or "")
        if not isinstance(parsed, dict):
            failures = ["invalid_json"]
            text = ""
            named_factors: list[str] = []
            named_conditions: list[str] = []
            cited_chunks: list[str] = []
        else:
            raw_text = parsed.get("patient_response")
            text = raw_text.strip() if isinstance(raw_text, str) else ""
            named_factors = _str_list(parsed.get("named_factors"))
            named_conditions = _str_list(parsed.get("named_conditions"))
            cited_chunks = _str_list(parsed.get("cited_chunk_ids")) if is_advise else []
            if is_advise:
                assert brief is not None
                failures = _verify_advise_draft(
                    text,
                    brief=brief,
                    kg_board=kg_board,
                    grounding_notes=grounding_notes,
                    cited_chunk_ids=cited_chunks,
                    valid_chunk_ids=valid_chunk_ids,
                    ontology=ontology,
                    pack=active_pack,
                )
            else:
                failures = _verify_ask_draft(
                    text,
                    outcome=outcome,
                    kg_board=kg_board,
                    grounding_notes=grounding_notes,
                    ontology=ontology,
                    pack=active_pack,
                    clarification_packet=clarification_packet,
                )

        if attempt == 0:
            initial_failures = list(failures)
        last_failures = list(failures)

        step_status = (
            ("recovered_after_repair" if attempt > 0 else "ok")
            if not failures
            else ("wording_failed" if attempt == max_attempts - 1 else "repair")
        )
        steps.append(
            AgentStep(
                step=attempt + 1,
                raw=last_raw,
                status=step_status,
                thought=("; ".join(failures) if failures else None),
            )
        )

        if not failures:
            return DraftResult(
                ok=True,
                patient_response=text,
                status="recovered_after_repair" if attempt > 0 else "ok",
                named_factors=named_factors,
                named_conditions=named_conditions,
                cited_chunk_ids=cited_chunks,
                initial_failures=initial_failures,
                final_failures=[],
                repair_attempts=attempt,
                steps=steps,
                llm_calls=llm_calls,
                raw_response=last_raw,
            )

        if attempt + 1 < max_attempts:
            messages = build_repair_messages(
                messages,
                previous_raw=last_raw[:800],
                failures=failures,
                mode="advise" if is_advise else "ask",
                triage_level=outcome.triage_level if is_advise else "",
                valid_chunk_ids=sorted(valid_chunk_ids),
                pack=active_pack,
            )

    final_status = "invalid_reply" if last_failures == ["invalid_json"] else "wording_failed"
    return DraftResult(
        ok=False,
        patient_response="",
        status=final_status,
        initial_failures=initial_failures,
        final_failures=last_failures,
        repair_attempts=max_repairs,
        steps=steps,
        llm_calls=llm_calls,
        raw_response=last_raw,
    )


# ---------------------------------------------------------------------------
# Trace assembly & Fail-Closed publication
# ---------------------------------------------------------------------------


def _latest_analyze_thought(state: Mapping[str, Any]) -> str:
    direct = str(state.get("analyze_thought") or "").strip()
    if direct:
        return direct
    history = state.get("extraction_history") or ()
    for entry in reversed(history):
        if isinstance(entry, Mapping) and entry.get("thought"):
            return str(entry["thought"]).strip()
    return ""


def _init_trace(
    state: Mapping[str, Any],
    kg_board: Mapping[str, Any],
    *,
    disposition_mode: str,
) -> AgentTrace:
    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ())]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ())]
    explored = _explored_gap_factors(kg_board)
    ddx = kg_board.get("working_ddx") or ()
    touched = [
        {
            "condition": str(row.get("condition") or ""),
            "factor_hit_count": len(row.get("scoring_factors") or ()),
            "matched_factors": list(row.get("scoring_factors") or ()),
        }
        for row in ddx
        if isinstance(row, Mapping) and row.get("condition")
    ]

    steps: list[AgentStep] = []
    step1_thought = _latest_analyze_thought(state)
    if step1_thought:
        steps.append(AgentStep(step=1, thought=step1_thought, status="analyze"))

    return AgentTrace(
        mode="amie_kg",
        status="ok",
        disposition_mode=disposition_mode,
        max_steps=2 + max(0, int(settings.route_max_repair_calls)),
        steps_taken=0,
        steps=steps,
        used_factors=list(dict.fromkeys([*confirmed, *denied])),
        used_conditions=[row["condition"] for row in touched],
        touched_conditions=touched,
        observed_factors=confirmed,
        denied_factors=denied,
        explored_factors=explored,
    )


def _append_step(trace: AgentTrace, step: AgentStep) -> None:
    step.step = len(trace.steps) + 1
    trace.steps.append(step)


def _record_decide_on_trace(trace: AgentTrace, outcome: DecideOutcome) -> None:
    trace.steps_taken += outcome.llm_calls
    trace.notes.extend(outcome.notes)
    action_args: dict[str, Any] = {}
    if outcome.decision == "ask":
        action_args = {
            "target_conditions": list(outcome.target_conditions),
            "newly_opened_conditions": list(outcome.newly_opened_conditions),
            "target_factors": list(outcome.target_factors),
            "target_slots": list(outcome.target_slots),
        }
    elif outcome.decision == "advise":
        action_args = {
            "concluded_condition": outcome.concluded_condition,
            "triage_level": outcome.triage_level,
            "cited_factors": list(outcome.cited_factors),
        }
    _append_step(
        trace,
        AgentStep(
            step=len(trace.steps) + 1,
            thought=outcome.thought or outcome.rationale or None,
            action=ToolCall(name=outcome.decision, arguments=action_args),
            raw=outcome.raw_response or None,
            status="decide",
        ),
    )
    if outcome.decision == "ask" and (
        outcome.target_conditions or outcome.target_factors
    ):
        hop_action = (
            "open_neighborhood"
            if outcome.newly_opened_conditions
            else "screen_neighborhood"
        )
        trace.graph_trajectory.append(
            GraphHop(
                step=len(trace.steps),
                thought=outcome.thought or outcome.rationale or None,
                action=hop_action,
                from_factors=list(outcome.target_factors),
                to_conditions=list(outcome.target_conditions),
                present_factors=list(outcome.cited_factors),
            )
        )
    for fac in (*outcome.target_factors, *outcome.cited_factors):
        if fac and fac not in trace.used_factors:
            trace.used_factors.append(fac)
    for cond in outcome.target_conditions:
        if cond and cond not in trace.used_conditions:
            trace.used_conditions.append(cond)
    if outcome.concluded_condition:
        trace.concluded_condition = outcome.concluded_condition
        if outcome.concluded_condition not in trace.used_conditions:
            trace.used_conditions.append(outcome.concluded_condition)
    trace.graph_minimum_triage_level = outcome.graph_minimum_triage_level
    trace.agent_triage_level = outcome.agent_triage_level
    trace.final_triage_level = outcome.triage_level
    trace.triage_escalated_by_agent = bool(outcome.triage_escalated_by_agent)
    trace.agent_below_floor_clamped = bool(outcome.agent_below_floor_clamped)
    trace.agent_triage_reason = outcome.rationale


def _fail_closed(
    state: dict[str, Any],
    trace: AgentTrace,
    *,
    status: str,
    detail: str = "",
    failures: Sequence[str] = (),
) -> dict[str, Any]:
    trace.status = status  # type: ignore[assignment]
    trace.stop_reason = status
    if detail:
        trace.notes.append(detail[:1000])
    state["draft_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["final_response"] = GENERATOR_SYSTEM_FAILURE_TEXT
    state["generator_failed"] = True
    state["generator_failure_kind"] = status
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
    state["wording_check"] = {
        "passed": False,
        "failures": list(failures),
        "fallback": False,
    }
    state["agent_trace"] = trace.model_dump()
    return state


# ---------------------------------------------------------------------------
# Top-level Entry Point
# ---------------------------------------------------------------------------


def reason_and_reply(
    state: dict[str, Any],
    *,
    pack: DomainPack | None = None,
    ontology: RedFlagOntology,
    model: Any = None,
) -> dict[str, Any]:
    """Run AMIE Steps 2 & 3 (Decide, Safety Rails, Draft & Verify) over ``state``."""
    if state.get("risk_hits"):
        return state

    active_pack = pack if pack is not None else pack_from_state(state)
    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )
    kg_board = state.get("kg_board")
    if not isinstance(kg_board, Mapping):
        kg_board = build_kg_board(
            state,
            pack=active_pack,
            ontology=ontology,
            max_questions=int(settings.max_questions),
        )
        state["kg_board"] = kg_board
    state["consultation_phase"] = str(kg_board.get("consultation_phase") or "intake")

    trace = _init_trace(state, kg_board, disposition_mode=mode)

    try:
        outcome = decide_next_action(
            state,
            kg_board=kg_board,
            pack=active_pack,
            ontology=ontology,
            model=model,
        )
    except BayesianNotConfiguredError as exc:
        trace.notes.append(f"tool_error:{exc}")
        return _fail_closed(state, trace, status="tool_error", detail=str(exc))
    except ReasonerFailedError as exc:
        trace.steps_taken += exc.attempts
        for reason in exc.retry_reasons:
            trace.notes.append(f"step2_retry:{reason}")
        return _fail_closed(
            state,
            trace,
            status=exc.status,
            detail=f"{exc}:{exc.raw_response[:300]}",
        )

    _record_decide_on_trace(trace, outcome)

    if outcome.decision == "closing_prompt":
        trace.status = "ok"
        trace.stop_reason = CLOSING_SYMPTOM_PROMPT
        state["reasoning_steps"] = []
        state["agent_trace"] = trace.model_dump()
        return state

    brief: dict[str, Any] | None = None
    chunk_matches: list[ChunkMatch] = []
    valid_chunk_ids: frozenset[str] = frozenset()

    if outcome.decision == "advise":
        brief, chunk_matches, valid_chunk_ids = _prepare_advise_artifacts(
            state,
            kg_board=kg_board,
            outcome=outcome,
            pack=active_pack,
            ontology=ontology,
        )

    try:
        draft = draft_and_verify_reply(
            state,
            kg_board=kg_board,
            outcome=outcome,
            pack=active_pack,
            ontology=ontology,
            brief=brief,
            chunk_matches=chunk_matches,
            valid_chunk_ids=valid_chunk_ids,
            model=model,
        )
    except ReasonerFailedError as exc:
        return _fail_closed(state, trace, status=exc.status, detail=str(exc))

    trace.steps_taken += draft.llm_calls
    for step in draft.steps:
        _append_step(trace, step)
    if draft.repair_attempts > 0:
        trace.notes.append(f"step3_wording_repair:{draft.repair_attempts}")
    if draft.initial_failures:
        trace.notes.append("wording_failed:" + ",".join(draft.initial_failures))
    if not draft.ok:
        if draft.final_failures:
            trace.notes.append("repair_failed:" + ",".join(draft.final_failures))
        return _fail_closed(
            state,
            trace,
            status=draft.status,
            detail=draft.raw_response[:500],
            failures=draft.final_failures,
        )

    trace.named_factors = list(draft.named_factors)
    trace.named_conditions = list(draft.named_conditions)
    trace.cited_chunk_ids = list(draft.cited_chunk_ids)
    for cid in draft.cited_chunk_ids:
        if cid not in trace.used_chunk_ids:
            trace.used_chunk_ids.append(cid)
    trace.status = draft.status  # type: ignore[assignment]
    trace.stop_reason = outcome.decision

    state["draft_response"] = draft.patient_response
    state["final_response"] = draft.patient_response
    state["generator_failed"] = False
    state["generator_failure_kind"] = None
    state["safety_reason"] = None
    state["escalated"] = False
    state["closing_prompt"] = False
    state["wording_check"] = {
        "passed": True,
        "failures": list(draft.initial_failures),
        "fallback": False,
    }

    if outcome.decision == "ask":
        release_closing_wait(state)
        opened_so_far = [
            str(c).strip()
            for c in (state.get("opened_neighborhoods") or ())
            if str(c).strip()
        ]
        opened_cf = {c.casefold() for c in opened_so_far}
        for cond in outcome.newly_opened_conditions:
            if cond.casefold() not in opened_cf:
                opened_so_far.append(cond)
                opened_cf.add(cond.casefold())
        state["opened_neighborhoods"] = opened_so_far
        state["question_mode"] = True
        state["question_reason"] = outcome.question_reason
        state["questions_asked"] = int(state.get("questions_asked") or 0) + 1
        state["asked_factors"] = list(outcome.target_factors)
        state["asked_bundle_condition"] = outcome.bundle_condition
        state["slots_being_asked"] = list(outcome.target_slots)
        state["session_phase"] = INTAKE_PHASE
        # Clear disposition-only artifacts on ask turns while keeping sticky factor_states/kg_board.
        state["evidence"] = []
        state["reasoning_steps"] = []
        state["graph_traversal"] = None
        state["traversed_chunk_ids"] = []
        state["factor_matching_audit"] = None
    else:
        release_closing_wait(state)
        clear_pending_disposition(state)
        state["question_mode"] = False
        state["question_reason"] = outcome.question_reason or "amie_kg:advise"
        state["session_phase"] = DORMANT_PHASE
        state["slots_being_asked"] = []
        state["asked_factors"] = []
        state["asked_bundle_condition"] = None
        state["reasoning_steps"] = build_decide_reasoning_steps(
            state.get("intake_history"),
            final_thought=outcome.thought,
            final_rationale=outcome.rationale,
        )
        if draft.cited_chunk_ids:
            from app.services.rag.evidence_builder import evidence_from_chunk_ids

            state["evidence"] = evidence_from_chunk_ids(
                draft.cited_chunk_ids,
                chunk_matches=chunk_matches,
                baseline=state.get("evidence") or [],
                pack=active_pack,
            )

    state["agent_trace"] = trace.model_dump()
    return state


__all__ = [
    "DECIDE_MAX_NEW_TOKENS",
    "DECIDE_SCHEMA",
    "DRAFT_ADVISE_SCHEMA",
    "DRAFT_ASK_SCHEMA",
    "DRAFT_MAX_NEW_TOKENS",
    "DecideOutcome",
    "DraftResult",
    "InvalidDecisionError",
    "ReasonerFailedError",
    "build_decide_reasoning_steps",
    "condition_minimum_triage_level",
    "decide_next_action",
    "draft_and_verify_reply",
    "enforce_safety_rails",
    "reason_and_reply",
]
