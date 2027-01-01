"""AMIE Steps 2 & 3 — KG-Bounded Formulate & Decide, Safety Rails, Critique & Refine.

Executes over the persistent ``kg_board`` produced by :mod:`app.services.amie_kg.kg_board`:

- **Step 2 (`decide_next_action`)**:
  - Budget/closing check setting ``force_advise=True`` when
    ``questions_remaining <= 0`` or when the closing symptom prompt was
    confirmed without new symptoms.
  - Single structured LLM call (`DECIDE_SCHEMA`, including initial plain-language
    ``draft_response``, 1 retry via :func:`invoke_structured_json`; fail closed
    if still invalid).
  - Pure-Python ``enforce_safety_rails`` (validated ask targets & combined
    bundling limit, validated advise provenance & shared
    :func:`apply_triage_floor_rail`, stale-draft discard on any rail mutation,
    plus fail-closed advisory Bayesian context attachment in ``bayesian`` mode).
  - Pre-disposition fixed ``closing_prompt`` check on ``advise``.
- **Step 3 (`draft_and_verify_reply`)**:
  - On ``ask``: critiques & refines the Step 2 ``draft_response`` (or writes
    fresh on rail override) via :func:`run_critique_and_verify` at
    ``temperature=0.2`` with optional KG Clarification Packet when
    ``patient_question`` is non-empty, multi-factor ``max_reply_chars``, and KG
    ontology provenance verification + targeted repair.
  - On ``advise``: optional Chroma RAG retrieval when ``settings.rag_load``,
    structural + concluded-condition ``GraphTraversalTrace`` (Arm 2 & Arm 3),
    grounded ``disposition_brief``, critiques & refines via
    :func:`run_critique_and_verify` at ``temperature=0.2`` (with
    ``cited_chunk_ids`` when RAG chunks are present), verifies acuity +
    provenance + chunk IDs, repairs or fails closed.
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
from app.services.amie_critique import (
    build_critique_schema,
    run_critique_and_verify,
)
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.llm_adapter import invoke_structured_json
from app.services.amie_kg.prompts import (
    build_decide_messages,
    build_kg_clarification_packet,
    build_kg_critique_messages,
)
from app.services.amie_kg.trace_schemas import AgentStep, AgentTrace, GraphHop, ToolCall
from app.services.clinical_rails import (
    WordingRepairResult,
    apply_triage_floor_rail,
    build_wording_check_dict,
    condition_minimum_triage_level,
    max_reply_chars,
)
from app.services.disposition_brief import build_disposition_brief
from app.services.generator import (
    DISPOSITION_MAX_NEW_TOKENS,
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
    generate_from_messages,
)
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
)

_log = logging.getLogger(__name__)

DECIDE_MAX_NEW_TOKENS = 4096
DRAFT_MAX_NEW_TOKENS = DISPOSITION_MAX_NEW_TOKENS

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
        "draft_response": {"type": "string"},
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
        "draft_response",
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
        out_of_ontology_events: Sequence[dict[str, Any]] = (),
    ) -> None:
        super().__init__(message or status)
        self.status = status
        self.raw_response = raw_response
        self.attempts = attempts
        self.retry_reasons = list(retry_reasons)
        self.out_of_ontology_events = [dict(ev) for ev in out_of_ontology_events]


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
    draft_response: str = ""
    rail_draft_stale: bool = False
    rail_override_note: str = ""
    question_reason: str = ""
    notes: list[str] = field(default_factory=list)
    posteriors: dict[str, float] | None = None
    bayesian_drivers: dict[str, list[dict[str, Any]]] | None = None
    raw_response: str = ""
    llm_calls: int = 0
    out_of_ontology_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DraftResult:
    """Verified output of AMIE Step 3 (``draft_and_verify_reply``)."""

    ok: bool
    patient_response: str
    critique: str = ""
    status: str = "ok"
    cited_chunk_ids: list[str] = field(default_factory=list)
    initial_failures: list[str] = field(default_factory=list)
    final_failures: list[str] = field(default_factory=list)
    repair_attempts: int = 0
    steps: list[AgentStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    wording_result: WordingRepairResult | None = None
    llm_calls: int = 0
    raw_response: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def _raw_str_items(
    mapping: Mapping[str, Any],
    list_key: str,
    singular_key: str,
) -> list[str]:
    out = _str_list(mapping.get(list_key))
    singular = mapping.get(singular_key)
    if isinstance(singular, str):
        text = singular.strip()
        if text and text not in out:
            out.append(text)
    elif isinstance(singular, list):
        for text in _str_list(singular):
            if text not in out:
                out.append(text)
    return out


# ---------------------------------------------------------------------------
# Pure-Python Safety Rails
# ---------------------------------------------------------------------------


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
    disposition_mode: str = "amie_kg",
    factor_states: Mapping[str, str] | None = None,
    force_advise: bool = False,
    triage_floor_clamp: bool | None = None,
    attempt: int = 1,
    out_of_ontology_events: list[dict[str, Any]] | None = None,
) -> DecideOutcome:
    """Thin deterministic safety and KG-provenance rails over Step 2 output."""
    active_pack = pack if pack is not None else get_domain_pack()
    mode = _normalize_disposition_mode(disposition_mode)
    clamp_enabled = (
        bool(settings.triage_floor_clamp)
        if triage_floor_clamp is None
        else bool(triage_floor_clamp)
    )
    ooo_events: list[dict[str, Any]] = (
        out_of_ontology_events if out_of_ontology_events is not None else []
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
    raw_draft = str(raw_decision.get("draft_response") or "").strip()
    raw_decision_val = str(raw_decision.get("decision") or "").strip().casefold()
    decision = raw_decision_val
    notes: list[str] = []
    auto_converted_from_ask = False

    if decision not in {"ask", "advise"}:
        raise InvalidDecisionError(f"invalid_decision:{decision!r}")
    if force_advise and decision != "advise":
        decision = "advise"
        notes.append("rail_override:force_advise")

    cond_by_cf = {c.casefold(): c for c in ontology.condition_set()}
    all_factors_cf = {f.casefold() for f in ontology.all_factors}

    raw_target_factors = _raw_str_items(raw_decision, "target_factors", "target_factor")
    raw_target_slots = _str_list(raw_decision.get("target_slots"))
    raw_target_conditions = _raw_str_items(
        raw_decision, "target_conditions", "target_condition"
    )
    for raw_fac in raw_target_factors:
        if raw_fac.casefold() not in all_factors_cf:
            ooo_events.append(
                {
                    "stage": "step2_target_factor",
                    "name": raw_fac,
                    "attempt": attempt,
                }
            )
    for raw_cond_target in raw_target_conditions:
        if raw_cond_target.casefold() not in cond_by_cf:
            ooo_events.append(
                {
                    "stage": "step2_target_condition",
                    "name": raw_cond_target,
                    "attempt": attempt,
                }
            )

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
        for raw_fac in raw_target_factors:
            canon = askable_by_cf.get(raw_fac.casefold())
            if canon and canon not in valid_factors:
                valid_factors.append(canon)
        if len(valid_factors) > max_targets:
            valid_factors = valid_factors[:max_targets]
            if not bundling_allowed:
                notes.append("rail_clamp:single_factor")

        valid_slots: list[str] = []
        for raw_slot in raw_target_slots:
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
            for raw_cond in raw_target_conditions:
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

            raw_factors_norm = list(dict.fromkeys(f.casefold() for f in raw_target_factors))
            valid_factors_norm = [f.casefold() for f in valid_factors]
            raw_slots_norm = list(dict.fromkeys(s.casefold() for s in raw_target_slots))
            valid_slots_norm = [s.casefold() for s in valid_slots]
            targets_mutated = (
                valid_factors_norm != raw_factors_norm
                or valid_slots_norm != raw_slots_norm
            )
            if targets_mutated:
                target_parts: list[str] = []
                if valid_factors:
                    target_parts.append("KG factor(s): " + ", ".join(valid_factors))
                if valid_slots:
                    target_parts.append("HPI slot(s): " + ", ".join(valid_slots))
                targets_desc = "; ".join(target_parts) if target_parts else "(none)"
                rail_draft_stale = True
                effective_draft = ""
                rail_override_note = (
                    "Safety rails modified the Step 2 ask targets "
                    "(dropped invalid/recorded targets, applied the bundling cap, or applied fallback selection). "
                    f"Ask ONLY about {targets_desc}."
                )
            else:
                rail_draft_stale = False
                effective_draft = raw_draft
                rail_override_note = ""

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
                draft_response=effective_draft,
                rail_draft_stale=rail_draft_stale,
                rail_override_note=rail_override_note,
                question_reason=q_reason,
                notes=notes,
                posteriors=bayesian_posteriors,
                bayesian_drivers=bayesian_drivers,
                out_of_ontology_events=[dict(ev) for ev in ooo_events],
            )

    # Rail 3: Validate advise provenance and condition minimum triage floor.
    # In advisory Bayesian mode, the LLM reasons with advisory posteriors/drivers
    # in Step 2 rather than being overridden by miss-cost thresholds; posteriors and
    # drivers are preserved on the outcome for audit/session logging only.
    decision_flipped = raw_decision_val != "advise"
    cond_autofilled = False
    level_autofilled = False

    raw_level = str(raw_decision.get("triage_level") or "").strip()
    if raw_level.casefold() == "none":
        raw_level = ""
    raw_cond = str(raw_decision.get("concluded_condition") or "").strip()
    canon_cond = cond_by_cf.get(raw_cond.casefold())
    if canon_cond is None:
        if raw_cond:
            ooo_events.append(
                {
                    "stage": "step2_concluded_condition",
                    "name": raw_cond,
                    "attempt": attempt,
                }
            )
        if auto_converted_from_ask:
            ddx = kg_board.get("working_ddx") or ()
            fallback_cond = (
                str(ddx[0].get("condition") or "").strip()
                if ddx and isinstance(ddx[0], Mapping)
                else active_pack.default_condition
            )
            canon_cond = cond_by_cf.get(fallback_cond.casefold(), active_pack.default_condition)
            cond_autofilled = True
        else:
            raise InvalidDecisionError(f"invalid_concluded_condition:{raw_cond!r}")

    if raw_level not in VALID_ADVICE_LEVELS:
        if auto_converted_from_ask:
            raw_level = condition_minimum_triage_level(canon_cond, active_pack)
            level_autofilled = True
        else:
            raise InvalidDecisionError(f"invalid_triage_level:{raw_level!r}")

    floor_res = apply_triage_floor_rail(
        None,
        concluded_condition=canon_cond,
        raw_triage_level=raw_level,
        pack=active_pack,
        triage_floor_clamp=clamp_enabled,
    )
    if floor_res.note:
        notes.append(floor_res.note)

    override_parts: list[str] = []
    if decision_flipped:
        override_parts.append("Safety rails flipped the Step 2 decision from ask to advise.")
    if cond_autofilled:
        override_parts.append(f"Concluded condition was auto-filled to {canon_cond}.")
    if level_autofilled:
        override_parts.append(f"Triage level was set to {floor_res.effective_level}.")
    if floor_res.clamped:
        override_parts.append(
            f"Triage level was clamped upward from {floor_res.agent_level} "
            f"to {floor_res.effective_level} (minimum safe floor for {canon_cond})."
        )

    if override_parts:
        rail_draft_stale = True
        effective_draft = ""
        rail_override_note = (
            " ".join(override_parts)
            + f" Write a fresh advise response for concluded_condition={canon_cond} "
            f"with triage_level={floor_res.effective_level}."
        )
    else:
        rail_draft_stale = False
        effective_draft = raw_draft
        rail_override_note = ""

    return DecideOutcome(
        decision="advise",
        thought=thought,
        concluded_condition=canon_cond,
        triage_level=floor_res.effective_level,
        graph_minimum_triage_level=floor_res.floor_level,
        agent_triage_level=floor_res.agent_level,
        triage_escalated_by_agent=floor_res.escalated,
        agent_below_floor_clamped=floor_res.clamped,
        cited_factors=cited_factors,
        rationale=rationale,
        draft_response=effective_draft,
        rail_draft_stale=rail_draft_stale,
        rail_override_note=rail_override_note,
        question_reason="amie_kg:advise_bayesian" if mode == "bayesian" else "amie_kg:advise",
        notes=notes,
        posteriors=bayesian_posteriors,
        bayesian_drivers=bayesian_drivers,
        out_of_ontology_events=[dict(ev) for ev in ooo_events],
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
        clamped = bool(pending.get("agent_below_floor_clamped", False))
        escalated = bool(pending.get("triage_escalated_by_agent", False))
        override_note = str(pending.get("rail_override_note") or "").strip()
        saved_draft = (
            ""
            if (clamped or override_note)
            else str(pending.get("draft_response") or "").strip()
        )
        return DecideOutcome(
            decision="advise",
            thought=pending["thought"],
            concluded_condition=pending["concluded_condition"],
            triage_level=pending["triage_level"],
            graph_minimum_triage_level=pending["graph_minimum_triage_level"],
            agent_triage_level=pending["agent_triage_level"],
            triage_escalated_by_agent=escalated,
            agent_below_floor_clamped=clamped,
            cited_factors=list(pending["cited_factors"]),
            rationale=pending["rationale"],
            draft_response=saved_draft,
            rail_draft_stale=bool(override_note),
            rail_override_note=override_note,
            question_reason=(
                "amie_kg:advise_bayesian" if mode == "bayesian" else "amie_kg:advise"
            ),
            notes=["closing_prompt:locked_pending"],
            posteriors=pending.get("posteriors"),
            bayesian_drivers=pending.get("bayesian_drivers"),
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

    out_of_ontology_events: list[dict[str, Any]] = []
    step2_notes: list[str] = []
    valid_conds = ", ".join(ontology.conditions)

    def _validate_decide(parsed: dict[str, Any] | None) -> tuple[bool, Any]:
        current_attempt = 1 + len(step2_notes)
        if not isinstance(parsed, dict):
            return False, "malformed_json"
        try:
            cand = enforce_safety_rails(
                parsed,
                kg_board=kg_board,
                pack=active_pack,
                ontology=ontology,
                disposition_mode=mode,
                factor_states=state.get("factor_states"),
                force_advise=force_advise,
                triage_floor_clamp=triage_floor_clamp_enabled(state),
                attempt=current_attempt,
                out_of_ontology_events=out_of_ontology_events,
            )
            return True, cand
        except BayesianNotConfiguredError:
            raise
        except InvalidDecisionError as exc:
            return False, str(exc)

    def _invalid_retry_prompt(err_tag: str, _parsed: dict[str, Any] | None) -> str:
        return (
            f"Your previous reply was invalid ({err_tag}). "
            "Return ONLY one valid JSON object matching DECIDE_SCHEMA. "
            f'When decision="advise", concluded_condition MUST be one of: {valid_conds}, '
            'and triage_level MUST be "routine_care", "urgent_care", or "emergency_care".'
        )

    try:
        json_res = invoke_structured_json(
            messages,
            schema=DECIDE_SCHEMA,
            validator=_validate_decide,
            model=model,
            generate_fn=generate_from_messages,
            unconfigured_error=lambda: ReasonerFailedError(
                "error", "generator_not_configured"
            ),
            max_new_tokens=DECIDE_MAX_NEW_TOKENS,
            temperature=0.1,
            system_instruction=system_instruction,
            max_attempts=2,
            empty_retry_prompt=(
                "Your previous response was empty or hit the output token limit. "
                "Return ONLY one concise valid JSON object matching DECIDE_SCHEMA "
                "with a 1-2 sentence thought."
            ),
            invalid_retry_prompt=_invalid_retry_prompt,
            notes=step2_notes,
            retry_note="step2_retry",
            step_label="step2",
            passthrough_exceptions=(ReasonerFailedError, BayesianNotConfiguredError),
        )
    except ReasonerFailedError as exc:
        if out_of_ontology_events and not exc.out_of_ontology_events:
            exc.out_of_ontology_events = [dict(ev) for ev in out_of_ontology_events]
        raise

    retry_reasons = list(json_res.retry_reasons[: max(0, json_res.attempts - 1)])

    if not json_res.ok or not isinstance(json_res.value, DecideOutcome):
        if json_res.error_kind in {"empty", "exception"} and json_res.exception is not None:
            raise ReasonerFailedError(
                "error",
                f"decide_llm_error: {json_res.exception}",
                raw_response=json_res.raw[:500],
                attempts=json_res.attempts,
                retry_reasons=retry_reasons,
                out_of_ontology_events=out_of_ontology_events,
            ) from json_res.exception
        last_err = json_res.retry_reasons[-1] if json_res.retry_reasons else json_res.error
        raise ReasonerFailedError(
            "invalid_commit",
            f"decide_failed:{last_err}",
            raw_response=json_res.raw[:500],
            attempts=json_res.attempts,
            retry_reasons=retry_reasons,
            out_of_ontology_events=out_of_ontology_events,
        )

    outcome: DecideOutcome = json_res.value
    outcome.raw_response = json_res.raw
    outcome.llm_calls = json_res.attempts
    outcome.out_of_ontology_events = [dict(ev) for ev in out_of_ontology_events]
    for reason in retry_reasons:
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
            draft_response=outcome.draft_response,
            rail_draft_stale=outcome.rail_draft_stale,
            rail_override_note=outcome.rail_override_note,
            question_reason=CLOSING_SYMPTOM_PROMPT,
            notes=[*outcome.notes, "closing_prompt:offered"],
            posteriors=outcome.posteriors,
            bayesian_drivers=outcome.bayesian_drivers,
            raw_response=outcome.raw_response,
            llm_calls=outcome.llm_calls,
            out_of_ontology_events=[dict(ev) for ev in outcome.out_of_ontology_events],
        )

    return outcome


# ---------------------------------------------------------------------------
# Grounding, RAG, Trace & Disposition Brief helpers for Step 3
# ---------------------------------------------------------------------------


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
            payload["inference"] = mode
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
# AMIE Step 3 — Critique & Refine + Verify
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
    """Critique & refine the Step 2 draft and verify/repair with KG provenance rails."""
    active_pack = pack if pack is not None else pack_from_state(state)
    system_instruction = active_pack.load_system_instruction()
    is_advise = outcome.decision == "advise"
    grounding_notes = _build_grounding_notes(
        state,
        kg_board,
        ontology,
        pack=active_pack,
    )
    effective_max_chars = max_reply_chars(
        decision=outcome.decision,
        num_targets=len(outcome.target_factors),
    )

    effective_valid_chunks: set[str] = {
        str(cid).strip() for cid in valid_chunk_ids if str(cid).strip()
    }
    for match in chunk_matches:
        cid = str(
            match.get("chunk_id")
            if isinstance(match, Mapping)
            else getattr(match, "chunk_id", "")
            or ""
        ).strip()
        if cid:
            effective_valid_chunks.add(cid)
    sorted_valid_chunk_ids = sorted(effective_valid_chunks)
    expect_chunk_ids = bool(is_advise and chunk_matches)

    clarification_packet = ""
    if is_advise:
        assert brief is not None
        messages = build_kg_critique_messages(
            state,
            kg_board=kg_board,
            decision="advise",
            draft_response=outcome.draft_response,
            rail_override_note=outcome.rail_override_note,
            concluded_condition=outcome.concluded_condition,
            triage_level=outcome.triage_level,
            cited_factors=outcome.cited_factors,
            rationale=outcome.rationale,
            ontology=ontology,
            pack=active_pack,
            chunk_matches=chunk_matches,
            max_chars=effective_max_chars,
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
        messages = build_kg_critique_messages(
            state,
            kg_board=kg_board,
            decision="ask",
            draft_response=outcome.draft_response,
            rail_override_note=outcome.rail_override_note,
            target_factors=outcome.target_factors,
            target_slots=outcome.target_slots,
            ontology=ontology,
            pack=active_pack,
            patient_question=patient_q,
            clarification_packet=clarification_packet,
            graph_client=graph_client,
            max_chars=effective_max_chars,
        )

    confirmed = [str(f) for f in (kg_board.get("confirmed_factors") or ())]
    denied = [str(f) for f in (kg_board.get("denied_factors") or ())]
    explored_base = _explored_gap_factors(kg_board)
    ddx_paths = _working_ddx_path_lines(kg_board)

    def _kg_extra_checker(
        candidate_text: str,
        candidate_chunks: Sequence[str],
    ) -> list[str]:
        extra: list[str] = []
        if is_advise:
            assert brief is not None
            extra.extend(
                advice_failures(
                    candidate_text,
                    brief=brief,
                    checklist_notes=grounding_notes,
                    ontology=ontology,
                    pack=active_pack,
                )
            )
            ground_paths = [
                *ddx_paths,
                str(brief.get("primary_condition") or ""),
                *confirmed,
            ]
            extra.extend(
                intake_provenance_failures(
                    candidate_text,
                    observed_factors=confirmed,
                    denied_factors=denied,
                    explored_factors=explored_base,
                    path_lines=ground_paths,
                    checklist_notes=grounding_notes,
                    ontology=ontology,
                    pack=active_pack,
                )
            )
            for cid in candidate_chunks:
                if cid not in effective_valid_chunks:
                    extra.append(f"invalid_chunk_id:{cid}")
        else:
            explored = list(dict.fromkeys([*explored_base, *outcome.target_factors]))
            ask_paths = [*ddx_paths, *outcome.target_factors]
            if clarification_packet:
                ask_paths.append(clarification_packet)
            provenance_text = candidate_text
            if len(outcome.target_factors) > 1:
                provenance_text = "\n".join(
                    line
                    for line in candidate_text.splitlines()
                    if not _BULLET_LINE_RE.match(line)
                )
            extra.extend(
                intake_provenance_failures(
                    provenance_text,
                    observed_factors=confirmed,
                    denied_factors=denied,
                    explored_factors=explored,
                    path_lines=ask_paths,
                    checklist_notes=grounding_notes,
                    ontology=ontology,
                    pack=active_pack,
                )
            )
        return list(dict.fromkeys(extra))

    action_args: dict[str, Any] = {}
    if is_advise:
        action_args = {
            "concluded_condition": outcome.concluded_condition,
            "triage_level": outcome.triage_level,
        }
    else:
        action_args = {
            "target_factors": list(outcome.target_factors),
            "target_slots": list(outcome.target_slots),
        }
    if outcome.rail_draft_stale:
        action_args["rail_draft_stale"] = True

    crit_res = run_critique_and_verify(
        messages,
        decision=outcome.decision,
        triage_level=outcome.triage_level if is_advise else "",
        pack=active_pack,
        max_chars=effective_max_chars,
        extra_checker=_kg_extra_checker,
        expect_chunk_ids=expect_chunk_ids,
        valid_chunk_ids=sorted_valid_chunk_ids,
        action_arguments=action_args,
        model=model,
        generate_fn=generate_from_messages,
        unconfigured_error=lambda: ReasonerFailedError(
            "error", "generator_not_configured"
        ),
        system_instruction=system_instruction,
        max_new_tokens=DRAFT_MAX_NEW_TOKENS,
        temperature=0.2,
        retry_note="step3_retry",
        step_label="step3",
        passthrough_exceptions=(ReasonerFailedError,),
    )

    wording = crit_res.wording_result
    if crit_res.ok:
        return DraftResult(
            ok=True,
            patient_response=crit_res.patient_response,
            critique=crit_res.critique,
            status=crit_res.status,
            cited_chunk_ids=list(crit_res.cited_chunk_ids),
            initial_failures=list(wording.initial_failures) if wording else [],
            final_failures=[],
            repair_attempts=crit_res.repair_attempts,
            steps=list(crit_res.steps),
            notes=list(crit_res.notes),
            wording_result=wording,
            llm_calls=crit_res.llm_calls,
            raw_response=crit_res.raw_response,
        )

    if wording is not None:
        initial_failures = list(wording.initial_failures)
        final_failures = list(wording.final_failures)
    else:
        initial_failures = ["invalid_json"]
        final_failures = (
            [f"draft_llm_error:{crit_res.detail}"]
            if crit_res.detail
            else ["invalid_json"]
        )

    return DraftResult(
        ok=False,
        patient_response="",
        critique=crit_res.critique,
        status=crit_res.status,
        cited_chunk_ids=[],
        initial_failures=initial_failures,
        final_failures=final_failures,
        repair_attempts=crit_res.repair_attempts,
        steps=list(crit_res.steps),
        notes=list(crit_res.notes),
        wording_result=wording,
        llm_calls=crit_res.llm_calls,
        raw_response=crit_res.raw_response,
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
    if outcome.out_of_ontology_events:
        trace.out_of_ontology_events.extend(
            dict(ev) for ev in outcome.out_of_ontology_events
        )


def _fail_closed(
    state: dict[str, Any],
    trace: AgentTrace,
    *,
    status: str,
    detail: str = "",
    failures: Sequence[str] = (),
    wording_check: dict[str, Any] | None = None,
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
    state["wording_check"] = (
        dict(wording_check)
        if wording_check is not None
        else {
            "passed": False,
            "failures": list(failures),
            "fallback": False,
        }
    )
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
        if exc.out_of_ontology_events:
            trace.out_of_ontology_events.extend(
                dict(ev) for ev in exc.out_of_ontology_events
            )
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
    if draft.notes:
        trace.notes.extend(draft.notes)
    wording_check_dict = (
        build_wording_check_dict(draft.wording_result)
        if draft.wording_result is not None
        else None
    )
    if not draft.ok:
        return _fail_closed(
            state,
            trace,
            status=draft.status,
            detail=draft.raw_response[:500],
            failures=draft.final_failures,
            wording_check=wording_check_dict,
        )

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
    state["wording_check"] = (
        wording_check_dict
        if wording_check_dict is not None
        else {
            "passed": True,
            "failures": list(draft.initial_failures),
            "fallback": False,
        }
    )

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
    "DRAFT_MAX_NEW_TOKENS",
    "DecideOutcome",
    "DraftResult",
    "InvalidDecisionError",
    "ReasonerFailedError",
    "build_critique_schema",
    "build_decide_reasoning_steps",
    "condition_minimum_triage_level",
    "decide_next_action",
    "draft_and_verify_reply",
    "enforce_safety_rails",
    "reason_and_reply",
]
