"""Deterministic supervisor for a ``route`` commit (:func:`supervise_commit`).

Evaluates the conversation agent's JSON commit (``question_mode`` plus at most one
ask target) without calling any LLM, enforcing strict gate precedence:
1. Protocol check — ``question_mode`` must be a boolean; ``final_answer``,
   ``patient_response``, and ``act`` are rejected.
2. Question cap (``questions_asked >= settings.max_questions``) — evaluated *before*
   coverage overrides so the interview never exceeds ``max_questions``. On
   ``deterministic`` mode, an open ``time_critical_conditions`` neighbourhood returns
   ``insufficient_info``; otherwise (and always on ``bayesian``) the cap forces ``advise``.
3. Debug hook — ``force_factor_ask`` when configured.
4. Coverage & neighbourhood floor (``must_ask``) — blocks premature ``advise`` while
   ``ready_for_disposition`` is false, or on ``deterministic`` mode while unknown
   time-critical or mechanical-confirmation factors remain open, falling back to
   ``ranked[0]`` if the committed target is invalid.
5. Target legality — validates single floor slots, ontology factors, and bounded
   up-to-3-slot chief-complaint bundles (:func:`validate_topic_pick`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import question_template
from app.orchestrator.question_policy import ordered_candidates
from app.orchestrator.relevance_ranker import (
    RankedCandidate,
    conditions_for_factor,
    early_convergence_hit,
    floor_budget_exhausted,
    has_unasked_mechanical_confirmation,
    has_unknown_time_critical,
    remaining_floor_count,
)
from app.orchestrator.topic_choice import (
    planned_bundle_text,
    planned_factor_bundle_text,
    validate_topic_pick,
)
from app.services.agentic_graph_rag.ontology import RedFlagOntology, get_factor_question_spec
from app.triage_profiles import TriageProfile, load_ontology_for_profile, profile_from_state


@dataclass
class RouteDecision:
    action: str
    question_mode: bool
    slot: str | None = None
    slots: tuple[str, ...] = ()
    asked_factor: str | None = None
    asked_factors: tuple[str, ...] = ()
    bundle_condition: str | None = None
    bundle_seed_factor: str | None = None
    symptom_id: str | None = None
    question_reason: str = ""
    planned_text: str = ""
    topic_choice: dict[str, Any] | None = None
    ordering: str = "heuristic"
    notes: list[str] = field(default_factory=list)


def supervise_commit(state: dict[str, Any], commit: dict[str, Any]) -> RouteDecision:
    """Apply planner overrides to one commit object. Does not call the model."""
    from app.config import _normalize_disposition_mode, settings
    from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON

    if not isinstance(commit, dict) or "question_mode" not in commit:
        return RouteDecision(action="invalid_commit", question_mode=False, question_reason="invalid_commit")
    if not isinstance(commit.get("question_mode"), bool):
        return RouteDecision(action="invalid_commit", question_mode=False, question_reason="invalid_commit")
    if "final_answer" in commit or "patient_response" in commit or "act" in commit:
        return RouteDecision(action="invalid_commit", question_mode=False, question_reason="invalid_commit")

    coverage: CoverageReport = state.get("coverage") or {}
    factor_states = dict(state.get("factor_states") or {})
    matched = list(state.get("matched_factors") or [])
    profile = profile_from_state(state)
    ontology = load_ontology_for_profile(profile)
    mode = _normalize_disposition_mode(
        str(state.get("disposition_mode") or settings.disposition_mode)
    )
    questions_asked = int(state.get("questions_asked") or 0)
    at_cap = questions_asked >= int(settings.max_questions)
    bayesian = mode == "bayesian"
    early_hit = (
        None
        if bayesian
        else early_convergence_hit(
            factor_states,
            matched_factors=matched,
            ontology=ontology,
            profile=profile,
        )
    )
    time_critical = has_unknown_time_critical(
        factor_states,
        matched_factors=matched,
        ontology=ontology,
        profile=profile,
    )
    mechanical_open = has_unasked_mechanical_confirmation(
        factor_states,
        matched_factors=matched,
        ontology=ontology,
        profile=profile,
    )
    ready = bool(coverage.get("ready_for_disposition"))

    # Invariant: evaluate max_questions cap BEFORE coverage overrides so a session at
    # the cap never emits question (max_questions + 1). Deterministic mode fails closed
    # to insufficient_info if time-critical red-flag neighbours remain unasked; Bayesian
    # mode advises from its current posterior distribution.
    if at_cap:
        if early_hit is not None and early_hit.tier == "emergency_care":
            return RouteDecision(
                action="advise",
                question_mode=False,
                question_reason=early_hit.reason,
                notes=[f"early_convergence:{early_hit.condition}"],
            )
        if not bayesian and time_critical:
            return RouteDecision(
                action="insufficient_info",
                question_mode=False,
                question_reason=INSUFFICIENT_INFO_REASON,
            )
        return RouteDecision(
            action="advise",
            question_mode=False,
            question_reason="max_questions_reached",
        )

    forced = _forced_factor(state, coverage, ontology)
    if forced is not None:
        return forced

    if early_hit is not None and early_hit.force_immediate:
        return RouteDecision(
            action="advise",
            question_mode=False,
            question_reason=early_hit.reason,
            notes=[f"early_convergence:{early_hit.condition}"],
        )

    # Bayesian mode may advise once the HPI floor is complete even if graph
    # neighbourhoods remain open; deterministic mode (including normalized legacy
    # "agentic" stamps) must clear time-critical and mechanical-confirmation asks first.
    must_ask = (not ready) or (
        (not bayesian) and (time_critical or mechanical_open)
    )
    ranked = _ranked(state, coverage, factor_states, matched, profile, mode, ontology)
    ordering = getattr(ranked, "ordering", "heuristic")

    if (
        early_hit is not None
        and not early_hit.force_immediate
        and commit.get("question_mode") is False
        and not _target_present(commit)
    ):
        return RouteDecision(
            action="advise",
            question_mode=False,
            question_reason=early_hit.reason,
            ordering=ordering,
            notes=[f"early_convergence:{early_hit.condition}"],
        )

    if must_ask:
        accepted = _accepted_ask(
            commit,
            ranked=ranked,
            coverage=coverage,
            factor_states=factor_states,
            ontology=ontology,
            newly_elicited=state.get("newly_elicited_symptom_id"),
        )
        if accepted is not None:
            accepted.ordering = ordering
            return _maybe_upgrade_factor_bundle(
                accepted, state=state, ranked=ranked, ontology=ontology
            )
        fallback = _from_candidate(ranked[0], coverage, ontology, prefix="route_fallback:") if ranked else None
        if fallback is None:
            return RouteDecision(
                action="no_legal_ask",
                question_mode=False,
                question_reason="no_plannable_gap",
                ordering=ordering,
            )
        fallback.ordering = ordering
        return _maybe_upgrade_factor_bundle(
            fallback, state=state, ranked=ranked, ontology=ontology
        )

    if commit.get("question_mode") is False:
        if _target_present(commit):
            return RouteDecision(
                action="invalid_commit",
                question_mode=False,
                question_reason="invalid_commit",
                ordering=ordering,
            )
        return RouteDecision(
            action="advise",
            question_mode=False,
            question_reason="coverage_complete",
            ordering=ordering,
        )

    accepted = _accepted_ask(
        commit,
        ranked=ranked,
        coverage=coverage,
        factor_states=factor_states,
        ontology=ontology,
        newly_elicited=state.get("newly_elicited_symptom_id"),
    )
    if accepted is None:
        return RouteDecision(
            action="invalid_commit",
            question_mode=False,
            question_reason="invalid_commit",
            ordering=ordering,
        )
    accepted.ordering = ordering
    return _maybe_upgrade_factor_bundle(
        accepted, state=state, ranked=ranked, ontology=ontology
    )


def _ranked(state, coverage, factor_states, matched, profile: TriageProfile, mode: str, ontology: RedFlagOntology):
    from app.config import settings

    remaining = remaining_floor_count(coverage)
    floor_only = floor_budget_exhausted(
        questions_asked=int(state.get("questions_asked") or 0),
        max_questions=int(settings.max_questions),
        remaining_floor=remaining,
    )
    return ordered_candidates(
        coverage,
        factor_states,
        matched,
        profile,
        mode,
        ontology=ontology,
        last_topic=state.get("last_rank_topic"),
        last_tier=state.get("last_rank_tier"),
        floor_only=floor_only,
    )


def _forced_factor(
    state: dict[str, Any],
    coverage: CoverageReport,
    ontology: RedFlagOntology,
) -> RouteDecision | None:
    from app.config import settings

    force = str(state.get("force_factor_ask") or settings.force_factor_ask or "").strip()
    if not force:
        return None
    spec = get_factor_question_spec(force, ontology=ontology)
    if spec is None or not spec.askable or not spec.fallback:
        return None
    return RouteDecision(
        action="ask",
        question_mode=True,
        asked_factor=spec.factor,
        asked_factors=(spec.factor,),
        question_reason=f"route:force:{spec.factor}",
        planned_text=spec.fallback,
        symptom_id=coverage.get("active_symptom_id"),
        topic_choice={"accepted": True, "reason": "force_factor_ask", "factor": spec.factor},
    )


def _target_present(commit: dict[str, Any]) -> bool:
    slot, slots, factor = _targets(commit)
    return bool(slot or slots is not None or factor)


def _targets(commit: dict[str, Any]) -> tuple[str | None, list[str] | None, str | None]:
    slot = _clean(commit.get("slot_being_asked"))
    if slot is None:
        slot = _clean(commit.get("slot"))
    raw_slots = commit.get("slots_being_asked")
    if raw_slots is None:
        raw_slots = commit.get("slots")
    slots = list(raw_slots) if isinstance(raw_slots, list) else None
    factor = _clean(commit.get("asked_factor"))
    if factor is None:
        factor = _clean(commit.get("factor"))
    return slot, slots, factor


def _clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _accepted_ask(
    commit: dict[str, Any],
    *,
    ranked: list[RankedCandidate],
    coverage: CoverageReport,
    factor_states: dict[str, str],
    ontology: RedFlagOntology,
    newly_elicited: str | None,
) -> RouteDecision | None:
    if commit.get("question_mode") is not True:
        return None
    slot, slots, factor = _targets(commit)
    present = [item for item in (slot, slots, factor) if item]
    if len(present) != 1:
        return None
    pick: dict[str, Any] = {}
    if factor:
        pick["factor"] = factor
    elif slots is not None:
        pick["slots"] = slots
        symptom_id = _clean(commit.get("symptom_id"))
        if symptom_id:
            pick["symptom_id"] = symptom_id
    else:
        pick["slot"] = slot
    decision = validate_topic_pick(
        pick,
        ranked=ranked,
        coverage=coverage,
        factor_states=factor_states,
        newly_elicited_symptom_id=newly_elicited if isinstance(newly_elicited, str) else None,
        ontology=ontology,
    )
    if not decision.accepted:
        return None
    return _from_decision(decision, coverage, ontology)


def _from_decision(decision, coverage: CoverageReport, ontology: RedFlagOntology) -> RouteDecision:
    symptom_id = decision.symptom_id or coverage.get("active_symptom_id")
    name = _display_name(coverage, symptom_id)
    if decision.slots:
        text = planned_bundle_text(decision.slots, name)
        reason = "route:bundle:" + ",".join(decision.slots)
        slot = decision.slots[0]
        slots = tuple(decision.slots)
        factor = None
    elif decision.asked_factor:
        spec = get_factor_question_spec(decision.asked_factor, ontology=ontology)
        text = spec.fallback if spec is not None else ""
        reason = f"route:factor:{decision.asked_factor}"
        slot = None
        slots = ()
        factor = decision.asked_factor
    else:
        text = question_template(decision.slot, display_name=name)  # type: ignore[arg-type]
        reason = f"route:slot:{decision.slot}"
        slot = decision.slot
        slots = ()
        factor = None
    return RouteDecision(
        action="ask",
        question_mode=True,
        slot=slot,
        slots=slots,
        asked_factor=factor,
        asked_factors=(factor,) if factor else (),
        symptom_id=symptom_id if isinstance(symptom_id, str) else None,
        question_reason=reason,
        planned_text=text,
        topic_choice={
            "accepted": True,
            "reason": decision.reason,
            "factor": factor,
            "slot": slot,
            "slots": list(slots),
        },
    )


def _from_candidate(
    item: RankedCandidate,
    coverage: CoverageReport,
    ontology: RedFlagOntology,
    *,
    prefix: str,
) -> RouteDecision | None:
    name = _display_name(coverage, item.symptom_id or coverage.get("active_symptom_id"))
    if item.kind == "factor":
        spec = get_factor_question_spec(item.name, ontology=ontology)
        if spec is None or not spec.askable or not spec.fallback:
            return None
        return RouteDecision(
            action="ask",
            question_mode=True,
            asked_factor=spec.factor,
            asked_factors=(spec.factor,),
            symptom_id=item.symptom_id,
            question_reason=prefix + item.reason,
            planned_text=spec.fallback,
            topic_choice={"accepted": False, "reason": "ranker_winner", "factor": spec.factor},
        )
    text = question_template(item.name, display_name=name)  # type: ignore[arg-type]
    return RouteDecision(
        action="ask",
        question_mode=True,
        slot=item.name,
        symptom_id=item.symptom_id or coverage.get("active_symptom_id"),
        question_reason=prefix + item.reason,
        planned_text=text,
        topic_choice={"accepted": False, "reason": "ranker_winner", "slot": item.name},
    )


def _maybe_upgrade_factor_bundle(
    decision: RouteDecision,
    *,
    state: dict[str, Any],
    ranked: list[RankedCandidate],
    ontology: RedFlagOntology,
) -> RouteDecision:
    """Expand a single-factor ask into the remaining askable neighbourhood of a newly opened red-flag condition."""
    from app.config import bundle_red_flag_neighbourhoods_enabled

    if decision.action != "ask" or not decision.asked_factor:
        return decision
    if not bundle_red_flag_neighbourhoods_enabled(state):
        return decision
    pending = state.get("pending_condition_bundles")
    if not isinstance(pending, dict) or not pending:
        return decision

    chosen_cand = next(
        (c for c in ranked if c.kind == "factor" and c.name == decision.asked_factor),
        None,
    )
    chosen_tier = chosen_cand.tier if chosen_cand is not None else 99
    cond: str | None = None
    if chosen_cand is not None and chosen_cand.condition in pending:
        cond = chosen_cand.condition
    else:
        for candidate_cond in conditions_for_factor(decision.asked_factor, ontology):
            if candidate_cond not in pending:
                continue
            cond_top = next(
                (
                    c
                    for c in ranked
                    if c.kind == "factor"
                    and candidate_cond in conditions_for_factor(c.name, ontology)
                ),
                None,
            )
            if cond_top is not None and cond_top.tier <= chosen_tier:
                cond = candidate_cond
                break
    if not cond:
        return decision

    bundle_factors: list[str] = []
    for item in ranked:
        if item.kind != "factor":
            continue
        if cond in conditions_for_factor(item.name, ontology) and item.name not in bundle_factors:
            bundle_factors.append(item.name)
    if not bundle_factors:
        return decision

    seed = str(pending.get(cond) or "").strip() or None
    decision.bundle_condition = cond
    decision.bundle_seed_factor = seed
    if len(bundle_factors) == 1:
        decision.asked_factors = (bundle_factors[0],)
        return decision

    decision.asked_factor = bundle_factors[0]
    decision.asked_factors = tuple(bundle_factors)
    decision.question_reason = f"route:condition_bundle:{cond}"
    decision.planned_text = planned_factor_bundle_text(
        bundle_factors,
        seed_factor=seed,
        ontology=ontology,
    )
    decision.topic_choice = {
        **(decision.topic_choice or {}),
        "bundle_condition": cond,
        "bundle_seed_factor": seed,
        "factors": list(bundle_factors),
    }
    return decision


def _display_name(coverage: CoverageReport, symptom_id: str | None) -> str:
    for inst in coverage.get("symptom_instances") or []:
        if not isinstance(inst, dict):
            continue
        if symptom_id and inst.get("symptom_id") != symptom_id:
            continue
        label = str(inst.get("display_name") or "").strip()
        if label:
            return label
    return "your symptom"
