"""Ontology-bounded topic validation and multi-slot bundle helpers for ``route``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import question_template
from app.orchestrator.relevance_ranker import (
    RankedCandidate,
    clinical_finding_seeds,
    conditions_for_factor,
    touched_conditions,
)
from app.services.agentic_graph_rag.ontology import (
    RedFlagOntology,
    get_factor_question_spec,
)
from app.services.intake_llm import _question_matches_slot
from app.triage_profiles import TriageProfile, load_ontology_for_profile

BUNDLE_SLOTS: frozenset[str] = frozenset(
    {
        "symptom_quality",
        "symptom_severity",
        "symptom_duration",
        "provocative",
        "palliative",
    }
)

_SLOT_NAMES: frozenset[str] = frozenset(
    {
        "age",
        "sex",
        "comorbidities",
        "symptom_anchor",
        *BUNDLE_SLOTS,
    }
)

_ILLEGAL_PICK_KEYS = frozenset({"question_mode", "act"})

_LEAD_IN_RE = re.compile(
    r"\b(?:i['’]d|i would)\s+like to know more about\s+(.+?)\s*(?:[.!?,]|$)",
    re.I,
)


@dataclass(frozen=True)
class TopicDecision:
    accepted: bool
    reason: str
    pick: dict[str, Any] | None = None
    asked_factor: str | None = None
    slot: str | None = None
    slots: tuple[str, ...] = ()
    symptom_id: str | None = None


def suggestion_rows(ranked: list[RankedCandidate]) -> list[dict[str, str]]:
    """Names in rank order. No tiers, posteriors, or question-value scores."""
    rows: list[dict[str, str]] = []
    for item in ranked:
        row = {"kind": item.kind, "name": item.name}
        if item.symptom_id:
            row["symptom_id"] = item.symptom_id
        rows.append(row)
    return rows


def newly_elicited_symptom_id(
    prior_instances: list[dict[str, Any]] | None,
    coverage: CoverageReport,
) -> str | None:
    """Chief-complaint id when its display name was not in the prior instances.

    Display names match the way ``build_symptom_instances`` reuses a prior
    instance (casefold). A reused id with a new display name still counts.
    """
    prior_names = {
        str(inst.get("display_name") or "").strip().casefold()
        for inst in (prior_instances or [])
        if isinstance(inst, dict) and str(inst.get("display_name") or "").strip()
    }
    instances = coverage.get("symptom_instances") or []
    if len(instances) != 1:
        return None
    chief = instances[0]
    name = str(chief.get("display_name") or "").strip()
    if not name or name.casefold() in prior_names:
        return None
    sid = str(chief.get("symptom_id") or "").strip()
    return sid or None


def planned_bundle_text(slots: list[str] | tuple[str, ...], display_name: str) -> str:
    """Lead-in plus one template question for each selected slot."""
    name = (display_name or "your symptom").strip() or "your symptom"
    parts = [f"I'd like to know more about {name}."]
    for slot in slots:
        parts.append(question_template(slot, display_name=name))  # type: ignore[arg-type]
    return " ".join(parts)


def bundle_text_ok(
    text: str,
    slots: list[str] | tuple[str, ...],
    display_name: str,
) -> bool:
    """Lead-in is present and every selected slot's intent keywords hit."""
    if not _lead_in_matches(text, display_name):
        return False
    for slot in slots:
        if slot not in _SLOT_NAMES:
            return False
        if not _question_matches_slot(text, slot):  # type: ignore[arg-type]
            return False
    return True


def planned_factor_bundle_text(
    factors: list[str] | tuple[str, ...],
    *,
    seed_factor: str | None = None,
    ontology: RedFlagOntology | None = None,
) -> str:
    """Offline fallback question for a newly opened red-flag condition bundle.

    Step 2 composes natural conversational phrasing from the chart and factor
    intents; this string is used only when no LLM is configured or safety fails.
    """
    from app.services.wording_checks import has_banned_abbreviation

    clauses: list[str] = []
    for raw in factors:
        spec = get_factor_question_spec(str(raw or "").strip(), ontology=ontology)
        if spec is None or not spec.askable:
            continue
        short = (
            next(
                (s for s in spec.synonyms if not has_banned_abbreviation(s)),
                spec.factor.lower(),
            )
            if spec.synonyms
            else spec.factor.lower()
        )
        clauses.append(short.strip())
    if not clauses:
        return ""
    if len(clauses) == 1:
        spec = get_factor_question_spec(str(factors[0]).strip(), ontology=ontology)
        return (spec.fallback or "").strip() if spec is not None else f"Do you have {clauses[0]}?"
    seed_spec = get_factor_question_spec((seed_factor or "").strip(), ontology=ontology)
    seed_label = (
        next(
            (s for s in seed_spec.synonyms if not has_banned_abbreviation(s)),
            seed_spec.intent.strip(),
        )
        if seed_spec is not None and (seed_spec.synonyms or seed_spec.intent)
        else (seed_factor or "your symptoms").lower()
    )
    joined = f"{'; '.join(clauses[:-1])}; or {clauses[-1]}"
    return (
        f"You mentioned {seed_label}, so I need to confirm whether any of the "
        f"following apply to you: {joined}? Please let me know which, if any, "
        f"apply, or say 'none'."
    )


def update_pending_condition_bundles(
    state: dict[str, Any],
    *,
    profile: TriageProfile,
    ontology: RedFlagOntology | None = None,
) -> dict[str, str]:
    """Detect newly opened red-flag conditions on this turn and prune empty bundles."""
    from app.config import bundle_red_flag_neighbourhoods_enabled

    if not bundle_red_flag_neighbourhoods_enabled(state):
        state["pending_condition_bundles"] = {}
        return {}

    ont = ontology or load_ontology_for_profile(profile)
    red_flags = frozenset(profile.time_critical_conditions) | frozenset(
        profile.other_high_acuity_conditions
    )
    bundled = {
        str(c).strip()
        for c in (state.get("bundled_conditions") or [])
        if str(c or "").strip()
    }
    raw_pending = state.get("pending_condition_bundles")
    pending: dict[str, str] = (
        {
            str(k).strip(): str(v).strip()
            for k, v in raw_pending.items()
            if str(k or "").strip() and str(v or "").strip()
        }
        if isinstance(raw_pending, dict)
        else {}
    )

    if "turn_start_factor_states" in state:
        prior_seeds = clinical_finding_seeds(
            state.get("turn_start_factor_states"), ontology=ont
        )
        curr_seeds = clinical_finding_seeds(
            state.get("factor_states"),
            state.get("matched_factors"),
            ontology=ont,
        )
        prior_conds = set(touched_conditions(prior_seeds, ont)) & red_flags
        curr_conds = set(touched_conditions(curr_seeds, ont)) & red_flags
        prior_seed_set = set(prior_seeds)
        newly_opened = curr_conds - prior_conds
        for cond in ont.conditions:
            if cond not in newly_opened or cond in bundled or cond in pending:
                continue
            seed = next(
                (
                    s
                    for s in curr_seeds
                    if s not in prior_seed_set and cond in conditions_for_factor(s, ont)
                ),
                None,
            ) or next(
                (s for s in curr_seeds if cond in conditions_for_factor(s, ont)),
                None,
            )
            if seed:
                pending[cond] = seed

    recorded = {str(k).casefold() for k in (state.get("factor_states") or {})}
    for cond in list(pending):
        if cond in bundled or cond not in red_flags:
            pending.pop(cond, None)
            continue
        has_remaining = False
        for factor in ont.factors_by_condition.get(cond, ()):
            if factor.casefold() in recorded:
                continue
            spec = ont.get_factor_question_spec(factor)
            if spec is not None and spec.askable:
                has_remaining = True
                break
        if not has_remaining:
            pending.pop(cond, None)

    state["pending_condition_bundles"] = pending
    return pending


def validate_topic_pick(
    pick: dict[str, Any] | None,
    *,
    ranked: list[RankedCandidate],
    coverage: CoverageReport,
    factor_states: dict[str, str] | None,
    newly_elicited_symptom_id: str | None,
    ontology: RedFlagOntology | None = None,
) -> TopicDecision:
    """Accept one legal target. Anything else is a fallback reason."""
    if not isinstance(pick, dict):
        return TopicDecision(False, "unusable_pick", pick=None)
    if any(key in pick for key in _ILLEGAL_PICK_KEYS):
        return TopicDecision(False, "illegal_field", pick=pick)

    factor_name = _clean_str(pick.get("factor"))
    slot_name = _clean_str(pick.get("slot"))
    raw_slots = pick.get("slots")
    has_slots = isinstance(raw_slots, list)
    if factor_name and (slot_name or has_slots):
        return TopicDecision(False, "mixed_target", pick=pick)
    if factor_name:
        return _validate_factor(
            pick,
            factor_name,
            ranked=ranked,
            factor_states=factor_states,
            ontology=ontology,
        )
    if has_slots:
        return _validate_bundle(
            pick,
            ranked=ranked,
            coverage=coverage,
            newly_elicited_symptom_id=newly_elicited_symptom_id,
        )
    if slot_name:
        return _validate_slot(pick, slot_name, ranked=ranked, coverage=coverage)
    return TopicDecision(False, "unusable_pick", pick=pick)


def _validate_factor(
    pick: dict[str, Any],
    name: str,
    *,
    ranked: list[RankedCandidate],
    factor_states: dict[str, str] | None,
    ontology: RedFlagOntology | None,
) -> TopicDecision:
    spec = get_factor_question_spec(name, ontology=ontology)
    if spec is None:
        return TopicDecision(False, "off_ontology", pick=pick)
    if not spec.askable:
        return TopicDecision(False, "not_askable", pick=pick)
    polarity = _polarity(factor_states, spec.factor)
    if polarity == "denied":
        return TopicDecision(False, "already_denied", pick=pick)
    if polarity in ("affirmed", "unknown"):
        return TopicDecision(False, "already_satisfied", pick=pick)
    match = next(
        (item for item in ranked if item.kind == "factor" and item.name == spec.factor),
        None,
    )
    if match is None:
        return TopicDecision(False, "not_eligible", pick=pick)
    return TopicDecision(
        True,
        "accepted",
        pick=pick,
        asked_factor=spec.factor,
    )


def _validate_slot(
    pick: dict[str, Any],
    name: str,
    *,
    ranked: list[RankedCandidate],
    coverage: CoverageReport,
) -> TopicDecision:
    if name not in _SLOT_NAMES:
        return TopicDecision(False, "off_ontology", pick=pick)
    symptom_id = _clean_str(pick.get("symptom_id"))
    if _names_a_second_symptom(pick, symptom_id):
        return TopicDecision(False, "cross_symptom", pick=pick)
    chief_id, _display = _chief_complaint(coverage)
    if symptom_id and chief_id and symptom_id != chief_id and name in BUNDLE_SLOTS:
        return TopicDecision(False, "cross_symptom", pick=pick)
    if not _slot_is_missing(coverage, name, symptom_id):
        return TopicDecision(False, "already_satisfied", pick=pick)
    match = _matching_slot(ranked, name, symptom_id)
    if match is None:
        return TopicDecision(False, "not_eligible", pick=pick)
    return TopicDecision(
        True,
        "accepted",
        pick=pick,
        slot=name,
        symptom_id=match.symptom_id,
    )


def _validate_bundle(
    pick: dict[str, Any],
    *,
    ranked: list[RankedCandidate],
    coverage: CoverageReport,
    newly_elicited_symptom_id: str | None,
) -> TopicDecision:
    raw_slots = pick.get("slots")
    if not isinstance(raw_slots, list):
        return TopicDecision(False, "illegal_bundle", pick=pick)
    slots: list[str] = []
    for item in raw_slots:
        name = _clean_str(item)
        if not name or name in slots:
            return TopicDecision(False, "illegal_bundle", pick=pick)
        slots.append(name)
    if len(slots) == 1:
        return _validate_slot(pick, slots[0], ranked=ranked, coverage=coverage)
    if len(slots) < 2 or len(slots) > 3:
        return TopicDecision(False, "illegal_bundle", pick=pick)
    if any(slot not in BUNDLE_SLOTS for slot in slots):
        return TopicDecision(False, "illegal_bundle", pick=pick)

    symptom_id = _clean_str(pick.get("symptom_id"))
    if _names_a_second_symptom(pick, symptom_id):
        return TopicDecision(False, "cross_symptom", pick=pick)
    chief_id, _display = _chief_complaint(coverage)
    if not chief_id:
        return TopicDecision(False, "cross_symptom", pick=pick)
    if symptom_id is None:
        symptom_id = chief_id
    if symptom_id != chief_id:
        return TopicDecision(False, "cross_symptom", pick=pick)
    if symptom_id != newly_elicited_symptom_id:
        return TopicDecision(False, "not_newly_elicited", pick=pick)

    open_slots = _open_bundle_slots(coverage, symptom_id)
    if len(open_slots) < 2:
        return TopicDecision(False, "illegal_bundle", pick=pick)
    if any(slot not in open_slots for slot in slots):
        return TopicDecision(False, "already_satisfied", pick=pick)
    return TopicDecision(
        True,
        "accepted",
        pick=pick,
        slot=slots[0],
        slots=tuple(slots),
        symptom_id=symptom_id,
    )


def _lead_in_matches(text: str, display_name: str) -> bool:
    name = (display_name or "").strip()
    if not name:
        return False
    match = _LEAD_IN_RE.search(text or "")
    if not match:
        return False
    spoken = match.group(1).strip().strip("\"'")
    return spoken.casefold() == name.casefold()


def _chief_complaint(coverage: CoverageReport) -> tuple[str | None, str | None]:
    instances = coverage.get("symptom_instances") or []
    if len(instances) != 1:
        return None, None
    chief = instances[0]
    sid = str(chief.get("symptom_id") or "").strip() or None
    name = str(chief.get("display_name") or "").strip() or None
    return sid, name


def _open_bundle_slots(coverage: CoverageReport, symptom_id: str) -> list[str]:
    found: list[str] = []
    for row in coverage.get("missing_slots") or []:
        if row.get("symptom_id") != symptom_id:
            continue
        slot = row.get("slot")
        if slot in BUNDLE_SLOTS and slot not in found:
            found.append(slot)
    return found


def _slot_is_missing(
    coverage: CoverageReport,
    slot: str,
    symptom_id: str | None,
) -> bool:
    for row in coverage.get("missing_slots") or []:
        if row.get("slot") != slot:
            continue
        row_symptom = row.get("symptom_id")
        if symptom_id and row_symptom and row_symptom != symptom_id:
            continue
        return True
    return False


def _matching_slot(
    ranked: list[RankedCandidate],
    slot: str,
    symptom_id: str | None,
) -> RankedCandidate | None:
    for item in ranked:
        if item.kind != "slot" or item.name != slot:
            continue
        if symptom_id and item.symptom_id and item.symptom_id != symptom_id:
            continue
        if symptom_id and not item.symptom_id:
            continue
        return item
    return None


def _names_a_second_symptom(pick: dict[str, Any], symptom_id: str | None) -> bool:
    ids: list[str] = []
    if symptom_id:
        ids.append(symptom_id)
    extra = pick.get("symptom_ids")
    if isinstance(extra, list):
        for item in extra:
            name = _clean_str(item)
            if name and name not in ids:
                ids.append(name)
    other = _clean_str(pick.get("other_symptom_id"))
    if other and other not in ids:
        ids.append(other)
    return len(ids) > 1


def _polarity(factor_states: dict[str, str] | None, name: str) -> str | None:
    states = factor_states or {}
    if name in states:
        return states[name]
    want = name.casefold()
    for key, value in states.items():
        if str(key).casefold() == want:
            return value
    return None


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None
