"""Persistent Knowledge Graph State Board and state-backed FactorMatch helpers.

Builds the deterministic, JSON-serializable ``kg_board`` view of the session's
grounded clinical facts against the local domain knowledge graph:

- Question budget (``questions_asked``, ``max_questions``, ``questions_remaining``)
- Consultation phase (``intake`` | ``diagnostic_validation`` | ``conclusion``)
- Verified factor buckets (``confirmed_factors``, ``denied_factors``, ``unknown_factors``)
- ``working_ddx`` from scoring KG edges (excluding ``CONFIRM_AGAINST``)
- ``opened_conditions`` / ``unopened_conditions`` tracking condition
  neighborhoods opened via scoring paths, ``CONFIRM_AGAINST`` links, or prior
  Step 2 LLM decisions (``state["opened_neighborhoods"]``)
- ``kg_gaps`` from triggered conditions (including ``CONFIRM_AGAINST`` hops) and
  top-level red-flag screening fallbacks when no red-flag condition is triggered
- ``open_hpi_slots`` missing from ``clinical_checklist``
- ``time_critical_open`` and ``bundling_allowed`` rails
- Optional ``bayesian_context`` (always ``None`` in default ``amie_kg`` mode;
  advisory posteriors, moving-answer drivers, and optional factor hints in
  ``bayesian`` mode)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from app.config import (
    _normalize_disposition_mode,
    _normalize_kg_board_sort,
    bundle_red_flag_neighbourhoods_enabled,
    effective_kg_board_sort,
    settings,
)
from app.domains import (
    DomainPack,
    HpiSlotSpec,
    get_domain_pack,
    graph_client_for_pack,
    pack_from_state,
)
from app.orchestrator.checklist import dump_checklist_rows
from app.schemas import ChecklistItem, ChecklistItemDump
from app.services.graphrag.condition_ranker import (
    convergence_for_condition,
    is_scoring_relationship,
)
from app.services.graphrag.factor_utils import (
    VALID_FACTOR_POLARITIES,
    normalize_factor_states,
)
from app.services.graphrag.graph_client_protocol import (
    PathSegment,
    format_path_segment,
)
from app.services.graphrag.local_graph import LocalGraphClient
from app.services.graphrag.ontology import RedFlagOntology
from app.services.graphrag.schemas import FactorMatch
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
)

_TAG_ORDER: tuple[str, ...] = (
    "time_critical",
    "specific",
    "confirm_against",
    "context",
)


def _row_satisfies_hpi_slot(
    row: Mapping[str, Any],
    slot: HpiSlotSpec,
) -> bool:
    target = slot.name.casefold()
    kind = str(row.get("kind") or "").strip().casefold()
    label = str(row.get("label") or "").strip().casefold()
    slot_field = str(row.get("slot") or "").strip().casefold()
    if slot_field == target or kind == target or label == target:
        return True
    if kind == "ner_entity":
        return label in slot.ner_labels
    return False


def compute_open_hpi_slots(
    clinical_checklist: Sequence[ChecklistItem | ChecklistItemDump] | None,
    *,
    pack: DomainPack | None = None,
) -> list[str]:
    """Return the subset of domain HPI slots not yet present in ``clinical_checklist``."""
    active_pack = pack if pack is not None else get_domain_pack()
    rows = dump_checklist_rows(clinical_checklist)
    open_slots: list[str] = []
    for slot in active_pack.hpi_slots:
        if any(_row_satisfies_hpi_slot(row, slot) for row in rows):
            continue
        open_slots.append(slot.name)
    return open_slots


def match_is_affirmed(match: FactorMatch) -> bool:
    """True when this match may seed graph traversal / ``matched_factors``."""
    if not match.factor_name:
        return False
    return match.polarity != FACTOR_STATE_DENIED


def affirmed_factor_names(matches: Sequence[FactorMatch]) -> list[str]:
    """Unique affirmed Factor names, including extra mentions on mixed items."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(name: str | None) -> None:
        if name and name not in seen:
            seen.add(name)
            out.append(name)

    for match in matches:
        if match_is_affirmed(match):
            _add(match.factor_name)
        for mention in match.mentions:
            if mention.polarity == FACTOR_STATE_AFFIRMED:
                _add(mention.factor_name)
    return out


def drop_denied_factor_matches(
    matches: Sequence[FactorMatch],
    factor_states: Mapping[str, str] | None,
) -> list[FactorMatch]:
    """Keep traversal from seeding Factors the session already denied."""
    denied = {
        str(name).strip()
        for name, polarity in (factor_states or {}).items()
        if str(polarity or "").strip().casefold() == FACTOR_STATE_DENIED
    }
    if not denied:
        return list(matches)
    denied_cf = {name.casefold() for name in denied}
    kept: list[FactorMatch] = []
    for match in matches:
        if match.factor_name and (
            match.factor_name in denied or match.factor_name.casefold() in denied_cf
        ):
            continue
        mentions = [
            m
            for m in match.mentions
            if m.factor_name not in denied and m.factor_name.casefold() not in denied_cf
        ]
        if mentions != list(match.mentions):
            match = match.model_copy(update={"mentions": mentions})
        kept.append(match)
    return kept


def build_factor_matches_from_state(
    clinical_checklist: Sequence[ChecklistItem | ChecklistItemDump] | None,
    factor_states: Mapping[str, str] | None,
    *,
    matched_factors: Sequence[str] | None = None,
) -> list[FactorMatch]:
    """Create ``list[FactorMatch]`` directly from verified ``factor_states`` + checklist rows.

    Only ``affirmed`` and ``denied`` states emit a ``FactorMatch`` (``unknown``
    is excluded from traversal seeds). Any ``kg_factors`` stamped on checklist
    rows or explicit ``matched_factors`` not already present in ``factor_states``
    are also included as ``affirmed`` with ``match_method="llm_kg"``.
    """
    rows = dump_checklist_rows(clinical_checklist)

    row_by_factor_cf: dict[str, ChecklistItemDump] = {}
    checklist_kg_factors: list[tuple[str, ChecklistItemDump]] = []
    for row in rows:
        kg_raw = str(row.get("kg_factors") or "").strip()
        if kg_raw:
            for part in kg_raw.split(";"):
                fname = part.strip()
                if not fname:
                    continue
                key = fname.casefold()
                row_by_factor_cf.setdefault(key, row)
                checklist_kg_factors.append((fname, row))
        text = str(row.get("text") or "").strip()
        if text:
            row_by_factor_cf.setdefault(text.casefold(), row)

    out: list[FactorMatch] = []
    recorded_cf: set[str] = set()

    for raw_name, raw_pol in (factor_states or {}).items():
        name = str(raw_name or "").strip()
        pol = str(raw_pol or "").strip().casefold()
        if not name or pol not in VALID_FACTOR_POLARITIES:
            continue
        name_cf = name.casefold()
        if name_cf in recorded_cf:
            continue
        recorded_cf.add(name_cf)
        if pol == FACTOR_STATE_UNKNOWN:
            continue
        linked_row = row_by_factor_cf.get(name_cf) or {
            "text": name,
            "kind": "other",
            "source": "factor_states",
            "label": "",
        }
        out.append(
            FactorMatch(
                checklist_item=dict(linked_row),
                factor_name=name,
                match_method="llm_kg",
                match_score=1.0,
                polarity=pol,  # type: ignore[arg-type]
            )
        )

    for raw_name in matched_factors or ():
        name = str(raw_name or "").strip()
        if not name:
            continue
        name_cf = name.casefold()
        if name_cf in recorded_cf:
            continue
        recorded_cf.add(name_cf)
        linked_row = row_by_factor_cf.get(name_cf) or {
            "text": name,
            "kind": "other",
            "source": "factor_states",
            "label": "",
        }
        out.append(
            FactorMatch(
                checklist_item=dict(linked_row),
                factor_name=name,
                match_method="llm_kg",
                match_score=1.0,
                polarity=FACTOR_STATE_AFFIRMED,
            )
        )

    for fname, row in checklist_kg_factors:
        name_cf = fname.casefold()
        if name_cf in recorded_cf:
            continue
        recorded_cf.add(name_cf)
        out.append(
            FactorMatch(
                checklist_item=dict(row),
                factor_name=fname,
                match_method="llm_kg",
                match_score=1.0,
                polarity=FACTOR_STATE_AFFIRMED,
            )
        )

    return out


def build_factor_matching_audit(
    matches: Sequence[FactorMatch],
) -> dict[str, Any]:
    """Serialize factor-match decisions for session / UI audit logging."""
    items: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    methods: dict[str, int] = {}
    matched_names: list[str] = []
    denied_names: list[str] = []
    seen_factors: set[str] = set()
    seen_denied: set[str] = set()

    for match in matches:
        item = dict(match.checklist_item or {})
        status = "matched" if match_is_affirmed(match) else "unmatched"
        if match.factor_name and match.polarity == FACTOR_STATE_DENIED:
            status = "denied"
        gap: dict[str, str] | None = None
        if not match.factor_name:
            gap = {
                "code": "unmatched",
                "detail": (
                    f"No graph Factor matched for {str(item.get('text') or '').strip()!r} "
                    f"(kind={str(item.get('kind') or '')!r}, "
                    f"label={str(item.get('label') or '')!r})."
                ),
            }
        entry: dict[str, Any] = {
            "checklist_item": item,
            "factor_name": match.factor_name,
            "match_method": match.match_method,
            "match_score": round(float(match.match_score), 4),
            "status": status,
            "polarity": match.polarity,
            "gap": gap,
        }
        items.append(entry)
        methods[match.match_method] = methods.get(match.match_method, 0) + 1

        if match_is_affirmed(match) and match.factor_name not in seen_factors:
            seen_factors.add(match.factor_name)
            matched_names.append(match.factor_name)
        if match.polarity == FACTOR_STATE_DENIED and match.factor_name:
            if match.factor_name not in seen_denied:
                seen_denied.add(match.factor_name)
                denied_names.append(match.factor_name)
        for mention in match.mentions:
            if mention.polarity == FACTOR_STATE_DENIED:
                if mention.factor_name not in seen_denied:
                    seen_denied.add(mention.factor_name)
                    denied_names.append(mention.factor_name)
            elif mention.polarity == FACTOR_STATE_AFFIRMED:
                if mention.factor_name not in seen_factors:
                    seen_factors.add(mention.factor_name)
                    matched_names.append(mention.factor_name)
        if gap:
            gaps.append(
                {
                    "code": gap["code"],
                    "detail": gap["detail"],
                    "checklist_item": item,
                    "factor_name": match.factor_name,
                    "match_method": match.match_method,
                    "match_score": entry["match_score"],
                }
            )

    unmatched = [e for e in items if not e["factor_name"]]
    return {
        "summary": {
            "checklist_items": len(items),
            "matched_count": len(matched_names),
            "unmatched_count": len(unmatched),
            "gap_count": len(gaps),
            "matched_factors": matched_names,
            "denied_factors": denied_names,
            "methods": methods,
        },
        "items": items,
        "gaps": gaps,
        "matched": [e for e in items if e["status"] == "matched"],
        "unmatched": unmatched,
    }


def _effective_bundling_allowed(state: Mapping[str, Any]) -> bool:
    stamped = state.get("bundle_red_flag_neighbourhoods")
    if isinstance(stamped, bool):
        return stamped
    return bundle_red_flag_neighbourhoods_enabled(None)


def _effective_disposition_mode(state: Mapping[str, Any]) -> str:
    raw = str(state.get("disposition_mode") or "").strip()
    return _normalize_disposition_mode(raw or settings.disposition_mode)


def _dedupe_paths(segments: Sequence[PathSegment]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for seg in segments:
        line = format_path_segment(seg)
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def _factor_is_askable(factor: str, ontology: RedFlagOntology) -> bool:
    spec = ontology.get_factor_question_spec(factor)
    return spec is None or bool(spec.askable)


def _factor_intent(factor: str, ontology: RedFlagOntology) -> str:
    spec = ontology.get_factor_question_spec(factor)
    return spec.intent if spec is not None else ""


def _order_conditions(
    conditions: Sequence[str],
    *,
    time_critical: frozenset[str],
    ontology: RedFlagOntology,
    sort_mode: str = "heuristic",
) -> list[str]:
    unique = list(dict.fromkeys(conditions))
    if sort_mode == "alphabetical":
        unique.sort(key=lambda cond: cond.casefold())
        return unique
    ont_idx = {name: idx for idx, name in enumerate(ontology.conditions)}
    unique.sort(
        key=lambda cond: (
            0 if cond in time_critical else 1,
            ont_idx.get(cond, len(ont_idx)),
            cond,
        )
    )
    return unique


def _gap_sort_key(
    gap: Mapping[str, Any],
    *,
    condition_rank: Mapping[str, int] | None = None,
) -> tuple[int, int, int, int, int, str]:
    tags = set(gap.get("tags") or ())
    if condition_rank:
        fallback_rank = len(condition_rank)
        best_rank = min(
            (condition_rank.get(str(c), fallback_rank) for c in (gap.get("conditions") or ())),
            default=fallback_rank,
        )
    else:
        best_rank = 0
    return (
        best_rank,
        0 if "time_critical" in tags else 1,
        0 if "specific" in tags else 1,
        0 if "confirm_against" in tags else 1,
        0 if "context" in tags else 1,
        str(gap.get("factor") or ""),
    )


def build_kg_board(
    state: Mapping[str, Any],
    *,
    pack: DomainPack | None = None,
    ontology: RedFlagOntology,
    max_questions: int,
    graph_client: LocalGraphClient | None = None,
    bayesian_context: Any = None,
    sort_mode: str | None = None,
) -> dict[str, Any]:
    """Build the deterministic, JSON-serializable Knowledge Graph State Board.

    Persisted onto ``ChatState["kg_board"]`` every turn so AMIE Step 2 reasons
    over grounded KG paths, unasked KG gaps, open HPI slots, time-critical
    status, exact remaining question budget, and (only when ``bayesian`` mode
    or an explicit ``bayesian_context`` is active) advisory Bayesian context.
    """
    active_pack = pack if pack is not None else pack_from_state(state)
    resolved_sort_mode = (
        _normalize_kg_board_sort(sort_mode)
        if sort_mode is not None
        else effective_kg_board_sort(state)
    )
    norm_states = normalize_factor_states(state.get("factor_states"), ontology)
    confirmed_factors = sorted(
        k for k, v in norm_states.items() if v == FACTOR_STATE_AFFIRMED
    )
    denied_factors = sorted(
        k for k, v in norm_states.items() if v == FACTOR_STATE_DENIED
    )
    unknown_factors = sorted(
        k for k, v in norm_states.items() if v == FACTOR_STATE_UNKNOWN
    )
    recorded_cf = {k.casefold() for k in norm_states}

    questions_asked = max(0, int(state.get("questions_asked") or 0))
    max_q = max(0, int(max_questions))
    questions_remaining = max(0, max_q - questions_asked)
    budget = {
        "questions_asked": questions_asked,
        "max_questions": max_q,
        "questions_remaining": questions_remaining,
    }

    disposition_mode = _effective_disposition_mode(state)

    client = graph_client or graph_client_for_pack(active_pack)
    segments: list[PathSegment] = (
        client.paths_for_seeds(confirmed_factors, []) if confirmed_factors else []
    )

    scoring_segs: list[PathSegment] = []
    confirm_against_conditions: set[str] = set()
    for seg in segments:
        if not seg.condition:
            continue
        if is_scoring_relationship(seg.relationship):
            scoring_segs.append(seg)
        else:
            confirm_against_conditions.add(seg.condition)

    time_critical_set = frozenset(active_pack.time_critical_conditions)
    red_flag_conditions = (
        frozenset(active_pack.time_critical_conditions)
        | frozenset(active_pack.other_high_acuity_conditions)
    )

    segs_by_condition: dict[str, list[PathSegment]] = defaultdict(list)
    for seg in scoring_segs:
        segs_by_condition[seg.condition].append(seg)

    working_ddx: list[dict[str, Any]] = []
    for cond, cond_segs in segs_by_condition.items():
        scoring_factors, specific_factors = convergence_for_condition(
            cond_segs, cond
        )
        working_ddx.append(
            {
                "condition": cond,
                "is_time_critical": cond in time_critical_set,
                "scoring_factors": scoring_factors,
                "specific_factors": specific_factors,
                "paths": _dedupe_paths(cond_segs),
                "posterior": None,
            }
        )

    if resolved_sort_mode == "alphabetical":
        working_ddx.sort(key=lambda row: row["condition"].casefold())
    else:
        working_ddx.sort(
            key=lambda row: (
                1 if row["condition"] == active_pack.default_condition else 0,
                -len(row["specific_factors"]),
                -len(row["scoring_factors"]),
                0 if row["is_time_critical"] else 1,
                row["condition"],
            )
        )

    ddx_conditions = {row["condition"] for row in working_ddx}
    triggered_conditions = ddx_conditions | confirm_against_conditions
    triggered_red_flags = triggered_conditions & red_flag_conditions
    triggered_time_critical = triggered_conditions & time_critical_set

    factor_conditions: dict[str, list[str]] = defaultdict(list)

    def _add_candidate(factor: str, condition: str) -> None:
        if factor.casefold() in recorded_cf:
            return
        if not _factor_is_askable(factor, ontology):
            return
        if condition not in factor_conditions[factor]:
            factor_conditions[factor].append(condition)

    for cond in _order_conditions(
        list(triggered_conditions),
        time_critical=time_critical_set,
        ontology=ontology,
        sort_mode=resolved_sort_mode,
    ):
        for factor in ontology.factors_by_condition.get(cond, ()):
            _add_candidate(factor, cond)

    if not triggered_red_flags:
        ordered_red_flags = _order_conditions(
            [c for c in ontology.conditions if c in red_flag_conditions],
            time_critical=time_critical_set,
            ontology=ontology,
            sort_mode=resolved_sort_mode,
        )
        for cond in ordered_red_flags:
            candidates = ontology.specific_factors_for(cond) or ontology.factors_by_condition.get(
                cond, ()
            )
            for factor in candidates:
                _add_candidate(factor, cond)

    kg_gaps: list[dict[str, Any]] = []
    for factor, raw_conds in factor_conditions.items():
        conds = _order_conditions(
            raw_conds,
            time_critical=time_critical_set,
            ontology=ontology,
            sort_mode=resolved_sort_mode,
        )
        tag_set: set[str] = set()
        if any(c in time_critical_set for c in conds):
            tag_set.add("time_critical")
        if any(factor in ontology.specific_factors_for(c) for c in conds):
            tag_set.add("specific")
        if any(c in confirm_against_conditions for c in conds):
            tag_set.add("confirm_against")
        if not tag_set:
            tag_set.add("context")
        ordered_tags = [t for t in _TAG_ORDER if t in tag_set]
        kg_gaps.append(
            {
                "factor": factor,
                "conditions": conds,
                "tags": ordered_tags,
                "intent": _factor_intent(factor, ontology),
            }
        )

    if resolved_sort_mode == "alphabetical":
        kg_gaps.sort(key=lambda g: str(g.get("factor") or "").casefold())
    else:
        condition_rank = {row["condition"]: idx for idx, row in enumerate(working_ddx)}
        for ca_cond in confirm_against_conditions:
            condition_rank.setdefault(ca_cond, 0)
        kg_gaps.sort(key=lambda g: _gap_sort_key(g, condition_rank=condition_rank))

        if not triggered_red_flags and kg_gaps:
            leading = [g for g in kg_gaps if any(c in condition_rank for c in g["conditions"])]
            by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for gap in kg_gaps:
                if any(c in condition_rank for c in gap["conditions"]):
                    continue
                primary_cond = gap["conditions"][0] if gap["conditions"] else ""
                by_cond[primary_cond].append(gap)
            ordered_conds = _order_conditions(
                list(by_cond.keys()),
                time_critical=time_critical_set,
                ontology=ontology,
                sort_mode=resolved_sort_mode,
            )
            interleaved: list[dict[str, Any]] = []
            while any(by_cond[c] for c in ordered_conds):
                for c in ordered_conds:
                    if by_cond[c]:
                        interleaved.append(by_cond[c].pop(0))
            kg_gaps = [*leading, *interleaved]

    resolved_bayesian_context: dict[str, Any] | None = None
    if bayesian_context is not None:
        to_dict_fn = getattr(bayesian_context, "to_dict", None)
        if callable(to_dict_fn):
            resolved_bayesian_context = dict(to_dict_fn())
        elif isinstance(bayesian_context, Mapping):
            resolved_bayesian_context = dict(bayesian_context)
    elif disposition_mode == "bayesian":
        from app.services.bayesian import route as bayesian_route_mod

        bayesian_route = bayesian_route_mod.get_bayesian_route()
        ctx = bayesian_route_mod.evaluate_bayesian_context(
            bayesian_route,
            norm_states,
            [g["factor"] for g in kg_gaps],
        )
        resolved_bayesian_context = ctx.to_dict()

    if isinstance(resolved_bayesian_context, Mapping):
        raw_posteriors = resolved_bayesian_context.get("posteriors")
        if isinstance(raw_posteriors, Mapping) and raw_posteriors:
            for row in working_ddx:
                cond_name = row["condition"]
                if cond_name in raw_posteriors:
                    row["posterior"] = float(raw_posteriors[cond_name])
            if disposition_mode == "bayesian":
                working_ddx.sort(
                    key=lambda row: (
                        -(row["posterior"] if row["posterior"] is not None else -1.0),
                        0 if row["is_time_critical"] else 1,
                        -len(row["specific_factors"]),
                        -len(row["scoring_factors"]),
                        row["condition"],
                    )
                )

    open_hpi_slots = compute_open_hpi_slots(
        state.get("clinical_checklist"),
        pack=active_pack,
    )

    time_critical_open = bool(triggered_time_critical) and any(
        any(
            cond in triggered_time_critical
            and gap["factor"] in ontology.specific_factors_for(cond)
            for cond in gap["conditions"]
        )
        for gap in kg_gaps
    )

    awaiting_closing = bool(state.get("awaiting_closing_symptoms"))
    has_non_default = any(
        row["condition"] != active_pack.default_condition for row in working_ddx
    )
    if questions_remaining == 0 or awaiting_closing:
        consultation_phase = "conclusion"
    elif has_non_default or questions_asked >= 2:
        consultation_phase = "diagnostic_validation"
    else:
        consultation_phase = "intake"

    cond_by_cf = {c.casefold(): c for c in ontology.conditions}
    llm_opened_list: list[str] = []
    for raw_cond in state.get("opened_neighborhoods") or ():
        canon_cond = cond_by_cf.get(str(raw_cond or "").strip().casefold())
        if canon_cond and canon_cond not in llm_opened_list:
            llm_opened_list.append(canon_cond)
    llm_opened_set = set(llm_opened_list)

    confirmed_set = set(confirmed_factors)
    denied_set = set(denied_factors)

    ordered_opened_names: list[str] = []
    for row in working_ddx:
        cond = str(row["condition"])
        if cond not in ordered_opened_names:
            ordered_opened_names.append(cond)
    for cond in _order_conditions(
        [c for c in confirm_against_conditions if c not in ordered_opened_names],
        time_critical=time_critical_set,
        ontology=ontology,
        sort_mode=resolved_sort_mode,
    ):
        ordered_opened_names.append(cond)
    for cond in _order_conditions(
        [c for c in llm_opened_list if c not in ordered_opened_names],
        time_critical=time_critical_set,
        ontology=ontology,
        sort_mode=resolved_sort_mode,
    ):
        ordered_opened_names.append(cond)
    if resolved_sort_mode == "alphabetical":
        ordered_opened_names.sort(key=lambda c: c.casefold())

    opened_conditions: list[dict[str, Any]] = []
    for cond in ordered_opened_names:
        opened_via: list[str] = []
        if cond in ddx_conditions:
            opened_via.append("scoring")
        if cond in confirm_against_conditions:
            opened_via.append("confirm_against")
        if cond in llm_opened_set:
            opened_via.append("llm")
        cond_factors = set(ontology.factors_by_condition.get(cond, ()))
        opened_conditions.append(
            {
                "condition": cond,
                "is_time_critical": cond in time_critical_set,
                "opened_via": opened_via,
                "confirmed_count": sum(1 for f in confirmed_set if f in cond_factors),
                "denied_count": sum(1 for f in denied_set if f in cond_factors),
            }
        )

    opened_name_set = set(ordered_opened_names)
    unopened_names = _order_conditions(
        [c for c in ontology.conditions if c not in opened_name_set],
        time_critical=time_critical_set,
        ontology=ontology,
        sort_mode=resolved_sort_mode,
    )
    unopened_conditions: list[dict[str, Any]] = []
    for cond in unopened_names:
        cond_factors = set(ontology.factors_by_condition.get(cond, ()))
        unopened_conditions.append(
            {
                "condition": cond,
                "is_time_critical": cond in time_critical_set,
                "denied_count": sum(1 for f in denied_set if f in cond_factors),
            }
        )

    return {
        "sort_mode": resolved_sort_mode,
        "budget": budget,
        "consultation_phase": consultation_phase,
        "confirmed_factors": confirmed_factors,
        "denied_factors": denied_factors,
        "unknown_factors": unknown_factors,
        "working_ddx": working_ddx,
        "opened_conditions": opened_conditions,
        "unopened_conditions": unopened_conditions,
        "kg_gaps": kg_gaps,
        "open_hpi_slots": open_hpi_slots,
        "time_critical_open": time_critical_open,
        "bundling_allowed": _effective_bundling_allowed(state),
        "bayesian_context": resolved_bayesian_context,
    }
