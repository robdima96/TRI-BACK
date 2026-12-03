"""Read-only checklist chart for the wording model.

Encoder and enricher still own the working chart. This packet is prompt text.
It does not choose the next question, and it does not include condition
scores, posteriors, or question-value numbers. That stays true when the
disposition mode is bayesian.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from app.orchestrator.relevance_ranker import (
    conditions_for_factor,
    eligible_neighbour_factors,
    has_unasked_mechanical_confirmation,
    has_unknown_time_critical,
    touched_time_critical_conditions,
)
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
)
from app.triage_profiles import (
    TriageProfile,
    get_triage_profile,
    load_ontology_for_profile,
    profile_from_state,
)

_POLARITIES = (FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED, FACTOR_STATE_UNKNOWN)

# Short chart labels. symptom_anchor has its own line.
_OPEN_SLOT_LABEL: dict[str, str] = {
    "age": "age",
    "sex": "sex",
    "comorbidities": "comorbidities",
    "symptom_quality": "quality",
    "symptom_severity": "severity",
    "symptom_duration": "duration",
    "provocative": "provocative",
    "palliative": "palliative",
}


def format_checklist_notes(
    *,
    coverage: Mapping[str, Any] | None = None,
    factor_states: Mapping[str, str] | None = None,
    last_asked_slot: str | None = None,
    asked_factor: str | None = None,
    asked_factors: Iterable[str] | None = None,
    matched_factors: Iterable[str] | None = None,
    profile: TriageProfile | None = None,
    ontology: Any | None = None,
    clinical_checklist: Iterable[Mapping[str, Any]] | None = None,
    disposition_mode: str | None = None,
    require_confirmed_gliner: bool = False,
) -> str:
    """Compact chart: readiness, open floor, recorded facts, factor polarity, gaps."""
    from app.config import _normalize_disposition_mode, settings

    chart = coverage or {}
    states = {
        str(name): str(polarity)
        for name, polarity in (factor_states or {}).items()
        if str(polarity) in _POLARITIES
    }
    active_profile = profile or get_triage_profile()
    ont = ontology or load_ontology_for_profile(active_profile)
    mode = _normalize_disposition_mode(
        str(disposition_mode or settings.disposition_mode)
    )
    lines: list[str] = [
        "coverage.ready_for_disposition: "
        + ("true" if chart.get("ready_for_disposition") else "false"),
        "symptom_anchor: " + ("open" if _anchor_open(chart) else "satisfied"),
    ]
    lines.extend(_open_slot_lines(chart))
    if clinical_checklist:
        lines.extend(
            _recorded_slot_lines(
                clinical_checklist,
                require_confirmed_gliner=require_confirmed_gliner,
                ontology=ont,
            )
        )
    asked_slot = (last_asked_slot or "").strip()
    if asked_slot:
        lines.append(f"last asked slot: {_slot_label(asked_slot)}")
    factor = (asked_factor or "").strip()
    factor_list = [str(f).strip() for f in (asked_factors or ()) if str(f or "").strip()]
    if len(factor_list) > 1:
        lines.append(f"last asked factors: {', '.join(factor_list)}")
    elif factor:
        lines.append(f"last asked factor: {factor}")
    lines.extend(_recorded_factor_lines(states))
    lines.extend(
        _high_priority_gap_lines(
            states,
            matched_factors=matched_factors,
            profile=active_profile,
            ontology=ont,
        )
    )
    neighbourhood_open = has_unknown_time_critical(
        states,
        matched_factors=matched_factors,
        ontology=ont,
        profile=active_profile,
    )
    lines.append(
        "high-priority neighbourhood: " + ("open" if neighbourhood_open else "closed")
    )
    mechanical_open = (mode != "bayesian") and has_unasked_mechanical_confirmation(
        states,
        matched_factors=matched_factors,
        ontology=ont,
        profile=active_profile,
    )
    lines.append(
        "mechanical confirmation: " + ("open" if mechanical_open else "closed")
    )
    return "\n".join(lines)


def attach_checklist_notes(state: dict[str, Any]) -> str:
    """Rebuild ``checklist_notes`` from the live chart. Ignore any stored packet."""
    packet = format_checklist_notes(
        coverage=state.get("coverage") if isinstance(state.get("coverage"), dict) else {},
        factor_states=state.get("factor_states") if isinstance(state.get("factor_states"), dict) else {},
        last_asked_slot=state.get("last_asked_slot"),
        asked_factor=state.get("asked_factor"),
        asked_factors=state.get("asked_factors"),
        matched_factors=state.get("matched_factors"),
        profile=profile_from_state(state),
        clinical_checklist=state.get("clinical_checklist") if isinstance(state.get("clinical_checklist"), list) else None,
        disposition_mode=state.get("disposition_mode"),
        require_confirmed_gliner=bool(state.get("enricher_ran")),
    )
    state["checklist_notes"] = packet
    return packet


def notes_prompt_block(packet: str | None) -> str:
    """Read-only chart prompt block when non-empty."""
    text = (packet or "").strip()
    if not text:
        return ""
    return (
        "Chart notes (read-only). These notes do not select the next question "
        "and do not change the disposition brief.\n"
        f"{text}\n\n"
    )


def notes_for_grounding(packet: str | None) -> str | None:
    """Chart text that may ground a factor or condition name."""
    text = (packet or "").strip()
    if not text:
        return None
    return text


def _anchor_open(coverage: Mapping[str, Any]) -> bool:
    instances = coverage.get("symptom_instances") or []
    if not instances:
        return True
    return any(
        isinstance(row, Mapping) and row.get("slot") == "symptom_anchor"
        for row in coverage.get("missing_slots") or []
    )


def _slot_label(slot: str) -> str:
    if slot == "symptom_anchor":
        return "symptom_anchor"
    return _OPEN_SLOT_LABEL.get(slot, slot)


def _open_slot_lines(coverage: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for row in coverage.get("missing_slots") or []:
        if not isinstance(row, Mapping):
            continue
        slot = row.get("slot")
        if not isinstance(slot, str) or slot not in _OPEN_SLOT_LABEL:
            continue
        label = _OPEN_SLOT_LABEL[slot]
        if label in seen:
            continue
        seen.add(label)
        lines.append(f"open slot: {label}")
    return lines


_RECORDED_KIND_LABELS: tuple[tuple[str, str, str], ...] = (
    ("demographic", "age", "age"),
    ("demographic", "sex", "sex"),
    ("comorbidity", "comorbidity", "comorbidities"),
    ("duration", "duration", "duration"),
    ("severity", "symptom_severity", "severity"),
    ("symptom_quality", "symptom_quality", "quality"),
    ("provocative", "provocative", "provocative"),
    ("palliative", "palliative", "palliative"),
)

_GLINER_RECORDED_LABELS: dict[str, str] = {
    "symptom duration": "duration",
    "symptom severity": "severity",
    "symptom quality": "quality",
    "symptom provocative factor": "provocative",
    "symptom palliative factor": "palliative",
}


def _sanitize_recorded_text(raw: str, ontology: Any) -> str:
    import re

    cleaned = raw.replace("{", "").replace("}", "").strip()
    if not cleaned:
        return ""
    for abbrev in ("AAA", "CES", "DVT"):
        cleaned = re.sub(rf"\b{abbrev}\b", "", cleaned, flags=re.I).strip()
    for cond in getattr(ontology, "conditions", ()) or ():
        if cond and re.search(rf"(?<!\w){re.escape(str(cond))}(?!\w)", cleaned, re.I):
            return ""
    cleaned = " ".join(cleaned.split())
    return cleaned[:120]


def _recorded_slot_lines(
    checklist: Iterable[Mapping[str, Any]],
    *,
    require_confirmed_gliner: bool = False,
    ontology: Any = None,
) -> list[str]:
    by_label: dict[str, list[str]] = {}
    for row in checklist:
        if not isinstance(row, Mapping):
            continue
        kind = str(row.get("kind") or "").strip()
        label = str(row.get("label") or "").strip().casefold()
        source = str(row.get("source") or "").strip()
        raw_text = str(row.get("text") or "").strip()
        if not raw_text:
            continue
        slot_tag: str | None = None
        for k_want, l_want, tag in _RECORDED_KIND_LABELS:
            if kind == k_want and label == l_want.casefold():
                slot_tag = tag
                break
        if slot_tag is None and kind == "ner_entity" and label in _GLINER_RECORDED_LABELS:
            if require_confirmed_gliner and source == "gliner" and not bool(row.get("confirmed")):
                continue
            slot_tag = _GLINER_RECORDED_LABELS[label]
        if slot_tag is None:
            continue
        safe = _sanitize_recorded_text(raw_text, ontology)
        if not safe:
            continue
        bucket = by_label.setdefault(slot_tag, [])
        if safe.casefold() not in {x.casefold() for x in bucket}:
            bucket.append(safe)

    lines: list[str] = []
    for _, _, tag in _RECORDED_KIND_LABELS:
        vals = by_label.get(tag)
        if vals:
            lines.append(f"recorded {tag}: {'; '.join(vals[:2])}")
    return lines


def _recorded_factor_lines(factor_states: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    for polarity in _POLARITIES:
        names = sorted(
            (name for name, recorded in factor_states.items() if recorded == polarity),
            key=str.casefold,
        )
        lines.extend(f"{polarity}: {name}" for name in names)
    return lines


def _high_priority_gap_lines(
    factor_states: Mapping[str, str],
    *,
    matched_factors: Iterable[str] | None,
    profile: TriageProfile,
    ontology: Any,
) -> list[str]:
    """Unrecorded askable factors in a touched time-critical neighbourhood."""
    states = dict(factor_states)
    touched_critical = touched_time_critical_conditions(
        states,
        matched_factors=matched_factors,
        ontology=ontology,
        profile=profile,
    )
    if not touched_critical:
        return []
    recorded = {name.casefold() for name in states}
    gaps: list[str] = []
    for factor in eligible_neighbour_factors(
        states,
        matched_factors=matched_factors,
        ontology=ontology,
    ):
        if factor.casefold() in recorded:
            continue
        conditions = conditions_for_factor(factor, ontology)
        if any(name in touched_critical for name in conditions):
            gaps.append(factor)
    return [f"unknown: {name}" for name in gaps]
