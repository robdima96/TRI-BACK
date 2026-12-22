"""Shared KG factor canonicalization and polarity-map normalization helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from app.schemas import ChecklistItem
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
    FACTOR_STATE_UNKNOWN,
)

if TYPE_CHECKING:
    from app.services.graphrag.ontology import RedFlagOntology

VALID_FACTOR_POLARITIES: frozenset[str] = frozenset(
    {FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED, FACTOR_STATE_UNKNOWN}
)


def canonicalize_factor(
    name: str,
    ontology: RedFlagOntology | None = None,
    *,
    canonical_by_cf: Mapping[str, str] | None = None,
    strict: bool = False,
) -> str:
    """Resolve ``name`` to its canonical ontology factor label (or cleaned input)."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if ontology is not None:
        spec = ontology.get_factor_question_spec(cleaned)
        if spec is not None:
            return spec.factor
    lookup = canonical_by_cf
    if lookup is None and ontology is not None:
        lookup = {f.casefold(): f for f in ontology.all_factors}
    if lookup:
        matched = lookup.get(cleaned.casefold())
        if matched is not None:
            return matched
        if strict:
            return ""
    return cleaned


def normalize_factor_states(
    raw_states: Mapping[str, Any] | None,
    ontology: RedFlagOntology | None = None,
    *,
    canonical_by_cf: Mapping[str, str] | None = None,
    matched_factors: Sequence[str] | None = None,
    checklist: Sequence[ChecklistItem | Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    """Normalize polarity map to canonical factor names, optionally backfilling affirmed seeds."""
    lookup = canonical_by_cf
    if lookup is None and ontology is not None:
        lookup = {f.casefold(): f for f in ontology.all_factors}

    out: dict[str, str] = {}
    seen_cf: set[str] = set()
    for raw_name, raw_pol in (raw_states or {}).items():
        pol = str(raw_pol or "").strip().casefold()
        if pol not in VALID_FACTOR_POLARITIES:
            continue
        canonical = canonicalize_factor(
            str(raw_name or ""),
            ontology,
            canonical_by_cf=lookup,
        )
        if not canonical:
            continue
        out[canonical] = pol
        seen_cf.add(canonical.casefold())

    for raw_name in matched_factors or ():
        canonical = canonicalize_factor(
            str(raw_name or ""),
            ontology,
            canonical_by_cf=lookup,
        )
        if canonical and canonical.casefold() not in seen_cf:
            out[canonical] = FACTOR_STATE_AFFIRMED
            seen_cf.add(canonical.casefold())

    for row in checklist or ():
        kg_raw = (
            row.kg_factors
            if isinstance(row, ChecklistItem)
            else str(row.get("kg_factors") or "")
        )
        if not kg_raw.strip():
            continue
        for part in kg_raw.split(";"):
            canonical = canonicalize_factor(
                part,
                ontology,
                canonical_by_cf=lookup,
            )
            if canonical and canonical.casefold() not in seen_cf:
                out[canonical] = FACTOR_STATE_AFFIRMED
                seen_cf.add(canonical.casefold())

    return out


__all__ = [
    "VALID_FACTOR_POLARITIES",
    "canonicalize_factor",
    "normalize_factor_states",
]
