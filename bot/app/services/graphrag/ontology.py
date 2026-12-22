"""Grounded clinical ontology derived from a domain pack's ground-truth CSVs.

Defines what exists in the graph: concrete conditions, factors, mediators
(conceptual gateways), and relation vocabulary. Rendering the ontology card
straight from the ground truth keeps the reasoner's vocabulary in sync with the
graph and stops it from reasoning over conditions or factors that are not real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from app.services.graphrag.condition_ranker import is_scoring_relationship
from app.services.graphrag.csv_rows import (
    ChunkRow,
    FactorRow,
    load_chunks,
    load_factor_sheet,
    load_inventory_factors,
)
from app.services.graphrag.pack_paths import (
    DEFAULT_CSV_PATH,
    DEFAULT_FACTORS_PATH,
    DEFAULT_INVENTORY_PATH,
)

if TYPE_CHECKING:
    from app.domains.base import DomainPack


@dataclass(frozen=True)
class FactorQuestionSpec:
    """Node properties for one Factor from the v4+ factors CSV."""

    factor: str
    askable: bool
    intent: str
    fallback: str
    synonyms: tuple[str, ...]

    @classmethod
    def from_row(cls, row: FactorRow) -> FactorQuestionSpec:
        return cls(
            factor=row.source_nodes,
            askable=row.askable,
            intent=row.intent,
            fallback=row.fallback,
            synonyms=row.synonyms,
        )


@dataclass(frozen=True)
class RedFlagOntology:
    """Structural summary of a domain knowledge graph (conditions, factors, gateways)."""

    graph_version: str
    conditions: tuple[str, ...]
    factors_by_condition: dict[str, tuple[str, ...]]
    mediators: tuple[str, ...]
    relations: tuple[str, ...]
    all_factors: tuple[str, ...] = field(default_factory=tuple)
    is_specific_by_factor: dict[str, bool] = field(default_factory=dict)
    factor_specs: dict[str, FactorQuestionSpec] = field(default_factory=dict)
    scoring_factors_by_condition: dict[str, tuple[str, ...]] = field(default_factory=dict)
    specific_factors_by_condition: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def scoring_factors_for(self, condition: str) -> tuple[str, ...]:
        if self.scoring_factors_by_condition:
            return self.scoring_factors_by_condition.get(condition, ())
        return self.factors_by_condition.get(condition, ())

    def specific_factors_for(self, condition: str) -> tuple[str, ...]:
        if self.specific_factors_by_condition:
            return self.specific_factors_by_condition.get(condition, ())
        return tuple(
            f
            for f in self.factors_by_condition.get(condition, ())
            if self.factor_is_specific(f)
        )

    def condition_set(self) -> set[str]:
        return set(self.conditions)

    def factor_set(self) -> set[str]:
        return set(self.all_factors)

    def factor_is_specific(self, factor: str) -> bool:
        spec = self._spec_for(factor)
        key = spec.factor if spec else factor
        return bool(self.is_specific_by_factor.get(key, False))

    def _spec_for(self, factor: str) -> FactorQuestionSpec | None:
        if factor in self.factor_specs:
            return self.factor_specs[factor]
        want = factor.casefold().strip()
        for name, spec in self.factor_specs.items():
            if name.casefold() == want:
                return spec
        return None

    def get_factor_question_spec(self, factor: str) -> FactorQuestionSpec | None:
        return self._spec_for(factor)


def _dedupe_preserve(values: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        key = v.casefold().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(v.strip())
    return tuple(out)


@lru_cache(maxsize=8)
def _load_ontology(
    csv_path: str,
    factors_path: str,
    inventory_path: str,
    graph_version: str,
) -> RedFlagOntology:
    rows: list[ChunkRow] = load_chunks(Path(csv_path))
    inventory = load_inventory_factors(Path(inventory_path))
    factor_rows = load_factor_sheet(Path(factors_path), inventory)

    conditions: list[str] = []
    factors_by_condition: dict[str, list[str]] = {}
    mediators: list[str] = []
    relations: list[str] = []
    all_factors: list[str] = []
    is_specific_by_factor: dict[str, bool] = {}
    scoring_factors_by_condition: dict[str, list[str]] = {}
    specific_factors_by_condition: dict[str, list[str]] = {}

    for row in rows:
        condition = row.parent_id.strip()
        factor = row.source_nodes.strip()
        if condition:
            conditions.append(condition)
            factors_by_condition.setdefault(condition, [])
            if factor:
                factors_by_condition[condition].append(factor)
        if condition and factor and is_scoring_relationship(row.edges):
            scoring_factors_by_condition.setdefault(condition, []).append(factor)
            if row.is_specific:
                specific_factors_by_condition.setdefault(condition, []).append(factor)
        if factor:
            all_factors.append(factor)
            if row.is_specific:
                is_specific_by_factor[factor] = True
            else:
                is_specific_by_factor.setdefault(factor, False)
        if row.edges.strip():
            relations.append(row.edges.strip().upper().replace(" ", "_"))
        # Mediators are the "path" nodes on mediated / both rows: the conceptual
        # gateways through which background risk factors reach a condition.
        if row.path_type in {"mediated", "both"} and row.path and row.path != "-":
            mediators.append(row.path.strip())

    specs = {fr.source_nodes: FactorQuestionSpec.from_row(fr) for fr in factor_rows}

    return RedFlagOntology(
        graph_version=graph_version,
        conditions=_dedupe_preserve(conditions),
        factors_by_condition={
            cond: _dedupe_preserve(facs) for cond, facs in factors_by_condition.items()
        },
        mediators=_dedupe_preserve(mediators),
        relations=_dedupe_preserve(relations),
        all_factors=_dedupe_preserve(all_factors),
        is_specific_by_factor=is_specific_by_factor,
        factor_specs=specs,
        scoring_factors_by_condition={
            cond: _dedupe_preserve(facs)
            for cond, facs in scoring_factors_by_condition.items()
        },
        specific_factors_by_condition={
            cond: _dedupe_preserve(facs)
            for cond, facs in specific_factors_by_condition.items()
        },
    )


def load_ontology(
    csv_path: Path | None = None,
    graph_version: str | None = None,
    *,
    factors_path: Path | None = None,
    inventory_path: Path | None = None,
) -> RedFlagOntology:
    """Load (and cache) the structural ontology from the ground-truth CSVs."""
    edges = csv_path or DEFAULT_CSV_PATH
    factors = factors_path or DEFAULT_FACTORS_PATH
    inventory = inventory_path or DEFAULT_INVENTORY_PATH
    version = (graph_version or "").strip() or edges.stem
    return _load_ontology(
        str(edges.resolve()),
        str(factors.resolve()),
        str(inventory.resolve()),
        version,
    )


def get_factor_question_spec(
    factor: str,
    ontology: RedFlagOntology | None = None,
) -> FactorQuestionSpec | None:
    """Return askable/intent/fallback/synonyms for ``factor``, or None if unknown."""
    ont = ontology or load_ontology()
    return ont.get_factor_question_spec(factor)


def factor_is_specific(factor: str, ontology: RedFlagOntology | None = None) -> bool:
    ont = ontology or load_ontology()
    return ont.factor_is_specific(factor)


def render_ontology_card(
    ontology: RedFlagOntology | None = None,
    *,
    conditions_note: str = "",
    pack: DomainPack | None = None,
    sort_mode: str = "heuristic",
) -> str:
    """Render a compact, grounded ontology card for the reasoning prompt."""
    ont = ontology or load_ontology()
    note = (conditions_note or "").strip()
    if not note and pack is not None:
        note = (pack.ontology_conditions_note or "").strip()
    alpha = (sort_mode or "").strip().lower() == "alphabetical"
    ordered_conditions = (
        sorted(ont.conditions, key=str.casefold) if alpha else list(ont.conditions)
    )

    lines: list[str] = []
    lines.append(f"GRAPH VERSION: {ont.graph_version}")
    lines.append("")
    if note:
        lines.append(f"CONDITIONS (only these may be named; {note}):")
    else:
        lines.append("CONDITIONS (only these may be named):")
    lines.append("  " + ", ".join(ordered_conditions))
    lines.append("")
    lines.append(
        "CONDITION -> CONTRIBUTING FACTORS (ground truth; select only unmarked "
        "askable factors in target_factors — entries marked '(derived/non-askable)' "
        "are inferred from HPI/history or act as conceptual mediators):"
    )
    for cond in ordered_conditions:
        raw_facs = ont.factors_by_condition.get(cond, ())
        facs = sorted(raw_facs, key=str.casefold) if alpha else list(raw_facs)
        if facs:
            rendered: list[str] = []
            for fac in facs:
                spec = ont.get_factor_question_spec(fac)
                if spec is not None and not spec.askable:
                    rendered.append(f"{fac} (derived/non-askable)")
                else:
                    rendered.append(fac)
            lines.append(f"  {cond}: " + ", ".join(rendered))
    lines.append("")
    if ont.mediators:
        lines.append(
            "CONCEPTUAL GATEWAYS (mediators linking background risk "
            "or loading patterns to a condition):"
        )
        lines.append("  " + ", ".join(ont.mediators))
        lines.append("")
    lines.append("RELATION VOCABULARY (edge types you may cite):")
    lines.append("  " + ", ".join(ont.relations))
    return "\n".join(lines)
