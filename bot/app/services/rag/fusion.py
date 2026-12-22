"""Merge factor matching and chunk seeds for graph traversal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.schemas import ChecklistItem, ChecklistItemDump, ChunkMatch
from app.services.amie_kg.kg_board import (
    affirmed_factor_names,
    build_factor_matches_from_state,
)
from app.services.graphrag.factor_utils import normalize_factor_states
from app.services.graphrag.schemas import FactorMatch, GraphTraversalTrace


@dataclass
class TraversalSeeds:
    factor_matches: list[FactorMatch] = field(default_factory=list)
    chunk_matches: list[ChunkMatch] = field(default_factory=list)

    @property
    def matched_factor_names(self) -> list[str]:
        return affirmed_factor_names(self.factor_matches)

    @property
    def chunk_ids(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for m in self.chunk_matches:
            if m.chunk_id not in seen:
                seen.add(m.chunk_id)
                out.append(m.chunk_id)
        return out

    def chunk_ids_in_trace(self, trace: GraphTraversalTrace) -> list[str]:
        ids = list(self.chunk_ids)
        for step in trace.steps:
            if step.chunk_id and step.chunk_id not in ids:
                ids.append(step.chunk_id)
        for node in trace.nodes:
            if node.label == "Chunk":
                cid = str(node.properties.get("chunk_id") or node.name)
                if cid and cid not in ids:
                    ids.append(cid)
        return ids


def build_disposition_seeds(
    *,
    factor_states: Mapping[str, str] | None = None,
    matched_factors: Sequence[str] | None = None,
    checklist: Sequence[ChecklistItem | ChecklistItemDump] | None = None,
    chunk_matches: list[ChunkMatch] | None = None,
) -> tuple[TraversalSeeds, dict[str, str], list[FactorMatch]]:
    """Session disposition: build ``FactorMatch`` seeds directly from verified states + chunks.

    Does not run regex rematching over historical checklist text.
    """
    filled = normalize_factor_states(
        factor_states,
        matched_factors=matched_factors,
        checklist=checklist,
    )
    synth = build_factor_matches_from_state(checklist or [], filled)
    seeds = TraversalSeeds(
        factor_matches=synth,
        chunk_matches=list(chunk_matches or []),
    )
    return seeds, filled, list(synth)
