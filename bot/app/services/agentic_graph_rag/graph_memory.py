"""Compact graph memory for the disposition agent.

The knowledge graph is a read-only store. This board is what the agent sees
between tool calls: paths it actually retrieved, and which factors on an
inspected condition are on this chart versus only in the ontology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.services.agentic_graph_rag.schemas import GraphHop, ToolResult

_DRAW_ACTIONS = frozenset({"get_condition_evidence", "get_factor_paths"})


@dataclass
class GraphWorkingMemory:
    matched_factors: list[str]
    paths: list[dict[str, Any]] = field(default_factory=list)
    inspected: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def note_result(self, result: ToolResult) -> None:
        if not result.ok:
            return
        data = result.data or {}
        if result.name == "get_condition_evidence":
            condition = str(data.get("condition") or "").strip()
            if condition:
                self.inspected[condition] = {
                    "present_factors": _names(data.get("present_factors")),
                    "unmatched_graph_factors": _names(data.get("unmatched_graph_factors")),
                }
        for raw in data.get("paths") or []:
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("path") or "").strip()
            if not text or any(str(item.get("path") or "") == text for item in self.paths):
                continue
            self.paths.append(dict(raw))
            condition = str(raw.get("condition") or "").strip()
            factor = str(raw.get("factor") or "").strip()
            if result.name == "get_factor_paths" and condition and factor:
                slot = self.inspected.setdefault(
                    condition,
                    {"present_factors": [], "unmatched_graph_factors": []},
                )
                bucket = (
                    "present_factors"
                    if factor in set(self.matched_factors)
                    else "unmatched_graph_factors"
                )
                if factor not in slot[bucket]:
                    slot[bucket].append(factor)

    def render(self, *, last_action: str) -> str:
        lines = [
            f"Last tool: {last_action}.",
            "Working memory (the graph is a store you are walking, not a ranking):",
            "Matched factors on this chart: "
            + (", ".join(self.matched_factors) if self.matched_factors else "(none)"),
        ]
        if self.paths:
            lines.append("Retrieved paths:")
            for path in self.paths[:24]:
                chunk = str(path.get("chunk_id") or "").strip()
                suffix = f" [{chunk}]" if chunk else ""
                lines.append(f"- {path.get('path')}{suffix}")
        else:
            lines.append("Retrieved paths: (none yet)")
        if self.inspected:
            lines.append("Inspected conditions:")
            for name, info in self.inspected.items():
                present = ", ".join(info.get("present_factors") or []) or "none on this chart"
                missing = ", ".join(info.get("unmatched_graph_factors") or []) or "none"
                lines.append(
                    f"- {name}: present [{present}]; "
                    f"in the graph but not matched [{missing}]"
                )
        return "\n".join(lines)


def hop_from_result(
    *,
    step: int,
    thought: str | None,
    result: ToolResult,
) -> GraphHop:
    data = result.data or {}
    paths = [
        str(raw.get("path"))
        for raw in (data.get("paths") or [])
        if isinstance(raw, dict) and raw.get("path")
    ]
    if result.name == "list_touched_conditions":
        to_conditions = [
            str(row.get("condition"))
            for row in (data.get("touched_conditions") or [])
            if isinstance(row, dict) and row.get("condition")
        ]
        present = _names(data.get("matched_factors"))
    else:
        to_conditions = list(result.conditions)
        present = _names(data.get("present_factors"))
    return GraphHop(
        step=step,
        thought=thought,
        action=result.name,
        from_factors=list(result.factors),
        to_conditions=to_conditions,
        paths=paths,
        chunk_ids=list(result.chunk_ids),
        present_factors=present,
        unmatched_graph_factors=_names(data.get("unmatched_graph_factors")),
    )


def drawing_conditions(hops: list[GraphHop]) -> list[str]:
    """Visit order for Arm 3. Orientation lists are not a walk."""
    ordered: list[str] = []
    for hop in hops:
        if hop.action not in _DRAW_ACTIONS:
            continue
        for name in hop.to_conditions:
            if name and name not in ordered:
                ordered.append(name)
    return ordered


def retrieved_path_texts(hops: list[GraphHop]) -> list[str]:
    texts: list[str] = []
    for hop in hops:
        if hop.action not in _DRAW_ACTIONS:
            continue
        for text in hop.paths:
            if text and text not in texts:
                texts.append(text)
    return texts


def _names(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out
