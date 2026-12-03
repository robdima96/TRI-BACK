"""Provenance extraction helpers for ``route`` trace and wording checks."""

from __future__ import annotations

from app.services.agentic_graph_rag.json_utils import _first_json_object
from app.services.agentic_graph_rag.schemas import AgentTrace

__all__ = [
    "_explored_factors",
    "_first_json_object",
    "_observed_and_denied",
    "_path_lines",
]

_PATH_TOOLS = frozenset({"get_factor_paths", "get_condition_evidence"})


def _observed_and_denied(
    factor_states: dict[str, str] | None,
    matched_factors: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Partition recorded factor polarities into unique observed and denied lists."""
    states = factor_states or {}
    denied = [name for name, polarity in states.items() if polarity == "denied"]
    denied_key = {name.casefold() for name in denied}
    observed: list[str] = []
    seen: set[str] = set()

    def add(name: str) -> None:
        key = name.casefold()
        if not name or key in denied_key or key in seen:
            return
        seen.add(key)
        observed.append(name)

    for name, polarity in states.items():
        if polarity == "affirmed":
            add(str(name))
    for name in matched_factors or []:
        add(str(name))
    return observed, denied


def _explored_factors(
    trace: AgentTrace,
    *,
    observed: list[str],
    denied: list[str],
) -> list[str]:
    """Return ontology factors inspected via path/evidence tools that remain unrecorded."""
    skip = {name.casefold() for name in (*observed, *denied)}
    explored: list[str] = []
    seen: set[str] = set()
    for step in trace.steps:
        result = step.result
        if result is None or result.name not in _PATH_TOOLS:
            continue
        for factor in result.factors:
            key = factor.casefold()
            if key in skip or key in seen:
                continue
            seen.add(key)
            explored.append(factor)
    return explored


def _path_lines(trace: AgentTrace) -> list[str]:
    """Collect unique graph path strings returned across tool observations in ``trace``."""
    lines: list[str] = []
    seen: set[str] = set()
    for step in trace.steps:
        result = step.result
        if result is None:
            continue
        paths = result.data.get("paths") if isinstance(result.data, dict) else None
        for row in paths or []:
            if not isinstance(row, dict):
                continue
            text = str(row.get("path") or "").strip()
            if text and text not in seen:
                seen.add(text)
                lines.append(text)
    return lines
