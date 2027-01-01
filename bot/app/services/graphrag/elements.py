"""Serialize graph nodes and relationships into Cytoscape-ready JSON models."""

from __future__ import annotations

import re
from typing import Any

from app.services.graphrag.schemas import GraphEdge, GraphNode, GraphNodeLabel

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9]")


def safe_element_id(element_id: str) -> str:
    """Return a Cytoscape-safe element id matching the shared presentation schema."""
    return f"n_{_SAFE_ID_RE.sub('_', str(element_id))}"


def _serialize_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "toNumber"):
        return value.toNumber()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def serialize_properties(props: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (props or {}).items():
        out[key] = _serialize_value(value)
    return out


def primary_label(labels: list[str]) -> GraphNodeLabel:
    if "Condition" in labels:
        return "Condition"
    if "Chunk" in labels:
        return "Chunk"
    if "Factor" in labels:
        return "Factor"
    return labels[0] if labels else "Factor"  # type: ignore[return-value]


def node_display_name(props: dict[str, Any], label: str) -> str:
    return str(props.get("name") or props.get("chunk_id") or label)


def node_from_record(
    *,
    element_id: str,
    labels: list[str],
    properties: dict[str, Any],
) -> GraphNode:
    label = primary_label(labels)
    return GraphNode(
        id=safe_element_id(element_id),
        elementId=element_id,
        label=label,
        name=node_display_name(properties, label),
        properties=serialize_properties(properties),
    )


def edge_from_record(
    *,
    element_id: str,
    rel_type: str,
    start_element_id: str,
    end_element_id: str,
    properties: dict[str, Any] | None = None,
) -> GraphEdge:
    return GraphEdge(
        id=safe_element_id(element_id),
        elementId=element_id,
        type=rel_type,
        source=safe_element_id(start_element_id),
        target=safe_element_id(end_element_id),
        sourceElementId=start_element_id,
        targetElementId=end_element_id,
        properties=serialize_properties(properties),
    )


def merge_citations(existing: Any, incoming: Any) -> list[dict[str, Any]]:
    """Merge citation lists, deduplicating by ``(chunk_id, condition, relationship)``."""
    out: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], int] = {}
    for source in (existing, incoming):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("chunk_id") or "").strip(),
                str(item.get("condition") or "").strip(),
                str(item.get("relationship") or "").strip(),
            )
            if key in seen:
                idx = seen[key]
                merged = dict(out[idx])
                for k, v in item.items():
                    if v not in (None, "") and merged.get(k) in (None, ""):
                        merged[k] = v
                out[idx] = merged
            else:
                seen[key] = len(out)
                out.append(dict(item))
    return out


def _merge_properties(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, Any]:
    if not existing:
        out = dict(incoming)
        if "citations" in out:
            out["citations"] = merge_citations([], out["citations"])
        return out
    out = dict(existing)
    for key, value in incoming.items():
        if key == "citations":
            out["citations"] = merge_citations(out.get("citations"), value)
        else:
            out[key] = value
    return out


def merge_elements(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
) -> tuple[list[GraphNode], list[GraphEdge]]:
    node_map: dict[str, GraphNode] = {}
    edge_map: dict[str, GraphEdge] = {}
    for node in nodes:
        prior = node_map.get(node.id)
        if prior is None:
            props = _merge_properties({}, node.properties)
            node_map[node.id] = (
                node.model_copy(update={"properties": props})
                if props != node.properties
                else node
            )
        else:
            merged_props = _merge_properties(prior.properties, node.properties)
            node_map[node.id] = prior.model_copy(update={"properties": merged_props})
    for edge in edges:
        prior = edge_map.get(edge.id)
        if prior is None:
            props = _merge_properties({}, edge.properties)
            edge_map[edge.id] = (
                edge.model_copy(update={"properties": props})
                if props != edge.properties
                else edge
            )
        else:
            merged_props = _merge_properties(prior.properties, edge.properties)
            edge_map[edge.id] = prior.model_copy(update={"properties": merged_props})
    return list(node_map.values()), list(edge_map.values())
