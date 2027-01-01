"""Arm 3: Cytoscape payload builder with v6 citations, scope layers, and turn timeline.

Visual presentation (colors, sizing, Cytoscape stylesheet) lives in
``shared/tri_back_cytoscape/tri_back_cytoscape.js`` and is applied in the browser
via ``TriBackCy.prepareElements`` / ``TriBackCy.cytoscapeStyle``.
This module builds structural element data, hydrates legacy traces from the v6
knowledge pack when conversation history is supplied, and serializes Arm 3
graph payloads (including ``styleConfig``, ``hasOtherPaths``, and ``turnTimeline``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from tri_back_study_app.config import normalize_graph_style
from tri_back_study_app.graph.schemas import (
    ConditionTraversal,
    GraphEdge,
    GraphNode,
    GraphTraversalTrace,
    TraversalStep,
)
from tri_back_study_app.graph.v6_lookup import (
    citations_for_factor,
    edges_for_condition,
    edges_for_factor,
    merge_citations,
)

_VALID_FACTOR_POLARITIES = frozenset({"affirmed", "denied", "asked", "mediator"})


def parse_traversal_payload(raw: dict[str, Any] | None) -> GraphTraversalTrace | None:
    if not raw:
        return None
    try:
        return GraphTraversalTrace.model_validate(raw)
    except Exception:
        return None


def _synthetic_id(prefix: str, key: str) -> str:
    digest = hashlib.sha256(f"{prefix}:{key}".encode("utf-8")).hexdigest()[:12]
    return f"n_v6_{prefix}_{digest}"


def _normalize_scope(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    return "other" if val == "other" else "concluded"


def _normalize_factor_polarity(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in _VALID_FACTOR_POLARITIES:
        return val
    return "mediator"


def _coerce_turn_int(raw: Any, default: int | None = None) -> int | None:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(raw)
        if val >= 1:
            return val
    except (TypeError, ValueError):
        pass
    return default


def _append_unique(items: list[str], value: str) -> None:
    cleaned = (value or "").strip()
    if cleaned and cleaned not in items:
        items.append(cleaned)


def _normalize_neighborhood(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        fac = str(entry.get("factor") or "").strip()
        rel = str(entry.get("relationship") or "").strip()
        if not fac:
            continue
        key = (fac.casefold(), rel)
        if key in seen:
            continue
        seen.add(key)
        out.append({"factor": fac, "relationship": rel})
    out.sort(key=lambda item: (item["factor"].casefold(), item["relationship"]))
    return out


def _extract_intake_decide_thought(entry: Mapping[str, Any]) -> str:
    direct = str(entry.get("decide_thought") or "").strip()
    if direct:
        return direct
    agent_trace = entry.get("agent_trace")
    if isinstance(agent_trace, Mapping):
        nested = str(agent_trace.get("decide_thought") or "").strip()
        if nested:
            return nested
        for step in agent_trace.get("steps") or ():
            if isinstance(step, Mapping) and str(step.get("status") or "") == "decide":
                thought = str(step.get("thought") or "").strip()
                if thought:
                    return thought
    return ""


def _default_turn_caption(
    turn: int,
    recorded_factors: list[str],
    asked_factors: list[str],
) -> str:
    if turn == 1 and recorded_factors:
        return "Recorded initial symptoms and risk factors."
    if asked_factors:
        return f"Screened additional factors: {', '.join(asked_factors)}."
    if recorded_factors:
        return f"Updated findings: {', '.join(recorded_factors)}."
    return f"Exam turn {turn}."


def format_step_summary(step: TraversalStep) -> str:
    note = (step.note or "").strip()
    if step.action == "checklist_item" and step.checklist_item:
        return f"Checklist: {step.checklist_item.get('text', '')}"
    if step.action == "match_factor":
        if note:
            return note
        if step.factor:
            return f"Affirmed: {step.factor}"
    if step.action == "deny_factor":
        if note:
            return note
        if step.factor:
            return f"Asked and denied: {step.factor}"
    if step.action == "match_chunk" and step.chunk_id:
        return f"Evidence chunk: {step.chunk_id}"
    if step.action == "unmatched" and step.checklist_item:
        return f"No factor match: {step.checklist_item.get('text', '')}"
    if step.action in ("traverse_direct", "traverse_mediated"):
        if note:
            return note
        rel = step.relationship or "linked"
        if (
            step.mediator
            and step.action == "traverse_mediated"
            and step.factor != step.mediator
        ):
            return f"{step.factor} -[{rel}]-> {step.mediator} -> {step.condition}"
        return f"{step.factor} -[{rel}]-> {step.condition}"
    if step.action == "evidence_link":
        return note or f"Evidence linked to {step.condition or 'path'}"
    if step.action == "aggregate_conditions":
        return note or "Ranked candidate conditions"
    return note or step.action


def _step_payload(step: TraversalStep) -> dict[str, Any]:
    node_ids = [ref.id for ref in step.node_refs if ref.id]
    edge_ids = [ref.id for ref in step.edge_refs if ref.id]
    return {
        "step": step.step,
        "action": step.action,
        "summary": format_step_summary(step),
        "condition": step.condition,
        "factor": step.factor,
        "nodeIds": node_ids,
        "edgeIds": edge_ids,
    }


def build_cytoscape_elements(
    *,
    nodes: list,
    edges: list,
    highlight_node_ids: set[str] | None = None,
    highlight_edge_ids: set[str] | None = None,
    concluded_condition: str = "",
    hydrate_v6: bool = True,
) -> list[dict[str, Any]]:
    """Structural Cytoscape elements; visual styling is applied client-side."""
    highlight_nodes = highlight_node_ids or set()
    highlight_edges = highlight_edge_ids or set()
    elements: list[dict[str, Any]] = []

    node_by_id = {n.id: n for n in nodes}
    # Map factor node IDs -> connected Condition names (1-hop or via mediator).
    outgoing_by_src: dict[str, list[Any]] = {}
    for edge in edges:
        outgoing_by_src.setdefault(edge.source, []).append(edge)

    def _connected_conditions(node_id: str) -> list[str]:
        conds: list[str] = []
        for edge in outgoing_by_src.get(node_id, ()):
            tgt = node_by_id.get(edge.target)
            if tgt is None:
                continue
            if tgt.label == "Condition":
                _append_unique(conds, tgt.name)
            elif tgt.label == "Factor":
                for next_edge in outgoing_by_src.get(tgt.id, ()):
                    next_tgt = node_by_id.get(next_edge.target)
                    if next_tgt is not None and next_tgt.label == "Condition":
                        _append_unique(conds, next_tgt.name)
        return conds

    edge_citations_by_target: dict[str, list[dict[str, str]]] = {}

    # Precompute edge citations so Condition nodes without citations can inherit them.
    resolved_edge_citations: dict[str, list[dict[str, str]]] = {}
    for edge in edges:
        props = getattr(edge, "properties", None) or {}
        cits = merge_citations([], props.get("citations"))
        if not cits and hydrate_v6:
            src = node_by_id.get(edge.source)
            tgt = node_by_id.get(edge.target)
            if src is not None and tgt is not None:
                if src.label == "Factor" and tgt.label == "Condition":
                    cits = citations_for_factor(src.name, tgt.name)
                elif src.label == "Factor" and tgt.label == "Factor":
                    med_cf = tgt.name.strip().casefold()
                    rows = [
                        r["citation"]
                        for r in edges_for_factor(src.name)
                        if (r.get("mediator") or "").strip().casefold() == med_cf
                    ]
                    cits = merge_citations([], rows)
        resolved_edge_citations[edge.id] = cits
        if cits:
            edge_citations_by_target[edge.target] = merge_citations(
                edge_citations_by_target.get(edge.target), cits
            )

    for node in nodes:
        props = getattr(node, "properties", None) or {}
        scope = _normalize_scope(props.get("scope"))
        if node.label == "Factor":
            polarity = _normalize_factor_polarity(props.get("polarity"))
        else:
            polarity = ""

        cits = merge_citations([], props.get("citations"))
        if not cits and hydrate_v6:
            if node.label == "Factor":
                linked_conds = _connected_conditions(node.id)
                if linked_conds:
                    for cond_name in linked_conds:
                        cits = merge_citations(
                            cits, citations_for_factor(node.name, cond_name)
                        )
                elif concluded_condition and scope == "concluded":
                    cits = citations_for_factor(node.name, concluded_condition)
                if not cits:
                    cits = citations_for_factor(node.name)
            elif node.label == "Condition":
                cits = merge_citations([], edge_citations_by_target.get(node.id))

        first_turn = _coerce_turn_int(props.get("first_turn"), 1) or 1
        recorded_turn = _coerce_turn_int(props.get("recorded_turn"), None)
        asked_turn = _coerce_turn_int(props.get("asked_turn"), None)
        asked_in_exam = bool(props.get("asked_in_exam", False))
        turn_reason = str(props.get("turn_reason") or "").strip()

        node_data: dict[str, Any] = {
            "id": node.id,
            "label": node.name,
            "nodeType": node.label,
            "highlighted": node.id in highlight_nodes,
            "polarity": polarity,
            "scope": scope,
            "citations": cits,
            "firstTurn": first_turn,
            "recordedTurn": recorded_turn,
            "askedTurn": asked_turn,
            "askedInExam": asked_in_exam,
            "turnReason": turn_reason,
        }
        if node.label == "Condition" and scope == "other":
            neighborhood = _normalize_neighborhood(props.get("neighborhood"))
            if not neighborhood and hydrate_v6:
                neighborhood = _normalize_neighborhood(edges_for_condition(node.name))
            if neighborhood:
                node_data["neighborhood"] = neighborhood

        elements.append({"data": node_data})

    for edge in edges:
        rel = getattr(edge, "type", "") or ""
        props = getattr(edge, "properties", None) or {}
        scope = _normalize_scope(props.get("scope"))
        via_mediation = bool(props.get("via_mediation", False))
        mediator = str(props.get("mediator") or "").strip()
        elements.append(
            {
                "data": {
                    "id": edge.id,
                    "source": edge.source,
                    "target": edge.target,
                    "label": rel,
                    "edgeType": rel,
                    "highlighted": edge.id in highlight_edges,
                    "confirmAgainst": "yes" if rel == "CONFIRM_AGAINST" else "no",
                    "scope": scope,
                    "citations": resolved_edge_citations.get(edge.id, []),
                    "viaMediation": via_mediation,
                    "mediator": mediator,
                }
            }
        )
    return elements


def select_top_condition_traversal(
    trace: GraphTraversalTrace,
) -> ConditionTraversal | None:
    if not trace.condition_traversals:
        return None
    concluded = (trace.concluded_condition or "").strip()
    if concluded:
        for traversal in trace.condition_traversals:
            if traversal.condition == concluded:
                return traversal
        concluded_cf = concluded.casefold()
        for traversal in trace.condition_traversals:
            if traversal.condition.strip().casefold() == concluded_cf:
                return traversal
    return sorted(
        trace.condition_traversals,
        key=lambda t: (t.rank, -t.risk_score),
    )[0]


def _denied_factors(nodes: list) -> list[str]:
    return sorted(
        {
            n.name
            for n in nodes
            if n.label == "Factor"
            and str((n.properties or {}).get("polarity") or "").strip().lower()
            == "denied"
        }
    )


def _has_mediators(nodes: list) -> bool:
    return any(
        n.label == "Factor"
        and _normalize_factor_polarity((n.properties or {}).get("polarity"))
        == "mediator"
        for n in nodes
    )


def _normalize_turn_timeline(raw_timeline: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_timeline, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_timeline, start=1):
        if not isinstance(entry, Mapping):
            continue
        turn = _coerce_turn_int(entry.get("turn"), idx) or idx
        rec = entry.get("recordedFactors")
        if rec is None:
            rec = entry.get("recorded_factors")
        ask = entry.get("askedFactors")
        if ask is None:
            ask = entry.get("asked_factors")
        new_conds = entry.get("newConditions")
        if new_conds is None:
            new_conds = entry.get("new_conditions")
        caption = str(entry.get("caption") or "").strip()
        rec_list = [str(f).strip() for f in (rec or ()) if str(f).strip()]
        ask_list = [str(f).strip() for f in (ask or ()) if str(f).strip()]
        cond_list = [str(c).strip() for c in (new_conds or ()) if str(c).strip()]
        out.append(
            {
                "turn": turn,
                "recordedFactors": rec_list,
                "askedFactors": ask_list,
                "newConditions": cond_list,
                "caption": caption or _default_turn_caption(turn, rec_list, ask_list),
            }
        )
    out.sort(key=lambda item: item["turn"])
    return out


def _hydrate_legacy_context(
    *,
    concluded_condition: str,
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    intake_history: Sequence[Mapping[str, Any]] | None,
    extraction_history: Sequence[Mapping[str, Any]] | None,
    factor_states: Mapping[str, str] | None,
) -> tuple[list[GraphNode], list[GraphEdge], list[dict[str, Any]]]:
    """Enrich a legacy trace with 1-hop v6 ``scope="other"`` links and per-turn provenance."""
    concluded_cf = (concluded_condition or "").strip().casefold()

    # Preserve existing nodes/edges while indexing by ID and (label, name.casefold()).
    node_map: dict[str, GraphNode] = {}
    node_id_by_key: dict[tuple[str, str], str] = {}
    for node in nodes:
        props = dict(node.properties or {})
        props.setdefault("scope", "concluded")
        props["citations"] = merge_citations([], props.get("citations"))
        copy_node = node.model_copy(update={"properties": props})
        node_map[copy_node.id] = copy_node
        node_id_by_key[(copy_node.label, copy_node.name.strip().casefold())] = copy_node.id

    edge_map: dict[tuple[str, str, str], GraphEdge] = {}
    for edge in edges:
        props = dict(edge.properties or {})
        props.setdefault("scope", "concluded")
        props["citations"] = merge_citations([], props.get("citations"))
        copy_edge = edge.model_copy(update={"properties": props})
        edge_map[(copy_edge.source, copy_edge.target, copy_edge.type)] = copy_edge

    # Gather affirmed / denied from factor_states + existing Factor nodes.
    affirmed: list[str] = []
    denied: list[str] = []
    affirmed_cf: set[str] = set()
    denied_cf: set[str] = set()

    for raw_name, raw_pol in (factor_states or {}).items():
        name = str(raw_name or "").strip()
        pol = str(raw_pol or "").strip().lower()
        if not name or pol not in {"affirmed", "denied"}:
            continue
        cf = name.casefold()
        if pol == "affirmed" and cf not in affirmed_cf:
            affirmed_cf.add(cf)
            affirmed.append(name)
        elif pol == "denied" and cf not in denied_cf and cf not in affirmed_cf:
            denied_cf.add(cf)
            denied.append(name)

    for node in node_map.values():
        if node.label != "Factor":
            continue
        pol = _normalize_factor_polarity(node.properties.get("polarity"))
        cf = node.name.strip().casefold()
        if pol == "affirmed" and cf not in affirmed_cf:
            affirmed_cf.add(cf)
            affirmed.append(node.name)
        elif pol == "denied" and cf not in denied_cf and cf not in affirmed_cf:
            denied_cf.add(cf)
            denied.append(node.name)

    # Parse per-turn provenance from extraction_history & intake_history.
    recorded_turn_by_cf: dict[str, int] = {}
    asked_turn_by_cf: dict[str, int] = {}
    turn_reason_by_cf: dict[str, str] = {}
    all_asked_factors: list[str] = []
    all_asked_cf: set[str] = set()
    turn_recorded: dict[int, list[str]] = {}
    turn_asked: dict[int, list[str]] = {}
    turn_extract_thought: dict[int, str] = {}
    turn_decide_caption: dict[int, str] = {}
    seen_turns: set[int] = set()

    for idx, entry in enumerate(extraction_history or (), start=1):
        if not isinstance(entry, Mapping):
            continue
        turn_idx = _coerce_turn_int(entry.get("turn_index"), idx) or idx
        seen_turns.add(turn_idx)
        thought = str(entry.get("thought") or "").strip()
        if thought and turn_idx not in turn_extract_thought:
            turn_extract_thought[turn_idx] = thought
        for raw_acc in entry.get("accepted_factors") or ():
            if isinstance(raw_acc, Mapping):
                raw_fac = raw_acc.get("factor")
                state_val = str(raw_acc.get("state") or "").strip().lower()
            else:
                raw_fac = raw_acc
                state_val = ""
            if state_val and state_val not in {"affirmed", "denied"}:
                continue
            fac = str(raw_fac or "").strip()
            if not fac:
                continue
            cf = fac.casefold()
            if state_val == "affirmed" and cf not in affirmed_cf:
                affirmed_cf.add(cf)
                affirmed.append(fac)
            elif state_val == "denied" and cf not in denied_cf and cf not in affirmed_cf:
                denied_cf.add(cf)
                denied.append(fac)
            _append_unique(turn_recorded.setdefault(turn_idx, []), fac)
            prev_t = recorded_turn_by_cf.get(cf)
            if prev_t is None or turn_idx < prev_t:
                recorded_turn_by_cf[cf] = turn_idx

    for idx, entry in enumerate(intake_history or (), start=1):
        if not isinstance(entry, Mapping):
            continue
        turn_idx = _coerce_turn_int(entry.get("turn_index"), idx) or idx
        seen_turns.add(turn_idx)
        reason = _extract_intake_decide_thought(entry)
        if reason and turn_idx not in turn_decide_caption:
            turn_decide_caption[turn_idx] = reason
        for raw_fac in entry.get("asked_factors") or ():
            fac = str(raw_fac or "").strip()
            if not fac:
                continue
            cf = fac.casefold()
            if cf not in all_asked_cf:
                all_asked_cf.add(cf)
                all_asked_factors.append(fac)
            _append_unique(turn_asked.setdefault(turn_idx, []), fac)
            prev_t = asked_turn_by_cf.get(cf)
            if prev_t is None or turn_idx < prev_t:
                asked_turn_by_cf[cf] = turn_idx
            if reason and cf not in turn_reason_by_cf:
                turn_reason_by_cf[cf] = reason

    for src_name, imp_name in (
        ("Bilat neuro motor deficit", "Neuro motor deficit"),
        ("Bilat neuro sensory deficit", "Neuro sensory deficit"),
    ):
        src_cf = src_name.casefold()
        imp_cf = imp_name.casefold()
        if (
            imp_cf in affirmed_cf
            and imp_cf not in recorded_turn_by_cf
            and src_cf in recorded_turn_by_cf
        ):
            t_imp = recorded_turn_by_cf[src_cf]
            recorded_turn_by_cf[imp_cf] = t_imp
            _append_unique(turn_recorded.setdefault(t_imp, []), imp_name)
        if (
            src_cf in denied_cf
            and src_cf not in recorded_turn_by_cf
            and imp_cf in recorded_turn_by_cf
        ):
            t_rev = recorded_turn_by_cf[imp_cf]
            recorded_turn_by_cf[src_cf] = t_rev
            _append_unique(turn_recorded.setdefault(t_rev, []), src_name)

    max_seen_turn = max(seen_turns) if seen_turns else 1
    for fac in (*affirmed, *denied):
        cf = fac.casefold()
        if cf in recorded_turn_by_cf:
            continue
        ask_t = asked_turn_by_cf.get(cf)
        if isinstance(ask_t, int) and ask_t >= 1:
            fallback_t = min(max_seen_turn, ask_t + 1) if max_seen_turn > ask_t else ask_t
            recorded_turn_by_cf[cf] = fallback_t
            _append_unique(turn_recorded.setdefault(fallback_t, []), fac)
        else:
            recorded_turn_by_cf[cf] = 1

    has_other_already = any(
        _normalize_scope(n.properties.get("scope")) == "other"
        for n in node_map.values()
    )
    if not has_other_already:
        context_factors: list[str] = []
        seen_ctx_cf: set[str] = set()
        for fac in (*affirmed, *denied, *all_asked_factors):
            cf = fac.casefold()
            if cf not in seen_ctx_cf:
                seen_ctx_cf.add(cf)
                context_factors.append(fac)

        for fac in context_factors:
            for row in edges_for_factor(fac):
                row_fac = row["factor"]
                row_cond = row["condition"]
                row_rel = row["relationship"]
                row_cit = [row["citation"]]
                row_fac_cf = row_fac.casefold()
                row_cond_cf = row_cond.casefold()

                is_other_cond = bool(concluded_cf) and row_cond_cf != concluded_cf
                is_unanswered_asked_for_concluded = (
                    not is_other_cond
                    and row_fac_cf in all_asked_cf
                    and row_fac_cf not in affirmed_cf
                    and row_fac_cf not in denied_cf
                )
                if not is_other_cond and not is_unanswered_asked_for_concluded:
                    continue

                fac_id = node_id_by_key.get(("Factor", row_fac_cf))
                if fac_id is None:
                    fac_id = _synthetic_id("fac", row_fac)
                    node_id_by_key[("Factor", row_fac_cf)] = fac_id
                    if row_fac_cf in affirmed_cf:
                        pol = "affirmed"
                    elif row_fac_cf in denied_cf:
                        pol = "denied"
                    elif row_fac_cf in all_asked_cf:
                        pol = "asked"
                    else:
                        pol = "mediator"
                    node_map[fac_id] = GraphNode(
                        id=fac_id,
                        elementId=fac_id,
                        label="Factor",
                        name=row_fac,
                        properties={
                            "scope": "other",
                            "polarity": pol,
                            "citations": merge_citations([], row_cit),
                        },
                    )
                else:
                    existing_fac = node_map[fac_id]
                    fac_props = dict(existing_fac.properties)
                    fac_props["citations"] = merge_citations(
                        fac_props.get("citations"), row_cit
                    )
                    node_map[fac_id] = existing_fac.model_copy(
                        update={"properties": fac_props}
                    )

                cond_id = node_id_by_key.get(("Condition", row_cond_cf))
                if cond_id is None:
                    cond_id = _synthetic_id("cond", row_cond)
                    node_id_by_key[("Condition", row_cond_cf)] = cond_id
                    node_map[cond_id] = GraphNode(
                        id=cond_id,
                        elementId=cond_id,
                        label="Condition",
                        name=row_cond,
                        properties={
                            "scope": "other",
                            "citations": merge_citations([], row_cit),
                        },
                    )
                else:
                    existing_cond = node_map[cond_id]
                    if _normalize_scope(existing_cond.properties.get("scope")) == "other":
                        cond_props = dict(existing_cond.properties)
                        cond_props["citations"] = merge_citations(
                            cond_props.get("citations"), row_cit
                        )
                        node_map[cond_id] = existing_cond.model_copy(
                            update={"properties": cond_props}
                        )

                ekey = (fac_id, cond_id, row_rel)
                existing_edge = edge_map.get(ekey)
                if existing_edge is None:
                    edge_id = _synthetic_id(
                        "rel", f"{row_fac}|{row_rel}|{row_cond}|other"
                    )
                    edge_props: dict[str, Any] = {
                        "scope": "other",
                        "path_type": row["path_type"],
                        "via_mediation": bool(row["via_mediation"]),
                        "citations": merge_citations([], row_cit),
                    }
                    if row["via_mediation"] and row["mediator"]:
                        edge_props["mediator"] = row["mediator"]
                    edge_map[ekey] = GraphEdge(
                        id=edge_id,
                        elementId=edge_id,
                        type=row_rel,
                        source=fac_id,
                        target=cond_id,
                        sourceElementId=node_map[fac_id].elementId,
                        targetElementId=node_map[cond_id].elementId,
                        properties=edge_props,
                    )
                elif _normalize_scope(existing_edge.properties.get("scope")) == "other":
                    merged_props = dict(existing_edge.properties)
                    merged_props["citations"] = merge_citations(
                        merged_props.get("citations"), row_cit
                    )
                    if not row["via_mediation"]:
                        merged_props["via_mediation"] = False
                    elif row["mediator"] and not merged_props.get("mediator"):
                        merged_props["mediator"] = row["mediator"]
                    edge_map[ekey] = existing_edge.model_copy(
                        update={"properties": merged_props}
                    )

    # Annotate turn provenance onto Factor nodes, mediators, and Condition nodes.
    factor_first_turn_by_id: dict[str, int] = {}
    pass1_nodes: list[GraphNode] = []
    for node in node_map.values():
        props = dict(node.properties)
        if node.label == "Factor":
            cf = node.name.strip().casefold()
            pol = _normalize_factor_polarity(props.get("polarity"))
            if cf in affirmed_cf:
                pol = "affirmed"
            elif cf in denied_cf:
                pol = "denied"
            elif cf in all_asked_cf and pol == "mediator":
                pol = "asked"
            props["polarity"] = pol

            if pol != "mediator":
                stored_rec = _coerce_turn_int(props.get("recorded_turn"))
                hist_rec = recorded_turn_by_cf.get(cf)
                ask_t = _coerce_turn_int(props.get("asked_turn")) or asked_turn_by_cf.get(cf)
                if (
                    extraction_history
                    and hist_rec is not None
                    and (
                        stored_rec is None
                        or (
                            ask_t is not None
                            and stored_rec < ask_t
                            and hist_rec >= ask_t
                        )
                    )
                ):
                    rec_t = hist_rec
                    repaired_turn = True
                else:
                    rec_t = stored_rec or hist_rec
                    repaired_turn = False
                existing_ft = None if repaired_turn else _coerce_turn_int(props.get("first_turn"))
                valid_turns = [t for t in (rec_t, ask_t) if isinstance(t, int) and t >= 1]
                first_t = existing_ft or (min(valid_turns) if valid_turns else 1)
                props["first_turn"] = first_t
                props["recorded_turn"] = rec_t
                props["asked_turn"] = ask_t
                props["asked_in_exam"] = bool(props.get("asked_in_exam")) or (
                    cf in all_asked_cf
                )
                if not props.get("turn_reason") and cf in turn_reason_by_cf:
                    props["turn_reason"] = turn_reason_by_cf[cf]
                factor_first_turn_by_id[node.id] = first_t
        pass1_nodes.append(node.model_copy(update={"properties": props}))

    kept_edges = list(edge_map.values())
    incoming_by_target: dict[str, list[str]] = {}
    for edge in kept_edges:
        incoming_by_target.setdefault(edge.target, []).append(edge.source)

    pass2_nodes: list[GraphNode] = []
    for node in pass1_nodes:
        if (
            node.label == "Factor"
            and _normalize_factor_polarity(node.properties.get("polarity")) == "mediator"
        ):
            props = dict(node.properties)
            src_turns = [
                factor_first_turn_by_id[src_id]
                for src_id in incoming_by_target.get(node.id, ())
                if src_id in factor_first_turn_by_id
            ]
            med_turn = _coerce_turn_int(props.get("first_turn")) or (
                min(src_turns) if src_turns else 1
            )
            props["first_turn"] = med_turn
            props.setdefault("recorded_turn", None)
            props.setdefault("asked_turn", None)
            props.setdefault("asked_in_exam", False)
            props.setdefault("turn_reason", "")
            factor_first_turn_by_id[node.id] = med_turn
            pass2_nodes.append(node.model_copy(update={"properties": props}))
        else:
            pass2_nodes.append(node)

    has_exam_activity = bool(
        seen_turns or factor_first_turn_by_id or affirmed or denied or all_asked_factors
    )
    max_turn = (
        max([1, *seen_turns, *factor_first_turn_by_id.values()])
        if has_exam_activity
        else 0
    )

    new_conditions_by_turn: dict[int, list[str]] = {}
    pass3_nodes: list[GraphNode] = []
    for node in pass2_nodes:
        if (
            node.label == "Condition"
            and _normalize_scope(node.properties.get("scope")) != "concluded"
        ):
            props = dict(node.properties)
            src_turns = [
                factor_first_turn_by_id[src_id]
                for src_id in incoming_by_target.get(node.id, ())
                if src_id in factor_first_turn_by_id
            ]
            cond_turn = _coerce_turn_int(props.get("first_turn")) or (
                min(src_turns) if src_turns else 1
            )
            props["first_turn"] = cond_turn
            new_conditions_by_turn.setdefault(cond_turn, []).append(node.name)
            pass3_nodes.append(node.model_copy(update={"properties": props}))
        else:
            pass3_nodes.append(node)

    synthesized_timeline: list[dict[str, Any]] = []
    if max_turn >= 1:
        has_extraction = bool(extraction_history)
        for turn in range(1, max_turn + 1):
            rec_list = [
                fac
                for fac in turn_recorded.get(turn, ())
                if recorded_turn_by_cf.get(fac.casefold()) == turn
            ]
            if not has_extraction and turn == 1:
                for fac in (*affirmed, *denied):
                    if recorded_turn_by_cf.get(fac.casefold()) == 1:
                        _append_unique(rec_list, fac)
            ask_list = list(turn_asked.get(turn, ()))
            new_conds = sorted(set(new_conditions_by_turn.get(turn, ())))
            caption = (
                turn_decide_caption.get(turn)
                or turn_extract_thought.get(turn)
                or _default_turn_caption(turn, rec_list, ask_list)
            )
            synthesized_timeline.append(
                {
                    "turn": turn,
                    "recordedFactors": rec_list,
                    "askedFactors": ask_list,
                    "newConditions": new_conds,
                    "caption": caption,
                }
            )

    final_nodes: list[GraphNode] = []
    for node in pass3_nodes:
        if (
            node.label == "Condition"
            and _normalize_scope(node.properties.get("scope")) == "concluded"
        ):
            props = dict(node.properties)
            props["first_turn"] = max(
                _coerce_turn_int(props.get("first_turn"), 0) or 0,
                max_turn + 1,
            )
            final_nodes.append(node.model_copy(update={"properties": props}))
        else:
            final_nodes.append(node)

    return final_nodes, kept_edges, synthesized_timeline


def _fallback_timeline_from_nodes(
    nodes: Sequence[GraphNode],
) -> tuple[list[GraphNode], list[dict[str, Any]]]:
    """Build a minimal 1-turn timeline when neither trace timeline nor history exists."""
    recorded: list[str] = []
    asked: list[str] = []
    other_conds: list[str] = []
    max_factor_turn = 0

    for node in nodes:
        props = node.properties or {}
        if node.label == "Factor":
            pol = _normalize_factor_polarity(props.get("polarity"))
            if pol in {"affirmed", "denied"}:
                _append_unique(recorded, node.name)
                max_factor_turn = max(
                    max_factor_turn, _coerce_turn_int(props.get("first_turn"), 1) or 1
                )
            elif pol == "asked":
                _append_unique(asked, node.name)
                max_factor_turn = max(
                    max_factor_turn, _coerce_turn_int(props.get("first_turn"), 1) or 1
                )
        elif (
            node.label == "Condition"
            and _normalize_scope(props.get("scope")) == "other"
        ):
            _append_unique(other_conds, node.name)

    if not recorded and not asked:
        return list(nodes), []

    updated_nodes: list[GraphNode] = []
    for node in nodes:
        props = dict(node.properties or {})
        if (
            node.label == "Condition"
            and _normalize_scope(props.get("scope")) == "concluded"
            and _coerce_turn_int(props.get("first_turn")) is None
        ):
            props["first_turn"] = max_factor_turn + 1
            updated_nodes.append(node.model_copy(update={"properties": props}))
        else:
            updated_nodes.append(node)

    timeline = [
        {
            "turn": 1,
            "recordedFactors": recorded,
            "askedFactors": asked,
            "newConditions": sorted(other_conds),
            "caption": _default_turn_caption(1, recorded, asked),
        }
    ]
    return updated_nodes, timeline


def build_arm3_graph_payload(
    trace: GraphTraversalTrace | None,
    *,
    default_style: str = "basic",
    # Archived multi-view default: allow_style_switch: bool = True
    allow_style_switch: bool = False,
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    extraction_history: Sequence[Mapping[str, Any]] | None = None,
    factor_states: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if trace is None:
        return {}

    traversal = select_top_condition_traversal(trace)
    if traversal is not None:
        condition = traversal.condition
        supporting_factors = list(traversal.supporting_factors)
        raw_nodes = list(traversal.nodes)
        raw_edges = list(traversal.edges)
        raw_steps = list(traversal.steps)
        highlight_node_ids = list(traversal.highlight.node_ids)
        highlight_edge_ids = list(traversal.highlight.edge_ids)
    elif trace.nodes and (trace.concluded_condition or trace.candidate_conditions):
        condition = trace.concluded_condition or trace.candidate_conditions[0]
        supporting_factors = list(trace.matched_factors)
        raw_nodes = list(trace.nodes)
        raw_edges = list(trace.edges)
        raw_steps = list(trace.steps)
        highlight_node_ids = list(trace.highlight.node_ids)
        highlight_edge_ids = list(trace.highlight.edge_ids)
    else:
        return {}

    # Extract embedded turn_timeline from the concluded Condition node when present.
    embedded_timeline: list[dict[str, Any]] = []
    for node in raw_nodes:
        if node.label == "Condition" and _normalize_scope(
            (node.properties or {}).get("scope")
        ) == "concluded":
            raw_tl = (node.properties or {}).get("turn_timeline")
            if raw_tl:
                embedded_timeline = _normalize_turn_timeline(raw_tl)
                break

    has_history = bool(intake_history or extraction_history or factor_states)
    has_other_already = any(
        _normalize_scope((n.properties or {}).get("scope")) == "other"
        for n in raw_nodes
    )

    working_nodes = raw_nodes
    working_edges = raw_edges
    turn_timeline = embedded_timeline

    if has_history and (not embedded_timeline or not has_other_already):
        working_nodes, working_edges, hydrated_timeline = _hydrate_legacy_context(
            concluded_condition=condition,
            nodes=raw_nodes,
            edges=raw_edges,
            intake_history=intake_history,
            extraction_history=extraction_history,
            factor_states=factor_states,
        )
        if not turn_timeline:
            turn_timeline = hydrated_timeline
    elif not turn_timeline:
        working_nodes, turn_timeline = _fallback_timeline_from_nodes(working_nodes)

    elements = build_cytoscape_elements(
        nodes=working_nodes,
        edges=working_edges,
        highlight_node_ids=set(highlight_node_ids),
        highlight_edge_ids=set(highlight_edge_ids),
        concluded_condition=condition,
    )
    has_other_paths = any(
        el["data"].get("scope") == "other"
        for el in elements
        if "source" not in el["data"]
    )
    valid_style = normalize_graph_style(default_style, "basic")

    return {
        "traceId": trace.trace_id,
        "condition": condition,
        "supportingFactors": supporting_factors,
        "deniedFactors": _denied_factors(working_nodes),
        "hasMediators": _has_mediators(working_nodes),
        "hasOtherPaths": has_other_paths,
        "styleConfig": {
            "defaultStyle": valid_style,
            "allowSwitch": bool(allow_style_switch),
        },
        "turnTimeline": turn_timeline,
        "steps": [_step_payload(step) for step in raw_steps],
        "elements": elements,
        "highlight": {
            "nodeIds": highlight_node_ids,
            "edgeIds": highlight_edge_ids,
        },
    }


def arm3_graph_json(
    trace: GraphTraversalTrace | None,
    *,
    default_style: str = "basic",
    # Archived multi-view default: allow_style_switch: bool = True
    allow_style_switch: bool = False,
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    extraction_history: Sequence[Mapping[str, Any]] | None = None,
    factor_states: Mapping[str, str] | None = None,
) -> str | None:
    payload = build_arm3_graph_payload(
        trace,
        default_style=default_style,
        allow_style_switch=allow_style_switch,
        intake_history=intake_history,
        extraction_history=extraction_history,
        factor_states=factor_states,
    )
    return json.dumps(payload, ensure_ascii=False) if payload else None
