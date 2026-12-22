"""Group graph traversal steps and subgraph slices per candidate condition."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from app.services.graphrag.condition_ranker import convergence_for_condition
from app.services.graphrag.elements import (
    edge_from_record,
    merge_citations,
    safe_element_id,
)
from app.services.graphrag.factor_utils import canonicalize_factor
from app.services.graphrag.graph_client_protocol import PathSegment, format_path_segment
from app.services.graphrag.inference import get_condition_scorer
from app.services.graphrag.local_graph import (
    LocalGraphClient,
    _synthetic_element_id,
    segment_citation_entry,
)
from app.services.graphrag.schemas import (
    ConditionRisk,
    ConditionTraversal,
    EdgeRef,
    GraphEdge,
    GraphHighlight,
    GraphNode,
    GraphTraversalTrace,
    NodeRef,
    TraversalStep,
)
from app.services.rag.factor_polarity import (
    FACTOR_STATE_AFFIRMED,
    FACTOR_STATE_DENIED,
)

if TYPE_CHECKING:
    from app.services.graphrag.ontology import RedFlagOntology

_SHARED_ACTIONS = frozenset(
    {
        "checklist_item",
        "match_factor",
        "match_chunk",
        "unmatched",
        "aggregate_conditions",
    }
)
_CONDITION_ACTIONS = frozenset(
    {"traverse_direct", "traverse_mediated", "evidence_link"}
)


def _refs_from_steps(steps: list[TraversalStep]) -> tuple[list[str], list[str]]:
    node_ids: list[str] = []
    edge_ids: list[str] = []
    for step in steps:
        for ref in step.node_refs:
            if ref.id:
                node_ids.append(ref.id)
        for ref in step.edge_refs:
            if ref.id:
                edge_ids.append(ref.id)
    return list(dict.fromkeys(node_ids)), list(dict.fromkeys(edge_ids))


def _filter_subgraph(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    *,
    node_ids: set[str],
    edge_ids: set[str],
) -> tuple[list[GraphNode], list[GraphEdge]]:
    kept_nodes = [n for n in nodes if n.id in node_ids]
    kept_node_set = {n.id for n in kept_nodes}
    kept_edges = [
        e
        for e in edges
        if e.id in edge_ids
        or (e.source in kept_node_set and e.target in kept_node_set)
    ]
    return kept_nodes, kept_edges


def build_condition_traversals(
    *,
    segments: list[PathSegment],
    steps: list[TraversalStep],
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    scorer=None,
) -> tuple[list[ConditionRisk], list[ConditionTraversal], list[TraversalStep]]:
    """Partition traversal artifacts by ranked candidate condition."""
    active = scorer or get_condition_scorer()
    risks = active.score(segments)
    shared_steps = [s for s in steps if s.action in _SHARED_ACTIONS]

    traversals: list[ConditionTraversal] = []
    for rank, risk in enumerate(risks, start=1):
        cond = risk.condition
        cond_segments = [s for s in segments if s.condition == cond]
        supporting_factors = sorted({s.factor for s in cond_segments if s.factor})
        scoring_factors, specific_factors = convergence_for_condition(segments, cond)

        path_steps = [s for s in steps if s.condition == cond and s.action in _CONDITION_ACTIONS]
        factor_steps = [
            s
            for s in steps
            if s.action == "match_factor" and s.factor in supporting_factors
        ]
        merged_steps = sorted(
            {s.step: s for s in (*factor_steps, *path_steps)}.values(),
            key=lambda s: s.step,
        )

        highlight_nodes, highlight_edges = _refs_from_steps(merged_steps)
        highlight = GraphHighlight(
            node_ids=highlight_nodes,
            edge_ids=highlight_edges,
        )
        cond_nodes, cond_edges = _filter_subgraph(
            nodes,
            edges,
            node_ids=set(highlight_nodes),
            edge_ids=set(highlight_edges),
        )

        traversals.append(
            ConditionTraversal(
                condition=cond,
                risk_score=risk.risk_score,
                rank=rank,
                path_count=risk.path_count,
                supporting_factors=supporting_factors,
                scoring_factors=scoring_factors,
                specific_factors=specific_factors,
                steps=merged_steps,
                highlight=highlight,
                nodes=cond_nodes,
                edges=cond_edges,
            )
        )

    return risks, traversals, shared_steps


def _node_ref_from_node(node: GraphNode) -> NodeRef:
    return NodeRef(
        label=node.label,
        name=node.name,
        elementId=node.elementId,
        id=node.id,
    )


def _edge_ref_from_edge(
    edge: GraphEdge,
    source_ref: NodeRef,
    target_ref: NodeRef,
) -> EdgeRef:
    return EdgeRef(
        type=edge.type,
        source=source_ref,
        target=target_ref,
        elementId=edge.elementId,
        id=edge.id,
        properties=dict(edge.properties),
    )


def _find_prior_traversal(
    scoring_trace: GraphTraversalTrace | None,
    condition: str,
) -> ConditionTraversal | None:
    if scoring_trace is None:
        return None
    for item in scoring_trace.condition_traversals:
        if item.condition == condition:
            return item
    target_cf = condition.casefold()
    for item in scoring_trace.condition_traversals:
        if item.condition.casefold() == target_cf:
            return item
    return None


def _coerce_turn_index(raw: Any, fallback: int) -> int:
    try:
        val = int(raw)
        if val >= 1:
            return val
    except (TypeError, ValueError):
        pass
    return max(1, fallback)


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


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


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


def build_concluded_condition_trace(
    *,
    concluded_condition: str,
    factor_states: dict[str, str] | None,
    graph_client: LocalGraphClient,
    ontology: RedFlagOntology,
    scoring_trace: GraphTraversalTrace | None = None,
    title: str = "",
    intake_history: Sequence[Mapping[str, Any]] | None = None,
    extraction_history: Sequence[Mapping[str, Any]] | None = None,
    include_other_conditions: bool | None = None,
) -> GraphTraversalTrace:
    """Build a concluded-condition subgraph trace with affirmed, denied, mediator,
    and (when conversation history is supplied) 1-hop context nodes/edges with v6
    citations and per-turn provenance."""
    factor_by_lower = {f.casefold(): f for f in ontology.all_factors}

    def _canon_factor(raw_name: Any) -> str:
        text = str(raw_name or "").strip()
        if not text:
            return ""
        return (
            canonicalize_factor(
                text,
                ontology,
                canonical_by_cf=factor_by_lower,
                strict=bool(factor_by_lower),
            )
            or ""
        )

    affirmed: list[str] = []
    denied: list[str] = []
    affirmed_seen: set[str] = set()
    denied_seen: set[str] = set()

    for raw_name, raw_pol in (factor_states or {}).items():
        pol = str(raw_pol or "").strip().casefold()
        if pol not in (FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED):
            continue
        canonical = _canon_factor(raw_name)
        if not canonical:
            continue
        if pol == FACTOR_STATE_AFFIRMED:
            if canonical not in affirmed_seen:
                affirmed_seen.add(canonical)
                affirmed.append(canonical)
        elif canonical not in denied_seen:
            denied_seen.add(canonical)
            denied.append(canonical)

    denied = [name for name in denied if name not in affirmed_seen]
    affirmed_set = set(affirmed)
    denied_set = set(denied)
    affirmed_cf = {name.casefold() for name in affirmed_set}
    denied_cf = {name.casefold() for name in denied_set}

    # --- Per-turn provenance from extraction_history & intake_history ---
    recorded_turn_by_factor: dict[str, int] = {}
    asked_turn_by_factor: dict[str, int] = {}
    turn_reason_by_factor: dict[str, str] = {}
    all_asked_factors: list[str] = []
    turn_recorded: dict[int, list[str]] = {}
    turn_asked: dict[int, list[str]] = {}
    turn_extract_thought: dict[int, str] = {}
    turn_decide_caption: dict[int, str] = {}
    seen_turns: set[int] = set()

    for idx, entry in enumerate(extraction_history or (), start=1):
        if not isinstance(entry, Mapping):
            continue
        turn_idx = _coerce_turn_index(entry.get("turn_index"), idx)
        seen_turns.add(turn_idx)
        thought = str(entry.get("thought") or "").strip()
        if thought and turn_idx not in turn_extract_thought:
            turn_extract_thought[turn_idx] = thought
        for raw_acc in entry.get("accepted_factors") or ():
            if isinstance(raw_acc, Mapping):
                raw_fac = raw_acc.get("factor")
                state_val = str(raw_acc.get("state") or "").strip().casefold()
            else:
                raw_fac = raw_acc
                state_val = ""
            if state_val and state_val not in (FACTOR_STATE_AFFIRMED, FACTOR_STATE_DENIED):
                continue
            canon = _canon_factor(raw_fac)
            if not canon:
                continue
            bucket = turn_recorded.setdefault(turn_idx, [])
            _append_unique(bucket, canon)
            prev_t = recorded_turn_by_factor.get(canon)
            if prev_t is None or turn_idx < prev_t:
                recorded_turn_by_factor[canon] = turn_idx

    for idx, entry in enumerate(intake_history or (), start=1):
        if not isinstance(entry, Mapping):
            continue
        turn_idx = _coerce_turn_index(entry.get("turn_index"), idx)
        seen_turns.add(turn_idx)
        reason = _extract_intake_decide_thought(entry)
        if reason and turn_idx not in turn_decide_caption:
            turn_decide_caption[turn_idx] = reason
        for raw_fac in entry.get("asked_factors") or ():
            canon = _canon_factor(raw_fac)
            if not canon:
                continue
            _append_unique(all_asked_factors, canon)
            bucket = turn_asked.setdefault(turn_idx, [])
            _append_unique(bucket, canon)
            prev_t = asked_turn_by_factor.get(canon)
            if prev_t is None or turn_idx < prev_t:
                asked_turn_by_factor[canon] = turn_idx
            if reason and canon not in turn_reason_by_factor:
                turn_reason_by_factor[canon] = reason

    # Propagate recorded turns across entailed factor pairs (e.g. bilateral -> general
    # on affirmation, general -> bilateral on denial) before falling back to asked_turn/1.
    for src_raw, implied_raw in (
        ("Bilat neuro motor deficit", "Neuro motor deficit"),
        ("Bilat neuro sensory deficit", "Neuro sensory deficit"),
    ):
        src_canon = _canon_factor(src_raw)
        imp_canon = _canon_factor(implied_raw)
        if not src_canon or not imp_canon:
            continue
        if (
            imp_canon in affirmed_set
            and imp_canon not in recorded_turn_by_factor
            and src_canon in recorded_turn_by_factor
        ):
            t_imp = recorded_turn_by_factor[src_canon]
            recorded_turn_by_factor[imp_canon] = t_imp
            _append_unique(turn_recorded.setdefault(t_imp, []), imp_canon)
        if (
            src_canon in denied_set
            and src_canon not in recorded_turn_by_factor
            and imp_canon in recorded_turn_by_factor
        ):
            t_rev = recorded_turn_by_factor[imp_canon]
            recorded_turn_by_factor[src_canon] = t_rev
            _append_unique(turn_recorded.setdefault(t_rev, []), src_canon)

    max_seen_turn = max(seen_turns) if seen_turns else 1
    for fac in (*affirmed, *denied):
        if fac in recorded_turn_by_factor:
            continue
        ask_t = asked_turn_by_factor.get(fac)
        if isinstance(ask_t, int) and ask_t >= 1:
            fallback_t = min(max_seen_turn, ask_t + 1) if max_seen_turn > ask_t else ask_t
            recorded_turn_by_factor[fac] = fallback_t
            _append_unique(turn_recorded.setdefault(fallback_t, []), fac)
        else:
            recorded_turn_by_factor[fac] = 1

    all_asked_set = set(all_asked_factors)
    all_asked_cf = {name.casefold() for name in all_asked_set}

    def _factor_turn_provenance(canonical_name: str) -> dict[str, Any]:
        rec_t = recorded_turn_by_factor.get(canonical_name)
        ask_t = asked_turn_by_factor.get(canonical_name)
        valid_turns = [t for t in (rec_t, ask_t) if isinstance(t, int) and t >= 1]
        first_t = min(valid_turns) if valid_turns else 1
        return {
            "first_turn": first_t,
            "recorded_turn": rec_t,
            "asked_turn": ask_t,
            "asked_in_exam": (
                canonical_name in all_asked_set
                or canonical_name.casefold() in all_asked_cf
            ),
            "turn_reason": turn_reason_by_factor.get(canonical_name, ""),
        }

    target_cond = str(concluded_condition or "").strip()
    cond_by_lower = {c.casefold(): c for c in ontology.conditions}
    normalized_condition = cond_by_lower.get(target_cond.casefold(), target_cond)

    raw_segments: list[PathSegment] = []
    if affirmed or denied:
        raw_segments = graph_client.paths_for_factors([*affirmed, *denied])

    matched_segments = [
        seg for seg in raw_segments if seg.condition == normalized_condition
    ]
    if not matched_segments:
        target_cf = normalized_condition.casefold()
        matched_segments = [
            seg
            for seg in raw_segments
            if (seg.condition or "").casefold().strip() == target_cf
        ]
        if matched_segments:
            normalized_condition = matched_segments[0].condition

    cond_segments: list[PathSegment] = []
    seen_seg_keys: set[tuple[str, str, str, str]] = set()
    for seg in matched_segments:
        key = (
            seg.factor,
            seg.condition,
            seg.relationship,
            seg.mediator or "",
        )
        if key in seen_seg_keys:
            continue
        seen_seg_keys.add(key)
        cond_segments.append(seg)

    # --- Layer A (scope = "concluded") ---
    layer_a_nodes: list[GraphNode] = []
    layer_a_edges: list[GraphEdge] = []
    if matched_segments:
        raw_nodes, raw_edges = graph_client.build_subgraph(matched_segments)
        non_chunk_nodes = [n for n in raw_nodes if n.label != "Chunk"]
        non_chunk_ids = {n.id for n in non_chunk_nodes}

        dedup_edges: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in raw_edges:
            if edge.type in {"DESCRIBES", "APPLIES_TO"}:
                continue
            if edge.source not in non_chunk_ids or edge.target not in non_chunk_ids:
                continue
            ekey = (edge.source, edge.target, edge.type)
            prior_edge = dedup_edges.get(ekey)
            if prior_edge is None:
                props = dict(edge.properties)
                props["scope"] = "concluded"
                props["citations"] = merge_citations([], props.get("citations"))
                dedup_edges[ekey] = edge.model_copy(update={"properties": props})
            else:
                merged_props = dict(prior_edge.properties)
                merged_props["citations"] = merge_citations(
                    merged_props.get("citations"),
                    edge.properties.get("citations"),
                )
                dedup_edges[ekey] = prior_edge.model_copy(
                    update={"properties": merged_props}
                )

        layer_a_edges = list(dedup_edges.values())
        connected_ids = {e.source for e in layer_a_edges} | {
            e.target for e in layer_a_edges
        }
        for node in non_chunk_nodes:
            if node.id not in connected_ids:
                continue
            props = dict(node.properties)
            props["scope"] = "concluded"
            props["citations"] = merge_citations([], props.get("citations"))
            layer_a_nodes.append(node.model_copy(update={"properties": props}))

    if not layer_a_edges:
        cond_eid = _synthetic_element_id("Condition", normalized_condition)
        layer_a_nodes = [
            GraphNode(
                id=safe_element_id(cond_eid),
                elementId=cond_eid,
                label="Condition",
                name=normalized_condition,
                properties={"scope": "concluded", "citations": []},
            )
        ]
        layer_a_edges = []

    node_map: dict[str, GraphNode] = {n.id: n for n in layer_a_nodes}
    edge_map: dict[tuple[str, str, str], GraphEdge] = {
        (e.source, e.target, e.type): e for e in layer_a_edges
    }

    # --- Layer B (scope = "other"): 1-hop v6 links for all exam factors ---
    expand_other = (
        bool(include_other_conditions)
        if include_other_conditions is not None
        else (intake_history is not None or extraction_history is not None)
    )
    if expand_other:
        all_context_factors = list(
            dict.fromkeys([*affirmed, *denied, *all_asked_factors])
        )
        if all_context_factors:
            if all_context_factors == [*affirmed, *denied]:
                all_segments = raw_segments
            else:
                all_segments = graph_client.paths_for_factors(all_context_factors)

            concluded_cf = normalized_condition.casefold()
            for seg in all_segments:
                seg_cond_cf = (seg.condition or "").strip().casefold()
                seg_fac_canon = _canon_factor(seg.factor) or seg.factor
                is_other_cond = seg_cond_cf != concluded_cf
                is_unanswered_asked_for_concluded = (
                    not is_other_cond
                    and seg_fac_canon in all_asked_set
                    and seg_fac_canon not in affirmed_set
                    and seg_fac_canon not in denied_set
                )
                if not is_other_cond and not is_unanswered_asked_for_concluded:
                    continue

                cit = segment_citation_entry(seg)
                cit_list = [cit] if cit is not None else []

                fac_id = safe_element_id(seg.factor_element_id)
                cond_id = safe_element_id(seg.condition_element_id)

                existing_fac = node_map.get(fac_id)
                if existing_fac is None:
                    node_map[fac_id] = GraphNode(
                        id=fac_id,
                        elementId=seg.factor_element_id,
                        label="Factor",
                        name=seg.factor,
                        properties={
                            "scope": "other",
                            "citations": merge_citations([], cit_list),
                        },
                    )
                elif cit_list:
                    fac_props = dict(existing_fac.properties)
                    fac_props["citations"] = merge_citations(
                        fac_props.get("citations"), cit_list
                    )
                    node_map[fac_id] = existing_fac.model_copy(
                        update={"properties": fac_props}
                    )

                existing_cond = node_map.get(cond_id)
                if existing_cond is None:
                    node_map[cond_id] = GraphNode(
                        id=cond_id,
                        elementId=seg.condition_element_id,
                        label="Condition",
                        name=seg.condition,
                        properties={
                            "scope": "other",
                            "citations": merge_citations([], cit_list),
                        },
                    )
                elif cit_list and existing_cond.properties.get("scope") == "other":
                    cond_props = dict(existing_cond.properties)
                    cond_props["citations"] = merge_citations(
                        cond_props.get("citations"), cit_list
                    )
                    node_map[cond_id] = existing_cond.model_copy(
                        update={"properties": cond_props}
                    )

                ekey = (fac_id, cond_id, seg.relationship)
                existing_edge = edge_map.get(ekey)
                if existing_edge is None:
                    edge_props: dict[str, Any] = {
                        "scope": "other",
                        "path_type": seg.path_type,
                        "via_mediation": bool(seg.via_mediation),
                        "citations": merge_citations([], cit_list),
                    }
                    if seg.via_mediation and seg.mediator:
                        edge_props["mediator"] = seg.mediator
                    edge_eid = _synthetic_element_id(
                        "Rel",
                        f"{seg.factor}|{seg.relationship}|{seg.condition}|other_1hop",
                    )
                    edge_map[ekey] = edge_from_record(
                        element_id=edge_eid,
                        rel_type=seg.relationship,
                        start_element_id=seg.factor_element_id,
                        end_element_id=seg.condition_element_id,
                        properties=edge_props,
                    )
                elif existing_edge.properties.get("scope") == "other":
                    merged_props = dict(existing_edge.properties)
                    merged_props["citations"] = merge_citations(
                        merged_props.get("citations"), cit_list
                    )
                    if not seg.via_mediation:
                        merged_props["via_mediation"] = False
                    elif seg.mediator and not merged_props.get("mediator"):
                        merged_props["mediator"] = seg.mediator
                    edge_map[ekey] = existing_edge.model_copy(
                        update={"properties": merged_props}
                    )

    kept_nodes = list(node_map.values())
    kept_edges = list(edge_map.values())

    # --- Annotate polarity + turn provenance on Factor nodes ---
    factor_first_turn_by_id: dict[str, int] = {}
    pass1_nodes: list[GraphNode] = []
    for node in kept_nodes:
        props = dict(node.properties)
        props.setdefault("citations", [])
        if node.label == "Factor":
            canonical_name = _canon_factor(node.name) or node.name
            if canonical_name in affirmed_set or node.name.casefold() in affirmed_cf:
                props["polarity"] = FACTOR_STATE_AFFIRMED
                prov = _factor_turn_provenance(canonical_name)
                props.update(prov)
                factor_first_turn_by_id[node.id] = int(prov["first_turn"])
            elif canonical_name in denied_set or node.name.casefold() in denied_cf:
                props["polarity"] = FACTOR_STATE_DENIED
                prov = _factor_turn_provenance(canonical_name)
                props.update(prov)
                factor_first_turn_by_id[node.id] = int(prov["first_turn"])
            elif (
                canonical_name in all_asked_set
                or node.name.casefold() in all_asked_cf
            ):
                props["polarity"] = "asked"
                prov = _factor_turn_provenance(canonical_name)
                props.update(prov)
                factor_first_turn_by_id[node.id] = int(prov["first_turn"])
            else:
                props["polarity"] = "mediator"
        pass1_nodes.append(node.model_copy(update={"properties": props}))

    # Second pass: mediator first_turn = earliest first_turn among incoming Factor nodes
    incoming_by_target: dict[str, list[str]] = {}
    for edge in kept_edges:
        incoming_by_target.setdefault(edge.target, []).append(edge.source)

    pass2_nodes: list[GraphNode] = []
    for node in pass1_nodes:
        if node.label == "Factor" and node.properties.get("polarity") == "mediator":
            props = dict(node.properties)
            src_turns = [
                factor_first_turn_by_id[src_id]
                for src_id in incoming_by_target.get(node.id, ())
                if src_id in factor_first_turn_by_id
            ]
            med_turn = min(src_turns) if src_turns else 1
            props["first_turn"] = med_turn
            props["recorded_turn"] = None
            props["asked_turn"] = None
            props["asked_in_exam"] = False
            props["turn_reason"] = ""
            factor_first_turn_by_id[node.id] = med_turn
            pass2_nodes.append(node.model_copy(update={"properties": props}))
        else:
            pass2_nodes.append(node)

    # Compute max_turn across history and graph factor turns
    has_exam_activity = bool(
        seen_turns or factor_first_turn_by_id or affirmed or denied or all_asked_factors
    )
    max_turn = (
        max([1, *seen_turns, *factor_first_turn_by_id.values()])
        if has_exam_activity
        else 0
    )

    # Third pass: non-concluded Condition first_turn = earliest connected factor first_turn,
    # plus full v6 condition neighborhood for client-side click-to-expand previews.
    paths_for_condition_fn = getattr(graph_client, "paths_for_condition", None)
    new_conditions_by_turn: dict[int, list[str]] = {}
    pass3_nodes: list[GraphNode] = []
    for node in pass2_nodes:
        if node.label == "Condition" and node.properties.get("scope") != "concluded":
            props = dict(node.properties)
            src_turns = [
                factor_first_turn_by_id[src_id]
                for src_id in incoming_by_target.get(node.id, ())
                if src_id in factor_first_turn_by_id
            ]
            cond_turn = min(src_turns) if src_turns else 1
            props["first_turn"] = cond_turn
            if callable(paths_for_condition_fn):
                seen_nb: set[tuple[str, str]] = set()
                neighborhood: list[dict[str, str]] = []
                for seg in paths_for_condition_fn(node.name):
                    fac_name = str(seg.factor or "").strip()
                    rel_name = str(seg.relationship or "").strip()
                    if not fac_name:
                        continue
                    nb_key = (fac_name.casefold(), rel_name)
                    if nb_key in seen_nb:
                        continue
                    seen_nb.add(nb_key)
                    neighborhood.append({"factor": fac_name, "relationship": rel_name})
                neighborhood.sort(
                    key=lambda item: (item["factor"].casefold(), item["relationship"])
                )
                if neighborhood:
                    props["neighborhood"] = neighborhood
            new_conditions_by_turn.setdefault(cond_turn, []).append(node.name)
            pass3_nodes.append(node.model_copy(update={"properties": props}))
        else:
            pass3_nodes.append(node)

    # Build compact turn_timeline (1..max_turn) and attach onto concluded Condition node
    turn_timeline: list[dict[str, Any]] = []
    if max_turn >= 1:
        has_extraction = bool(extraction_history)
        for turn in range(1, max_turn + 1):
            rec_list = [
                fac
                for fac in turn_recorded.get(turn, ())
                if recorded_turn_by_factor.get(fac) == turn
            ]
            if not has_extraction and turn == 1:
                for fac in (*affirmed, *denied):
                    if recorded_turn_by_factor.get(fac) == 1:
                        _append_unique(rec_list, fac)
            ask_list = list(turn_asked.get(turn, ()))
            new_conds = sorted(set(new_conditions_by_turn.get(turn, ())))
            caption = (
                turn_decide_caption.get(turn)
                or turn_extract_thought.get(turn)
                or _default_turn_caption(turn, rec_list, ask_list)
            )
            turn_timeline.append(
                {
                    "turn": turn,
                    "recorded_factors": rec_list,
                    "asked_factors": ask_list,
                    "new_conditions": new_conds,
                    "caption": caption,
                }
            )

    annotated_nodes: list[GraphNode] = []
    for node in pass3_nodes:
        if node.label == "Condition" and node.properties.get("scope") == "concluded":
            props = dict(node.properties)
            props["first_turn"] = max_turn + 1
            props["turn_timeline"] = turn_timeline
            annotated_nodes.append(node.model_copy(update={"properties": props}))
        else:
            annotated_nodes.append(node)
    kept_nodes = annotated_nodes

    node_by_id: dict[str, GraphNode] = {n.id: n for n in kept_nodes}
    factor_node_by_name: dict[str, GraphNode] = {}
    cond_node_by_name: dict[str, GraphNode] = {}
    for node in kept_nodes:
        if node.label == "Factor":
            factor_node_by_name[node.name] = node
            factor_node_by_name.setdefault(node.name.casefold(), node)
        elif node.label == "Condition":
            cond_node_by_name[node.name] = node
            cond_node_by_name.setdefault(node.name.casefold(), node)

    edge_by_key: dict[tuple[str, str, str], GraphEdge] = {
        (e.source, e.target, e.type): e for e in kept_edges
    }

    steps: list[TraversalStep] = []
    step_num = 0

    for name in affirmed:
        node = factor_node_by_name.get(name) or factor_node_by_name.get(name.casefold())
        if node is None:
            continue
        step_num += 1
        steps.append(
            TraversalStep(
                step=step_num,
                action="match_factor",
                factor=node.name,
                node_refs=[_node_ref_from_node(node)],
                note=f"Affirmed: {node.name}",
            )
        )

    for name in denied:
        node = factor_node_by_name.get(name) or factor_node_by_name.get(name.casefold())
        if node is None:
            continue
        step_num += 1
        steps.append(
            TraversalStep(
                step=step_num,
                action="deny_factor",
                factor=node.name,
                node_refs=[_node_ref_from_node(node)],
                note=f"Asked and denied: {node.name}",
            )
        )

    if layer_a_edges:
        seen_contrib: set[tuple[str, str]] = set()
        for seg in cond_segments:
            factor_node = node_by_id.get(
                safe_element_id(seg.factor_element_id)
            ) or factor_node_by_name.get(seg.factor)
            cond_node = node_by_id.get(
                safe_element_id(seg.condition_element_id)
            ) or cond_node_by_name.get(seg.condition)
            if factor_node is None or cond_node is None:
                continue

            if seg.via_mediation and seg.mediator:
                mediator_node = (
                    node_by_id.get(safe_element_id(seg.mediator_element_id))
                    if seg.mediator_element_id
                    else None
                ) or factor_node_by_name.get(seg.mediator)
                if mediator_node is None:
                    continue

                rel_edge = edge_by_key.get(
                    (factor_node.id, mediator_node.id, seg.relationship)
                )
                if rel_edge is not None:
                    factor_ref = _node_ref_from_node(factor_node)
                    mediator_ref = _node_ref_from_node(mediator_node)
                    step_num += 1
                    steps.append(
                        TraversalStep(
                            step=step_num,
                            action="traverse_mediated",
                            factor=seg.factor,
                            mediator=seg.mediator,
                            condition=seg.condition,
                            relationship=seg.relationship,
                            path_type=seg.path_type or "mediated",
                            node_refs=[factor_ref, mediator_ref],
                            edge_refs=[
                                _edge_ref_from_edge(rel_edge, factor_ref, mediator_ref)
                            ],
                            note=f"{seg.factor} -[{seg.relationship}]-> {seg.mediator}",
                        )
                    )

                contrib_key = (seg.mediator, seg.condition)
                contrib_edge = edge_by_key.get(
                    (mediator_node.id, cond_node.id, "CONTRIBUTES_TO")
                )
                if contrib_edge is not None and contrib_key not in seen_contrib:
                    seen_contrib.add(contrib_key)
                    mediator_ref = _node_ref_from_node(mediator_node)
                    cond_ref = _node_ref_from_node(cond_node)
                    step_num += 1
                    steps.append(
                        TraversalStep(
                            step=step_num,
                            action="traverse_mediated",
                            factor=seg.mediator,
                            mediator=seg.mediator,
                            condition=seg.condition,
                            relationship="CONTRIBUTES_TO",
                            path_type=seg.path_type or "mediated",
                            node_refs=[mediator_ref, cond_ref],
                            edge_refs=[
                                _edge_ref_from_edge(
                                    contrib_edge, mediator_ref, cond_ref
                                )
                            ],
                            note=f"{seg.mediator} -[CONTRIBUTES_TO]-> {seg.condition}",
                        )
                    )
            else:
                direct_edge = edge_by_key.get(
                    (factor_node.id, cond_node.id, seg.relationship)
                )
                if direct_edge is not None:
                    factor_ref = _node_ref_from_node(factor_node)
                    cond_ref = _node_ref_from_node(cond_node)
                    step_num += 1
                    steps.append(
                        TraversalStep(
                            step=step_num,
                            action="traverse_direct",
                            factor=seg.factor,
                            condition=seg.condition,
                            relationship=seg.relationship,
                            path_type=seg.path_type or "direct",
                            node_refs=[factor_ref, cond_ref],
                            edge_refs=[
                                _edge_ref_from_edge(direct_edge, factor_ref, cond_ref)
                            ],
                            note=format_path_segment(seg),
                        )
                    )

    highlight = GraphHighlight(
        node_ids=[
            n.id for n in kept_nodes if n.properties.get("scope") == "concluded"
        ],
        edge_ids=[
            e.id for e in kept_edges if e.properties.get("scope") == "concluded"
        ],
    )
    prior = _find_prior_traversal(scoring_trace, normalized_condition)
    supporting_factors = sorted(
        {
            s.factor
            for s in cond_segments
            if s.factor in affirmed_set or s.factor.casefold() in affirmed_cf
        }
    )
    single_traversal = ConditionTraversal(
        condition=normalized_condition,
        risk_score=prior.risk_score if prior is not None else 0.0,
        rank=1,
        path_count=len(cond_segments),
        supporting_factors=supporting_factors,
        scoring_factors=list(prior.scoring_factors) if prior is not None else [],
        specific_factors=list(prior.specific_factors) if prior is not None else [],
        steps=steps,
        highlight=highlight,
        nodes=kept_nodes,
        edges=kept_edges,
    )

    return GraphTraversalTrace(
        trace_id=(
            scoring_trace.trace_id
            if scoring_trace is not None
            else f"graphrag-{uuid.uuid4().hex[:12]}"
        ),
        title=(
            title
            or (
                scoring_trace.title
                if scoring_trace is not None
                else f"Concluded: {normalized_condition}"
            )
        ),
        graph_version=ontology.graph_version,
        checklist_items=(
            list(scoring_trace.checklist_items) if scoring_trace is not None else []
        ),
        matched_factors=list(affirmed),
        unmatched_items=(
            list(scoring_trace.unmatched_items) if scoring_trace is not None else []
        ),
        candidate_conditions=[normalized_condition],
        concluded_condition=normalized_condition,
        condition_risks=(
            list(scoring_trace.condition_risks) if scoring_trace is not None else []
        ),
        condition_traversals=[single_traversal],
        shared_steps=[],
        steps=list(single_traversal.steps),
        highlight=single_traversal.highlight,
        nodes=kept_nodes,
        edges=kept_edges,
    )

