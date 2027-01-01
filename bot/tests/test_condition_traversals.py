"""Tests for condition scoring, traversal grouping, and concluded-condition traces."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.schemas import ChecklistItem
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.services.graphrag.ontology import load_ontology
from app.services.graphrag.condition_ranker import collect_conditions
from app.services.graphrag.condition_traversals import build_concluded_condition_trace
from app.services.graphrag.elements import safe_element_id
from app.services.graphrag.graph_client_protocol import PathSegment
from app.services.graphrag.orchestrator import traverse_from_turn
from app.services.graphrag.schemas import (
    ConditionRisk,
    ConditionTraversal,
    GraphEdge,
    GraphNode,
    GraphTraversalTrace,
)


def _segment(
    *,
    factor: str,
    condition: str,
    relationship: str = "RISK_FACTOR_FOR",
    is_specific: bool = False,
    via_mediation: bool = False,
    mediator: str | None = None,
    chunk_id: str = "",
) -> PathSegment:
    mediator_eid = f"factor:{mediator}" if mediator else None
    return PathSegment(
        factor=factor,
        factor_element_id=f"factor:{factor}",
        condition=condition,
        condition_element_id=f"condition:{condition}",
        relationship=relationship,
        relationship_element_id=f"rel:{factor}:{mediator or condition}:{relationship}:{chunk_id}",
        path_type="mediated" if via_mediation else "direct",
        via_mediation=via_mediation,
        mediator=mediator,
        mediator_element_id=mediator_eid,
        contributes_element_id=(
            f"rel:{mediator}:{condition}:CONTRIBUTES_TO:{chunk_id}"
            if via_mediation and mediator
            else None
        ),
        chunk_id=chunk_id,
        chunk_element_id=f"chunk:{chunk_id}" if chunk_id else None,
        describes_element_id=f"rel:chunk:{chunk_id}:desc:{factor}" if chunk_id else None,
        applies_element_id=f"rel:chunk:{chunk_id}:app:{condition}" if chunk_id else None,
        is_specific=is_specific,
    )


def _node(element_id: str, label: str, name: str) -> GraphNode:
    return GraphNode(
        id=safe_element_id(element_id),
        elementId=element_id,
        label=label,  # type: ignore[arg-type]
        name=name,
    )


def _edge(element_id: str, edge_type: str, source: str, target: str) -> GraphEdge:
    return GraphEdge(
        id=safe_element_id(element_id),
        elementId=element_id,
        type=edge_type,
        source=safe_element_id(source),
        target=safe_element_id(target),
        sourceElementId=source,
        targetElementId=target,
    )


@dataclass
class _StubOntology:
    all_factors: list[str]
    conditions: list[str]
    graph_version: str = "red_flags/test"

    def get_factor_question_spec(self, name: str):
        return None


class _StubGraphClient:
    def __init__(self, segments: list[PathSegment]) -> None:
        self._segments = segments

    def paths_for_factors(self, factors: list[str]) -> list[PathSegment]:
        wanted = set(factors)
        return [seg for seg in self._segments if seg.factor in wanted]

    def build_subgraph(
        self, segments: list[PathSegment]
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []
        for seg in segments:
            nodes.setdefault(
                seg.factor_element_id,
                _node(seg.factor_element_id, "Factor", seg.factor),
            )
            nodes.setdefault(
                seg.condition_element_id,
                _node(seg.condition_element_id, "Condition", seg.condition),
            )
            if seg.via_mediation and seg.mediator and seg.mediator_element_id:
                nodes.setdefault(
                    seg.mediator_element_id,
                    _node(seg.mediator_element_id, "Factor", seg.mediator),
                )
                edges.append(
                    _edge(
                        seg.relationship_element_id,
                        seg.relationship,
                        seg.factor_element_id,
                        seg.mediator_element_id,
                    )
                )
                if seg.contributes_element_id:
                    edges.append(
                        _edge(
                            seg.contributes_element_id,
                            "CONTRIBUTES_TO",
                            seg.mediator_element_id,
                            seg.condition_element_id,
                        )
                    )
            else:
                edges.append(
                    _edge(
                        seg.relationship_element_id,
                        seg.relationship,
                        seg.factor_element_id,
                        seg.condition_element_id,
                    )
                )
            if seg.chunk_element_id:
                nodes.setdefault(
                    seg.chunk_element_id,
                    _node(seg.chunk_element_id, "Chunk", seg.chunk_id),
                )
                if seg.describes_element_id:
                    edges.append(
                        _edge(
                            seg.describes_element_id,
                            "DESCRIBES",
                            seg.chunk_element_id,
                            seg.factor_element_id,
                        )
                    )
                if seg.applies_element_id:
                    edges.append(
                        _edge(
                            seg.applies_element_id,
                            "APPLIES_TO",
                            seg.chunk_element_id,
                            seg.condition_element_id,
                        )
                    )
        return list(nodes.values()), edges


def test_collect_conditions_groups_unranked_with_path_counts():
    segments = [
        _segment(factor="Fever", condition="Infection"),
        _segment(factor="Severe pain", condition="Fracture"),
        _segment(factor="Recent trauma", condition="Fracture", is_specific=True),
    ]
    risks = collect_conditions(segments)
    assert [r.condition for r in risks] == ["Fracture", "Infection"]
    assert all(r.risk_score == 0.0 for r in risks)
    assert risks[0].path_count == 2
    assert risks[1].path_count == 1


def test_confirm_against_is_excluded_from_score():
    segments = [
        _segment(
            factor="Neuro sensory deficit",
            condition="CES",
            relationship="CONFIRM_AGAINST",
        ),
        _segment(
            factor="Fever",
            condition="Infection",
            relationship="SUGGESTIVE_OF",
        ),
    ]
    risks = collect_conditions(segments)
    assert [r.condition for r in risks] == ["Infection"]
    assert all(r.condition != "CES" for r in risks)


def test_unilateral_sensory_does_not_rank_ces():
    items = [
        ChecklistItem(
            text="tingling down my leg",
            kind="symptom",
            source="gliner",
            label="symptom",
        ),
    ]
    trace = traverse_from_turn(
        checklist=items,
        factor_states={"Neuro sensory deficit": "affirmed"},
        trace_id="confirm-against-ces",
    )
    assert "Neuro sensory deficit" in trace.matched_factors
    assert "CES" not in trace.candidate_conditions
    assert any(
        s.relationship == "CONFIRM_AGAINST" and s.condition == "CES"
        for s in trace.steps
        if s.relationship
    )

    items = [
        ChecklistItem(
            text="severe pain",
            kind="severity",
            source="pattern",
            label="symptom_severity",
        ),
        ChecklistItem(
            text="had a recent fall last week",
            kind="symptom",
            source="gliner",
            label="symptom",
        ),
    ]
    trace = traverse_from_turn(
        checklist=items,
        factor_states={"Severe pain": "affirmed", "Recent trauma": "affirmed"},
        trace_id="grouped",
    )
    assert trace.condition_risks
    assert trace.condition_traversals
    assert len(trace.condition_traversals) == len(trace.condition_risks)

    by_name = {t.condition: t for t in trace.condition_traversals}
    for risk in trace.condition_risks:
        traversal = by_name[risk.condition]
        assert traversal.risk_score == risk.risk_score
        assert traversal.rank >= 1
        assert any(
            s.action in ("traverse_direct", "traverse_mediated", "evidence_link")
            for s in traversal.steps
        )

    assert any(s.action == "match_factor" for s in trace.shared_steps)


def test_concluded_trace_selects_concluded_condition_over_higher_scoring_red_flag():
    client = _StubGraphClient(
        [
            _segment(factor="Age over 50", condition="Fracture"),
            _segment(factor="Recent trauma", condition="Fracture"),
            _segment(factor="Fever", condition="Infection", relationship="SUGGESTIVE_OF"),
        ]
    )
    ontology = _StubOntology(
        all_factors=["Age over 50", "Recent trauma", "Fever"],
        conditions=["Fracture", "Infection", "Non-specific Mechanical Cause"],
    )
    scoring_trace = GraphTraversalTrace(
        trace_id="score-1",
        title="Heuristic scoring",
        condition_risks=[
            ConditionRisk(condition="Fracture", risk_score=9.5, path_count=2),
            ConditionRisk(condition="Infection", risk_score=1.5, path_count=1),
        ],
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                risk_score=9.5,
                rank=1,
                path_count=2,
                supporting_factors=["Age over 50", "Recent trauma"],
            ),
            ConditionTraversal(
                condition="Infection",
                risk_score=1.5,
                rank=2,
                path_count=1,
                supporting_factors=["Fever"],
                scoring_factors=["Fever"],
                specific_factors=["Fever"],
            ),
        ],
    )

    trace = build_concluded_condition_trace(
        concluded_condition="Infection",
        factor_states={
            "Age over 50": "affirmed",
            "Recent trauma": "affirmed",
            "Fever": "affirmed",
        },
        graph_client=client,  # type: ignore[arg-type]
        ontology=ontology,  # type: ignore[arg-type]
        scoring_trace=scoring_trace,
    )

    assert trace.concluded_condition == "Infection"
    assert trace.candidate_conditions == ["Infection"]
    assert len(trace.condition_traversals) == 1
    assert trace.condition_traversals[0].condition == "Infection"
    assert trace.condition_traversals[0].rank == 1
    assert trace.condition_traversals[0].risk_score == 1.5
    assert [r.condition for r in trace.condition_risks] == ["Fracture", "Infection"]
    assert all(n.name != "Fracture" for n in trace.nodes)


def test_concluded_trace_polarities_exclusions_and_supporting_factors():
    client = _StubGraphClient(
        [
            _segment(
                factor="Smoking",
                condition="Fracture",
                relationship="RISK_FACTOR_FOR",
                via_mediation=True,
                mediator="Bone fragility",
                chunk_id="chunk-1",
            ),
            _segment(
                factor="Recent trauma",
                condition="Fracture",
                relationship="SUGGESTIVE_OF",
                chunk_id="chunk-2",
            ),
            _segment(
                factor="Unasked factor",
                condition="Fracture",
                relationship="RISK_FACTOR_FOR",
                chunk_id="chunk-3",
            ),
        ]
    )
    ontology = _StubOntology(
        all_factors=["Smoking", "Recent trauma", "Unasked factor", "Bone fragility"],
        conditions=["Fracture"],
    )

    trace = build_concluded_condition_trace(
        concluded_condition="Fracture",
        factor_states={
            "Smoking": "affirmed",
            "Recent trauma": "denied",
            "Unasked factor": "unknown",
        },
        graph_client=client,  # type: ignore[arg-type]
        ontology=ontology,  # type: ignore[arg-type]
    )

    by_name = {n.name: n for n in trace.nodes}
    assert set(by_name) == {"Smoking", "Bone fragility", "Recent trauma", "Fracture"}
    assert by_name["Smoking"].properties["polarity"] == "affirmed"
    assert by_name["Recent trauma"].properties["polarity"] == "denied"
    assert by_name["Bone fragility"].properties["polarity"] == "mediator"
    assert "polarity" not in by_name["Fracture"].properties

    # Chunk nodes, DESCRIBES/APPLIES_TO edges, and unasked/unknown factors are excluded.
    assert all(n.label != "Chunk" for n in trace.nodes)
    assert all(e.type not in {"DESCRIBES", "APPLIES_TO"} for e in trace.edges)
    assert "Unasked factor" not in by_name

    # supporting_factors contains affirmed factors ONLY (never denied factors or mediators).
    assert trace.condition_traversals[0].supporting_factors == ["Smoking"]
    assert "Recent trauma" not in trace.condition_traversals[0].supporting_factors
    assert "Bone fragility" not in trace.condition_traversals[0].supporting_factors
    assert any(
        s.action == "deny_factor" and s.factor == "Recent trauma"
        for s in trace.condition_traversals[0].steps
    )


def test_concluded_trace_dedupes_multi_chunk_edges_and_shared_mediator():
    client = _StubGraphClient(
        [
            # Duplicate direct segment across two chunks
            _segment(
                factor="Recent trauma",
                condition="Fracture",
                relationship="SUGGESTIVE_OF",
                chunk_id="c1",
            ),
            _segment(
                factor="Recent trauma",
                condition="Fracture",
                relationship="SUGGESTIVE_OF",
                chunk_id="c2",
            ),
            # Two factors sharing one mediator -> single CONTRIBUTES_TO edge & step
            _segment(
                factor="Smoking",
                condition="Fracture",
                relationship="RISK_FACTOR_FOR",
                via_mediation=True,
                mediator="Bone fragility",
                chunk_id="c3",
            ),
            _segment(
                factor="Corticosteroids",
                condition="Fracture",
                relationship="RISK_FACTOR_FOR",
                via_mediation=True,
                mediator="Bone fragility",
                chunk_id="c4",
            ),
        ]
    )
    ontology = _StubOntology(
        all_factors=["Recent trauma", "Smoking", "Corticosteroids", "Bone fragility"],
        conditions=["Fracture"],
    )

    trace = build_concluded_condition_trace(
        concluded_condition="Fracture",
        factor_states={
            "Recent trauma": "affirmed",
            "Smoking": "affirmed",
            "Corticosteroids": "denied",
        },
        graph_client=client,  # type: ignore[arg-type]
        ontology=ontology,  # type: ignore[arg-type]
    )

    edge_triples = [(e.source, e.target, e.type) for e in trace.edges]
    assert len(edge_triples) == len(set(edge_triples))
    contributes_edges = [e for e in trace.edges if e.type == "CONTRIBUTES_TO"]
    assert len(contributes_edges) == 1

    steps = trace.condition_traversals[0].steps
    direct_steps = [s for s in steps if s.action == "traverse_direct"]
    assert len(direct_steps) == 1
    contrib_steps = [s for s in steps if s.relationship == "CONTRIBUTES_TO"]
    assert len(contrib_steps) == 1


def test_concluded_trace_empty_edge_fallback_emits_single_condition_node():
    client = _StubGraphClient([])
    ontology = load_ontology()

    trace = build_concluded_condition_trace(
        concluded_condition="Non-specific Mechanical Cause",
        factor_states={},
        graph_client=client,  # type: ignore[arg-type]
        ontology=ontology,
    )

    assert trace.concluded_condition == "Non-specific Mechanical Cause"
    assert len(trace.condition_traversals) == 1
    assert trace.edges == []
    assert trace.condition_traversals[0].edges == []
    assert len(trace.nodes) == 1
    assert trace.nodes[0].label == "Condition"
    assert trace.nodes[0].name == "Non-specific Mechanical Cause"
    assert "polarity" not in trace.nodes[0].properties
    assert trace.condition_traversals[0].supporting_factors == []


def test_concluded_trace_expanded_layers_turn_provenance_and_v6_citations():
    from app.services.graphrag.local_graph import LocalGraphClient
    from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    ontology = load_ontology()

    extraction_history = [
        {
            "turn_index": 1,
            "thought": "Patient reports recent fall and severe 8/10 pain.",
            "accepted_factors": [
                {"factor": "Recent trauma", "state": "affirmed"},
                {"factor": "Severe pain", "state": "affirmed"},
            ],
        },
        {
            "turn_index": 2,
            "thought": "Patient denies fever and recent surgery.",
            "accepted_factors": [
                {"factor": "Fever", "state": "denied"},
                {"factor": "Recent surgery", "state": "denied"},
            ],
        },
        {
            "turn_index": 3,
            "thought": "Patient confirms long-term steroid use.",
            "accepted_factors": [
                {"factor": "Corticosteroids", "state": "affirmed"},
            ],
        },
    ]
    intake_history = [
        {
            "turn_index": 1,
            "asked_factors": ["Fever", "Recent surgery"],
            "agent_trace": {
                "decide_thought": "Screen infection and DVT risks after fall.",
            },
        },
        {
            "turn_index": 2,
            "asked_factors": ["Corticosteroids", "Saddle anaesthesia"],
            "agent_trace": {
                "decide_thought": "Check fracture steroid risk and cauda equina numbness.",
            },
        },
    ]

    trace = build_concluded_condition_trace(
        concluded_condition="Fracture",
        factor_states={
            "Recent trauma": "affirmed",
            "Severe pain": "affirmed",
            "Corticosteroids": "affirmed",
            "Fever": "denied",
            "Recent surgery": "denied",
            # Saddle anaesthesia asked in Turn 2 but left unknown/unanswered -> polarity="asked"
            "Saddle anaesthesia": "unknown",
        },
        graph_client=client,
        ontology=ontology,
        intake_history=intake_history,
        extraction_history=extraction_history,
    )

    by_label_name = {(n.label, n.name): n for n in trace.nodes}

    # Layer A (concluded): Fracture + affirmed/denied/mediator nodes connected to Fracture
    fracture = by_label_name[("Condition", "Fracture")]
    assert fracture.properties["scope"] == "concluded"
    assert "polarity" not in fracture.properties
    assert fracture.properties["first_turn"] == 4  # max_turn (3) + 1 apex marker
    assert fracture.properties["citations"]

    assert by_label_name[("Factor", "Recent trauma")].properties["scope"] == "concluded"
    assert by_label_name[("Factor", "Recent trauma")].properties["polarity"] == "affirmed"
    assert by_label_name[("Factor", "Recent trauma")].properties["first_turn"] == 1
    assert by_label_name[("Factor", "Recent trauma")].properties["recorded_turn"] == 1
    assert by_label_name[("Factor", "Recent trauma")].properties["asked_in_exam"] is False

    # Mediated 2-hop chain preserved in Layer A: Corticosteroids -> Osteoporosis -> Fracture
    osteo = by_label_name[("Factor", "Osteoporosis")]
    assert osteo.properties["scope"] == "concluded"
    assert osteo.properties["polarity"] == "mediator"
    assert osteo.properties["first_turn"] == 2  # asked at turn 2 (min(recorded=3, asked=2))

    # Multi-condition factor in Layer A keeps scope="concluded" AND aggregates v6 citations
    severe = by_label_name[("Factor", "Severe pain")]
    assert severe.properties["scope"] == "concluded"
    assert severe.properties["polarity"] == "affirmed"
    severe_cit_conds = {c["condition"] for c in severe.properties["citations"]}
    assert {"Fracture", "Malignancy", "Infection", "Non-specific Mechanical Cause"} <= severe_cit_conds

    # Layer B (other): Fever -> Infection, Recent surgery -> DVT/Infection (1-hop, NO grey mediator),
    # Saddle anaesthesia -> CES (polarity="asked")
    fever = by_label_name[("Factor", "Fever")]
    assert fever.properties["scope"] == "other"
    assert fever.properties["polarity"] == "denied"
    assert fever.properties["asked_turn"] == 1
    assert fever.properties["recorded_turn"] == 2
    assert fever.properties["first_turn"] == 1
    assert fever.properties["asked_in_exam"] is True
    assert "infection" in fever.properties["turn_reason"].lower()

    saddle = by_label_name[("Factor", "Saddle anaesthesia")]
    assert saddle.properties["scope"] == "other"
    assert saddle.properties["polarity"] == "asked"
    assert saddle.properties["asked_turn"] == 2
    assert saddle.properties["recorded_turn"] is None
    assert saddle.properties["first_turn"] == 2

    # Recent surgery -> DVT is mediated in v6 (r_69 via Endothelial injury),
    # but Layer B emits a clean 1-hop edge without adding a grey Endothelial injury node.
    assert ("Factor", "Endothelial injury") not in by_label_name
    dvt_cond = by_label_name[("Condition", "DVT")]
    assert dvt_cond.properties["scope"] == "other"
    assert "polarity" not in dvt_cond.properties
    assert dvt_cond.properties["first_turn"] == 1

    surgery_id = by_label_name[("Factor", "Recent surgery")].id
    dvt_edges = [e for e in trace.edges if e.source == surgery_id and e.target == dvt_cond.id]
    assert len(dvt_edges) == 1
    assert dvt_edges[0].properties["scope"] == "other"
    assert dvt_edges[0].properties["via_mediation"] is True
    assert dvt_edges[0].properties["mediator"] == "Endothelial injury"
    assert any(c["chunk_id"] == "r_69" and c["doi_url"] for c in dvt_edges[0].properties["citations"])

    # turn_timeline attached to the concluded Condition node
    timeline = fracture.properties["turn_timeline"]
    assert len(timeline) == 3
    assert [row["turn"] for row in timeline] == [1, 2, 3]
    assert timeline[0]["recorded_factors"] == ["Recent trauma", "Severe pain"]
    assert timeline[0]["asked_factors"] == ["Fever", "Recent surgery"]
    assert "Infection" in timeline[0]["new_conditions"]
    assert "DVT" in timeline[0]["new_conditions"]
    assert timeline[1]["asked_factors"] == ["Corticosteroids", "Saddle anaesthesia"]
    assert "CES" in timeline[1]["new_conditions"]
    assert timeline[2]["recorded_factors"] == ["Corticosteroids"]

    # Highlight scopes to concluded slice
    concluded_node_ids = {n.id for n in trace.nodes if n.properties.get("scope") == "concluded"}
    assert set(trace.highlight.node_ids) == concluded_node_ids
    client.close()


def test_concluded_trace_isolated_concluded_condition_still_includes_other_layer():
    from app.services.graphrag.local_graph import LocalGraphClient
    from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    ontology = load_ontology()

    trace = build_concluded_condition_trace(
        concluded_condition="Non-specific Mechanical Cause",
        factor_states={"Fever": "denied"},
        graph_client=client,
        ontology=ontology,
        intake_history=[
            {
                "turn_index": 1,
                "asked_factors": ["Fever"],
                "agent_trace": {"decide_thought": "Rule out spinal infection."},
            }
        ],
        extraction_history=[
            {
                "turn_index": 2,
                "accepted_factors": [{"factor": "Fever", "state": "denied"}],
            }
        ],
    )

    by_label_name = {(n.label, n.name): n for n in trace.nodes}
    mech = by_label_name[("Condition", "Non-specific Mechanical Cause")]
    assert mech.properties["scope"] == "concluded"
    assert "neighborhood" not in mech.properties
    assert ("Factor", "Fever") in by_label_name
    assert by_label_name[("Factor", "Fever")].properties["scope"] == "other"
    assert ("Condition", "Infection") in by_label_name
    inf = by_label_name[("Condition", "Infection")]
    assert inf.properties["scope"] == "other"
    nb_factors = {item["factor"] for item in inf.properties.get("neighborhood", [])}
    assert {"Fever", "Chills", "Night sweats", "IV drug user"}.issubset(nb_factors)
    assert len(trace.edges) == 1
    assert trace.edges[0].properties["scope"] == "other"
    client.close()


def test_concluded_trace_timeline_dedupes_reextracted_factors_across_turns():
    from app.services.graphrag.local_graph import LocalGraphClient
    from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    ontology = load_ontology()

    trace = build_concluded_condition_trace(
        concluded_condition="Fracture",
        factor_states={"Severe pain": "affirmed", "Recent trauma": "affirmed"},
        graph_client=client,
        ontology=ontology,
        extraction_history=[
            {
                "turn_index": 1,
                "accepted_factors": [{"factor": "Severe pain", "state": "affirmed"}],
            },
            {
                "turn_index": 2,
                "accepted_factors": [
                    {"factor": "Severe pain", "state": "affirmed"},
                    {"factor": "Recent trauma", "state": "affirmed"},
                ],
            },
        ],
    )
    fracture = next(n for n in trace.nodes if n.label == "Condition" and n.name == "Fracture")
    timeline = fracture.properties["turn_timeline"]
    assert timeline[0]["recorded_factors"] == ["Severe pain"]
    assert timeline[1]["recorded_factors"] == ["Recent trauma"]
    client.close()

