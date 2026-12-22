"""Tests for single-condition Arm 3 graph payload selection and serialization."""

import json

from tri_back_study_app.graph.cytoscape_builder import (
    arm3_graph_json,
    build_arm3_graph_payload,
    select_top_condition_traversal,
)
from tri_back_study_app.graph.schemas import (
    ConditionRisk,
    ConditionTraversal,
    GraphNode,
    GraphTraversalTrace,
    TraversalStep,
)


def test_select_top_condition_prefers_concluded_over_heuristic_rank_one():
    trace = GraphTraversalTrace(
        trace_id="t1",
        title="Test traversal",
        concluded_condition="Infection",
        condition_risks=[
            ConditionRisk(condition="Fracture", risk_score=8.5, path_count=2),
            ConditionRisk(condition="Infection", risk_score=2.0, path_count=1),
        ],
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                risk_score=8.5,
                rank=1,
                path_count=2,
                supporting_factors=["Severe pain"],
                steps=[
                    TraversalStep(
                        step=1,
                        action="traverse_direct",
                        factor="Severe pain",
                        condition="Fracture",
                        relationship="RISK_FACTOR_FOR",
                    )
                ],
            ),
            ConditionTraversal(
                condition="Infection",
                risk_score=2.0,
                rank=2,
                path_count=1,
                supporting_factors=["Fever"],
                nodes=[
                    GraphNode(
                        id="f-fever",
                        elementId="factor:Fever",
                        label="Factor",
                        name="Fever",
                        properties={"polarity": "affirmed"},
                    ),
                    GraphNode(
                        id="f-chills",
                        elementId="factor:Chills",
                        label="Factor",
                        name="Chills",
                        properties={"polarity": "denied"},
                    ),
                    GraphNode(
                        id="f-med",
                        elementId="factor:Systemic response",
                        label="Factor",
                        name="Systemic response",
                        properties={"polarity": "mediator"},
                    ),
                    GraphNode(
                        id="c-inf",
                        elementId="condition:Infection",
                        label="Condition",
                        name="Infection",
                    ),
                ],
                steps=[
                    TraversalStep(step=1, action="match_factor", factor="Fever"),
                    TraversalStep(step=2, action="deny_factor", factor="Chills"),
                    TraversalStep(
                        step=3,
                        action="traverse_direct",
                        factor="Fever",
                        condition="Infection",
                        relationship="SUGGESTIVE_OF",
                    ),
                ],
            ),
        ],
    )

    selected = select_top_condition_traversal(trace)
    assert selected is not None
    assert selected.condition == "Infection"

    payload = build_arm3_graph_payload(trace)
    assert payload["condition"] == "Infection"
    assert payload["supportingFactors"] == ["Fever"]
    assert payload["deniedFactors"] == ["Chills"]
    assert payload["hasMediators"] is True
    assert len(payload["steps"]) == 3
    assert payload["steps"][0]["summary"] == "Affirmed: Fever"
    assert payload["steps"][1]["summary"] == "Asked and denied: Chills"

    raw = arm3_graph_json(trace)
    assert raw is not None
    parsed = json.loads(raw)
    assert parsed["condition"] == "Infection"
    assert parsed["deniedFactors"] == ["Chills"]
    assert parsed["hasMediators"] is True


def test_build_arm3_payload_without_mediators_sets_flag_false():
    trace = GraphTraversalTrace(
        trace_id="t-no-med",
        title="No mediators",
        concluded_condition="Fracture",
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                risk_score=4.0,
                rank=1,
                path_count=1,
                supporting_factors=["Recent trauma"],
                nodes=[
                    GraphNode(
                        id="f1",
                        elementId="factor:Recent trauma",
                        label="Factor",
                        name="Recent trauma",
                        properties={"polarity": "affirmed"},
                    ),
                    GraphNode(
                        id="c1",
                        elementId="condition:Fracture",
                        label="Condition",
                        name="Fracture",
                    ),
                ],
                steps=[],
            )
        ],
    )
    payload = build_arm3_graph_payload(trace)
    assert payload["deniedFactors"] == []
    assert payload["hasMediators"] is False


def test_traversal_step_accepts_confirmed_bool():
    step = TraversalStep.model_validate(
        {
            "step": 1,
            "action": "checklist_item",
            "checklist_item": {
                "text": "low back pain",
                "kind": "symptom",
                "source": "pattern",
                "label": "symptom",
                "id": "c1",
                "confirmed": False,
            },
        }
    )
    assert step.checklist_item["confirmed"] is False
    trace = GraphTraversalTrace.model_validate(
        {
            "trace_id": "t-confirmed",
            "title": "confirmed-bool",
            "steps": [step.model_dump()],
        }
    )
    assert trace.steps[0].checklist_item["confirmed"] is False


def test_traversal_step_accepts_kg_factors_and_offsets():
    step = TraversalStep.model_validate(
        {
            "step": 1,
            "action": "checklist_item",
            "checklist_item": {
                "text": "pulmonary tuberculosis",
                "kind": "comorbidity",
                "source": "slot_answer",
                "label": "comorbidity",
                "id": "cl_tb",
                "start": 0,
                "end": 24,
                "kg_factors": "Previous infection",
            },
        }
    )
    assert step.checklist_item["start"] == 0
    assert step.checklist_item["end"] == 24
    assert step.checklist_item["kg_factors"] == "Previous infection"
    trace = GraphTraversalTrace.model_validate(
        {
            "trace_id": "t-kg-factors",
            "title": "kg-factors",
            "steps": [step.model_dump()],
        }
    )
    item = trace.steps[0].checklist_item
    assert item["start"] == 0
    assert item["end"] == 24
    assert item["kg_factors"] == "Previous infection"


def test_agentic_drawing_validates_as_graph_traversal_trace():
    trace = GraphTraversalTrace.model_validate(
        {
            "trace_id": "agentic-compact",
            "title": "Chat turn",
            "inference": "agentic",
            "nodes": [
                {
                    "id": "n-male",
                    "elementId": "n-male",
                    "label": "Factor",
                    "name": "Male sex",
                }
            ],
            "edges": [
                {
                    "id": "e-1",
                    "elementId": "e-1",
                    "type": "RISK_FACTOR_FOR",
                    "source": "n-male",
                    "target": "n-aaa",
                    "sourceElementId": "n-male",
                    "targetElementId": "n-aaa",
                }
            ],
            "condition_traversals": [
                {
                    "condition": "AAA",
                    "risk_score": 0.0,
                    "rank": 1,
                    "path_count": 1,
                    "steps": [
                        {
                            "step": 1,
                            "action": "traverse_direct",
                            "factor": "Male sex",
                            "condition": "AAA",
                            "relationship": "RISK_FACTOR_FOR",
                        }
                    ],
                }
            ],
        }
    )
    assert trace.inference == "agentic"
    assert trace.condition_traversals[0].steps[0].action == "traverse_direct"
    assert trace.condition_traversals[0].risk_score == 0.0
