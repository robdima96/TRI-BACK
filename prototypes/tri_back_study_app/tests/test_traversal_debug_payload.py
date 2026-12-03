"""Tests for per-condition traversal debug payloads."""

from tri_back_study_app.graph.cytoscape_builder import (
    build_traversal_debug_payload,
    traversal_debug_json,
)
from tri_back_study_app.graph.schemas import (
    ConditionRisk,
    ConditionTraversal,
    GraphTraversalTrace,
    TraversalStep,
)


def test_build_traversal_debug_payload_groups_conditions():
    trace = GraphTraversalTrace(
        trace_id="t1",
        title="Test traversal",
        shared_steps=[
            TraversalStep(step=1, action="match_factor", factor="Severe pain"),
        ],
        condition_risks=[
            ConditionRisk(condition="Fracture", risk_score=5.5, path_count=2),
            ConditionRisk(condition="Infection", risk_score=2.0, path_count=1),
        ],
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                risk_score=5.5,
                rank=1,
                path_count=2,
                supporting_factors=["Severe pain"],
                steps=[
                    TraversalStep(
                        step=2,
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
                steps=[
                    TraversalStep(
                        step=3,
                        action="traverse_direct",
                        factor="Fever",
                        condition="Infection",
                        relationship="SUGGESTIVE_OF",
                    )
                ],
            ),
        ],
    )
    payload = build_traversal_debug_payload(trace)
    assert len(payload["conditions"]) == 2
    assert payload["conditions"][0]["condition"] == "Fracture"
    assert payload["conditions"][0]["riskScore"] == 5.5
    assert payload["sharedSteps"][0]["summary"].startswith("Matched factor")

    raw = traversal_debug_json(trace)
    assert "Fracture" in raw
    assert "Infection" in raw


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
