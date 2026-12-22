"""Structural Cytoscape payloads; presentation sizing lives in TriBackCy JS."""

from __future__ import annotations

from tri_back_study_app.graph.cytoscape_builder import build_cytoscape_elements


class _Node:
    def __init__(self, id: str, name: str, label: str, properties: dict | None = None):
        self.id = id
        self.name = name
        self.label = label
        self.properties = properties or {}


def test_build_elements_is_structural_only():
    elements = build_cytoscape_elements(
        nodes=[_Node("c1", "Non-specific Mechanical Cause", "Condition")],
        edges=[],
        highlight_node_ids={"c1"},
    )
    data = elements[0]["data"]
    assert data["id"] == "c1"
    assert data["label"] == "Non-specific Mechanical Cause"
    assert data["nodeType"] == "Condition"
    assert data["highlighted"] is True
    assert data["polarity"] == ""
    assert "askTarget" not in data
    assert "dimmed" not in data
    assert "size" not in data
    assert "textMaxWidth" not in data
    assert "color" not in data


def test_factor_polarity_normalizes_unknown_or_empty_to_mediator():
    elements = build_cytoscape_elements(
        nodes=[
            _Node("f1", "Smoking", "Factor", {"polarity": "denied"}),
            _Node("f2", "Age over 70", "Factor", {"polarity": "affirmed"}),
            _Node("f3", "Osteoporosis", "Factor", {"polarity": "maybe"}),
            _Node("f4", "Steroid use", "Factor", {}),
            _Node("f5", "Bone fragility", "Factor", {"polarity": "mediator"}),
            _Node("c1", "Fracture", "Condition", {"polarity": "affirmed"}),
        ],
        edges=[],
    )
    by_id = {el["data"]["id"]: el["data"] for el in elements}
    assert by_id["f1"]["polarity"] == "denied"
    assert by_id["f2"]["polarity"] == "affirmed"
    assert by_id["f3"]["polarity"] == "mediator"
    assert by_id["f4"]["polarity"] == "mediator"
    assert by_id["f5"]["polarity"] == "mediator"
    assert by_id["c1"]["polarity"] == ""
    for data in by_id.values():
        assert "askTarget" not in data
        assert "dimmed" not in data
