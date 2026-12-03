"""Model-facing graph text is a path line, not a source paragraph."""

from __future__ import annotations

from app.services.agentic_graph_rag.ontology import RedFlagOntology
from app.services.agentic_graph_rag.tools import ToolContext, tool_get_condition_evidence
from app.services.graphrag.graph_client_protocol import PathSegment
from app.services.question_brief import build_question_graph_packet

_PROSE = "This long paragraph about steroids and fracture risk should not appear."


def _segment(*, chunk_id: str, via_mediation: bool = False) -> PathSegment:
    return PathSegment(
        factor="Long-term steroid use",
        factor_element_id="f",
        condition="Vertebral fracture",
        condition_element_id="c",
        relationship="ASSOCIATED_WITH",
        relationship_element_id="r",
        path_type="mediated" if via_mediation else "direct",
        via_mediation=via_mediation,
        mediator="Bone fragility" if via_mediation else None,
        chunk_id=chunk_id,
        chunk_string=_PROSE,
    )


class _Client:
    def __init__(self, segments: list[PathSegment]) -> None:
        self._segments = segments

    def paths_for_factors(self, factors: list[str]) -> list[PathSegment]:
        return list(self._segments)


def test_question_packet_uses_path_lines_not_chunk_text(monkeypatch):
    from app.config import settings
    import app.services.graphrag as graphrag
    import app.services.question_brief as question_brief

    monkeypatch.setattr(settings, "graphrag_load", True)
    monkeypatch.setattr(question_brief, "_match_question_factors", lambda _question: [])
    monkeypatch.setattr(
        graphrag,
        "get_graph_client",
        lambda: _Client([_segment(chunk_id="chunk-9"), _segment(chunk_id="chunk-9")]),
    )

    packet = build_question_graph_packet(
        ["what does that mean?"],
        asked_factor="Long-term steroid use",
    )

    link = "Long-term steroid use -[ASSOCIATED_WITH]-> Vertebral fracture"
    assert link in packet
    assert _PROSE not in packet
    assert "Chroma snippet" not in packet
    assert "Graph links:" in packet


def test_question_packet_includes_mediated_middle_factor(monkeypatch):
    from app.config import settings
    import app.services.graphrag as graphrag
    import app.services.question_brief as question_brief

    monkeypatch.setattr(settings, "graphrag_load", True)
    monkeypatch.setattr(question_brief, "_match_question_factors", lambda _question: [])
    monkeypatch.setattr(
        graphrag,
        "get_graph_client",
        lambda: _Client([_segment(chunk_id="chunk-2", via_mediation=True)]),
    )

    packet = build_question_graph_packet(
        ["what does that mean?"],
        asked_factor="Long-term steroid use",
    )
    assert (
        "Long-term steroid use -[ASSOCIATED_WITH]-> Bone fragility -> Vertebral fracture"
        in packet
    )
    assert _PROSE not in packet


def test_condition_evidence_observation_keeps_paths_and_chunk_ids(monkeypatch):
    import app.services.graphrag as graphrag

    ontology = RedFlagOntology(
        graph_version="test",
        conditions=("Vertebral fracture",),
        factors_by_condition={"Vertebral fracture": ("Long-term steroid use",)},
        mediators=(),
        relations=("ASSOCIATED_WITH",),
        all_factors=("Long-term steroid use",),
    )
    monkeypatch.setattr(
        graphrag,
        "get_graph_client",
        lambda: _Client(
            [
                _segment(chunk_id="chunk-9"),
                _segment(chunk_id="chunk-10"),
            ]
        ),
    )
    result = tool_get_condition_evidence(
        ToolContext(checklist=[], chunk_matches=[], ontology=ontology),
        condition="Vertebral fracture",
    )

    assert result.ok
    assert _PROSE not in result.observation
    assert "snippet" not in result.observation
    assert "Long-term steroid use -[ASSOCIATED_WITH]-> Vertebral fracture" in result.observation
    assert result.observation.count("ASSOCIATED_WITH") == 1
    assert result.chunk_ids == ["chunk-9", "chunk-10"]
    assert result.data["paths"][0]["chunk_id"] == "chunk-9"
    assert "snippet" not in result.data["paths"][0]
