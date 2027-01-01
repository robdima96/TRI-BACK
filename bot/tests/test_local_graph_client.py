"""Tests for local CSV graph client."""

from __future__ import annotations

import pytest

from app.services.graphrag.csv_rows import load_chunks, parse_evidence_citation
from app.services.graphrag.elements import merge_elements
from app.services.graphrag.local_graph import (
    LocalGraphClient,
    get_graph_client,
    reset_graph_client_cache,
)
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.services.graphrag.schemas import GraphNode

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def test_paths_for_factors_fracture():
    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    segments = client.paths_for_factors(["Recent trauma", "Severe pain"])
    conditions = {s.condition for s in segments}
    assert "Fracture" in conditions
    assert segments
    client.close()


def test_paths_for_chunks():
    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    segments = client.paths_for_chunks(["r_2"])
    assert len(segments) >= 1
    assert segments[0].chunk_id == "r_2"
    assert segments[0].condition == "Fracture"
    client.close()


def test_paths_for_seeds_dedupes():
    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    segments = client.paths_for_seeds(["Recent trauma"], ["r_2"])
    keys = {(s.factor, s.condition, s.chunk_id) for s in segments}
    assert len(keys) == len(segments)
    client.close()


def test_get_graph_client_is_process_wide_singleton():
    reset_graph_client_cache()
    a = get_graph_client()
    b = get_graph_client()
    assert a is b
    reset_graph_client_cache()
    c = get_graph_client()
    assert c is not a


def test_parse_evidence_citation_covers_all_97_v6_rows():
    rows = load_chunks(DEFAULT_CSV_PATH)
    assert len(rows) == 97
    by_id = {row.chunk_id: row for row in rows}

    # Check every single v6 row parses cleanly with no raw "tbd" leaking through
    for row in rows:
        cit = parse_evidence_citation(row.evidence, row.evidence_level)
        assert set(cit.keys()) == {
            "title",
            "author",
            "year",
            "authority",
            "doi_url",
            "evidence_level",
        }
        for val in cit.values():
            assert val.casefold() != "tbd", (row.chunk_id, cit)
        if row.chunk_id in {"r_52", "r_61"}:
            assert cit["doi_url"] == ""
            assert cit["title"] == ""
            assert cit["evidence_level"] == ""
        else:
            assert cit["title"], row.chunk_id
            assert cit["author"], row.chunk_id
            assert cit["year"].isdigit(), (row.chunk_id, cit["year"])
            assert cit["authority"], row.chunk_id
            assert cit["doi_url"].startswith("https://"), (row.chunk_id, cit["doi_url"])
            assert cit["evidence_level"] in {"SRMA", "OBS"}, (row.chunk_id, cit["evidence_level"])

    # Spot-check specific formats: doi.org, hdl.handle.net, ncbi.nlm.nih.gov, jospt.org, bare URLs, tbd
    c1 = parse_evidence_citation(by_id["r_1"].evidence, by_id["r_1"].evidence_level)
    assert c1["title"] == "The diagnostic value of Red Flags in thoracolumbar pain: a systematic review"
    assert c1["author"] == "Maselli F"
    assert c1["year"] == "2022"
    assert c1["authority"] == "Disability and Rehabilitation"
    assert c1["doi_url"] == "https://doi.org/10.1080/09638288.2020.1804626"
    assert c1["evidence_level"] == "SRMA"

    c16 = parse_evidence_citation(by_id["r_16"].evidence, by_id["r_16"].evidence_level)
    assert c16["doi_url"] == "https://hdl.handle.net/20.500.14242/101517"
    assert c16["year"] == "2019"

    c74 = parse_evidence_citation(by_id["r_74"].evidence, by_id["r_74"].evidence_level)
    assert c74["doi_url"] == "https://www.ncbi.nlm.nih.gov/books/NBK572334/"
    assert c74["author"] == "Chiodo Anthony"

    c83 = parse_evidence_citation(by_id["r_83"].evidence, by_id["r_83"].evidence_level)
    assert c83["doi_url"] == "https://www.jospt.org/doi/10.2519/jospt.2020.9635"

    # Bare URLs without "doi:" prefix (r_79 and r_85)
    c79 = parse_evidence_citation(by_id["r_79"].evidence, by_id["r_79"].evidence_level)
    assert c79["doi_url"] == "https://doi.org/10.1186/s12891-017-1534-0"
    assert c79["author"] == "Sadler Sean"
    assert c79["year"] == "2017"

    c85 = parse_evidence_citation(by_id["r_85"].evidence, by_id["r_85"].evidence_level)
    assert c85["doi_url"] == "https://doi.org/10.1007/s13244-018-0638-x"
    assert c85["author"] == "Perolat, Romain"
    assert c85["year"] == "2018"

    # tbd entries (r_52 and r_61)
    for cid in ("r_52", "r_61"):
        ctbd = parse_evidence_citation(by_id[cid].evidence, by_id[cid].evidence_level)
        assert ctbd == {
            "title": "",
            "author": "",
            "year": "",
            "authority": "",
            "doi_url": "",
            "evidence_level": "",
        }


def test_local_graph_build_subgraph_merges_multicondition_and_mediated_citations():
    client = LocalGraphClient(csv_path=DEFAULT_CSV_PATH)
    # Severe pain spans 6 conditions in v6: Fracture (r_5), Malignancy (r_25),
    # Infection (r_42), AAA (r_52 tbd), DVT (r_61 tbd), Non-specific Mechanical Cause (r_84).
    segments = client.paths_for_factors(["Severe pain", "Corticosteroids"])
    assert any(seg.citation.get("doi_url") for seg in segments)
    nodes, edges = client.build_subgraph(segments)

    node_by_name = {(n.label, n.name): n for n in nodes}
    severe_node = node_by_name[("Factor", "Severe pain")]
    severe_cits = severe_node.properties.get("citations") or []
    severe_conditions = {c["condition"] for c in severe_cits}
    assert {
        "Fracture",
        "Malignancy",
        "Infection",
        "AAA",
        "DVT",
        "Non-specific Mechanical Cause",
    } <= severe_conditions

    by_cond = {c["condition"]: c for c in severe_cits}
    assert by_cond["Fracture"]["doi_url"] == "https://doi.org/10.1080/09638288.2020.1804626"
    assert by_cond["Malignancy"]["doi_url"] == "https://hdl.handle.net/20.500.14242/101517"
    assert by_cond["Non-specific Mechanical Cause"]["doi_url"] == "https://doi.org/10.1016/S0140-6736(16)30970-9"
    assert by_cond["AAA"]["doi_url"] == ""
    assert by_cond["AAA"]["chunk_id"] == "r_52"
    assert by_cond["DVT"]["doi_url"] == ""
    assert by_cond["DVT"]["chunk_id"] == "r_61"

    # Mediated path: Corticosteroids -> Osteoporosis -[CONTRIBUTES_TO]-> Fracture (r_6)
    contrib_edges = [e for e in edges if e.type == "CONTRIBUTES_TO"]
    assert contrib_edges
    assert any(
        any(c.get("chunk_id") == "r_6" and c.get("doi_url") for c in (e.properties.get("citations") or []))
        for e in contrib_edges
    )

    # merge_elements deduplicates citations cleanly without dropping prior citations
    n_a = GraphNode(
        id="n_1",
        elementId="e1",
        label="Factor",
        name="Severe pain",
        properties={"citations": [{"chunk_id": "r_5", "condition": "Fracture", "relationship": "ASSOCIATED_WITH", "doi_url": "https://a"}]},
    )
    n_b = GraphNode(
        id="n_1",
        elementId="e1",
        label="Factor",
        name="Severe pain",
        properties={"citations": [
            {"chunk_id": "r_5", "condition": "Fracture", "relationship": "ASSOCIATED_WITH", "doi_url": "https://a"},
            {"chunk_id": "r_25", "condition": "Malignancy", "relationship": "ASSOCIATED_WITH", "doi_url": "https://b"},
        ]},
    )
    merged_nodes, _ = merge_elements([n_a, n_b], [])
    assert len(merged_nodes) == 1
    assert len(merged_nodes[0].properties["citations"]) == 2
    client.close()
