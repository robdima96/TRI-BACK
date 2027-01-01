"""Tests for v6 lookup, Arm 2 step reasoning, Arm 3 payload, and style config."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from tri_back_study_app.adapters.base import ChatTurnResult
from tri_back_study_app.adapters.http_client import chat_turn_from_payload
from tri_back_study_app.adapters.presentation import apply_arm_presentation
import tri_back_study_app.config as study_config
from tri_back_study_app.graph import (
    arm3_graph_json,
    build_arm3_graph_payload,
    build_cytoscape_elements,
    build_reasoning_steps,
    citations_for_factor,
    edges_for_condition,
    edges_for_factor,
    parse_evidence_citation,
    reasoning_steps_from_text,
    reasoning_text,
)
from tri_back_study_app.graph.schemas import (
    ConditionTraversal,
    GraphEdge,
    GraphHighlight,
    GraphNode,
    GraphTraversalTrace,
    TraversalStep,
)
from tri_back_study_app.graph.v6_lookup import clear_v6_cache, resolve_v6_csv_path
from tri_back_study_app.models.chat_types import empty_message, normalize_reasoning_steps

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_graph_style_config_normalization_and_presentation_overrides(monkeypatch):
    # Study app locks to the single radial graph view (Tree & Replay are archived).
    assert study_config.VALID_GRAPH_STYLES == ("basic",)
    assert study_config.GRAPH_STYLE_LOCK is True
    assert study_config.normalize_graph_style("TREE") == "basic"
    assert study_config.normalize_graph_style("Replay") == "basic"
    assert study_config.normalize_graph_style("invalid") == "basic"
    assert study_config.normalize_graph_style(None) == "basic"

    trace_dict = {
        "trace_id": "t-style",
        "concluded_condition": "Fracture",
        "condition_traversals": [
            {
                "condition": "Fracture",
                "rank": 1,
                "risk_score": 1.0,
                "supporting_factors": ["Recent trauma"],
                "nodes": [
                    {
                        "id": "f1",
                        "elementId": "f1",
                        "label": "Factor",
                        "name": "Recent trauma",
                        "properties": {"polarity": "affirmed"},
                    },
                    {
                        "id": "c1",
                        "elementId": "c1",
                        "label": "Condition",
                        "name": "Fracture",
                    },
                ],
                "edges": [],
                "steps": [],
                "highlight": {"node_ids": ["f1", "c1"], "edge_ids": []},
            }
        ],
    }

    # Default study presentation locks to basic radial view with switcher disabled,
    # even if legacy style env values like "tree" are passed.
    monkeypatch.setattr(study_config, "GRAPH_DEFAULT_STYLE", "tree")
    monkeypatch.setattr(study_config, "GRAPH_STYLE_LOCK", True)

    locked = apply_arm_presentation(
        ChatTurnResult(session_id="s1", response="ok", graph_traversal=trace_dict),
        3,
    )
    payload_locked = json.loads(locked.graph_json or "{}")
    assert payload_locked["styleConfig"] == {"defaultStyle": "basic", "allowSwitch": False}

    # Explicit overrides still pass through for compatibility with Evaluation tests.
    eval_turn = apply_arm_presentation(
        ChatTurnResult(session_id="s1", response="ok", graph_traversal=trace_dict),
        3,
        graph_default_style="basic",
        graph_allow_switch=True,
    )
    payload_eval = json.loads(eval_turn.graph_json or "{}")
    assert payload_eval["styleConfig"] == {"defaultStyle": "basic", "allowSwitch": True}


def test_v6_citation_parser_handles_standard_bare_url_and_tbd():
    std = parse_evidence_citation(
        "title: Framework | author: Finucane L | year: 2020 | authority: JOSPT | doi: https://doi.org/10.2519/jospt.2020.9971",
        "SRMA",
    )
    assert std["title"] == "Framework"
    assert std["author"] == "Finucane L"
    assert std["year"] == "2020"
    assert std["authority"] == "JOSPT"
    assert std["doi_url"] == "https://doi.org/10.2519/jospt.2020.9971"
    assert std["evidence_level"] == "SRMA"

    bare = parse_evidence_citation(
        "title: Facet joint syndrome | author: Perolat, Romain | year: 2018 | authority: Insights into Imaging | https://doi.org/10.1007/s13244-018-0638-x",
        "SRMA",
    )
    assert bare["doi_url"] == "https://doi.org/10.1007/s13244-018-0638-x"

    tbd = parse_evidence_citation("tbd", "tbd")
    assert tbd["doi_url"] == ""
    assert tbd["title"] == ""
    assert tbd["evidence_level"] == ""


def test_v6_lookup_reads_real_csv_and_handles_r52_r61_r79_r85():
    csv_path = resolve_v6_csv_path()
    assert csv_path is not None and csv_path.is_file()

    # Bare URLs without a doi: prefix (Lumbar stiffness; Osteoarthritis -> Non-specific Mechanical Cause)
    stiff_cits = citations_for_factor("Lumbar stiffness", "Non-specific Mechanical Cause")
    assert stiff_cits
    assert stiff_cits[0]["doi_url"] == "https://doi.org/10.1186/s12891-017-1534-0"

    oa_cits = citations_for_factor("Osteoarthritis", "Non-specific Mechanical Cause")
    assert oa_cits
    assert oa_cits[0]["doi_url"] == "https://doi.org/10.1007/s13244-018-0638-x"

    # Placeholder tbd evidence entries (Severe pain -> AAA / DVT) normalize to empty doi_url
    aaa_severe = citations_for_factor("Severe pain", "AAA")
    assert aaa_severe
    assert aaa_severe[0]["doi_url"] == ""
    assert aaa_severe[0]["evidence_level"] == ""

    dvt_severe = citations_for_factor("Severe pain", "DVT")
    assert dvt_severe
    assert dvt_severe[0]["doi_url"] == ""

    # Multi-condition factor & mediated edge
    surgery_edges = edges_for_factor("Recent surgery")
    dvt_rows = [r for r in surgery_edges if r["condition"] == "DVT"]
    assert dvt_rows
    assert dvt_rows[0]["via_mediation"] is True
    assert dvt_rows[0]["mediator"] == "Endothelial injury"
    assert dvt_rows[0]["citation"]["doi_url"].startswith("https://")

    # Condition neighborhood lookup
    inf_edges = edges_for_condition("Infection")
    inf_factors = {r["factor"] for r in inf_edges}
    assert {"Fever", "Chills", "Night sweats", "IV drug user"}.issubset(inf_factors)


def test_v6_lookup_fails_gracefully_when_csv_absent(monkeypatch):
    clear_v6_cache()
    monkeypatch.setattr(
        "tri_back_study_app.graph.v6_lookup.resolve_v6_csv_path",
        lambda: None,
    )
    assert citations_for_factor("Severe pain") == []
    assert edges_for_factor("Severe pain") == []
    assert edges_for_condition("Infection") == []


def test_chat_turn_and_empty_message_normalize_reasoning_steps():
    raw_steps = [
        {"title": "  What you shared  ", "summary": "  Pain started after a fall.  "},
        {"title": "   ", "summary": "No numbness or bladder changes were reported."},
        {"title": "Blank summary should be dropped", "summary": "   "},
        *[{"title": f"Step {i}", "summary": f"Detail {i}"} for i in range(3, 18)],
    ]
    turn = chat_turn_from_payload(
        {"session_id": "s1", "response": "See a doctor.", "reasoning_steps": raw_steps}
    )
    assert len(turn.reasoning_steps) == 15
    assert turn.reasoning_steps[0] == {
        "title": "What you shared",
        "summary": "Pain started after a fall.",
    }
    assert turn.reasoning_steps[1] == {
        "title": "Step 2",
        "summary": "No numbness or bladder changes were reported.",
    }

    msg = empty_message(
        message_id="m1",
        role="assistant",
        content="See a doctor.",
        timestamp="2026-12-21T00:00:00Z",
        reasoning_steps=turn.reasoning_steps,
    )
    assert len(msg["reasoning_steps"]) == 15
    assert len(normalize_reasoning_steps(raw_steps, max_items=5)) == 5
    assert normalize_reasoning_steps(None) == []


def test_arm2_prefers_llm_steps_and_hides_on_questions_and_other_arms():
    llm_steps = [
        {"title": "What you shared", "summary": "You noted severe back pain after falling."},
        {"title": "Checks completed", "summary": "You did not report numbness or fever."},
        {"title": "Next step", "summary": "An urgent in-person check is recommended."},
    ]
    arm2 = apply_arm_presentation(
        ChatTurnResult(
            session_id="s1",
            response="Please visit urgent care today.",
            disposition_turn=True,
            reasoning_steps=llm_steps,
        ),
        2,
    )
    assert arm2.reasoning_steps == llm_steps
    assert arm2.reasoning_text is not None
    assert "What you shared: You noted severe back pain after falling." in arm2.reasoning_text
    assert not arm2.reasoning_text.startswith("1. ")

    # Question turn on Arm 2 hides reasoning
    arm2_q = apply_arm_presentation(
        ChatTurnResult(
            session_id="s1",
            response="Do you have any numbness?",
            question_mode=True,
            reasoning_steps=llm_steps,
        ),
        2,
    )
    assert arm2_q.reasoning_steps == []
    assert arm2_q.reasoning_text is None

    # Arm 1 and Arm 3 clear reasoning_steps
    arm1 = apply_arm_presentation(
        ChatTurnResult(
            session_id="s1",
            response="Please visit urgent care today.",
            disposition_turn=True,
            reasoning_steps=llm_steps,
        ),
        1,
    )
    assert arm1.reasoning_steps == []
    assert arm1.reasoning_text is None

    arm3 = apply_arm_presentation(
        ChatTurnResult(
            session_id="s1",
            response="Please visit urgent care today.",
            disposition_turn=True,
            reasoning_steps=llm_steps,
        ),
        3,
    )
    assert arm3.reasoning_steps == []
    assert arm3.reasoning_text is None


def test_deterministic_reasoning_fallback_uses_v6_and_restores_from_text():
    trace = GraphTraversalTrace(
        trace_id="t-v6",
        concluded_condition="Fracture",
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                rank=1,
                risk_score=1.0,
                supporting_factors=["Recent trauma"],
                steps=[
                    TraversalStep(step=1, action="match_factor", factor="Recent trauma"),
                    TraversalStep(step=2, action="deny_factor", factor="Fever"),
                ],
                nodes=[
                    GraphNode(
                        id="f1",
                        elementId="f1",
                        label="Factor",
                        name="Recent trauma",
                        properties={"polarity": "affirmed", "scope": "concluded"},
                    ),
                    GraphNode(
                        id="f2",
                        elementId="f2",
                        label="Factor",
                        name="Fever",
                        properties={"polarity": "denied", "scope": "other"},
                    ),
                ],
            )
        ],
    )
    steps = build_reasoning_steps(trace)
    assert 2 <= len(steps) <= 5
    assert all(s["title"] != "Next step & reminder" for s in steps)
    joined = " ".join(f"{s['title']}: {s['summary']}" for s in steps)
    assert "Recent trauma" in joined
    assert "Fever" in joined
    assert "Next step & reminder" not in joined
    assert "r_2" not in joined
    assert "-[" not in joined
    assert "The patient reports" not in joined

    # Verbatim Step 2 decide_thought steps preserve actual LLM wording and omit Next step & reminder
    verbatim_steps = build_reasoning_steps(
        trace,
        intake_history=[
            {
                "turn_index": 1,
                "asked_factors": ["Fever", "Recent trauma"],
                "decide_thought": (
                    "The patient reports severe night pain. Screening fever and trauma "
                    "to check infection and fracture pathways."
                ),
            }
        ],
        final_decide_thought="The patient confirmed trauma with severe pain; advising urgent care.",
    )
    assert verbatim_steps == [
        {
            "title": "Checking Fever and Recent trauma",
            "summary": (
                "The patient reports severe night pain. Screening fever and trauma "
                "to check infection and fracture pathways."
            ),
        },
        {
            "title": "Final assessment",
            "summary": "The patient confirmed trauma with severe pain; advising urgent care.",
        },
    ]

    # Legacy Next step & reminder cards are filtered out of llm_steps and reasoning_steps_from_text
    cleaned_llm = build_reasoning_steps(
        trace,
        llm_steps=[
            {"title": "Checking Fever", "summary": "Checked fever."},
            {"title": "Next step & reminder", "summary": "Not a diagnosis."},
        ],
    )
    assert cleaned_llm == [{"title": "Checking Fever", "summary": "Checked fever."}]
    assert reasoning_steps_from_text(
        "Checking Fever: Checked fever.\nNext step & reminder: Not a diagnosis."
    ) == [{"title": "Checking Fever", "summary": "Checked fever."}]

    rendered = reasoning_text(trace)
    restored = reasoning_steps_from_text(rendered)
    assert len(restored) == len(steps)
    assert restored[0]["title"] == steps[0]["title"]

    legacy_restored = reasoning_steps_from_text("1. First point.\n2. Second point.")
    assert len(legacy_restored) == 2
    assert legacy_restored[0]["summary"] == "First point."


def test_arm3_payload_preserves_phase1_metadata_and_asked_is_not_mediator():
    trace = GraphTraversalTrace(
        trace_id="t-p1",
        concluded_condition="Fracture",
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                rank=1,
                risk_score=1.0,
                supporting_factors=["Recent trauma"],
                nodes=[
                    GraphNode(
                        id="f-trauma",
                        elementId="f-trauma",
                        label="Factor",
                        name="Recent trauma",
                        properties={
                            "scope": "concluded",
                            "polarity": "affirmed",
                            "first_turn": 1,
                            "recorded_turn": 1,
                            "asked_turn": None,
                            "asked_in_exam": False,
                            "turn_reason": "",
                            "citations": [
                                {
                                    "chunk_id": "r_2",
                                    "chunk_string": "Trauma raises suspicion for fracture.",
                                    "condition": "Fracture",
                                    "relationship": "TRIGGER_FOR",
                                    "title": "Red Flags Review",
                                    "author": "Maselli F",
                                    "year": "2022",
                                    "authority": "Disability and Rehabilitation",
                                    "doi_url": "https://doi.org/10.1080/09638288.2020.1804626",
                                    "evidence_level": "SRMA",
                                }
                            ],
                        },
                    ),
                    GraphNode(
                        id="f-fever",
                        elementId="f-fever",
                        label="Factor",
                        name="Fever",
                        properties={
                            "scope": "other",
                            "polarity": "asked",
                            "first_turn": 2,
                            "recorded_turn": None,
                            "asked_turn": 2,
                            "asked_in_exam": True,
                            "turn_reason": "Screening for spinal infection.",
                            "citations": [],
                        },
                    ),
                    GraphNode(
                        id="c-inf",
                        elementId="c-inf",
                        label="Condition",
                        name="Infection",
                        properties={"scope": "other", "first_turn": 2, "citations": []},
                    ),
                    GraphNode(
                        id="c-frac",
                        elementId="c-frac",
                        label="Condition",
                        name="Fracture",
                        properties={
                            "scope": "concluded",
                            "first_turn": 3,
                            "citations": [],
                            "turn_timeline": [
                                {
                                    "turn": 1,
                                    "recorded_factors": ["Recent trauma"],
                                    "asked_factors": [],
                                    "new_conditions": [],
                                    "caption": "Recorded initial fall.",
                                },
                                {
                                    "turn": 2,
                                    "recorded_factors": [],
                                    "asked_factors": ["Fever"],
                                    "new_conditions": ["Infection"],
                                    "caption": "Screened for infection.",
                                },
                            ],
                        },
                    ),
                ],
                edges=[
                    GraphEdge(
                        id="e1",
                        elementId="e1",
                        type="TRIGGER_FOR",
                        source="f-trauma",
                        target="c-frac",
                        sourceElementId="f-trauma",
                        targetElementId="c-frac",
                        properties={"scope": "concluded", "via_mediation": False, "citations": []},
                    ),
                    GraphEdge(
                        id="e2",
                        elementId="e2",
                        type="SUGGESTIVE_OF",
                        source="f-fever",
                        target="c-inf",
                        sourceElementId="f-fever",
                        targetElementId="c-inf",
                        properties={"scope": "other", "via_mediation": False, "citations": []},
                    ),
                ],
                highlight=GraphHighlight(node_ids=["f-trauma", "c-frac"], edge_ids=["e1"]),
            )
        ],
    )

    payload = build_arm3_graph_payload(trace, default_style="replay", allow_style_switch=False)
    assert payload["hasMediators"] is False  # "asked" must NOT count as a mediator!
    assert payload["hasOtherPaths"] is True
    assert payload["styleConfig"] == {"defaultStyle": "basic", "allowSwitch": False}
    assert payload["turnTimeline"] == [
        {
            "turn": 1,
            "recordedFactors": ["Recent trauma"],
            "askedFactors": [],
            "newConditions": [],
            "caption": "Recorded initial fall.",
        },
        {
            "turn": 2,
            "recordedFactors": [],
            "askedFactors": ["Fever"],
            "newConditions": ["Infection"],
            "caption": "Screened for infection.",
        },
    ]

    nodes_by_id = {
        el["data"]["id"]: el["data"]
        for el in payload["elements"]
        if "source" not in el["data"]
    }
    assert nodes_by_id["f-trauma"]["scope"] == "concluded"
    assert nodes_by_id["f-trauma"]["firstTurn"] == 1
    assert nodes_by_id["f-trauma"]["recordedTurn"] == 1
    assert nodes_by_id["f-trauma"]["citations"][0]["doi_url"].startswith("https://doi.org/")
    assert nodes_by_id["f-fever"]["scope"] == "other"
    assert nodes_by_id["f-fever"]["polarity"] == "asked"
    assert nodes_by_id["f-fever"]["askedInExam"] is True
    assert nodes_by_id["f-fever"]["turnReason"] == "Screening for spinal infection."
    assert nodes_by_id["c-frac"]["firstTurn"] == 3


def test_arm3_legacy_trace_hydrates_v6_other_paths_citations_and_timeline():
    legacy_trace = GraphTraversalTrace(
        trace_id="t-legacy",
        concluded_condition="Fracture",
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                rank=1,
                risk_score=1.0,
                supporting_factors=["Severe pain"],
                nodes=[
                    GraphNode(
                        id="f-sev",
                        elementId="f-sev",
                        label="Factor",
                        name="Severe pain",
                        properties={"polarity": "affirmed"},
                    ),
                    GraphNode(
                        id="c-frac",
                        elementId="c-frac",
                        label="Condition",
                        name="Fracture",
                    ),
                ],
                edges=[
                    GraphEdge(
                        id="e-sev-frac",
                        elementId="e-sev-frac",
                        type="ASSOCIATED_WITH",
                        source="f-sev",
                        target="c-frac",
                        sourceElementId="f-sev",
                        targetElementId="c-frac",
                    )
                ],
                highlight=GraphHighlight(node_ids=["f-sev", "c-frac"], edge_ids=["e-sev-frac"]),
            )
        ],
    )

    payload = build_arm3_graph_payload(
        legacy_trace,
        intake_history=[
            {
                "turn_index": 2,
                "asked_factors": ["Fever"],
                "decide_thought": "Check systemic signs to rule out infection.",
            }
        ],
        extraction_history=[
            {
                "turn_index": 1,
                "accepted_factors": [{"factor": "Severe pain", "state": "affirmed"}],
            },
            {
                "turn_index": 2,
                "accepted_factors": [
                    {"factor": "Severe pain", "state": "affirmed"},
                    {"factor": "Fever", "state": "denied"},
                ],
            },
        ],
        factor_states={"Severe pain": "affirmed", "Fever": "denied"},
    )
    assert payload["hasOtherPaths"] is True
    assert len(payload["turnTimeline"]) == 2
    assert payload["turnTimeline"][0]["turn"] == 1
    assert payload["turnTimeline"][0]["recordedFactors"] == ["Severe pain"]
    assert payload["turnTimeline"][1]["turn"] == 2
    assert "Fever" in payload["turnTimeline"][1]["askedFactors"]
    assert payload["turnTimeline"][1]["recordedFactors"] == ["Fever"]

    node_datas = [el["data"] for el in payload["elements"] if "source" not in el["data"]]
    other_conditions = {
        d["label"] for d in node_datas if d["nodeType"] == "Condition" and d["scope"] == "other"
    }
    assert "Infection" in other_conditions
    inf_node = next(
        d for d in node_datas if d["nodeType"] == "Condition" and d["label"] == "Infection"
    )
    inf_nb_factors = {item["factor"] for item in inf_node.get("neighborhood", [])}
    assert {"Fever", "Chills", "Night sweats"}.issubset(inf_nb_factors)
    # Concluded condition sits at apex (max_turn + 1 == 3)
    concluded_node = next(
        d for d in node_datas if d["nodeType"] == "Condition" and d["scope"] == "concluded"
    )
    assert concluded_node["firstTurn"] == 3
    assert "neighborhood" not in concluded_node
    # v6 DOI citation hydrated onto Severe pain -> Fracture edge
    sev_edge = next(el["data"] for el in payload["elements"] if el["data"].get("id") == "e-sev-frac")
    assert sev_edge["citations"]
    assert sev_edge["citations"][0]["doi_url"].startswith("https://")
    assert arm3_graph_json(legacy_trace) is not None

    # Verify graph_inline.js cleanup & single-view contracts
    inline_js = (STUDY_ROOT / "assets/graph_inline.js").read_text(encoding="utf-8")
    assert "filterElementsByScope" not in inline_js
    assert "Leading match" not in inline_js
    assert "Other screened path" in inline_js
    assert " &rarr; " not in inline_js
    assert "inspector-title-edge" in inline_js
    assert "inspector-title-rel" in inline_js
    assert "data-scope" not in inline_js
    assert "Connected factors" not in inline_js
    assert "Recorded on Turn " not in inline_js
    assert "expandConditionNeighborhood" in inline_js
    assert "collapseConditionNeighborhood" in inline_js
    # No multi-view switcher, "Basic" label, or Tree/Replay UI in active runtime
    assert "traversal-pill-group" not in inline_js
    assert "traversal-pill-btn" not in inline_js
    assert "Graph view mode" not in inline_js
    assert ">Basic<" not in inline_js
    assert ">Tree<" not in inline_js
    assert ">Replay<" not in inline_js
    assert "traversal-replay-bar" not in inline_js
    assert "function computeTreeLayout" not in inline_js
    assert "function applyReplayVisibility" not in inline_js

    # Archived multi-view script preserves Tree and Replay generators for retrieval
    archived_js = (STUDY_ROOT / "archive/graph_inline_multiview.js").read_text(encoding="utf-8")
    assert "function computeTreeLayout" in archived_js
    assert "function applyReplayVisibility" in archived_js
    assert "computeConcludedScreenTurn" in archived_js
    assert "_finalPolarity" in archived_js

    legend_block = inline_js.split('class="traversal-legend"', 1)[1].split("</div>", 1)[0]
    legend_tokens = [
        "Closest symptom match",
        "Affirmed",
        "Uncertain",
        "Asked &amp; denied",
        "otherLegendHtml",
    ]
    positions = [legend_block.index(tok) for tok in legend_tokens]
    assert positions == sorted(positions)
    assert "legend-asked" in legend_block

    cy_css = (STUDY_ROOT / "assets/tri_back_cytoscape.css").read_text(encoding="utf-8")
    assert ".inspector-title-edge" in cy_css
    assert ".inspector-title-rel" in cy_css
    assert ".legend-asked" in cy_css

    cy_js = (STUDY_ROOT / "assets/tri_back_cytoscape.js").read_text(encoding="utf-8")
    assert "#7c3aed" not in cy_js
    assert "#6d28d9" not in cy_js
    assert '"line-style": "dashed"' in cy_js
    assert "node[replayPending = 'yes'][nodeType = 'Condition']" in cy_js
    assert "edge[replayPending = 'yes']" in cy_js


def test_arm3_entailed_factor_inherits_turn_instead_of_backdating_to_turn_1():
    trace = GraphTraversalTrace(
        trace_id="t-entail",
        concluded_condition="CES",
        condition_traversals=[
            ConditionTraversal(
                condition="CES",
                rank=1,
                risk_score=1.0,
                supporting_factors=["Bilat neuro motor deficit", "Neuro motor deficit"],
                nodes=[
                    GraphNode(
                        id="f-bilat",
                        elementId="f-bilat",
                        label="Factor",
                        name="Bilat neuro motor deficit",
                        properties={"polarity": "affirmed", "first_turn": 6, "recorded_turn": 6},
                    ),
                    GraphNode(
                        id="f-motor",
                        elementId="f-motor",
                        label="Factor",
                        name="Neuro motor deficit",
                        properties={
                            "polarity": "affirmed",
                            "first_turn": 1,
                            "recorded_turn": 1,
                            "asked_turn": 5,
                        },
                    ),
                    GraphNode(
                        id="c-ces",
                        elementId="c-ces",
                        label="Condition",
                        name="CES",
                        properties={"scope": "concluded", "first_turn": 7},
                    ),
                ],
                edges=[
                    GraphEdge(
                        id="e1",
                        elementId="e1",
                        type="SUGGESTIVE_OF",
                        source="f-bilat",
                        target="c-ces",
                        sourceElementId="f-bilat",
                        targetElementId="c-ces",
                    ),
                    GraphEdge(
                        id="e2",
                        elementId="e2",
                        type="CONFIRM_AGAINST",
                        source="f-motor",
                        target="c-ces",
                        sourceElementId="f-motor",
                        targetElementId="c-ces",
                    ),
                ],
                highlight=GraphHighlight(node_ids=["f-bilat", "f-motor", "c-ces"], edge_ids=["e1", "e2"]),
            )
        ],
    )
    payload = build_arm3_graph_payload(
        trace,
        intake_history=[{"turn_index": 5, "asked_factors": ["Neuro motor deficit"]}],
        extraction_history=[
            {"turn_index": 1, "accepted_factors": []},
            {
                "turn_index": 6,
                "accepted_factors": [
                    {"factor": "Bilat neuro motor deficit", "state": "affirmed"}
                ],
            },
        ],
        factor_states={
            "Bilat neuro motor deficit": "affirmed",
            "Neuro motor deficit": "affirmed",
        },
    )
    nodes_by_label = {
        el["data"]["label"]: el["data"]
        for el in payload["elements"]
        if "source" not in el["data"]
    }
    assert nodes_by_label["Neuro motor deficit"]["askedTurn"] == 5
    assert nodes_by_label["Neuro motor deficit"]["recordedTurn"] == 6
    assert nodes_by_label["Neuro motor deficit"]["firstTurn"] == 5


def test_reflex_components_and_theme_css_contracts():
    for rel in (
        "tri_back_study_app/components/reasoning_block.py",
        "tri_back_study_app/components/chat_message.py",
        "tri_back_study_app/state/chat_state.py",
    ):
        src = (STUDY_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)

    rb_src = (STUDY_ROOT / "tri_back_study_app/components/reasoning_block.py").read_text(encoding="utf-8")
    assert "rx.foreach" in rb_src
    assert "reasoning-timeline" in rb_src
    assert "reasoning-step-card" in rb_src
    assert "reasoning-step-badge" in rb_src
    assert "reasoning-step-title" in rb_src
    assert "reasoning-step-summary" in rb_src
    assert "reasoning-disclaimer" in rb_src

    cm_src = (STUDY_ROOT / "tri_back_study_app/components/chat_message.py").read_text(encoding="utf-8")
    assert 'msg["reasoning_steps"]' in cm_src
    assert 'msg["reasoning_text"]' in cm_src
    assert "bubble-has-graph" in cm_src

    css = (STUDY_ROOT / "assets/theme.css").read_text(encoding="utf-8")
    for selector in (
        ".bubble-assistant.bubble-has-graph",
        ".reasoning-timeline",
        ".reasoning-step-card",
        ".reasoning-step-badge",
        ".reasoning-step-title",
        ".reasoning-step-summary",
        ".reasoning-disclaimer",
    ):
        assert selector in css


def test_chat_state_reasoning_steps_persistence_and_legacy_reload(monkeypatch):
    import importlib
    import sys
    import types

    injected = False
    if "reflex" not in sys.modules:
        try:
            importlib.import_module("reflex")
        except ModuleNotFoundError:
            stub = types.ModuleType("reflex")

            class _State:
                pass

            def _event(fn=None, **_kwargs):
                return fn if fn is not None else (lambda f: f)

            stub.State = _State
            stub.event = _event
            stub.var = _event
            stub.Cookie = lambda *a, **k: ""
            stub.redirect = lambda *a, **k: None
            monkeypatch.setitem(sys.modules, "reflex", stub)
            injected = True

    try:
        chat_state = importlib.import_module("tri_back_study_app.state.chat_state")
        steps = [
            {"title": "What you shared", "summary": "Severe back pain after a fall."},
            {"title": "Next step", "summary": "Seek urgent in-person care."},
        ]
        msg = empty_message(
            message_id="msg_001",
            role="assistant",
            content="Please visit urgent care.",
            timestamp="2026-12-21T00:00:00Z",
            reasoning_text="What you shared: Severe back pain after a fall.\nNext step: Seek urgent in-person care.",
            reasoning_steps=steps,
        )
        serialized = chat_state._messages_to_session([msg])
        assert serialized[0]["reasoning_steps"] == steps

        restored = chat_state._session_messages_to_chat(serialized)
        assert restored[0]["reasoning_steps"] == steps

        # Legacy saved session with only reasoning_text restores structured steps
        legacy_restored = chat_state._session_messages_to_chat(
            [
                {
                    "message_id": "msg_old",
                    "role": "assistant",
                    "content": "See your doctor.",
                    "reasoning_text": "1. You reported movement-related pain.\n2. No urgent warning signs were found.",
                    "timestamp": "2026-10-01T00:00:00Z",
                }
            ]
        )
        assert len(legacy_restored[0]["reasoning_steps"]) == 2
        assert legacy_restored[0]["reasoning_steps"][0]["summary"] == "You reported movement-related pain."
    finally:
        if injected:
            sys.modules.pop("tri_back_study_app.state.chat_state", None)
            sys.modules.pop("tri_back_study_app.state.auth_state", None)

