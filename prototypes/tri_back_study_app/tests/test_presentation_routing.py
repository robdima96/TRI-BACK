"""Presentation adapter routing tests."""

import asyncio
import json

import pytest

from tri_back_study_app.adapters.base import ChatTurnResult
from tri_back_study_app.adapters.http_client import chat_turn_from_payload
from tri_back_study_app.adapters.presentation import (
    PresentationAdapter,
    apply_arm_presentation,
    get_presentation_adapter,
    simplify_disposition,
)
from tri_back_study_app.graph import parse_traversal_payload, reasoning_text
from tri_back_study_app.graph.schemas import GraphTraversalTrace, TraversalStep, ConditionTraversal
from tri_back_study_app.models.chat_types import filter_display_citations


def test_factory_returns_adapters_per_arm():
    assert get_presentation_adapter(1).group_id == 1
    assert get_presentation_adapter(2).group_id == 2
    assert get_presentation_adapter(3).group_id == 3
    assert get_presentation_adapter(99).group_id == 1


def test_simplify_disposition_keeps_short_text():
    text = "Please attend your nearest emergency department for assessment."
    assert simplify_disposition(text) == text


def test_simplify_disposition_trims_long_explanation():
    text = (
        "Please attend your nearest emergency department for assessment. "
        "This is because several red flags were present in the history. "
        "You should also bring a list of medications and prior imaging."
    )
    out = simplify_disposition(text)
    assert out.startswith("Please attend")
    assert "medications" not in out
    assert out.count(".") == 2


def test_simplify_disposition_does_not_collapse_numbered_cot_leak():
    leaked = (
        "`.\n2.  **Accuracy:** Strictly follow the `graph disposition brief` "
        "and `Evidence`.\n3.  **No Diagnosis/Prescription:** Do not diagnose.\n"
        "Please go to the emergency department now for an in-person assessment."
    )
    out = simplify_disposition(leaked)
    assert out != "`. 2."
    assert "emergency department" in out.casefold()


def test_agentic_reasoning_names_the_concluded_condition_only():
    trace = GraphTraversalTrace(
        trace_id="agentic",
        title="Agent walk",
        inference="agentic",
        concluded_condition="Non-specific Mechanical Cause",
        matched_factors=["Male sex"],
        condition_traversals=[
            ConditionTraversal(condition="AAA", risk_score=0.0, rank=1, path_count=1),
            ConditionTraversal(
                condition="Non-specific Mechanical Cause",
                risk_score=0.0,
                rank=2,
                path_count=1,
                supporting_factors=["Movement-related pain"],
            ),
        ],
    )
    text = reasoning_text(trace)
    assert "The conclusion is Non-specific Mechanical Cause" not in text
    assert "factors support Non-specific Mechanical Cause" in text
    assert "Movement-related pain" in text
    assert "AAA" not in text
    assert "leading triage concern" not in text.casefold()


def test_agentic_reasoning_names_inspected_conditions_not_a_leader():
    trace = GraphTraversalTrace(
        trace_id="agentic",
        title="Agent walk",
        inference="agentic",
        condition_traversals=[
            ConditionTraversal(condition="AAA", risk_score=0.0, rank=1, path_count=1),
            ConditionTraversal(
                condition="Non-specific Mechanical Cause",
                risk_score=0.0,
                rank=2,
                path_count=1,
            ),
        ],
    )
    text = reasoning_text(trace)
    assert "Conditions inspected, in the order they were opened, were AAA" in text
    assert "leading triage concern" not in text.casefold()


@pytest.mark.parametrize("inference_mode", ["llm", "amie_kg"])
def test_llm_reasoning_without_concluded_condition_stays_unranked(inference_mode: str):
    trace = GraphTraversalTrace(
        trace_id=inference_mode,
        title="AMIE-KG trace",
        inference=inference_mode,
        condition_traversals=[
            ConditionTraversal(condition="AAA", risk_score=0.0, rank=1, path_count=1),
            ConditionTraversal(
                condition="Non-specific Mechanical Cause",
                risk_score=0.0,
                rank=2,
                path_count=1,
            ),
        ],
    )
    text = reasoning_text(trace)
    assert "Conditions inspected, in the order they were opened, were AAA" in text
    assert "leading triage concern" not in text.casefold()
    assert "lower priority" not in text.casefold()


def test_reasoning_is_narrative_not_debug_dump():
    trace = GraphTraversalTrace(
        trace_id="t1",
        title="Test",
        matched_factors=["Severe pain", "Recent trauma"],
        candidate_conditions=["Fracture", "AAA"],
        shared_steps=[],
        condition_traversals=[
            ConditionTraversal(
                condition="Fracture",
                risk_score=26.5,
                rank=1,
                path_count=2,
                supporting_factors=["Severe pain", "Recent trauma"],
                steps=[
                    TraversalStep(
                        step=1,
                        action="evidence_link",
                        factor="Recent trauma",
                        condition="Fracture",
                        note="A recent history of trauma is a primary trigger for vertebral fracture.",
                    ),
                    TraversalStep(
                        step=2,
                        action="traverse_direct",
                        factor="Severe pain",
                        condition="Fracture",
                        relationship="ASSOCIATED_WITH",
                    ),
                    TraversalStep(
                        step=3,
                        action="match_chunk",
                        chunk_id="r_5",
                    ),
                ],
            ),
            ConditionTraversal(
                condition="AAA",
                risk_score=18.0,
                rank=2,
                path_count=1,
                supporting_factors=[],
                steps=[],
            ),
        ],
        steps=[],
    )
    text = reasoning_text(trace)
    assert "Severe pain" in text
    assert "Recent trauma" in text
    assert "Fracture" in text
    assert "AAA" in text
    assert "Checklist:" not in text
    assert "Evidence chunk:" not in text
    assert "Evidence cited:" not in text
    assert "graph:conditions" not in text
    assert "-[ASSOCIATED_WITH]->" not in text
    assert "risk score" not in text.lower()


def test_reasoning_omits_raw_checklist_dumps():
    trace = GraphTraversalTrace(
        trace_id="t1",
        title="Test",
        matched_factors=["Male sex"],
        candidate_conditions=["AAA"],
        shared_steps=[],
        condition_traversals=[],
        steps=[
            TraversalStep(
                step=1,
                action="checklist_item",
                checklist_item={"text": "exercise", "kind": "ner_entity"},
            ),
            TraversalStep(step=2, action="match_factor", factor="Male sex"),
            TraversalStep(
                step=3,
                action="unmatched",
                checklist_item={"text": "stiffness", "kind": "symptom_quality"},
            ),
        ],
    )
    text = reasoning_text(trace)
    assert "Checklist:" not in text
    assert "No factor match" not in text
    assert "Male sex" in text


def test_filter_display_citations_drops_debug_stubs():
    filtered = filter_display_citations(
        [
            {
                "source": "title: Red Flags Review",
                "snippet": "Trauma raises fracture concern.",
                "chunk_id": "r_5",
                "score": 0.9,
            },
            {
                "source": "factor:Severe pain",
                "snippet": "Checklist matched",
                "chunk_id": "",
                "score": 0.95,
            },
            {
                "source": "graph:conditions",
                "snippet": "Fracture, AAA",
                "chunk_id": "",
                "score": 0.8,
            },
            {
                "source": "r_5",
                "snippet": "dup",
                "chunk_id": "r_5",
                "score": 0.9,
            },
            {
                "source": "Female sex -[RISK_FACTOR_FOR]-> Fracture",
                "snippet": "path",
                "chunk_id": "r_4",
                "score": 1.0,
            },
        ]
    )
    assert len(filtered) == 1
    assert filtered[0]["chunk_id"] == "r_5"
    assert "title:" in filtered[0]["source"]


def test_parse_traversal_payload_parses_dict():
    trace = parse_traversal_payload(
        {
            "trace_id": "t1",
            "title": "x",
            "matched_factors": [],
            "candidate_conditions": [],
            "steps": [],
            "highlight": {"node_ids": [], "edge_ids": []},
            "nodes": [],
            "edges": [],
        }
    )
    assert trace is not None
    assert trace.trace_id == "t1"
    assert parse_traversal_payload(None) is None


def test_arm2_gets_reasoning_not_graph(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response="ok",
            citations=[
                {
                    "chunk_id": "r_1",
                    "source": "title: Example paper",
                    "snippet": "n",
                    "score": 0.8,
                },
                {
                    "chunk_id": "",
                    "source": "graph:conditions",
                    "snippet": "x",
                    "score": 0.5,
                },
            ],
            graph_traversal={
                "trace_id": "t1",
                "title": "Traversal",
                "matched_factors": ["Male sex"],
                "candidate_conditions": ["AAA"],
                "shared_steps": [
                    {"step": 1, "action": "match_factor", "factor": "Male sex"},
                ],
                "condition_traversals": [
                    {
                        "condition": "AAA",
                        "risk_score": 1.0,
                        "rank": 1,
                        "path_count": 1,
                        "supporting_factors": ["Male sex"],
                        "steps": [],
                        "nodes": [],
                        "edges": [],
                        "highlight": {"node_ids": [], "edge_ids": []},
                    }
                ],
                "steps": [],
                "highlight": {"node_ids": [], "edge_ids": []},
                "nodes": [],
                "edges": [],
            },
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(2).send_message("s1", "hi"))
    assert result.reasoning_text
    assert "Male sex" in result.reasoning_text
    assert "Evidence cited:" not in result.reasoning_text
    assert result.graph_json is None
    assert result.has_graph is False
    assert all(c["source"] != "graph:conditions" for c in result.citations)


_LONG_ADVICE = (
    "Please arrange an in-person assessment soon. "
    "Several features in the history need a clinician to review. "
    "Bring prior imaging if available."
)


def test_arm1_simplifies_disposition_and_hides_extras(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response=_LONG_ADVICE,
            coverage_ready=True,
            disposition_turn=True,
            graph_traversal={
                "trace_id": "t1",
                "title": "Traversal",
                "matched_factors": ["Severe pain"],
                "candidate_conditions": ["Fracture"],
                "shared_steps": [],
                "condition_traversals": [],
                "steps": [],
                "highlight": {"node_ids": [], "edge_ids": []},
                "nodes": [],
                "edges": [],
            },
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(1).send_message("s1", "hi"))
    assert result.reasoning_text is None
    assert result.has_graph is False
    assert "Bring prior imaging" not in result.response
    assert "in-person assessment" in result.response


def test_arm1_does_not_trim_closing_prompt(monkeypatch):
    full = (
        "I think I have all the information I need. "
        "Is there anything about your symptoms you haven't mentioned yet? "
        'If so, please let me know, otherwise say "no".'
    )

    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response=full,
            coverage_ready=True,
            disposition_turn=True,
            closing_prompt=True,
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(1).send_message("s1", "hi"))
    assert result.response == full


def test_arm1_leaves_hard_risk_intact(monkeypatch):
    full = (
        "Go to the emergency department now or call emergency services. "
        "Do not wait to see if this settles. "
        "Tell them your symptoms began suddenly."
    )

    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response=full,
            escalated=True,
            coverage_ready=True,
            disposition_turn=False,
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(1).send_message("s1", "hi"))
    assert result.response == full
    assert result.reasoning_text is None
    assert result.has_graph is False


def test_arm1_does_not_trim_question_or_dormant_reply(monkeypatch):
    question = (
        "Where is the pain worst right now? "
        "A short description of the spot is enough. "
        "You can also mention anything that makes it worse."
    )
    dormant = (
        "I was built to help you navigate the healthcare system. "
        "I cannot provide a medical diagnosis. "
        "If your symptoms have changed, please let me know in the chat."
    )
    replies = iter((question, dormant))

    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        text = next(replies)
        return ChatTurnResult(
            session_id="s1",
            response=text,
            question_mode=text is question,
            coverage_ready=True,
            disposition_turn=False,
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    adapter = PresentationAdapter(1)
    asked = asyncio.run(adapter.send_message("s1", "hi"))
    later = asyncio.run(adapter.send_message("s1", "no change"))
    assert asked.response == question
    assert later.response == dormant


def test_arm1_trims_a_later_recommendation(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response=_LONG_ADVICE,
            coverage_ready=True,
            disposition_turn=True,
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(1).send_message("s1", "it is worse"))
    assert "Bring prior imaging" not in result.response
    assert "in-person assessment" in result.response


def test_arm3_gets_flat_single_condition_graph_not_reasoning(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response="ok",
            graph_traversal={
                "trace_id": "t1",
                "title": "Traversal",
                "concluded_condition": "AAA",
                "matched_factors": ["Male sex"],
                "candidate_conditions": ["AAA"],
                "shared_steps": [],
                "condition_traversals": [
                    {
                        "condition": "AAA",
                        "risk_score": 1.0,
                        "rank": 1,
                        "path_count": 1,
                        "supporting_factors": ["Male sex"],
                        "steps": [
                            {"step": 1, "action": "match_factor", "factor": "Male sex"},
                            {"step": 2, "action": "deny_factor", "factor": "Fever"},
                        ],
                        "nodes": [
                            {
                                "id": "n1",
                                "elementId": "n1",
                                "label": "Factor",
                                "name": "Male sex",
                                "properties": {"polarity": "affirmed"},
                            },
                            {
                                "id": "n2",
                                "elementId": "n2",
                                "label": "Factor",
                                "name": "Fever",
                                "properties": {"polarity": "denied"},
                            },
                            {
                                "id": "m1",
                                "elementId": "m1",
                                "label": "Factor",
                                "name": "Vascular risk",
                                "properties": {"polarity": "mediator"},
                            },
                            {
                                "id": "c1",
                                "elementId": "c1",
                                "label": "Condition",
                                "name": "AAA",
                            },
                        ],
                        "edges": [],
                        "highlight": {"node_ids": ["n1", "n2", "m1", "c1"], "edge_ids": []},
                    }
                ],
                "steps": [],
                "highlight": {"node_ids": [], "edge_ids": []},
                "nodes": [],
                "edges": [],
            },
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(3).send_message("s1", "hi"))
    assert result.reasoning_text is None
    assert result.has_graph is True
    assert result.graph_json
    payload = json.loads(result.graph_json)
    assert payload["condition"] == "AAA"
    assert payload["supportingFactors"] == ["Male sex"]
    assert payload["deniedFactors"] == ["Fever"]
    assert payload["hasMediators"] is True
    assert len(payload["steps"]) == 2
    assert len(payload["elements"]) == 4
    assert "mode" not in payload
    assert "intake" not in payload
    assert "disposition" not in payload


def test_arm3_question_turn_hides_graph(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response="Have you noticed numbness around the groin?",
            question_mode=True,
            graph_traversal={
                "trace_id": "t-q",
                "title": "Traversal",
                "concluded_condition": "CES",
                "matched_factors": ["Neuro sensory deficit"],
                "candidate_conditions": ["CES"],
                "condition_traversals": [
                    {
                        "condition": "CES",
                        "risk_score": 1.0,
                        "rank": 1,
                        "path_count": 1,
                        "supporting_factors": ["Neuro sensory deficit"],
                        "steps": [],
                        "nodes": [
                            {
                                "id": "n1",
                                "elementId": "n1",
                                "label": "Factor",
                                "name": "Neuro sensory deficit",
                                "properties": {"polarity": "affirmed"},
                            }
                        ],
                        "edges": [],
                        "highlight": {"node_ids": ["n1"], "edge_ids": []},
                    }
                ],
                "steps": [],
                "highlight": {"node_ids": ["n1"], "edge_ids": []},
                "nodes": [],
                "edges": [],
            },
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(3).send_message("s1", "hi"))
    assert result.has_graph is False
    assert result.graph_json is None


def test_arm3_closing_prompt_hides_graph(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return ChatTurnResult(
            session_id="s1",
            response="Anything else you haven't mentioned yet?",
            question_mode=False,
            closing_prompt=True,
            graph_traversal={
                "trace_id": "t-close",
                "title": "Traversal",
                "concluded_condition": "CES",
                "matched_factors": ["Neuro sensory deficit"],
                "candidate_conditions": ["CES"],
                "condition_traversals": [
                    {
                        "condition": "CES",
                        "risk_score": 1.0,
                        "rank": 1,
                        "path_count": 1,
                        "supporting_factors": ["Neuro sensory deficit"],
                        "steps": [],
                        "nodes": [
                            {
                                "id": "n1",
                                "elementId": "n1",
                                "label": "Factor",
                                "name": "Neuro sensory deficit",
                                "properties": {"polarity": "affirmed"},
                            }
                        ],
                        "edges": [],
                        "highlight": {"node_ids": ["n1"], "edge_ids": []},
                    }
                ],
                "steps": [],
                "highlight": {"node_ids": ["n1"], "edge_ids": []},
                "nodes": [],
                "edges": [],
            },
        )

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    result = asyncio.run(PresentationAdapter(3).send_message("s1", "no"))
    assert result.has_graph is False
    assert result.graph_json is None


def _sample_turn() -> ChatTurnResult:
    return ChatTurnResult(
        session_id="s1",
        response=(
            "Please arrange an in-person assessment soon. "
            "Several features in the history need a clinician to review. "
            "Bring prior imaging if available."
        ),
        citations=[
            {"chunk_id": "r_1", "source": "title: Example paper", "snippet": "n", "score": 0.8},
            {"chunk_id": "", "source": "graph:conditions", "snippet": "x", "score": 0.5},
        ],
        disposition_turn=True,
        coverage_ready=True,
        graph_traversal={
            "trace_id": "t1",
            "title": "Traversal",
            "matched_factors": ["Severe pain"],
            "candidate_conditions": ["Fracture"],
            "condition_traversals": [
                {
                    "condition": "Fracture",
                    "risk_score": 1.0,
                    "rank": 1,
                    "path_count": 1,
                    "supporting_factors": ["Severe pain"],
                    "steps": [
                        {"step": 1, "action": "match_factor", "factor": "Severe pain"},
                    ],
                    "nodes": [],
                    "edges": [],
                    "highlight": {"node_ids": [], "edge_ids": []},
                }
            ],
            "steps": [],
            "highlight": {"node_ids": [], "edge_ids": []},
            "nodes": [],
            "edges": [],
        },
    )


def test_apply_arm_presentation_matches_adapter(monkeypatch):
    async def fake_chat(_session_id: str, _message: str) -> ChatTurnResult:
        return _sample_turn()

    monkeypatch.setattr(
        "tri_back_study_app.adapters.presentation.call_chat_api",
        fake_chat,
    )
    for arm in (1, 2, 3):
        via_adapter = asyncio.run(PresentationAdapter(arm).send_message("s1", "hi"))
        direct = apply_arm_presentation(_sample_turn(), arm)
        assert via_adapter.response == direct.response
        assert via_adapter.reasoning_text == direct.reasoning_text
        assert via_adapter.graph_json == direct.graph_json
        assert via_adapter.has_graph == direct.has_graph
        assert via_adapter.citations == direct.citations


def test_chat_turn_from_payload_maps_flags():
    turn = chat_turn_from_payload(
        {
            "session_id": "s9",
            "response": "How long?",
            "question_mode": True,
            "closing_prompt": False,
            "disposition_turn": False,
            "coverage_ready": True,
            "escalated": False,
            "questions_asked": 2,
            "citations": [],
        },
        round_trip_ms=12.5,
    )
    assert turn.session_id == "s9"
    assert turn.question_mode is True
    assert turn.coverage_ready is True
    assert turn.questions_asked == 2
    assert turn.round_trip_ms == 12.5


def test_call_chat_api_triage_profile_id_optional(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    from tri_back_study_app.adapters import http_client

    sent_payloads: list[dict] = []

    async def fake_post(_url, *, json, headers, timeout):
        sent_payloads.append(json)
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"session_id": json["session_id"], "response": "ok"}
        return resp

    fake_client = MagicMock()
    fake_client.post = AsyncMock(side_effect=fake_post)
    monkeypatch.setattr(http_client, "_get_async_client", lambda timeout=120.0: fake_client)
    monkeypatch.setattr(http_client, "async_bot_headers", AsyncMock(return_value={}))

    asyncio.run(http_client.call_chat_api("s1", "hello"))
    asyncio.run(http_client.call_chat_api("s2", "knee pain", triage_profile_id="knee"))

    assert sent_payloads[0] == {"session_id": "s1", "message": "hello"}
    assert sent_payloads[1] == {
        "session_id": "s2",
        "message": "knee pain",
        "triage_profile_id": "knee",
    }


def test_arm2_zero_factor_concluded_mechanical_lists_denied_factors():
    from tri_back_study_app.graph.reasoning_formatter import format_reasoning_steps
    from tri_back_study_app.graph.schemas import (
        ConditionTraversal,
        GraphTraversalTrace,
        TraversalStep,
    )

    trace = GraphTraversalTrace(
        trace_id="t-mech-0",
        title="zero-factor mechanical",
        concluded_condition="Non-specific Mechanical Cause",
        condition_traversals=[
            ConditionTraversal(
                condition="Non-specific Mechanical Cause",
                rank=1,
                risk_score=0.0,
                supporting_factors=[],
                steps=[
                    TraversalStep(step=1, action="deny_factor", factor="Fever"),
                    TraversalStep(step=2, action="deny_factor", factor="Saddle anaesthesia"),
                ],
            )
        ],
    )
    lines = format_reasoning_steps(trace)
    joined = " ".join(lines)
    assert "Non-specific Mechanical Cause" in joined
    assert "not present" in joined
    assert "Fever" in joined
    assert "shares red-flag markers" not in joined
