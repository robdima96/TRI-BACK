"""Hooks for advisory Bayesian mode (Dec 17 design): seam, prompts, trace, brief, and Cytoscape."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
import pytest

from app.config import (
    _normalize_disposition_mode,
    _normalize_graph_inference,
    bind_disposition_mode,
    settings,
)
from app.domains import get_domain_pack, load_ontology_for_pack
from app.orchestrator.graph import build_chat_graph
from app.orchestrator.session_resume import resume_values_from_session
from app.services.amie_kg.kg_board import build_kg_board
from app.services.amie_kg.prompts import (
    build_decide_messages,
    build_kg_critique_messages,
    format_kg_board_for_prompt,
)
from app.services.amie_kg.reasoner import decide_next_action, reason_and_reply
from app.services.bayesian.route import (
    BayesianContext,
    DispositionRecommendation,
    FactorDriver,
    UnconfiguredBayesianRoute,
    evaluate_bayesian_context,
    get_bayesian_route,
)
from app.services.disposition_brief import build_disposition_brief
from app.services.graphrag.inference import (
    BayesianConditionScorer,
    BayesianNotConfiguredError,
    get_condition_scorer,
)
from app.services.graphrag.orchestrator import attach_structural_trace
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.session_enrichment import build_orchestrator_snapshot

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_STUDY_ROOT = REPO_ROOT / "prototypes" / "tri_back_study_app"
if str(_STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDY_ROOT))

from tri_back_study_app.graph.cytoscape_builder import build_cytoscape_elements  # noqa: E402
from tri_back_study_app.graph.schemas import (  # noqa: E402
    GraphTraversalTrace as StudyTrace,
)


class _Route:
    """Fake Dec-17 BayesianRoute returning posteriors, drivers, and optional hints."""

    def __init__(self, orderer, *, model_version: str = "fake-bn-v1"):
        self.orderer = orderer
        self.model_version = model_version
        self.evaluate_calls = 0
        self.evidence_calls = 0
        self.rank_calls = 0
        self.recommend_calls = 0

    def evaluate(self, factor_states, eligible_factors=()):
        self.evaluate_calls += 1
        posteriors = self.update_evidence(factor_states)
        suggested = self.rank_factors(eligible_factors, factor_states) if eligible_factors else []
        drivers = {
            "Fracture": [
                FactorDriver(
                    factor="Neuro sensory deficit",
                    state="affirmed",
                    delta=0.18,
                    direction="up",
                ).to_dict(),
                FactorDriver(
                    factor="Movement-related pain",
                    state="affirmed",
                    delta=-0.09,
                    direction="down",
                ).to_dict(),
            ],
            "Non-specific Mechanical Cause": [
                FactorDriver(
                    factor="Movement-related pain",
                    state="affirmed",
                    delta=0.14,
                    direction="up",
                ).to_dict(),
            ],
        }
        return BayesianContext(
            posteriors=posteriors,
            drivers=drivers,
            suggested_factors=suggested,
            model_version=self.model_version,
        )

    def update_evidence(self, factor_states):
        self.evidence_calls += 1
        return {"Fracture": 0.4, "Non-specific Mechanical Cause": 0.6}

    def rank_factors(self, eligible_factors, factor_states):
        self.rank_calls += 1
        return list(self.orderer(list(eligible_factors)))

    def recommend_disposition(self, posteriors):
        self.recommend_calls += 1
        return DispositionRecommendation(
            primary_condition="Fracture",
            action="urgent_care",
            posteriors={"Fracture": 0.4},
        )


def _install(monkeypatch, route: _Route) -> None:
    monkeypatch.setattr(
        "app.services.bayesian.route.get_bayesian_route",
        lambda: route,
    )


def test_normalize_accepts_only_canonical_modes_and_rejects_legacy_aliases():
    assert _normalize_disposition_mode("amie_kg") == "amie_kg"
    assert _normalize_disposition_mode("llm") == "amie_kg"
    assert _normalize_disposition_mode("bayesian") == "bayesian"
    assert _normalize_disposition_mode("amie_llm") == "amie_llm"
    assert _normalize_disposition_mode("free_llm") == "free_llm"
    for legacy in ("deterministic", "det", "agentic", "agent", "bn", "probabilistic", "heuristic"):
        with pytest.raises(ValueError):
            _normalize_disposition_mode(legacy)

    assert _normalize_graph_inference("unranked") == "unranked"
    assert _normalize_graph_inference("bayesian") == "bayesian"
    with pytest.raises(ValueError):
        _normalize_graph_inference("heuristic")
    with pytest.raises(ValueError):
        get_condition_scorer("heuristic")


def test_default_llm_brief_stays_unranked(monkeypatch):
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")
    brief = build_disposition_brief(
        graph_traversal={
            "condition_risks": [
                {"condition": "Fracture", "risk_score": 0.0, "path_count": 1},
            ],
        },
        factor_matching_audit={"matched": [], "unmatched": []},
        matched_factors=["Recent trauma"],
    )
    assert brief["inference_mode"] == "amie_kg"
    assert brief["minimum_triage_level"] == ""
    assert brief["primary_condition"] == ""


def test_disposition_mode_stamp_is_sticky(monkeypatch):
    monkeypatch.setattr(settings, "disposition_mode", "amie_kg")
    state: dict = {"requested_disposition_mode": "bayesian"}
    bind_disposition_mode(state)
    assert state["disposition_mode"] == "bayesian"
    state["requested_disposition_mode"] = ""
    bind_disposition_mode(state)
    assert state["disposition_mode"] == "bayesian"

    snap = build_orchestrator_snapshot(
        {"disposition_mode": "bayesian", "question_mode": True, "coverage": {}},
        turn_index=1,
    )
    assert snap["disposition_mode"] == "bayesian"
    resumed = resume_values_from_session(
        {
            "session_id": "stamp-1",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": snap,
        }
    )
    assert resumed["disposition_mode"] == "bayesian"

    # Legacy archived "llm" session normalizes cleanly to canonical "amie_kg".
    archived_llm = resume_values_from_session(
        {
            "session_id": "stamp-legacy-llm",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": {"questions_asked": 1, "disposition_mode": "llm"},
        }
    )
    assert archived_llm["disposition_mode"] == "amie_kg"

    # Unrecognized/archived legacy mode falls back cleanly to settings.disposition_mode ("amie_kg").
    archived_agentic = resume_values_from_session(
        {
            "session_id": "stamp-2",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": {"questions_asked": 1, "disposition_mode": "agentic"},
        }
    )
    assert archived_agentic["disposition_mode"] == "amie_kg"


def test_default_llm_mode_has_null_bayesian_context_and_zero_extra_prompt_text():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    state = {
        "disposition_mode": "llm",
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "questions_asked": 1,
    }
    llm_board = build_kg_board(
        state,
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    assert llm_board["bayesian_context"] is None

    prompt_text = format_kg_board_for_prompt(llm_board)
    assert "BAYESIAN CONTEXT" not in prompt_text
    assert "Condition posteriors" not in prompt_text
    assert "Optional suggested factors" not in prompt_text

    # Removing the key altogether produces byte-identical Step 2 prompt text.
    board_without_key = {k: v for k, v in llm_board.items() if k != "bayesian_context"}
    assert prompt_text == format_kg_board_for_prompt(board_without_key)

    decide_msgs = build_decide_messages(state, kg_board=llm_board, ontology=ontology)
    assert all("BAYESIAN CONTEXT" not in m["content"] for m in decide_msgs)


def test_bayesian_context_surfaces_in_step2_only_and_never_in_step3(monkeypatch):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    route = _Route(lambda names: list(reversed(names)))
    _install(monkeypatch, route)

    base_state = {
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "questions_asked": 1,
    }
    llm_board = build_kg_board(
        {**base_state, "disposition_mode": "llm"},
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    bayes_board = build_kg_board(
        {**base_state, "disposition_mode": "bayesian"},
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    assert route.evaluate_calls == 1
    assert route.evidence_calls == 1
    assert route.rank_calls == 1
    assert llm_board["bayesian_context"] is None

    ctx = bayes_board["bayesian_context"]
    assert isinstance(ctx, dict)
    assert ctx["posteriors"] == {"Fracture": 0.4, "Non-specific Mechanical Cause": 0.6}
    assert ctx["model_version"] == "fake-bn-v1"
    assert "Fracture" in ctx["drivers"]
    assert any(
        d["factor"] == "Movement-related pain" and d["delta"] == -0.09
        for d in ctx["drivers"]["Fracture"]
    )

    # kg_gaps stays intact; suggested_factors is an optional hint rather than a forced ranker.
    llm_gap_order = [g["factor"] for g in llm_board["kg_gaps"]]
    bayes_gap_order = [g["factor"] for g in bayes_board["kg_gaps"]]
    assert bayes_gap_order == llm_gap_order
    assert ctx["suggested_factors"] == list(reversed(llm_gap_order))

    decide_msgs = build_decide_messages(
        {**base_state, "disposition_mode": "bayesian"},
        kg_board=bayes_board,
        ontology=ontology,
    )
    assert len(decide_msgs) == 2
    assert decide_msgs[0]["role"] == "system"
    assert decide_msgs[1]["role"] == "user"
    step2_user = decide_msgs[1]["content"]
    assert "BAYESIAN CONTEXT (advisory" in step2_user
    assert "Fracture: 0.400" in step2_user
    assert "Non-specific Mechanical Cause: 0.600" in step2_user
    assert "Movement-related pain=affirmed (-0.090)" in step2_user
    assert "Optional suggested factors (hint only" in step2_user

    # Step 3 prompts (ask and advise) MUST NEVER contain posterior floats/percentages or bayesian_context.
    ask_msgs = build_kg_critique_messages(
        {**base_state, "disposition_mode": "bayesian"},
        kg_board=bayes_board,
        decision="ask",
        target_factors=[llm_gap_order[0]],
        target_slots=[],
        ontology=ontology,
        draft_response="Have you noticed any related symptoms?",
    )
    advise_msgs = build_kg_critique_messages(
        {**base_state, "disposition_mode": "bayesian"},
        kg_board=bayes_board,
        decision="advise",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        cited_factors=["Neuro sensory deficit"],
        rationale="Clinical features support urgent evaluation.",
        draft_response="Please visit an urgent care clinic today.",
    )
    for msgs in (ask_msgs, advise_msgs):
        for m in msgs:
            body = m["content"]
            assert "BAYESIAN CONTEXT" not in body
            assert "0.4" not in body
            assert "0.6" not in body
            assert "40%" not in body
            assert "60%" not in body


def test_bayesian_mode_is_advisory_not_forced_ranker_or_threshold_override(monkeypatch):
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    route = _Route(lambda names: list(reversed(names)))
    _install(monkeypatch, route)

    # 1. Ask turn: LLM chooses a valid factor different from suggested_factors[0] — NOT forced.
    ask_state = {
        "questions_asked": 1,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "bayesian",
    }
    ask_board = build_kg_board(ask_state, pack=pack, ontology=ontology, max_questions=10)
    suggested_top = ask_board["bayesian_context"]["suggested_factors"][0]
    chosen_factor = next(
        g["factor"] for g in ask_board["kg_gaps"] if g["factor"] != suggested_top
    )
    ask_payload = json.dumps(
        {
            "thought": "Screen a different clinically relevant factor than the optional BN hint.",
            "decision": "ask",
            "target_conditions": ["CES"],
            "target_factors": [chosen_factor],
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": ["Neuro sensory deficit"],
            "rationale": "Clarify red flags first.",
            "draft_response": "Could you share whether you have noticed this symptom?",
        }
    )
    ask_outcome = decide_next_action(
        ask_state,
        kg_board=ask_board,
        pack=pack,
        ontology=ontology,
        model=lambda _m: ask_payload,
    )
    assert ask_outcome.decision == "ask"
    assert ask_outcome.target_factors == [chosen_factor]
    assert ask_outcome.target_factors[0] != suggested_top
    assert route.recommend_calls == 0

    # 2. Advise turn: LLM reasons with advisory posteriors/drivers and selects disposition;
    #    miss-cost threshold override (recommend_disposition) is NOT forced.
    step2_payload = json.dumps(
        {
            "thought": "Mechanical pattern dominates; advise routine care with safety net.",
            "decision": "advise",
            "target_conditions": [],
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "Non-specific Mechanical Cause",
            "triage_level": "routine_care",
            "cited_factors": ["Neuro sensory deficit"],
            "rationale": "Mechanical presentation is most likely.",
        }
    )
    advise_state = {
        "questions_asked": settings.max_questions,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "bayesian",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
    }
    advise_board = build_kg_board(
        advise_state, pack=pack, ontology=ontology, max_questions=settings.max_questions
    )
    outcome = decide_next_action(
        advise_state,
        kg_board=advise_board,
        pack=pack,
        ontology=ontology,
        model=lambda _m: step2_payload,
    )
    assert route.recommend_calls == 0
    assert outcome.decision == "advise"
    assert outcome.concluded_condition == "Non-specific Mechanical Cause"
    assert outcome.triage_level == "routine_care"
    assert outcome.question_reason == "amie_kg:advise_bayesian"
    assert outcome.posteriors == {"Fracture": 0.4, "Non-specific Mechanical Cause": 0.6}
    assert outcome.bayesian_drivers is not None
    assert "Fracture" in outcome.bayesian_drivers


def test_unconfigured_bayesian_fails_closed_everywhere(monkeypatch):
    monkeypatch.setattr(settings, "bayesian_model", None)
    route = get_bayesian_route()
    assert isinstance(route, UnconfiguredBayesianRoute)

    with pytest.raises(BayesianNotConfiguredError):
        route.evaluate({"Neuro sensory deficit": "affirmed"}, ["Fever"])
    with pytest.raises(BayesianNotConfiguredError):
        route.update_evidence({"Neuro sensory deficit": "affirmed"})
    with pytest.raises(BayesianNotConfiguredError):
        route.rank_factors(["Fever"], {"Neuro sensory deficit": "affirmed"})
    with pytest.raises(BayesianNotConfiguredError):
        route.recommend_disposition({"Fracture": 0.4})
    with pytest.raises(BayesianNotConfiguredError):
        evaluate_bayesian_context(route, {"Neuro sensory deficit": "affirmed"}, ["Fever"])
    with pytest.raises(BayesianNotConfiguredError):
        BayesianConditionScorer().score([])

    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    with pytest.raises(BayesianNotConfiguredError):
        build_kg_board(
            {
                "disposition_mode": "bayesian",
                "factor_states": {"Neuro sensory deficit": "affirmed"},
                "clinical_checklist": [],
            },
            pack=pack,
            ontology=ontology,
            max_questions=10,
        )


def test_minimal_route_stub_falls_back_cleanly_in_evaluate_bayesian_context():
    class _LegacyStub:
        def update_evidence(self, factor_states):
            return {"Fracture": 0.35}

        def rank_factors(self, eligible_factors, factor_states):
            return list(reversed(eligible_factors))

    ctx = evaluate_bayesian_context(
        _LegacyStub(),  # type: ignore[arg-type]
        {"Recent trauma": "affirmed"},
        ["Fever", "Night pain"],
    )
    assert isinstance(ctx, BayesianContext)
    assert ctx.posteriors == {"Fracture": 0.35}
    assert ctx.drivers == {}
    assert ctx.suggested_factors == ["Night pain", "Fever"]


def test_fake_route_logs_posteriors_drivers_keeps_step3_clean_and_validates_study_cytoscape(
    monkeypatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)

    checklist = [
        {
            "text": "tingling down my leg",
            "kind": "symptom",
            "source": "llm",
            "label": "symptom",
        }
    ]
    seen_prompts: list[list[dict[str, str]]] = []
    replies = [
        json.dumps(
            {
                "thought": "Advisory posteriors and clinical findings warrant urgent Fracture evaluation.",
                "decision": "advise",
                "target_conditions": [],
                "target_factors": [],
                "target_slots": [],
                "concluded_condition": "Fracture",
                "triage_level": "urgent_care",
                "cited_factors": ["Neuro sensory deficit"],
                "rationale": "Neurological sensory findings warrant same-day urgent care evaluation.",
                "draft_response": "Please visit an urgent care clinic today for evaluation.",
            }
        ),
        json.dumps(
            {
                "critique": "Clear urgent care recommendation with safety net.",
                "patient_response": (
                    "Please go to an urgent care clinic today for an in-person assessment. "
                    "If you develop leg weakness or bladder changes, go to the emergency department."
                ),
            }
        ),
    ]

    def _recording_model(messages):
        seen_prompts.append(list(messages))
        return replies.pop(0)

    state = {
        "session_id": "bayes-1",
        "clinical_checklist": checklist,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "matched_factors": ["Neuro sensory deficit"],
        "chunk_matches": [],
        "message": "tingling down my leg",
        "message_normalized": "tingling down my leg",
        "messages": [{"role": "user", "content": "tingling down my leg"}],
        "disposition_mode": "bayesian",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "risk_hits": [],
    }
    out = reason_and_reply(
        state,
        pack=pack,
        ontology=ontology,
        model=_recording_model,
    )
    assert len(seen_prompts) == 2
    # Step 2 received advisory BAYESIAN CONTEXT
    assert any("BAYESIAN CONTEXT (advisory" in m["content"] for m in seen_prompts[0])
    # Step 3 NEVER received posterior floats/percentages or BAYESIAN CONTEXT
    for m in seen_prompts[1]:
        assert "BAYESIAN CONTEXT" not in m["content"]
        assert "0.4" not in m["content"]
        assert "0.6" not in m["content"]
    # Patient reply contains zero posterior floats or percentages
    assert "0.4" not in out["final_response"]
    assert "0.6" not in out["final_response"]
    assert "%" not in out["final_response"]

    payload = out["graph_traversal"]
    assert payload["inference"] == "bayesian"
    assert payload["concluded_condition"] == "Fracture"
    assert len(payload["condition_traversals"]) == 1
    assert payload["condition_traversals"][0]["condition"] == "Fracture"
    assert any(
        row.get("condition") == "Fracture" and float(row.get("posterior") or 0) == 0.4
        for row in payload["condition_risks"]
    )
    assert payload["posteriors"] == {"Fracture": 0.4, "Non-specific Mechanical Cause": 0.6}
    assert "Fracture" in payload["bayesian_drivers"]
    assert payload["nodes"]

    brief = out["disposition_brief"]
    assert brief["minimum_triage_level"] == "urgent_care"
    assert brief["posterior"] == 0.4
    assert brief["posteriors"] == {"Fracture": 0.4, "Non-specific Mechanical Cause": 0.6}
    assert "Fracture" in brief["bayesian_drivers"]
    assert brief["inference_mode"] == "bayesian"

    study = StudyTrace.model_validate(payload)
    assert study.concluded_condition == "Fracture"
    assert len(study.condition_traversals) == 1
    assert study.condition_traversals[0].condition == "Fracture"
    elements = build_cytoscape_elements(nodes=study.nodes, edges=study.edges)
    expected_ids = [n.id for n in study.nodes] + [e.id for e in study.edges]
    assert [el["data"]["id"] for el in elements] == expected_ids


def test_risk_catalog_never_calls_bayesian_route(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    graph = build_chat_graph()
    out = graph.invoke(
        {
            "session_id": "risk-bayes",
            "requested_disposition_mode": "bayesian",
            "messages": [HumanMessage(content="I have crushing chest pain")],
        },
        {"configurable": {"thread_id": "risk-bayes"}},
    )
    assert out["escalated"] is True
    assert route.evaluate_calls == 0
    assert route.rank_calls == 0
    assert route.evidence_calls == 0


def test_confirm_against_stays_in_trace_and_out_of_score(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    state = {
        "session_id": "confirm-1",
        "clinical_checklist": [
            {
                "text": "tingling down my leg",
                "kind": "symptom",
                "source": "llm",
                "label": "symptom",
            }
        ],
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "chunk_matches": [],
    }
    trace = attach_structural_trace(state, scorer=get_condition_scorer("unranked"))
    assert trace is not None
    assert any(edge.type == "CONFIRM_AGAINST" for edge in trace.edges)
    assert "CES" not in trace.candidate_conditions
