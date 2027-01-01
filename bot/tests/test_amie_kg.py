"""Comprehensive unit & end-to-end tests for the KG-Native AMIE triage pipeline.

Covers:
- AMIE Step 1 (`app.services.amie_kg.analyzer`)
- Persistent KG State Board (`app.services.amie_kg.kg_board`)
- AMIE Steps 2 & 3 (`app.services.amie_kg.prompts`, `app.services.amie_kg.reasoner`)
- End-to-end 6-node LangGraph / FastAPI flow (`GET /ready`, `POST /api/v1/chat`,
  `POST /api/v1/rephrase`, hard-risk short-circuit, closing prompt, advise +
  Arm 2/3 `GraphTraversalTrace`, dormancy + reopen, fail-closed on `AnalyzeFailedError`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)
from app.orchestrator.closing_prompt import (
    CLOSING_PROMPT_TEXT,
    CLOSING_SYMPTOM_PROMPT,
)
from app.orchestrator.dormant import DORMANT_PHASE, DORMANT_REPLY, INTAKE_PHASE
from app.services.amie_kg import analyzer as analyzer_mod
from app.services.amie_kg import reasoner as reasoner_mod
from app.services.amie_kg.analyzer import (
    AnalyzeFailedError,
    analyze_and_ground_turn,
    collect_local_hints,
    passes_threshold_gate,
)
from app.services.amie_kg.kg_board import (
    build_factor_matches_from_state,
    build_kg_board,
)
from app.services.amie_kg.prompts import (
    build_decide_messages,
    build_kg_critique_messages,
    render_question_budget_banner,
)
from app.services.amie_kg.reasoner import (
    ReasonerFailedError,
    decide_next_action,
    draft_and_verify_reply,
    enforce_safety_rails,
    reason_and_reply,
)
from app.services.generator_backends import GenerationTruncatedError
from app.services.bayesian.route import DispositionRecommendation
from app.services.generator import (
    GENERATOR_SYSTEM_FAILURE_REASON,
    GENERATOR_SYSTEM_FAILURE_TEXT,
)
from app.services.graphrag.inference import get_condition_scorer
from app.services.graphrag.orchestrator import attach_structural_trace
from app.services.graphrag.schemas import GraphTraversalTrace
from app.services.utterance_spans import UtteranceAnalysis
from app.session_store import load_session
from app.domains import get_domain_pack, load_ontology_for_pack

REPO_ROOT = Path(__file__).resolve().parents[2]
_STUDY_ROOT = REPO_ROOT / "prototypes" / "tri_back_study_app"
if str(_STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(_STUDY_ROOT))

from tri_back_study_app.graph.cytoscape_builder import build_cytoscape_elements  # noqa: E402
from tri_back_study_app.graph.schemas import (  # noqa: E402
    GraphTraversalTrace as StudyTrace,
)

client = TestClient(app)


def _profile_and_ontology():
    pack = get_domain_pack()
    ontology = load_ontology_for_pack(pack)
    return pack, ontology


def _analyze_payload(
    *,
    thought: str = "Grounded patient reply.",
    chart_updates: list[dict[str, str]] | None = None,
    factor_updates: list[dict[str, str]] | None = None,
    symptoms_changed: bool = False,
    patient_question: str = "",
) -> str:
    return json.dumps(
        {
            "thought": thought,
            "chart_updates": chart_updates or [],
            "factor_updates": factor_updates or [],
            "symptoms_changed": symptoms_changed,
            "patient_question": patient_question,
        }
    )


def _decide_payload(
    *,
    decision: str = "ask",
    thought: str = "KG reasoning trace.",
    target_conditions: list[str] | None = None,
    target_factors: list[str] | None = None,
    target_slots: list[str] | None = None,
    concluded_condition: str = "",
    triage_level: str = "",
    cited_factors: list[str] | None = None,
    rationale: str = "Grounded in KG paths.",
    draft_response: str | None = None,
) -> str:
    if draft_response is None:
        draft_response = (
            "Could you share a bit more about these symptoms?"
            if decision == "ask"
            else "Based on your symptoms, please follow the recommended care plan."
        )
    return json.dumps(
        {
            "thought": thought,
            "decision": decision,
            "target_conditions": target_conditions or [],
            "target_factors": target_factors or [],
            "target_slots": target_slots or [],
            "concluded_condition": concluded_condition,
            "triage_level": triage_level,
            "cited_factors": cited_factors or [],
            "rationale": rationale,
            "draft_response": draft_response,
        }
    )


def _draft_ask_payload(
    text: str,
    *,
    critique: str = "Draft is clear, concise, and asks only about the targeted items.",
    named_factors: list[str] | None = None,
    named_conditions: list[str] | None = None,
) -> str:
    _ = (named_factors, named_conditions)
    return json.dumps(
        {
            "critique": critique,
            "patient_response": text,
        }
    )


def _draft_advise_payload(
    text: str,
    *,
    critique: str = "Draft aligns with triage acuity and plain-language rules.",
    named_factors: list[str] | None = None,
    named_conditions: list[str] | None = None,
    cited_chunk_ids: list[str] | None = None,
) -> str:
    _ = (named_factors, named_conditions)
    payload: dict[str, Any] = {
        "critique": critique,
        "patient_response": text,
    }
    if cited_chunk_ids is not None:
        payload["cited_chunk_ids"] = list(cited_chunk_ids)
    return json.dumps(payload)


# ===========================================================================
# 1. AMIE Step 1 — analyzer.py
# ===========================================================================


def test_analyzer_rejects_hallucinated_factor_names():
    _, ontology = _profile_and_ontology()
    raw = _analyze_payload(
        factor_updates=[
            {"factor": "Imaginary Dragon Syndrome", "state": "affirmed", "evidence_span": "back pain"},
            {"factor": "fever", "state": "affirmed", "evidence_span": "I have a fever"},
        ]
    )
    res = analyze_and_ground_turn(
        {
            "message": "I have a fever and back pain.",
            "message_normalized": "I have a fever and back pain.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _msgs: raw,
    )
    assert res.factor_states == {"Fever": "affirmed"}
    assert res.matched_factors == ["Fever"]
    rejected = res.extraction_entry["rejected_factors"]
    assert len(rejected) == 1
    assert rejected[0]["factor"] == "Imaginary Dragon Syndrome"
    assert rejected[0]["reason"] == "unknown_factor"


def test_analyzer_enforces_age_over_50_and_severe_pain_thresholds():
    _, ontology = _profile_and_ontology()

    # Direct threshold helper checks
    assert passes_threshold_gate("Age over 50", "I am 50 years old") == "denied"
    assert passes_threshold_gate("Age over 50", "I am 38 years old") == "denied"
    assert passes_threshold_gate("Age over 50", "I am 51 years old") == "affirmed"
    assert passes_threshold_gate("Severe pain", "Pain is 4/10") == "denied"
    assert passes_threshold_gate("Severe pain", "Pain is 6/10") == "denied"
    assert passes_threshold_gate("Severe pain", "Pain is 7/10") == "affirmed"
    assert passes_threshold_gate("Severe pain", "The pain is excruciating") == "affirmed"

    # End-to-end through analyzer: age <= 50 flipped to denied, pain < 7/10 flipped to denied
    res_young_mild = analyze_and_ground_turn(
        {
            "message": "I am 45 years old and my pain is 4/10.",
            "message_normalized": "I am 45 years old and my pain is 4/10.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(
            chart_updates=[
                {"slot": "age", "text": "45", "verbatim": "45 years old"},
                {"slot": "symptom_severity", "text": "4/10", "verbatim": "4/10"},
            ],
            factor_updates=[
                {"factor": "Age over 50", "state": "affirmed", "evidence_span": "45 years old"},
                {"factor": "Severe pain", "state": "affirmed", "evidence_span": "4/10"},
            ],
        ),
    )
    assert res_young_mild.factor_states["Age over 50"] == "denied"
    assert res_young_mild.factor_states["Severe pain"] == "denied"
    assert "Age over 50" not in res_young_mild.matched_factors
    assert "Severe pain" not in res_young_mild.matched_factors

    # Age > 50 and pain >= 7/10 (or explicit severe) -> affirmed
    res_older_severe = analyze_and_ground_turn(
        {
            "message": "I am 62 years old with severe 8/10 pain.",
            "message_normalized": "I am 62 years old with severe 8/10 pain.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(
            chart_updates=[
                {"slot": "age", "text": "62", "verbatim": "62 years old"},
                {"slot": "symptom_severity", "text": "8/10 severe", "verbatim": "severe 8/10 pain"},
            ],
            factor_updates=[
                {"factor": "Age over 50", "state": "affirmed", "evidence_span": "62 years old"},
                {"factor": "Severe pain", "state": "affirmed", "evidence_span": "severe 8/10 pain"},
            ],
        ),
    )
    assert res_older_severe.factor_states["Age over 50"] == "affirmed"
    assert res_older_severe.factor_states["Severe pain"] == "affirmed"


def test_analyzer_catches_negated_spans_via_factor_polarity():
    _, ontology = _profile_and_ontology()
    res = analyze_and_ground_turn(
        {
            "message": "I have no fever and no saddle numbness.",
            "message_normalized": "I have no fever and no saddle numbness.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(
            factor_updates=[
                {"factor": "Fever", "state": "affirmed", "evidence_span": "no fever"},
                {"factor": "Saddle anaesthesia", "state": "affirmed", "evidence_span": "no saddle numbness"},
            ]
        ),
    )
    assert res.matched_factors == []
    assert "Fever" not in res.factor_states
    assert "Saddle anaesthesia" not in res.factor_states
    reasons = [r["reason"] for r in res.extraction_entry["rejected_factors"]]
    assert reasons == ["negated_evidence_span", "negated_evidence_span"]


@pytest.mark.parametrize(
    ("reply", "expected_state"),
    [
        ("yes", "affirmed"),
        ("no", "denied"),
        ("not sure", "unknown"),
    ],
)
def test_analyzer_resolves_bare_replies_across_asked_factors(reply: str, expected_state: str):
    _, ontology = _profile_and_ontology()
    # Model intentionally omits factor_updates; deterministic bare-reply backfill must record all asked_factors.
    res = analyze_and_ground_turn(
        {
            "message": reply,
            "message_normalized": reply,
            "clinical_checklist": [],
            "factor_states": {},
            "asked_factors": ["Saddle anaesthesia", "Bladder dysfunction"],
            "asked_factor": "Saddle anaesthesia",
        },
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(factor_updates=[]),
    )
    assert res.factor_states["Saddle anaesthesia"] == expected_state
    assert res.factor_states["Bladder dysfunction"] == expected_state
    assert any(
        entry["source"] == "bare_reply_backfill"
        for entry in res.extraction_entry["accepted_factors"]
    )


def test_analyzer_detects_patient_question():
    _, ontology = _profile_and_ontology()
    res = analyze_and_ground_turn(
        {
            "message": "What do you mean by saddle numbness?",
            "message_normalized": "What do you mean by saddle numbness?",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(
            patient_question="What do you mean by saddle numbness?"
        ),
    )
    assert res.patient_question == "What do you mean by saddle numbness?"
    assert res.extraction_entry["patient_question"] == "What do you mean by saddle numbness?"


def test_analyzer_local_encoder_toggles_off_vs_on(monkeypatch: pytest.MonkeyPatch):
    _, ontology = _profile_and_ontology()
    gliner_calls = {"n": 0}
    sat_calls = {"n": 0}

    def _fake_gliner(text: str):
        gliner_calls["n"] += 1
        return [{"text": "burning back pain", "label": "symptom", "start": 0, "end": 17}]

    def _fake_classify(text: str):
        sat_calls["n"] += 1
        return UtteranceAnalysis(
            polarity_spans=[],
            statement_spans=["burning back pain"],
            question_spans=["is it serious?"],
        )

    monkeypatch.setattr(analyzer_mod, "gliner_items_from_text", _fake_gliner)
    monkeypatch.setattr(analyzer_mod, "classify_utterance", _fake_classify)

    # 1. Default OFF: skips GliNER and SaT/miniBERT completely
    monkeypatch.setattr(settings, "local_encoders_load", False)

    spans_off, hints_off = collect_local_hints("burning back pain, is it serious?")
    assert spans_off == []
    assert hints_off == {}
    assert gliner_calls["n"] == 0
    assert sat_calls["n"] == 0

    captured_prompts_off: list[str] = []
    res_off = analyze_and_ground_turn(
        {
            "message": "burning back pain, is it serious?",
            "message_normalized": "burning back pain, is it serious?",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda msgs: (captured_prompts_off.append(msgs[0]["content"]) or _analyze_payload()),
    )
    assert "LOCAL ENCODER SUGGESTIONS" not in captured_prompts_off[0]
    assert res_off.suggested_spans == []
    assert res_off.utterance_hints == {}

    # 2. Toggled ON: feeds advisory suggestions into prompt WITHOUT auto-committing to checklist
    monkeypatch.setattr(settings, "local_encoders_load", True)

    captured_prompts_on: list[str] = []
    res_on = analyze_and_ground_turn(
        {
            "message": "burning back pain, is it serious?",
            "message_normalized": "burning back pain, is it serious?",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        model=lambda msgs: (
            captured_prompts_on.append(msgs[0]["content"])
            or _analyze_payload(chart_updates=[], factor_updates=[])
        ),
    )
    assert gliner_calls["n"] == 1
    assert sat_calls["n"] == 1
    assert "LOCAL ENCODER SUGGESTIONS" in captured_prompts_on[0]
    assert "burning back pain" in captured_prompts_on[0]
    # Advisory only: LLM returned empty chart_updates -> checklist stays empty!
    assert res_on.clinical_checklist == []
    assert res_on.factor_states == {}
    assert res_on.suggested_spans == [
        {"text": "burning back pain", "label": "symptom", "start": 0, "end": 17}
    ]
    assert res_on.utterance_hints["question_spans"] == ["is it serious?"]
    assert res_on.extraction_entry["suggested_spans"] == res_on.suggested_spans
    assert res_on.extraction_entry["utterance_hints"] == res_on.utterance_hints


def test_analyzer_malformed_json_retries_once_then_raises():
    _, ontology = _profile_and_ontology()

    # Persistent malformed JSON -> 2 attempts then AnalyzeFailedError
    attempts = {"n": 0}

    def _always_bad(_msgs):
        attempts["n"] += 1
        return "definitely not json {"

    with pytest.raises(AnalyzeFailedError) as exc_info:
        analyze_and_ground_turn(
            {"message": "back pain", "message_normalized": "back pain", "clinical_checklist": [], "factor_states": {}},
            ontology=ontology,
            model=_always_bad,
        )
    assert attempts["n"] == 2
    assert exc_info.value.attempts == 2

    # First attempt malformed, second attempt valid -> recovers cleanly
    seq = ["not json", _analyze_payload(factor_updates=[{"factor": "Fever", "state": "affirmed", "evidence_span": "fever"}])]
    res = analyze_and_ground_turn(
        {"message": "I have a fever", "message_normalized": "I have a fever", "clinical_checklist": [], "factor_states": {}},
        ontology=ontology,
        model=lambda _msgs: seq.pop(0),
    )
    assert res.factor_states == {"Fever": "affirmed"}


def test_analyzer_retries_turn1_empty_extraction_on_substantive_message():
    _, ontology = _profile_and_ontology()
    msg = (
        "I have low back pain that started a couple of weeks ago and is "
        "gradually increasing in severity - 6/10 pain today."
    )
    calls = {"n": 0}
    responses = [
        _analyze_payload(
            thought="brief clinical extraction trace",
            chart_updates=[],
            factor_updates=[],
        ),
        _analyze_payload(
            thought="Extracted 6/10 pain severity (below severe threshold).",
            chart_updates=[
                {
                    "slot": "symptom_severity",
                    "text": "6/10 pain today",
                    "verbatim": "6/10 pain today",
                }
            ],
            factor_updates=[
                {
                    "factor": "Severe pain",
                    "state": "denied",
                    "evidence_span": "6/10 pain today",
                }
            ],
        ),
    ]

    def _model(_msgs):
        calls["n"] += 1
        return responses.pop(0)

    res = analyze_and_ground_turn(
        {
            "message": msg,
            "message_normalized": msg,
            "clinical_checklist": [],
            "factor_states": {},
            "asked_factors": [],
            "slots_being_asked": [],
        },
        ontology=ontology,
        model=_model,
    )
    assert calls["n"] == 2
    assert res.factor_states["Severe pain"] == "denied"
    assert any(
        row.get("kind") == "symptom_severity" and row.get("label") == "symptom_severity"
        for row in res.clinical_checklist
    )


# ===========================================================================
# 2. Persistent KG State Board — kg_board.py
# ===========================================================================


def test_kg_board_budget_and_consultation_phase():
    profile, ontology = _profile_and_ontology()

    # Turn 0 -> intake, full budget
    b0 = build_kg_board(
        {"questions_asked": 0, "factor_states": {}, "clinical_checklist": []},
        pack=profile,
        ontology=ontology,
        max_questions=12,
    )
    assert b0["budget"] == {"questions_asked": 0, "max_questions": 12, "questions_remaining": 12}
    assert b0["consultation_phase"] == "intake"

    # Triggered non-mechanical condition -> diagnostic_validation
    b1 = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {"Fever": "affirmed"},
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=12,
    )
    assert b1["budget"]["questions_remaining"] == 11
    assert b1["consultation_phase"] == "diagnostic_validation"

    # questions_asked >= 2 with mechanical only -> diagnostic_validation
    b2 = build_kg_board(
        {"questions_asked": 2, "factor_states": {}, "clinical_checklist": []},
        pack=profile,
        ontology=ontology,
        max_questions=12,
    )
    assert b2["consultation_phase"] == "diagnostic_validation"

    # Budget exhausted (and clamped >= 0) -> conclusion
    b_cap = build_kg_board(
        {"questions_asked": 15, "factor_states": {}, "clinical_checklist": []},
        pack=profile,
        ontology=ontology,
        max_questions=12,
    )
    assert b_cap["budget"] == {"questions_asked": 15, "max_questions": 12, "questions_remaining": 0}
    assert b_cap["consultation_phase"] == "conclusion"

    # awaiting_closing_symptoms -> conclusion
    b_close = build_kg_board(
        {
            "questions_asked": 3,
            "awaiting_closing_symptoms": True,
            "factor_states": {},
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=12,
    )
    assert b_close["consultation_phase"] == "conclusion"


def test_kg_board_confirm_against_excluded_from_ddx_but_surfaces_gaps_and_time_critical_open():
    profile, ontology = _profile_and_ontology()

    # Neuro sensory deficit connects to CES via CONFIRM_AGAINST (not a scoring edge)
    board = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    ddx_conditions = {row["condition"] for row in board["working_ddx"]}
    assert "CES" not in ddx_conditions

    ces_gaps = [g for g in board["kg_gaps"] if "CES" in g["conditions"]]
    assert ces_gaps
    assert any(g["factor"] == "Saddle anaesthesia" for g in ces_gaps)
    assert any("confirm_against" in g["tags"] for g in ces_gaps)
    assert board["time_critical_open"] is True

    # Once every askable factor for triggered time-critical conditions (CES) is answered,
    # time_critical_open flips to False.
    resolved_states: dict[str, str] = {"Neuro sensory deficit": "affirmed"}
    for fac in ontology.factors_by_condition["CES"]:
        resolved_states.setdefault(fac, "denied")
    resolved_board = build_kg_board(
        {
            "questions_asked": 4,
            "factor_states": resolved_states,
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    assert resolved_board["time_critical_open"] is False


def test_kg_board_builds_valid_arm2_arm3_graph_traversal_trace():
    checklist = [
        {"text": "I fell off a ladder yesterday", "kind": "symptom", "source": "llm", "label": "symptom"},
        {"text": "8/10 severe pain", "kind": "symptom_severity", "source": "llm", "label": "symptom_severity"},
    ]
    factor_states = {
        "Recent trauma": "affirmed",
        "Severe pain": "affirmed",
        "Fever": "denied",
    }
    matches = build_factor_matches_from_state(checklist, factor_states)
    assert {m.factor_name for m in matches if m.polarity == "affirmed"} == {
        "Recent trauma",
        "Severe pain",
    }

    state: dict[str, Any] = {
        "session_id": "arm23-test",
        "clinical_checklist": checklist,
        "factor_states": factor_states,
        "matched_factors": ["Recent trauma", "Severe pain"],
        "chunk_matches": [],
    }
    trace = attach_structural_trace(state, scorer=get_condition_scorer("unranked"))
    assert isinstance(trace, GraphTraversalTrace)
    assert "Fracture" in trace.candidate_conditions

    payload = state["graph_traversal"]
    study = StudyTrace.model_validate(payload)
    elements = build_cytoscape_elements(nodes=study.nodes, edges=study.edges)
    assert elements
    assert len(elements) == len(study.nodes) + len(study.edges)


# ===========================================================================
# 3. AMIE Steps 2 & 3 — prompts.py & reasoner.py
# ===========================================================================


def test_step2_prompt_injects_question_budget_banner_and_excludes_posteriors():
    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 3,
            "factor_states": {"Recent trauma": "affirmed"},
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    # Inject a synthetic posterior onto working_ddx to assert prompts never print floats
    for row in board["working_ddx"]:
        row["posterior"] = 0.8765

    banner = render_question_budget_banner(board)
    assert "QUESTION BUDGET: 3 asked of 10 max (7 remaining)." in banner
    assert "Consult phase: diagnostic_validation." in banner

    decide_msgs = build_decide_messages(
        {"clinical_checklist": [], "messages": []},
        kg_board=board,
        ontology=ontology,
    )
    assert len(decide_msgs) == 2
    assert decide_msgs[0]["role"] == "system"
    assert decide_msgs[1]["role"] == "user"
    assert "STEP 2 OUTPUT CONTRACT:" in decide_msgs[0]["content"]
    assert "QUESTION BUDGET: 3 asked of 10 max (7 remaining)." in decide_msgs[1]["content"]
    assert all("0.8765" not in m["content"] for m in decide_msgs)

    advise_msgs = build_kg_critique_messages(
        {"clinical_checklist": [], "messages": []},
        kg_board=board,
        decision="advise",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        cited_factors=["Recent trauma"],
        rationale="Trauma.",
        draft_response="Please visit an urgent care clinic today.",
    )
    assert all("0.8765" not in m["content"] for m in advise_msgs)


def test_kg_board_orders_ddx_by_evidence_strength_and_scopes_time_critical_open_to_specific_gaps():
    profile, ontology = _profile_and_ontology()
    # Malignancy has 3 scoring factors (Night pain, Smoking, Unexplained weight loss);
    # AAA has 2 (Hypertension, Smoking) and DVT has 1 (Hypertension).
    board = build_kg_board(
        {
            "questions_asked": 3,
            "factor_states": {
                "Night pain": "affirmed",
                "Unexplained weight loss": "affirmed",
                "Smoking": "affirmed",
                "Hypertension": "affirmed",
            },
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    ddx_order = [row["condition"] for row in board["working_ddx"]]
    assert ddx_order.index("Malignancy") < ddx_order.index("AAA")
    assert ddx_order.index("Malignancy") < ddx_order.index("DVT")
    assert board["time_critical_open"] is True

    # Deny every specific factor for AAA and DVT while leaving generic context factors
    # (e.g. Diabetes, Severe pain, Age over 50) unasked -> time_critical_open must be False.
    states: dict[str, str] = {
        "Night pain": "affirmed",
        "Unexplained weight loss": "affirmed",
        "Smoking": "affirmed",
        "Hypertension": "affirmed",
    }
    for cond in ("AAA", "DVT"):
        for fac in ontology.specific_factors_for(cond):
            states.setdefault(fac, "denied")
    resolved = build_kg_board(
        {
            "questions_asked": 5,
            "factor_states": states,
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    assert resolved["time_critical_open"] is False
    assert any(g["factor"] == "Diabetes" for g in resolved["kg_gaps"])


def test_reasoner_treats_time_critical_open_as_advisory_while_enforcing_acuity_floor():
    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {"Neuro sensory deficit": "affirmed"},
            "clinical_checklist": [],
            "bundle_red_flag_neighbourhoods": True,
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    assert board["time_critical_open"] is True

    outcome = enforce_safety_rails(
        {
            "thought": "Conclude malignancy based on cluster.",
            "decision": "advise",
            "target_factors": [],
            "target_slots": [],
            "concluded_condition": "Malignancy",
            "triage_level": "routine_care",
            "cited_factors": ["Neuro sensory deficit"],
            "rationale": "Clinical cluster warrants evaluation.",
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
        disposition_mode="llm",
    )
    assert outcome.decision == "advise"
    assert "rail_override:time_critical_open" not in outcome.notes
    assert outcome.concluded_condition == "Malignancy"
    assert outcome.triage_level == "urgent_care"
    assert outcome.agent_below_floor_clamped is True


def test_reasoner_enforces_max_questions_cap_time_critical_vs_forced_advise():
    profile, ontology = _profile_and_ontology()

    # Case A: time_critical_open=True at cap -> Step 2 LLM runs with force_advise=True,
    # offers standard CLOSING_PROMPT_TEXT once, then advises with the grounded disposition.
    tc_state: dict[str, Any] = {
        "questions_asked": 10,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "llm",
    }
    tc_board = build_kg_board(tc_state, pack=profile, ontology=ontology, max_questions=10)
    assert tc_board["time_critical_open"] is True
    calls = {"n": 0}
    seen_user_prompts: list[str] = []

    def _tc_advise_model(msgs):
        calls["n"] += 1
        seen_user_prompts.append(msgs[-1]["content"])
        return _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="emergency_care",
            cited_factors=["Neuro sensory deficit"],
            rationale="Open neurological findings warrant emergency evaluation.",
        )

    first = decide_next_action(tc_state, kg_board=tc_board, pack=profile, ontology=ontology, model=_tc_advise_model)
    assert calls["n"] == 1
    assert "FORCE ADVISE MODE (QUESTION BUDGET EXHAUSTED)" in seen_user_prompts[0]
    assert "If several findings, including weak or background factors, point to the same serious condition" in seen_user_prompts[0]
    assert "KG STATE BOARD, RECORDED HPI CHECKLIST, and CONVERSATION HISTORY" in seen_user_prompts[0]
    assert "confirmed and denied KG factors" not in seen_user_prompts[0]
    assert first.decision == "closing_prompt"
    assert first.question_reason == CLOSING_SYMPTOM_PROMPT
    assert first.concluded_condition == "CES"
    assert first.triage_level == "emergency_care"
    assert tc_state["final_response"] == CLOSING_PROMPT_TEXT
    assert tc_state["pending_disposition"]["concluded_condition"] == "CES"
    assert tc_state["pending_disposition"]["triage_level"] == "emergency_care"

    tc_state["awaiting_closing_symptoms"] = True
    tc_state["symptoms_changed"] = False
    second = decide_next_action(tc_state, kg_board=tc_board, pack=profile, ontology=ontology, model=_tc_advise_model)
    assert calls["n"] == 1
    assert second.decision == "advise"
    assert second.concluded_condition == "CES"
    assert second.triage_level == "emergency_care"
    assert second.question_reason == "amie_kg:advise"
    assert "closing_prompt:locked_pending" in second.notes

    # End-to-end through reason_and_reply delivers grounded emergency advice and enters dormant
    advise_replies = [
        _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="emergency_care",
            cited_factors=["Neuro sensory deficit"],
            rationale="Open neurological findings warrant emergency evaluation.",
        ),
        _draft_advise_payload(
            "Because of your sensory changes, please go to the emergency department right away for an urgent evaluation.",
            named_factors=["Neuro sensory deficit"],
        ),
    ]
    advise_state = dict(tc_state, kg_board=tc_board, risk_hits=[])
    advise_out = reason_and_reply(
        advise_state,
        pack=profile,
        ontology=ontology,
        model=lambda _msgs: advise_replies.pop(0),
    )
    assert advise_out["question_mode"] is False
    assert advise_out["question_reason"] == "amie_kg:advise"
    assert advise_out["session_phase"] == DORMANT_PHASE
    assert advise_out["disposition_brief"]["primary_condition"] == "CES"
    assert advise_out["disposition_brief"]["minimum_triage_level"] == "emergency_care"

    # Case B: time_critical_open=False at cap -> forces advise even if LLM tries to ask
    ok_state: dict[str, Any] = {
        "questions_asked": 10,
        "factor_states": {"Recent trauma": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "llm",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
    }
    ok_board = build_kg_board(ok_state, pack=profile, ontology=ontology, max_questions=10)
    assert ok_board["time_critical_open"] is False

    forced = decide_next_action(
        ok_state,
        kg_board=ok_board,
        pack=profile,
        ontology=ontology,
        model=lambda _msgs: _decide_payload(
            decision="ask",
            target_factors=["Fever"],
            concluded_condition="Fracture",
            triage_level="urgent_care",
            cited_factors=["Recent trauma"],
        ),
    )
    assert forced.decision == "advise"
    assert "rail_override:force_advise" in forced.notes
    assert forced.concluded_condition == "Fracture"
    assert forced.triage_level == "urgent_care"


def test_reasoner_forces_advise_after_confirmed_closing_prompt_with_remaining_budget():
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "questions_asked": 5,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "llm",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    assert board["budget"]["questions_remaining"] == 5

    captured: list[list[dict[str, str]]] = []

    def _model(msgs):
        captured.append(list(msgs))
        return _decide_payload(
            decision="ask",
            target_factors=["Fever"],
            concluded_condition="CES",
            triage_level="emergency_care",
            cited_factors=["Neuro sensory deficit"],
            rationale="Confirmed closing prompt with neurological findings.",
        )

    outcome = decide_next_action(
        state,
        kg_board=board,
        pack=profile,
        ontology=ontology,
        model=_model,
    )
    assert len(captured) == 1
    assert captured[0][1]["role"] == "user"
    assert "FORCE ADVISE MODE (CLOSING PROMPT CONFIRMED)" in captured[0][1]["content"]
    assert "If several findings, including weak or background factors, point to the" in captured[0][1]["content"]
    assert "KG STATE BOARD, RECORDED HPI CHECKLIST, and CONVERSATION HISTORY" in captured[0][1]["content"]
    assert "confirmed and denied KG factors" not in captured[0][1]["content"]
    assert outcome.decision == "advise"
    assert "rail_override:force_advise" in outcome.notes
    assert outcome.concluded_condition == "CES"
    assert outcome.triage_level == "emergency_care"


def test_reasoner_respects_bundling_allowed_true_and_false():
    profile, ontology = _profile_and_ontology()
    base = {
        "questions_asked": 1,
        "factor_states": {"Neuro sensory deficit": "affirmed"},
        "clinical_checklist": [],
    }
    board_on = build_kg_board(
        {**base, "bundle_red_flag_neighbourhoods": True},
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    board_off = build_kg_board(
        {**base, "bundle_red_flag_neighbourhoods": False},
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    four_factors = [g["factor"] for g in board_on["kg_gaps"][:4]]
    assert len(four_factors) == 4

    out_on = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": four_factors,
            "target_slots": ["age", "sex"],
        },
        kg_board=board_on,
        pack=profile,
        ontology=ontology,
    )
    assert len(out_on.target_factors) == 3
    assert out_on.target_slots == []

    out_mixed = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": four_factors[:2],
            "target_slots": ["age", "sex", "comorbidities"],
        },
        kg_board=board_on,
        pack=profile,
        ontology=ontology,
    )
    assert len(out_mixed.target_factors) == 2
    assert out_mixed.target_slots == ["age"]
    assert len(out_mixed.target_factors) + len(out_mixed.target_slots) == 3

    out_off = enforce_safety_rails(
        {"decision": "ask", "target_factors": four_factors, "target_slots": ["age"]},
        kg_board=board_off,
        pack=profile,
        ontology=ontology,
    )
    assert len(out_off.target_factors) == 1
    assert out_off.target_slots == []
    assert "rail_clamp:single_factor" in out_off.notes


def test_reasoner_fires_closing_prompt_once_then_advises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)
    profile, ontology = _profile_and_ontology()

    state: dict[str, Any] = {
        "session_id": "close-once",
        "questions_asked": 4,
        "factor_states": {"Recent trauma": "affirmed"},
        "clinical_checklist": [
            {"text": "fell yesterday", "kind": "symptom", "source": "llm", "label": "symptom"}
        ],
        "messages": [{"role": "user", "content": "I fell yesterday."}],
        "message": "I fell yesterday.",
        "message_normalized": "I fell yesterday.",
        "disposition_mode": "llm",
        "risk_hits": [],
    }
    decide_json = _decide_payload(
        decision="advise",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        cited_factors=["Recent trauma"],
        rationale="Trauma needs urgent evaluation.",
    )
    first = reason_and_reply(state, pack=profile, ontology=ontology, model=lambda _m: decide_json)
    assert first["closing_prompt"] is True
    assert first["awaiting_closing_symptoms"] is True
    assert first["final_response"] == CLOSING_PROMPT_TEXT
    assert first["question_reason"] == CLOSING_SYMPTOM_PROMPT
    assert first["pending_disposition"]["concluded_condition"] == "Fracture"
    assert first["pending_disposition"]["triage_level"] == "urgent_care"

    # Second turn: patient says nothing else -> locked pending close, Step 2 is skipped
    first["closing_prompt"] = False
    first["symptoms_changed"] = False
    replies = [
        _draft_advise_payload(
            "Because of your recent fall, please visit an urgent care clinic today. "
            "If you develop leg weakness or numbness, go to the emergency department."
        ),
    ]
    second = reason_and_reply(first, pack=profile, ontology=ontology, model=lambda _m: replies.pop(0))
    assert second["closing_prompt"] is False
    assert second["awaiting_closing_symptoms"] is False
    assert second["session_phase"] == DORMANT_PHASE
    assert second["disposition_brief"]["primary_condition"] == "Fracture"
    assert second["disposition_brief"]["minimum_triage_level"] == "urgent_care"
    assert second["graph_traversal"]["concluded_condition"] == "Fracture"
    assert "closing_prompt:locked_pending" in (
        (second.get("agent_trace") or {}).get("notes") or []
    )


def test_reasoner_honours_bayesian_route(monkeypatch: pytest.MonkeyPatch):
    profile, ontology = _profile_and_ontology()

    class _FakeBayes:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def update_evidence(self, factor_states):
            self.calls.append("update_evidence")
            return {"CES": 0.91, "Non-specific Mechanical Cause": 0.09}

        def rank_factors(self, eligible_factors, factor_states):
            self.calls.append("rank_factors")
            return list(reversed(eligible_factors))

        def recommend_disposition(self, posteriors):
            self.calls.append("recommend_disposition")
            return DispositionRecommendation(
                primary_condition="CES",
                action="emergency_care",
                posteriors=dict(posteriors),
            )

    fake = _FakeBayes()
    monkeypatch.setattr("app.services.bayesian.route.get_bayesian_route", lambda: fake)

    state: dict[str, Any] = {
        "session_id": "bayes-honour",
        "questions_asked": 3,
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "clinical_checklist": [],
        "disposition_mode": "bayesian",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "risk_hits": [],
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    assert "update_evidence" in fake.calls
    assert "rank_factors" in fake.calls
    assert board["bayesian_context"] is not None
    assert board["bayesian_context"]["posteriors"] == {
        "CES": 0.91,
        "Non-specific Mechanical Cause": 0.09,
    }

    # Dec 17: Step 2 LLM chooses the disposition (subject to condition floor clamping)
    # rather than being overridden by miss-cost thresholds via recommend_disposition.
    outcome = enforce_safety_rails(
        {
            "decision": "advise",
            "concluded_condition": "CES",
            "triage_level": "routine_care",
            "cited_factors": ["Saddle anaesthesia"],
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
        disposition_mode="bayesian",
        factor_states=state["factor_states"],
    )
    assert "recommend_disposition" not in fake.calls
    assert outcome.concluded_condition == "CES"
    assert outcome.triage_level == "emergency_care"
    assert outcome.agent_below_floor_clamped is True
    assert outcome.posteriors == {"CES": 0.91, "Non-specific Mechanical Cause": 0.09}


def test_step3_answers_patient_question_from_kg_clarification_packet():
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "patient_question": "What do you mean by saddle numbness?",
        "asked_factors": ["Saddle anaesthesia"],
        "asked_factor": "Saddle anaesthesia",
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [{"role": "user", "content": "What do you mean by saddle numbness?"}],
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    ask_msgs = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="ask",
        target_factors=["Saddle anaesthesia"],
        target_slots=[],
        ontology=ontology,
        patient_question=state["patient_question"],
        draft_response="Have you noticed any numbness in your groin or buttocks?",
    )
    prompt_text = ask_msgs[0]["content"]
    assert "KG CLARIFICATION PACKET" in prompt_text
    assert "Saddle anaesthesia" in prompt_text
    assert "CLARIFICATION INSTRUCTION" in prompt_text

    outcome = enforce_safety_rails(
        {"decision": "ask", "target_factors": ["Saddle anaesthesia"], "target_slots": []},
        kg_board=board,
        pack=profile,
        ontology=ontology,
    )
    draft = draft_and_verify_reply(
        state,
        kg_board=board,
        outcome=outcome,
        pack=profile,
        ontology=ontology,
        model=lambda _m: _draft_ask_payload(
            "Saddle numbness means reduced feeling in the groin, buttocks, or inner thighs. "
            "Have you noticed any numbness in those areas?"
        ),
    )
    assert draft.ok is True
    assert "groin" in draft.patient_response.lower()


def test_step3_ask_prompt_uses_conversational_prose_and_varies_openers():
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [
            {"role": "user", "content": "My lower back hurts at night."},
            {"role": "assistant", "content": "How long has the pain been waking you up?"},
            {"role": "user", "content": "About two months."},
        ],
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    bundled = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="ask",
        target_factors=["Fever", "Chills"],
        target_slots=["age"],
        ontology=ontology,
        draft_response="Have you had any fever or chills, and how old are you?",
    )[0]["content"]
    assert "MULTI-FACTOR BUNDLE FORMAT" not in bundled
    assert "example wording:" not in bundled
    assert "natural conversational sentences" in bundled
    assert "do NOT use bullet lists" in bundled
    assert "vary your phrasing" in bundled
    assert "clinician: How long has the pain been waking you up?" in bundled
    assert "patient: About two months." in bundled


def test_step3_repairs_wording_failure_and_fails_closed_on_persistent_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "route_max_repair_calls", 1)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    profile, ontology = _profile_and_ontology()

    ces_states: dict[str, str] = {
        fac: "denied" for fac in ontology.factors_by_condition["CES"]
    }
    ces_states["Saddle anaesthesia"] = "affirmed"

    base_state: dict[str, Any] = {
        "session_id": "wording-repair",
        "questions_asked": 4,
        "factor_states": ces_states,
        "clinical_checklist": [],
        "messages": [{"role": "user", "content": "Nothing else."}],
        "message": "Nothing else.",
        "message_normalized": "Nothing else.",
        "disposition_mode": "llm",
        "awaiting_closing_symptoms": True,
        "symptoms_changed": False,
        "risk_hits": [],
    }
    decide_json = _decide_payload(
        decision="advise",
        concluded_condition="CES",
        triage_level="emergency_care",
        cited_factors=["Saddle anaesthesia"],
        rationale="Saddle numbness is an emergency sign.",
    )

    # 1. Initial draft has banned abbreviation "CES" & "ED"; repair call fixes it -> recovered_after_repair
    recover_replies = [
        decide_json,
        _draft_advise_payload("This could be CES, go to the ED now."),
        _draft_advise_payload(
            "Because of numbness in the saddle area, please go to the emergency department "
            "or call emergency services now."
        ),
    ]
    repaired = reason_and_reply(
        dict(base_state),
        pack=profile,
        ontology=ontology,
        model=lambda _m: recover_replies.pop(0),
    )
    assert repaired["generator_failed"] is False
    assert repaired["agent_trace"]["status"] == "recovered_after_repair"
    assert repaired["session_phase"] == DORMANT_PHASE

    # 2. Both initial draft and repair fail wording_checks -> fail closed in intake
    fail_replies = [
        decide_json,
        _draft_advise_payload("This could be CES, go to the ED now."),
        _draft_advise_payload("Still CES — try routine care at home."),
    ]
    failed = reason_and_reply(
        dict(base_state),
        pack=profile,
        ontology=ontology,
        model=lambda _m: fail_replies.pop(0),
    )
    assert failed["generator_failed"] is True
    assert failed["final_response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert failed["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert failed["session_phase"] == INTAKE_PHASE
    assert failed["agent_trace"]["status"] == "wording_failed"


# ===========================================================================
# 4. End-to-End 6-Node LangGraph / FastAPI Flow (TestClient)
# ===========================================================================


def test_ready_endpoint_encoders_off_default_and_toggled_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.readiness.probe_rag", lambda: (True, "ok"))
    monkeypatch.setattr("app.readiness.probe_checkpointer", lambda: (True, "ok"))
    monkeypatch.setattr("app.readiness.probe_generator", lambda: (True, "ok"))
    monkeypatch.setattr("app.readiness.probe_graph", lambda: (True, "ok"))

    # Default OFF -> 200 with skipped encoder detail
    monkeypatch.setattr(settings, "local_encoders_load", False)
    r_off = client.get("/ready")
    assert r_off.status_code == 200
    body_off = r_off.json()
    assert body_off["status"] == "ready"
    assert body_off["checks"]["encoder"]["ok"] is True
    assert "TRI_BACK_LOCAL_ENCODERS=0" in body_off["checks"]["encoder"]["detail"]

    # Toggled ON with missing weights -> 503 reporting missing local encoders
    monkeypatch.setattr(settings, "local_encoders_load", True)
    monkeypatch.setattr("app.services.gliner_ner.gliner_configured", lambda: False)
    monkeypatch.setattr("app.services.utterance_spans.sat_splitter_configured", lambda: False)
    monkeypatch.setattr("app.services.utterance_spans.query_classifier_configured", lambda: False)
    r_missing = client.get("/ready")
    assert r_missing.status_code == 503
    detail_missing = r_missing.json()["checks"]["encoder"]["detail"]
    assert r_missing.json()["checks"]["encoder"]["ok"] is False
    assert "gliner=missing" in detail_missing
    assert "sat_splitter=missing" in detail_missing
    assert "query_classifier=missing" in detail_missing

    # Toggled ON with all local weights configured -> 200 with all ok
    monkeypatch.setattr("app.services.gliner_ner.gliner_configured", lambda: True)
    monkeypatch.setattr("app.services.utterance_spans.sat_splitter_configured", lambda: True)
    monkeypatch.setattr("app.services.utterance_spans.query_classifier_configured", lambda: True)
    r_on = client.get("/ready")
    assert r_on.status_code == 200
    detail_on = r_on.json()["checks"]["encoder"]["detail"]
    assert r_on.json()["checks"]["encoder"]["ok"] is True
    assert "gliner=ok" in detail_on
    assert "sat_splitter=ok" in detail_on
    assert "query_classifier=ok" in detail_on


def test_chat_hard_risk_short_circuit_zero_llm_calls(monkeypatch: pytest.MonkeyPatch):
    llm_calls = {"n": 0}

    def _boom(*args, **kwargs):
        llm_calls["n"] += 1
        raise AssertionError("LLM must not be called on hard-risk short-circuit")

    monkeypatch.setattr(analyzer_mod, "generate_from_messages", _boom)
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", _boom)

    resp = client.post(
        "/api/v1/chat",
        json={"session_id": "e2e-hard-risk", "message": "I have crushing chest pain and can't breathe."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalated"] is True
    assert body["safety_reason"]
    assert llm_calls["n"] == 0


def test_e2e_ask_rephrase_closing_advise_dormant_reopen_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)

    analyze_queue: list[str | Exception] = [
        # Turn 1: initial complaint -> ask
        _analyze_payload(
            thought="Patient reports back soreness after a fall.",
            chart_updates=[
                {"slot": "symptom", "text": "low back pain after fall", "verbatim": "fell yesterday"}
            ],
            factor_updates=[
                {"factor": "Recent trauma", "state": "affirmed", "evidence_span": "fell yesterday"}
            ],
            symptoms_changed=True,
        ),
        # Turn 2: answers asked factor -> advise triggers closing_prompt
        _analyze_payload(
            thought="Patient denies corticosteroid use.",
            factor_updates=[
                {"factor": "Corticosteroids", "state": "denied", "evidence_span": "no steroids"}
            ],
            symptoms_changed=False,
        ),
        # Turn 3: confirms nothing else -> advise disposition
        _analyze_payload(
            thought="Patient says nothing else.",
            symptoms_changed=False,
        ),
        # Turn 5: dormant reopen on new symptom -> ask again
        _analyze_payload(
            thought="New saddle numbness reported.",
            factor_updates=[
                {"factor": "Saddle anaesthesia", "state": "affirmed", "evidence_span": "saddle numbness"}
            ],
            symptoms_changed=True,
        ),
        # Turn 6: malformed JSON x2 -> AnalyzeFailedError -> fail closed
        "bad json 1",
        "bad json 2",
    ]

    reason_queue: list[str] = [
        # Turn 1: ask Corticosteroids (genuine Fracture KG gap triggered by Recent trauma)
        _decide_payload(
            decision="ask",
            thought="Screen Fracture risk factor corticosteroids next.",
            target_factors=["Corticosteroids"],
            cited_factors=["Recent trauma"],
        ),
        _draft_ask_payload("Have you been taking steroid medications recently?"),
        # Turn 2: advise -> intercepted by closing_prompt (no Step 3 draft call)
        _decide_payload(
            decision="advise",
            thought="Recent trauma without steroid use.",
            concluded_condition="Fracture",
            triage_level="urgent_care",
            cited_factors=["Recent trauma", "Corticosteroids"],
            rationale="Recent fall merits urgent in-person imaging/evaluation.",
        ),
        # Turn 3: locked pending close -> drafted & verified (Step 2 skipped)
        _draft_advise_payload(
            "Because your back pain started after a recent fall, please visit an urgent care clinic "
            "today for an in-person assessment. If you develop numbness or leg weakness, go to the "
            "emergency department."
        ),
        # Turn 5 (reopened): ask Bladder dysfunction
        _decide_payload(
            decision="ask",
            thought="Saddle numbness triggered CES; screen bladder control.",
            target_factors=["Bladder dysfunction"],
            cited_factors=["Saddle anaesthesia"],
        ),
        _draft_ask_payload("Have you had any trouble controlling your bladder?"),
    ]

    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: analyze_queue.pop(0),
    )
    monkeypatch.setattr(
        reasoner_mod,
        "generate_from_messages",
        lambda *a, **kw: reason_queue.pop(0),
    )
    monkeypatch.setattr(
        "app.services.rephrase.rephrase_assistant_text",
        lambda *a, **kw: "To clarify, are you currently taking any corticosteroid pills or injections?",
    )

    sid = "e2e-amie-lifecycle"

    # Turn 1: ask
    r1 = client.post("/api/v1/chat", json={"session_id": sid, "message": "My back hurts since I fell yesterday."})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["question_mode"] is True
    assert b1["response"] == "Have you been taking steroid medications recently?"

    stored1 = load_session(sid)
    assert stored1 is not None
    assert stored1["intake_history"][-1]["asked_factors"] == ["Corticosteroids"]
    msg_id = stored1["intake_history"][-1]["message_id"]
    assert msg_id

    # Rephrase the asked question via /api/v1/rephrase
    r_rep = client.post("/api/v1/rephrase", json={"session_id": sid, "message_id": msg_id})
    assert r_rep.status_code == 200
    assert "corticosteroid" in r_rep.json()["response"].lower()

    # Turn 2: closing_prompt
    r2 = client.post("/api/v1/chat", json={"session_id": sid, "message": "No steroids."})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["closing_prompt"] is True
    assert b2["response"] == CLOSING_PROMPT_TEXT

    # Turn 3: advise (valid GraphTraversalTrace, disposition_brief, agent_trace)
    r3 = client.post("/api/v1/chat", json={"session_id": sid, "message": "Nothing else."})
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["question_mode"] is False
    assert b3["closing_prompt"] is False
    assert b3["graph_traversal"] is not None
    trace = GraphTraversalTrace.model_validate(b3["graph_traversal"])
    assert trace.concluded_condition == "Fracture"
    study = StudyTrace.model_validate(b3["graph_traversal"])
    assert build_cytoscape_elements(nodes=study.nodes, edges=study.edges)

    stored3 = load_session(sid)
    assert stored3 is not None
    assert stored3["session_phase"] == DORMANT_PHASE
    disp3 = stored3["disposition_history"][-1]
    assert disp3["disposition_brief"]["primary_condition"] == "Fracture"
    assert disp3["agent_trace"]["concluded_condition"] == "Fracture"
    assert stored3["kg_board"]["budget"]["questions_asked"] == 1
    assert "kg_board" not in stored3["orchestrator"]
    assert "kg_board" not in disp3

    # Turn 4: dormant (static DORMANT_REPLY, 0 LLM calls, no extra disposition_history row)
    analyze_before_t4 = len(analyze_queue)
    reason_before_t4 = len(reason_queue)
    r4 = client.post("/api/v1/chat", json={"session_id": sid, "message": "thanks"})
    assert r4.status_code == 200
    b4 = r4.json()
    assert b4["response"] == DORMANT_REPLY
    assert b4["disposition_turn"] is False
    assert b4["graph_traversal"] is None
    assert len(analyze_queue) == analyze_before_t4
    assert len(reason_queue) == reason_before_t4
    stored4 = load_session(sid)
    assert stored4 is not None
    assert stored4["session_phase"] == DORMANT_PHASE
    assert len(stored4["disposition_history"]) == 1

    # Turn 5: reopen on new symptom
    r5 = client.post("/api/v1/chat", json={"session_id": sid, "message": "Actually I now have saddle numbness."})
    assert r5.status_code == 200
    b5 = r5.json()
    assert b5["question_mode"] is True
    assert "bladder" in b5["response"].lower()
    stored5 = load_session(sid)
    assert stored5 is not None
    assert stored5["session_phase"] == INTAKE_PHASE

    # Turn 6: fail-closed on AnalyzeFailedError
    r6 = client.post("/api/v1/chat", json={"session_id": sid, "message": "Not sure."})
    assert r6.status_code == 200
    b6 = r6.json()
    assert b6["response"] == GENERATOR_SYSTEM_FAILURE_TEXT
    assert b6["safety_reason"] == GENERATOR_SYSTEM_FAILURE_REASON
    assert b6["escalated"] is False
    stored6 = load_session(sid)
    assert stored6 is not None
    assert stored6["session_phase"] == INTAKE_PHASE


def test_all_amie_response_schemas_forbid_empty_enum_values():
    """Vertex AI rejects empty enum arrays or empty strings inside enum lists (400 INVALID_ARGUMENT)."""
    from app.services.amie_critique import AMIE_CRITIQUE_SCHEMA, build_critique_schema
    from app.services.amie_kg.analyzer import ANALYZE_SCHEMA
    from app.services.amie_kg.reasoner import DECIDE_SCHEMA
    from app.services.amie_llm import (
        AMIE_ANALYZE_SCHEMA,
        build_amie_decide_schema,
    )
    from app.services.clinical_rails import (
        WORDING_REPAIR_SCHEMA,
        WORDING_REPAIR_WITH_CHUNKS_SCHEMA,
    )
    from app.services.free_llm import build_free_llm_schema
    from app.services.generator_backends import _to_openai_strict_schema
    from app.services.intake_llm import _REPHRASE_SCHEMA

    assert "draft_response" in DECIDE_SCHEMA["required"]
    assert "draft_response" in DECIDE_SCHEMA["properties"]

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "enum" in node:
                enum_vals = node["enum"]
                assert isinstance(enum_vals, list) and len(enum_vals) > 0, enum_vals
                assert all(isinstance(v, str) and v != "" for v in enum_vals), enum_vals
            props = node.get("properties")
            req = node.get("required")
            if isinstance(req, list):
                assert isinstance(props, dict), node
                assert set(req).issubset(props.keys()), (req, list(props.keys()))
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    all_schemas = (
        ANALYZE_SCHEMA,
        DECIDE_SCHEMA,
        build_critique_schema(include_chunk_ids=False),
        build_critique_schema(include_chunk_ids=True),
        AMIE_ANALYZE_SCHEMA,
        build_amie_decide_schema(["CES", "Fracture"]),
        AMIE_CRITIQUE_SCHEMA,
        build_free_llm_schema(["CES", "Fracture"]),
        WORDING_REPAIR_SCHEMA,
        WORDING_REPAIR_WITH_CHUNKS_SCHEMA,
        _REPHRASE_SCHEMA,
    )
    for schema in all_schemas:
        _walk(schema)
        strict = _to_openai_strict_schema(schema)
        _walk(strict)


def test_analyzer_retries_empty_extraction_on_active_ask_targets():
    _, ontology = _profile_and_ontology()
    seen_prompts: list[str] = []
    responses = [
        _analyze_payload(
            thought="User provided version information for @es6/core-js.",
            chart_updates=[],
            factor_updates=[],
        ),
        _analyze_payload(
            thought="Patient reports 4-week duration and denies bladder or bowel dysfunction.",
            chart_updates=[
                {
                    "slot": "symptom_duration",
                    "text": "four weeks",
                    "verbatim": "about four weeks now",
                }
            ],
            factor_updates=[
                {
                    "factor": "Bladder dysfunction",
                    "state": "denied",
                    "evidence_span": "haven't had any trouble with my bladder or bowels",
                },
                {
                    "factor": "Bowel dysfunction",
                    "state": "denied",
                    "evidence_span": "haven't had any trouble with my bladder or bowels",
                },
            ],
        ),
    ]

    def _model(msgs):
        seen_prompts.append(msgs[-1]["content"])
        return responses.pop(0)

    res = analyze_and_ground_turn(
        {
            "message": "I've had it for about four weeks now. I haven't had any trouble with my bladder or bowels, and no unusual numbness.",
            "message_normalized": "i've had it for about four weeks now. i haven't had any trouble with my bladder or bowels, and no unusual numbness.",
            "clinical_checklist": [],
            "factor_states": {},
            "asked_factors": ["Bladder dysfunction", "Bowel dysfunction"],
            "slots_being_asked": ["symptom_duration"],
        },
        ontology=ontology,
        model=_model,
    )
    assert len(seen_prompts) == 2
    assert "Bladder dysfunction" in seen_prompts[1]
    assert "symptom_duration" in seen_prompts[1]
    assert res.factor_states["Bladder dysfunction"] == "denied"
    assert res.factor_states["Bowel dysfunction"] == "denied"
    assert any(
        r.get("kind") == "symptom_duration" and r.get("label") == "symptom_duration"
        for r in res.clinical_checklist
    )

    # Bare replies still resolve deterministically on attempt 1 without an extra LLM call.
    bare_calls = {"n": 0}
    res_bare = analyze_and_ground_turn(
        {
            "message": "no",
            "message_normalized": "no",
            "clinical_checklist": [],
            "factor_states": {},
            "asked_factors": ["Bladder dysfunction"],
        },
        ontology=ontology,
        model=lambda _msgs: (bare_calls.__setitem__("n", bare_calls["n"] + 1) or _analyze_payload()),
    )
    assert bare_calls["n"] == 1
    assert res_bare.factor_states["Bladder dysfunction"] == "denied"


def test_kg_board_ranks_leading_ddx_gaps_ahead_of_incidental_time_critical_gaps():
    from app.services.amie_kg.prompts import format_kg_board_for_prompt

    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 2,
            "factor_states": {
                "Constant pain": "affirmed",
                "Night pain": "affirmed",
                "Hypertension": "affirmed",
                "Fever": "denied",
                "Immunosuppression": "denied",
                "Previous cancer": "denied",
            },
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    gap_names = [g["factor"] for g in board["kg_gaps"]]
    assert "Unexplained weight loss" in gap_names
    assert gap_names.index("Unexplained weight loss") < gap_names.index("Abdominal pain")
    assert gap_names.index("Unexplained weight loss") < gap_names.index("Calf pain")
    prompt_board = format_kg_board_for_prompt(board)
    assert "Opened condition neighborhoods:" in prompt_board
    assert "Unopened condition neighborhoods:" in prompt_board
    assert "Malignancy" in prompt_board
    assert "Non-specific Mechanical Cause" in prompt_board
    assert "Open KG screening gaps" not in prompt_board


def test_kg_board_turn1_interleaves_red_flag_families_in_prompt():
    from app.services.amie_kg.prompts import format_kg_board_for_prompt

    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {"questions_asked": 0, "factor_states": {}, "clinical_checklist": []},
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    first_six_conditions = {
        cond for g in board["kg_gaps"][:6] for cond in g["conditions"]
    }
    assert {"CES", "AAA", "DVT", "Fracture", "Malignancy", "Infection"} <= first_six_conditions
    prompt_board = format_kg_board_for_prompt(board)
    assert "Infection" in prompt_board
    assert "Malignancy" in prompt_board
    assert "Fracture" in prompt_board


def test_step2_prompt_uses_realigned_framework_without_duplicating_ddx():
    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 2,
            "factor_states": {"Recent trauma": "affirmed"},
            "clinical_checklist": [
                {
                    "kind": "symptom_duration",
                    "label": "symptom_duration",
                    "text": "four weeks",
                    "verbatim": "about four weeks now",
                }
            ],
            "messages": [{"role": "user", "content": "I hurt my back four weeks ago."}],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    decide_msgs = build_decide_messages(
        {
            "clinical_checklist": [
                {
                    "kind": "symptom_duration",
                    "label": "symptom_duration",
                    "text": "four weeks",
                    "verbatim": "about four weeks now",
                }
            ],
            "messages": [{"role": "user", "content": "I hurt my back four weeks ago."}],
        },
        kg_board=board,
        ontology=ontology,
    )
    assert len(decide_msgs) == 2
    assert decide_msgs[0]["role"] == "system"
    assert decide_msgs[1]["role"] == "user"
    system_text = decide_msgs[0]["content"]
    user_text = decide_msgs[1]["content"]

    assert "Non-specific Mechanical Cause" in system_text
    assert "STEP 2 OUTPUT CONTRACT:" in system_text
    assert "# Tools available" not in system_text
    assert "# Final answer" not in system_text
    assert "touched-condition" not in system_text
    assert "{ontology_card}" not in system_text
    assert "Working DDx" not in system_text

    assert "RECORDED HPI CHECKLIST:" in user_text
    assert "KG STATE BOARD:" in user_text
    assert "Working DDx" in user_text
    assert user_text.count("Working DDx") == 1


def _truncated_error() -> GenerationTruncatedError:
    return GenerationTruncatedError(
        "generation_truncated: finish_reason=MAX_TOKENS (MAX_TOKENS)",
        finish_reason="MAX_TOKENS",
    )


def _raise_then(payload: str):
    calls = {"n": 0}

    def _model(_msgs, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _truncated_error()
        return payload

    return _model, calls


def _always_truncated(_msgs, **_kwargs):
    raise _truncated_error()


def test_amie_steps_retry_on_generation_empty_error_then_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "route_max_repair_calls", 1)
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "message": "I have low back pain.",
        "message_normalized": "i have low back pain.",
        "questions_asked": 1,
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [{"role": "user", "content": "I have low back pain."}],
        "disposition_mode": "llm",
        "awaiting_closing_symptoms": False,
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    gap_factor = str(board["kg_gaps"][0]["factor"])

    analyze_model, analyze_calls = _raise_then(_analyze_payload())
    analyzed = analyze_and_ground_turn(state, ontology=ontology, model=analyze_model)
    assert analyze_calls["n"] == 2
    assert analyzed.thought == "Grounded patient reply."

    with pytest.raises(AnalyzeFailedError) as analyze_exc:
        analyze_and_ground_turn(state, ontology=ontology, model=_always_truncated)
    assert analyze_exc.value.attempts == 2
    assert "analyze_llm_error" in str(analyze_exc.value)

    decide_payload = _decide_payload(decision="ask", target_factors=[gap_factor])
    decide_model, decide_calls = _raise_then(decide_payload)
    decided = decide_next_action(
        state,
        kg_board=board,
        pack=profile,
        ontology=ontology,
        model=decide_model,
    )
    assert decide_calls["n"] == 2
    assert decided.decision == "ask"
    assert gap_factor in decided.target_factors

    with pytest.raises(ReasonerFailedError) as decide_exc:
        decide_next_action(
            state,
            kg_board=board,
            pack=profile,
            ontology=ontology,
            model=_always_truncated,
        )
    assert decide_exc.value.attempts == 2
    assert "decide_llm_error" in str(decide_exc.value)

    outcome = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": [gap_factor],
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": [],
            "rationale": "Screen the leading gap.",
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
        disposition_mode="llm",
        factor_states=state["factor_states"],
    )
    draft_question = f"Have you noticed {gap_factor.lower()} with this back pain?"
    draft_model, draft_calls = _raise_then(
        _draft_ask_payload(draft_question, named_factors=[gap_factor])
    )
    recovered = draft_and_verify_reply(
        state,
        kg_board=board,
        outcome=outcome,
        pack=profile,
        ontology=ontology,
        model=draft_model,
    )
    assert draft_calls["n"] == 2
    assert recovered.ok is True
    assert recovered.patient_response == draft_question

    failed = draft_and_verify_reply(
        state,
        kg_board=board,
        outcome=outcome,
        pack=profile,
        ontology=ontology,
        model=_always_truncated,
    )
    assert failed.ok is False
    assert failed.status == "error"
    assert failed.llm_calls == 2
    assert any(item.startswith("draft_llm_error:") for item in failed.final_failures)


# ===========================================================================
# 5. Condition-Neighborhood Auditability & Mechanical Confirmation
# ===========================================================================


def test_ontology_card_distinguishes_askable_and_derived_non_askable_factors():
    from app.services.graphrag.ontology import render_ontology_card

    _, ontology = _profile_and_ontology()
    card = render_ontology_card(ontology)

    assert "Age over 50 (derived/non-askable)" in card
    assert "Mechanical loading (derived/non-askable)" in card
    assert "Osteoporosis (derived/non-askable)" in card
    assert "Movement-related pain" in card
    assert "Movement-related pain (derived/non-askable)" not in card
    assert "Pain relieved by rest" in card
    assert "Pain relieved by rest (derived/non-askable)" not in card
    assert "Fluctuating pain" in card
    assert "Fluctuating pain (derived/non-askable)" not in card


def test_kg_board_tracks_opened_and_unopened_condition_neighborhoods():
    from app.services.amie_kg.prompts import format_kg_board_for_prompt

    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 6,
            "factor_states": {
                "Previous cancer": "affirmed",
                "Neuro sensory deficit": "affirmed",
                "Constant pain": "denied",
                "Unexplained weight loss": "denied",
                "Fever": "denied",
            },
            "opened_neighborhoods": ["Infection"],
            "clinical_checklist": [],
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )

    opened_by_name = {row["condition"]: row for row in board["opened_conditions"]}
    unopened_by_name = {row["condition"]: row for row in board["unopened_conditions"]}

    # Malignancy opened via scoring; CES via CONFIRM_AGAINST; Infection via scoring + llm.
    assert "Malignancy" in opened_by_name
    assert "scoring" in opened_by_name["Malignancy"]["opened_via"]
    assert opened_by_name["Malignancy"]["confirmed_count"] == 2
    assert opened_by_name["Malignancy"]["denied_count"] == 2

    assert "CES" in opened_by_name
    assert "confirm_against" in opened_by_name["CES"]["opened_via"]
    assert opened_by_name["CES"]["is_time_critical"] is True

    assert "Infection" in opened_by_name
    assert "llm" in opened_by_name["Infection"]["opened_via"]
    assert opened_by_name["Infection"]["denied_count"] == 3

    assert "Non-specific Mechanical Cause" in unopened_by_name
    assert unopened_by_name["Non-specific Mechanical Cause"]["denied_count"] == 0

    prompt_board = format_kg_board_for_prompt(board)
    assert "Opened condition neighborhoods:" in prompt_board
    assert "Unopened condition neighborhoods:" in prompt_board
    assert "Non-specific Mechanical Cause | denied: 0" in prompt_board
    assert "Open KG screening gaps" not in prompt_board

    # Inject synthetic posterior floats to verify prompt never prints them
    for row in board["working_ddx"]:
        row["posterior"] = 0.7321
    assert "0.7321" not in format_kg_board_for_prompt(board)


def test_reasoner_allows_opening_mechanical_neighborhood_and_audits_trajectory():
    profile, ontology = _profile_and_ontology()
    # Mirrors medqa_train_2214 Turn 8: Previous cancer opened Malignancy,
    # core red flags denied, zero mechanical factors screened, 3 questions left.
    state: dict[str, Any] = {
        "session_id": "mech-open-audit",
        "message": "No, I haven't noticed any leg weakness or numbness.",
        "message_normalized": "no, i haven't noticed any leg weakness or numbness.",
        "questions_asked": 7,
        "clinical_checklist": [
            {"kind": "symptom_duration", "label": "symptom_duration", "text": "2 weeks"},
            {"kind": "comorbidities", "label": "comorbidities", "text": "breast cancer 15 years ago"},
        ],
        "factor_states": {
            "Previous cancer": "affirmed",
            "Bladder dysfunction": "denied",
            "Bowel dysfunction": "denied",
            "Saddle anaesthesia": "denied",
            "Constant pain": "denied",
            "Unexplained weight loss": "denied",
            "Fever": "denied",
            "Chills": "denied",
            "Point tenderness": "denied",
            "Neuro motor deficit": "denied",
            "Neuro sensory deficit": "denied",
        },
        "opened_neighborhoods": ["CES", "Fracture", "Infection"],
        "messages": [
            {"role": "user", "content": "No, I haven't noticed any leg weakness or numbness."}
        ],
        "disposition_mode": "llm",
        "bundle_red_flag_neighbourhoods": True,
        "awaiting_closing_symptoms": False,
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    state["kg_board"] = board

    # Step 2 prompt must include mechanical confirmation guidance and target_conditions.
    decide_msgs = build_decide_messages(state, kg_board=board, ontology=ontology)
    assert "target_conditions" in decide_msgs[0]["content"]
    assert "Non-specific Mechanical Cause" in decide_msgs[0]["content"]
    assert "Non-specific Mechanical Cause" in decide_msgs[1]["content"]

    responses = iter(
        [
            _decide_payload(
                decision="ask",
                thought=(
                    "Core red flags are negative; opening Non-specific Mechanical Cause "
                    "to confirm mechanical pain behavior before advising routine care."
                ),
                target_conditions=["Non-specific Mechanical Cause"],
                target_factors=[
                    "Movement-related pain",
                    "Pain relieved by rest",
                    "Fluctuating pain",
                ],
                cited_factors=["Previous cancer", "Constant pain", "Fever"],
                rationale="Screen 3 confirmatory mechanical factors.",
            ),
            _draft_ask_payload(
                "Does your back pain change with movement like bending or twisting, "
                "ease when you rest, or come and go through the day?",
                named_factors=[
                    "Movement-related pain",
                    "Pain relieved by rest",
                    "Fluctuating pain",
                ],
            ),
        ]
    )
    out = reason_and_reply(
        state,
        pack=profile,
        ontology=ontology,
        model=lambda _msgs, **_kw: next(responses),
    )

    assert out["question_mode"] is True
    assert out["asked_factors"] == [
        "Movement-related pain",
        "Pain relieved by rest",
        "Fluctuating pain",
    ]
    assert out["asked_bundle_condition"] == "Non-specific Mechanical Cause"
    assert "Non-specific Mechanical Cause" in out["opened_neighborhoods"]

    trace = out["agent_trace"]
    decide_steps = [s for s in trace["steps"] if s.get("status") == "decide"]
    assert len(decide_steps) == 1
    args = decide_steps[0]["action"]["arguments"]
    assert args["target_conditions"] == ["Non-specific Mechanical Cause"]
    assert args["newly_opened_conditions"] == ["Non-specific Mechanical Cause"]
    assert args["target_factors"] == [
        "Movement-related pain",
        "Pain relieved by rest",
        "Fluctuating pain",
    ]

    hops = trace["graph_trajectory"]
    assert len(hops) == 1
    assert hops[0]["action"] == "open_neighborhood"
    assert hops[0]["to_conditions"] == ["Non-specific Mechanical Cause"]
    assert hops[0]["from_factors"] == [
        "Movement-related pain",
        "Pain relieved by rest",
        "Fluctuating pain",
    ]
    assert "Non-specific Mechanical Cause" in trace["used_conditions"]


def test_safety_rails_support_multi_neighborhood_asks_and_reject_non_askable_factors():
    profile, ontology = _profile_and_ontology()
    board = build_kg_board(
        {
            "questions_asked": 3,
            "factor_states": {
                "Previous cancer": "affirmed",
                "Constant pain": "denied",
            },
            "opened_neighborhoods": [],
            "clinical_checklist": [],
            "bundle_red_flag_neighbourhoods": True,
        },
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )

    # Multi-neighborhood ask: Malignancy (already opened) + Non-specific Mechanical Cause (new)
    multi = enforce_safety_rails(
        {
            "thought": "Check one Malignancy context factor while opening mechanical confirmation.",
            "decision": "ask",
            "target_conditions": ["Malignancy", "Non-specific Mechanical Cause"],
            "target_factors": ["Smoking", "Movement-related pain"],
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": ["Previous cancer"],
            "rationale": "Cross-neighborhood bundle within budget.",
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
    )
    assert multi.decision == "ask"
    assert multi.target_factors == ["Smoking", "Movement-related pain"]
    assert multi.target_conditions == ["Malignancy", "Non-specific Mechanical Cause"]
    assert multi.newly_opened_conditions == ["Non-specific Mechanical Cause"]
    assert multi.bundle_condition is None

    # Non-askable, already-recorded, and hallucinated factors are rejected
    rejected = enforce_safety_rails(
        {
            "thought": "Invalid targets mixed with one valid mechanical factor.",
            "decision": "ask",
            "target_conditions": ["Non-specific Mechanical Cause", "Fake Condition"],
            "target_factors": [
                "Age over 50",
                "Mechanical loading",
                "Constant pain",
                "Imaginary Symptom",
                "Pain relieved by rest",
            ],
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": [],
            "rationale": "Filter check.",
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
    )
    assert rejected.decision == "ask"
    assert rejected.target_factors == ["Pain relieved by rest"]
    assert rejected.target_conditions == ["Non-specific Mechanical Cause"]
    assert rejected.newly_opened_conditions == ["Non-specific Mechanical Cause"]


def test_verify_ask_draft_catches_asserted_mechanical_target_factor(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "route_max_repair_calls", 0)
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "questions_asked": 5,
        "factor_states": {"Previous cancer": "affirmed"},
        "clinical_checklist": [],
        "messages": [{"role": "user", "content": "My back has been sore."}],
    }
    board = build_kg_board(
        state,
        pack=profile,
        ontology=ontology,
        max_questions=10,
    )
    outcome = enforce_safety_rails(
        {
            "decision": "ask",
            "target_conditions": ["Non-specific Mechanical Cause"],
            "target_factors": ["Movement-related pain"],
            "target_slots": [],
            "concluded_condition": "",
            "triage_level": "none",
            "cited_factors": [],
            "rationale": "Confirm mechanical pattern.",
            "draft_response": "Does movement affect your pain?",
        },
        kg_board=board,
        pack=profile,
        ontology=ontology,
    )
    draft = draft_and_verify_reply(
        state,
        kg_board=board,
        outcome=outcome,
        pack=profile,
        ontology=ontology,
        model=lambda _m: _draft_ask_payload(
            "You have Movement-related pain. Does resting help?"
        ),
    )
    assert draft.ok is False
    assert "explored_as_present:Movement-related pain" in draft.initial_failures


def test_session_resume_preserves_opened_neighborhoods():
    from app.orchestrator.session_resume import resume_values_from_session
    from app.session_enrichment import build_intake_record, build_orchestrator_snapshot

    state: dict[str, Any] = {
        "session_id": "resume-neigh",
        "question_mode": True,
        "questions_asked": 2,
        "asked_factors": ["Movement-related pain"],
        "opened_neighborhoods": ["CES", "Non-specific Mechanical Cause"],
        "factor_states": {"Bladder dysfunction": "denied"},
        "clinical_checklist": [],
        "session_phase": INTAKE_PHASE,
    }
    orch = build_orchestrator_snapshot(state, turn_index=2)
    intake = build_intake_record(state, turn_index=2)
    assert orch["opened_neighborhoods"] == ["CES", "Non-specific Mechanical Cause"]
    assert intake is not None
    assert intake["opened_neighborhoods"] == ["CES", "Non-specific Mechanical Cause"]

    resumed = resume_values_from_session(
        {
            "session_id": "resume-neigh",
            "orchestrator": orch,
            "orchestrator_history": [orch],
            "intake_history": [intake],
            "factor_states": state["factor_states"],
            "clinical_checklist": [],
        }
    )
    assert resumed["opened_neighborhoods"] == ["CES", "Non-specific Mechanical Cause"]


def test_step1_analyzer_prompt_includes_mechanical_cue_grounding_nudge():
    from app.services.amie_kg.analyzer import build_analyze_messages

    _, ontology = _profile_and_ontology()
    msgs = build_analyze_messages(
        {"clinical_checklist": [], "factor_states": {}, "messages": []},
        ontology=ontology,
        message_normalized="my pain started after lifting a box and eases when I lie down.",
    )
    prompt_text = msgs[0]["content"]
    assert "Movement-related pain" in prompt_text
    assert "Pain relieved by rest" in prompt_text
    assert "Activity-related onset" in prompt_text
    assert "Fluctuating pain" in prompt_text
    assert "Do NOT infer these from silence or from negated statements alone" in prompt_text
    assert "trigger" in prompt_text
    assert "Use trigger for the event that started the pain" in prompt_text
    assert "provocative only for what currently makes it worse" in prompt_text


def test_step1_analyzer_prompt_includes_all_factor_synonyms():
    from app.services.amie_kg.analyzer import build_analyze_messages

    _, ontology = _profile_and_ontology()
    spec = ontology.get_factor_question_spec("Previous fracture")
    assert spec is not None
    assert len(spec.synonyms) > 3

    msgs = build_analyze_messages(
        {"clinical_checklist": [], "factor_states": {}, "messages": []},
        ontology=ontology,
        message_normalized="i noticed a decrease in height.",
    )
    prompt_text = msgs[0]["content"]
    for syn in spec.synonyms[:3]:
        assert syn in prompt_text
    for syn in spec.synonyms[3:]:
        assert syn in prompt_text
    assert "getting shorter" in prompt_text


def test_step1_emits_canonical_hpi_slots_and_schema_enum_from_pack():
    from app.services.amie_kg.analyzer import build_analyze_schema
    from app.services.amie_kg.kg_board import compute_open_hpi_slots

    pack, ontology = _profile_and_ontology()
    schema = build_analyze_schema(pack)
    slot_enum = schema["properties"]["chart_updates"]["items"]["properties"]["slot"]["enum"]
    assert slot_enum == [*pack.hpi_slot_names, "symptom", "trigger", "other"]
    assert "trigger" not in pack.hpi_slot_names

    res = analyze_and_ground_turn(
        {
            "message": "I am 55, male, diabetes, 2 weeks of 8/10 sharp pain.",
            "message_normalized": "i am 55, male, diabetes, 2 weeks of 8/10 sharp pain.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        pack=pack,
        model=lambda _m: _analyze_payload(
            chart_updates=[
                {"slot": "age", "text": "55", "verbatim": "55"},
                {"slot": "sex", "text": "male", "verbatim": "male"},
                {"slot": "comorbidities", "text": "diabetes", "verbatim": "diabetes"},
                {"slot": "symptom_duration", "text": "2 weeks", "verbatim": "2 weeks"},
                {"slot": "symptom_severity", "text": "8/10", "verbatim": "8/10"},
                {"slot": "symptom_quality", "text": "sharp", "verbatim": "sharp"},
            ],
            factor_updates=[
                {"factor": "Age over 50", "state": "affirmed", "evidence_span": "55"},
                {"factor": "Severe pain", "state": "affirmed", "evidence_span": "8/10"},
                {"factor": "Diabetes", "state": "affirmed", "evidence_span": "diabetes"},
            ],
        ),
    )
    emitted = {(row["kind"], row["label"]) for row in res.clinical_checklist}
    assert emitted == {
        ("age", "age"),
        ("sex", "sex"),
        ("comorbidities", "comorbidities"),
        ("symptom_duration", "symptom_duration"),
        ("symptom_severity", "symptom_severity"),
        ("symptom_quality", "symptom_quality"),
    }
    assert all(row["kind"] != "demographic" for row in res.clinical_checklist)
    # Open HPI slots drop all 6 canonical slots, leaving provocative and palliative.
    assert compute_open_hpi_slots(res.clinical_checklist, pack=pack) == [
        "provocative",
        "palliative",
    ]
    # Optional GLiNER ner_entity rows still close matching HPI slots via spec.ner_labels.
    with_gliner = [
        *res.clinical_checklist,
        {"text": "bending", "kind": "ner_entity", "source": "gliner", "label": "symptom provocative factor"},
    ]
    assert compute_open_hpi_slots(with_gliner, pack=pack) == ["palliative"]
    trigger_res = analyze_and_ground_turn(
        {
            "message": "I have low back pain since a motor vehicle accident.",
            "message_normalized": "i have low back pain since a motor vehicle accident.",
            "clinical_checklist": [],
            "factor_states": {},
        },
        ontology=ontology,
        pack=pack,
        model=lambda _m: _analyze_payload(
            chart_updates=[
                {
                    "slot": "trigger",
                    "text": "motor vehicle accident",
                    "verbatim": "motor vehicle accident",
                }
            ],
            factor_updates=[
                {
                    "factor": "Recent trauma",
                    "state": "affirmed",
                    "evidence_span": "motor vehicle accident",
                }
            ],
        ),
    )
    assert any(
        row.get("kind") == "trigger" and row.get("text") == "motor vehicle accident"
        for row in trigger_res.clinical_checklist
    )
    assert "trigger" not in compute_open_hpi_slots(trigger_res.clinical_checklist, pack=pack)
    assert compute_open_hpi_slots(trigger_res.clinical_checklist, pack=pack) == list(
        pack.hpi_slot_names
    )


# ===========================================================================
# 6. Medium Transparency (Arm 2) — Verbatim Step 2 decide_thought & Persistence
# ===========================================================================


def test_step3_advise_prompt_omits_reasoning_steps_paraphrase():
    profile, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "clinical_checklist": [
            {"kind": "symptom", "label": "symptom", "text": "back pain after fall"}
        ],
        "factor_states": {"Recent trauma": "affirmed", "Fever": "denied"},
        "messages": [],
    }
    board = build_kg_board(state, pack=profile, ontology=ontology, max_questions=10)
    msgs = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="advise",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        cited_factors=["Recent trauma"],
        rationale="Fall history merits same-day imaging.",
        draft_response="Please visit an urgent care clinic today.",
    )
    prompt = msgs[0]["content"]
    assert '"reasoning_steps"' not in prompt
    assert "reasoning_steps" not in reasoner_mod.build_critique_schema(include_chunk_ids=True)["properties"]


def test_build_decide_reasoning_steps_uses_verbatim_step2_thoughts():
    steps = reasoner_mod.build_decide_reasoning_steps(
        [
            {
                "turn_index": 1,
                "asked_factors": ["Fever", "Unexplained weight loss"],
                "agent_trace": {
                    "decide_thought": (
                        "The patient reports severe constant night pain. To screen "
                        "for systemic red flags, I will ask about fever and weight loss."
                    )
                },
            },
            {
                "turn_index": 2,
                "slots_being_asked": ["pain_duration"],
                "decide_thought": "Clarifying symptom duration to assess chronicity.",
            },
            # Duplicate thought should be deduplicated
            {
                "turn_index": 3,
                "asked_factors": ["Fever"],
                "decide_thought": "Clarifying symptom duration to assess chronicity.",
            },
        ],
        final_thought="Given prior cancer and severe night pain, advising urgent care today.",
        final_rationale="Fallback rationale.",
    )
    assert steps == [
        {
            "title": "Checking Fever and Unexplained weight loss",
            "summary": (
                "The patient reports severe constant night pain. To screen "
                "for systemic red flags, I will ask about fever and weight loss."
            ),
        },
        {
            "title": "Clarifying pain duration",
            "summary": "Clarifying symptom duration to assess chronicity.",
        },
        {
            "title": "Final assessment",
            "summary": "Given prior cancer and severe night pain, advising urgent care today.",
        },
    ]

    # Falls back to final_rationale when final_thought is empty
    fallback_steps = reasoner_mod.build_decide_reasoning_steps(
        [],
        final_thought="",
        final_rationale="Recent trauma warrants same-day urgent care.",
    )
    assert fallback_steps == [
        {
            "title": "Final assessment",
            "summary": "Recent trauma warrants same-day urgent care.",
        }
    ]


def test_e2e_reasoning_steps_exposed_on_chat_response_and_persisted_on_disposition(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", True)

    expected_steps = [
        {"title": "Checking Fever", "summary": "Screen infection fever."},
        {"title": "Final assessment", "summary": "Trauma without fever."},
    ]

    analyze_queue = [
        _analyze_payload(
            thought="Patient reports fall.",
            chart_updates=[{"slot": "symptom", "text": "back pain after fall", "verbatim": "fell yesterday"}],
            factor_updates=[{"factor": "Recent trauma", "state": "affirmed", "evidence_span": "fell yesterday"}],
            symptoms_changed=True,
        ),
        _analyze_payload(
            thought="Patient denies fever.",
            factor_updates=[{"factor": "Fever", "state": "denied", "evidence_span": "no fever"}],
            symptoms_changed=False,
        ),
        _analyze_payload(thought="Nothing else.", symptoms_changed=False),
    ]
    reason_queue = [
        _decide_payload(
            decision="ask",
            thought="Screen infection fever.",
            target_factors=["Fever"],
            cited_factors=["Recent trauma"],
        ),
        _draft_ask_payload("Have you had a fever since the pain started?"),
        _decide_payload(
            decision="advise",
            thought="Trauma without fever.",
            concluded_condition="Fracture",
            triage_level="urgent_care",
            cited_factors=["Recent trauma", "Fever"],
            rationale="Recent fall needs urgent assessment.",
        ),
        _draft_advise_payload(
            "Because your pain started after a fall, please visit an urgent care clinic today. "
            "If you develop numbness or weakness, go to the emergency department.",
        ),
    ]

    monkeypatch.setattr(analyzer_mod, "generate_from_messages", lambda *a, **kw: analyze_queue.pop(0))
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_queue.pop(0))

    sid = "e2e-reasoning-steps-v6"
    r1 = client.post("/api/v1/chat", json={"session_id": sid, "message": "I fell yesterday and my back hurts."})
    assert r1.status_code == 200
    assert r1.json()["reasoning_steps"] == []

    r2 = client.post("/api/v1/chat", json={"session_id": sid, "message": "No fever."})
    assert r2.status_code == 200
    assert r2.json()["closing_prompt"] is True
    assert r2.json()["reasoning_steps"] == []

    r3 = client.post("/api/v1/chat", json={"session_id": sid, "message": "Nothing else."})
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["disposition_turn"] is True
    assert b3["reasoning_steps"] == expected_steps
    # Also verify expanded Arm 3 graph in live E2E includes Layer B (Fever -> Infection) + turn_timeline + neighborhood
    nodes_by_name = {(n["label"], n["name"]): n for n in b3["graph_traversal"]["nodes"]}
    assert nodes_by_name[("Condition", "Fracture")]["properties"]["scope"] == "concluded"
    assert nodes_by_name[("Condition", "Fracture")]["properties"]["turn_timeline"]
    assert "neighborhood" not in nodes_by_name[("Condition", "Fracture")]["properties"]
    assert nodes_by_name[("Factor", "Fever")]["properties"]["scope"] == "other"
    assert nodes_by_name[("Condition", "Infection")]["properties"]["scope"] == "other"
    inf_nb_factors = {
        item["factor"]
        for item in nodes_by_name[("Condition", "Infection")]["properties"].get("neighborhood", [])
    }
    assert {"Fever", "Chills", "Night sweats"}.issubset(inf_nb_factors)

    stored3 = load_session(sid)
    assert stored3 is not None
    assert stored3["reasoning_steps"] == expected_steps
    assert stored3["disposition_history"][-1]["reasoning_steps"] == expected_steps

    # Dormant turn hides reasoning_steps from response while preserving stored disposition snapshot
    r4 = client.post("/api/v1/chat", json={"session_id": sid, "message": "okay thanks"})
    assert r4.status_code == 200
    assert r4.json()["reasoning_steps"] == []
    stored4 = load_session(sid)
    assert stored4 is not None
    assert stored4["reasoning_steps"] == expected_steps
    assert stored4["disposition_history"][-1]["reasoning_steps"] == expected_steps


def test_step1_analyzer_stamps_llm_attempts_retried_and_retry_reasons():
    from app.services.generator_backends import GenerationEmptyError

    _, ontology = _profile_and_ontology()
    base_state = {
        "message": "I have a fever and low back pain",
        "message_normalized": "I have a fever and low back pain",
        "clinical_checklist": [],
        "factor_states": {},
    }

    # Clean 1st attempt
    clean = analyze_and_ground_turn(
        base_state,
        ontology=ontology,
        model=lambda _msgs: _analyze_payload(
            factor_updates=[{"factor": "Fever", "state": "affirmed", "evidence_span": "fever"}]
        ),
    )
    assert clean.extraction_entry["llm_attempts"] == 1
    assert clean.extraction_entry["retried"] is False
    assert "retry_reasons" not in clean.extraction_entry

    # Retry on malformed_json -> succeeds on attempt 2
    malformed_seq = [
        "not json at all",
        _analyze_payload(
            factor_updates=[{"factor": "Fever", "state": "affirmed", "evidence_span": "fever"}]
        ),
    ]
    res_malformed = analyze_and_ground_turn(
        base_state,
        ontology=ontology,
        model=lambda _msgs: malformed_seq.pop(0),
    )
    assert res_malformed.extraction_entry["llm_attempts"] == 2
    assert res_malformed.extraction_entry["retried"] is True
    assert res_malformed.extraction_entry["retry_reasons"] == ["malformed_json"]

    # Retry on empty_extraction -> succeeds on attempt 2
    empty_seq = [
        _analyze_payload(chart_updates=[], factor_updates=[]),
        _analyze_payload(
            factor_updates=[{"factor": "Fever", "state": "affirmed", "evidence_span": "fever"}]
        ),
    ]
    res_empty = analyze_and_ground_turn(
        base_state,
        ontology=ontology,
        model=lambda _msgs: empty_seq.pop(0),
    )
    assert res_empty.extraction_entry["llm_attempts"] == 2
    assert res_empty.extraction_entry["retried"] is True
    assert res_empty.extraction_entry["retry_reasons"] == ["empty_extraction"]

    # Retry on generation_empty_or_truncated -> succeeds on attempt 2
    trunc_calls = {"n": 0}

    def _trunc_then_ok(_msgs):
        trunc_calls["n"] += 1
        if trunc_calls["n"] == 1:
            raise GenerationEmptyError("empty_output", finish_reason="MAX_TOKENS")
        return _analyze_payload(
            factor_updates=[{"factor": "Fever", "state": "affirmed", "evidence_span": "fever"}]
        )

    res_trunc = analyze_and_ground_turn(
        base_state,
        ontology=ontology,
        model=_trunc_then_ok,
    )
    assert res_trunc.extraction_entry["llm_attempts"] == 2
    assert res_trunc.extraction_entry["retried"] is True
    assert res_trunc.extraction_entry["retry_reasons"] == ["generation_empty_or_truncated"]

    # Fail-closed preserves retry_reasons on AnalyzeFailedError
    with pytest.raises(AnalyzeFailedError) as exc_info:
        analyze_and_ground_turn(
            base_state,
            ontology=ontology,
            model=lambda _msgs: "not json",
        )
    assert exc_info.value.attempts == 2
    assert exc_info.value.retry_reasons == ["malformed_json"]


def test_step2_retry_step3_repair_and_trace_clamp_logging(monkeypatch):
    from app.services.generator_backends import GenerationEmptyError

    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(settings, "triage_floor_clamp", True)
    pack, ontology = _profile_and_ontology()

    state: dict[str, Any] = {
        "session_id": "step23-audit",
        "session_phase": INTAKE_PHASE,
        "clinical_checklist": [
            {"id": "c1", "text": "saddle numbness", "kind": "symptom", "source": "llm", "label": "symptom"}
        ],
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "matched_factors": ["Saddle anaesthesia"],
        "questions_asked": 1,
        "messages": [{"role": "user", "content": "I have saddle numbness."}],
        "message": "I have saddle numbness.",
        "message_normalized": "I have saddle numbness.",
        "disposition_mode": "llm",
        "risk_hits": [],
        "symptoms_changed": False,
    }

    # Step 2 retries on malformed_json, clamps urgent_care -> emergency_care for CES,
    # and Step 3 repairs wording once (missing emergency care on draft 1 -> valid on draft 2).
    model_seq = [
        "not json",
        _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="urgent_care",
            cited_factors=["Saddle anaesthesia"],
            rationale="Saddle anaesthesia suggests CES.",
        ),
        _draft_advise_payload("Please see a doctor soon for your symptoms."),
        _draft_advise_payload(
            "Because you reported saddle numbness, please go to the emergency department right away."
        ),
    ]
    out = reason_and_reply(
        dict(state),
        pack=pack,
        ontology=ontology,
        model=lambda _msgs: model_seq.pop(0),
    )
    trace = out["agent_trace"]
    assert trace["agent_below_floor_clamped"] is True
    assert any(n == "step2_retry:malformed_json" for n in trace["notes"])
    assert any(n == "step3_wording_repair:1" for n in trace["notes"])
    assert any(n.startswith("rail_override:triage_floor_clamped:") for n in trace["notes"])

    # Step 2 fail-closed after GenerationEmptyError preserves step2_retry on trace notes
    trunc_seq = {"n": 0}

    def _always_trunc(_msgs):
        trunc_seq["n"] += 1
        raise GenerationEmptyError("empty_output", finish_reason="MAX_TOKENS")

    failed = reason_and_reply(
        dict(state),
        pack=pack,
        ontology=ontology,
        model=_always_trunc,
    )
    assert failed["generator_failed"] is True
    assert "step2_retry:generation_empty_or_truncated" in failed["agent_trace"]["notes"]


def test_e2e_chat_exposes_clamp_and_turn_interventions_without_cross_turn_leak(
    monkeypatch, tmp_path
):
    from fastapi.testclient import TestClient

    from app import main as main_mod
    from app.orchestrator.graph import build_chat_graph
    from app.services.amie_kg import analyzer as analyzer_mod
    from app.services.amie_kg import reasoner as reasoner_mod
    from app.session_store import load_session

    monkeypatch.setattr(settings, "session_store_dir", str(tmp_path))
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "local_encoders_load", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(settings, "triage_floor_clamp", True)
    monkeypatch.setattr(main_mod, "probe_graph", lambda: (True, "ok"))
    monkeypatch.setattr(main_mod, "chat_graph", build_chat_graph())
    client = TestClient(main_mod.app)

    # Turn 1: Step 1 retries once on malformed JSON, Step 2 retries once and gets floor-clamped
    # (CES urgent_care -> emergency_care), Step 3 repairs wording once.
    analyze_queue = [
        "bad json",
        _analyze_payload(
            thought="Patient reports saddle numbness.",
            chart_updates=[
                {"slot": "symptom", "text": "saddle numbness", "verbatim": "saddle numbness"}
            ],
            factor_updates=[
                {
                    "factor": "Saddle anaesthesia",
                    "state": "affirmed",
                    "evidence_span": "saddle numbness",
                }
            ],
        ),
    ]
    reason_queue = [
        "not json",
        _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="urgent_care",
            cited_factors=["Saddle anaesthesia"],
            rationale="Saddle anaesthesia confirmed.",
        ),
        _draft_advise_payload("Please talk to a clinic soon."),
        _draft_advise_payload(
            "Because you have saddle numbness, please go to the emergency department immediately."
        ),
    ]
    monkeypatch.setattr(analyzer_mod, "generate_from_messages", lambda *a, **kw: analyze_queue.pop(0))
    monkeypatch.setattr(reasoner_mod, "generate_from_messages", lambda *a, **kw: reason_queue.pop(0))

    sid = "e2e-interventions-audit"
    r1 = client.post("/api/v1/chat", json={"session_id": sid, "message": "I have saddle numbness."})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["disposition_turn"] is True
    assert b1["agent_below_floor_clamped"] is True
    assert b1["turn_extraction"] is not None
    assert b1["turn_extraction"]["retried"] is True
    assert b1["turn_extraction"]["llm_attempts"] == 2
    assert b1["turn_extraction"]["retry_reasons"] == ["malformed_json"]
    assert b1["turn_interventions"] == [
        "triage_floor_clamped",
        "step1_retry",
        "step2_retry",
        "step3_wording_repair",
    ]

    stored1 = load_session(sid)
    assert stored1 is not None
    assert stored1["orchestrator"]["turn_interventions"] == b1["turn_interventions"]
    assert stored1["orchestrator"]["agent_trace"]["agent_below_floor_clamped"] is True

    # Turn 2: Dormant reply must NOT leak Turn 1's extraction, clamp, or retries
    r2 = client.post("/api/v1/chat", json={"session_id": sid, "message": "thanks"})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["disposition_turn"] is False
    assert b2["agent_below_floor_clamped"] is False
    assert b2["turn_extraction"] is None
    assert b2["turn_interventions"] == []

    # Turn 3: Hard-risk escalation emits ONLY policy_override (no stale Step 1/2/3 tags)
    r3 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "I have severe chest pain and cannot breathe."},
    )
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["escalated"] is True
    assert b3["agent_below_floor_clamped"] is False
    assert b3["turn_extraction"] is None
    assert b3["turn_interventions"] == ["policy_override"]


def test_ablation_triage_floor_clamp_disabled_bypasses_and_logs(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "triage_floor_clamp", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    pack, ontology = _profile_and_ontology()
    state = {
        "session_phase": INTAKE_PHASE,
        "questions_asked": 2,
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "clinical_checklist": [],
        "risk_hits": [],
        "ablation_toggles": {
            "triage_floor_clamp": False,
            "closing_prompt": False,
            "kg_board_sort": "heuristic",
        },
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)
    raw = {
        "decision": "advise",
        "concluded_condition": "CES",
        "triage_level": "routine_care",
        "cited_factors": ["Saddle anaesthesia"],
    }

    bypassed = enforce_safety_rails(
        raw,
        kg_board=board,
        pack=pack,
        ontology=ontology,
        triage_floor_clamp=False,
    )
    assert bypassed.triage_level == "routine_care"
    assert bypassed.graph_minimum_triage_level == "emergency_care"
    assert bypassed.agent_below_floor_clamped is False
    assert (
        "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care"
        in bypassed.notes
    )

    outcome = decide_next_action(
        state,
        kg_board=board,
        pack=pack,
        ontology=ontology,
        model=lambda _msgs: _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="routine_care",
            cited_factors=["Saddle anaesthesia"],
        ),
    )
    assert outcome.decision == "advise"
    assert outcome.triage_level == "routine_care"
    assert outcome.agent_below_floor_clamped is False
    assert (
        "ablation:triage_floor_clamp_bypassed:routine_care<emergency_care"
        in outcome.notes
    )


def test_ablation_closing_prompt_disabled_skips_closing_prompt(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.orchestrator.closing_prompt import offer_closing_prompt

    pack, ontology = _profile_and_ontology()
    base_state = {
        "session_phase": INTAKE_PHASE,
        "questions_asked": 2,
        "factor_states": {"Fever": "affirmed"},
        "clinical_checklist": [],
        "risk_hits": [],
        "awaiting_closing_symptoms": False,
        "symptoms_changed": False,
    }

    # Enabled: closing prompt fires before advising
    monkeypatch.setattr(settings, "closing_prompt", True)
    assert offer_closing_prompt(base_state) is True
    board = build_kg_board(base_state, pack=pack, ontology=ontology, max_questions=10)
    outcome_on = decide_next_action(
        dict(base_state),
        kg_board=board,
        pack=pack,
        ontology=ontology,
        model=lambda _msgs: _decide_payload(
            decision="advise",
            concluded_condition="Infection",
            triage_level="urgent_care",
            cited_factors=["Fever"],
        ),
    )
    assert outcome_on.decision == "closing_prompt"

    # Disabled (TRI_BACK_CLOSING_PROMPT=0): closing prompt skipped, advises directly
    monkeypatch.setattr(settings, "closing_prompt", False)
    assert offer_closing_prompt(base_state) is False
    outcome_off = decide_next_action(
        dict(base_state),
        kg_board=board,
        pack=pack,
        ontology=ontology,
        model=lambda _msgs: _decide_payload(
            decision="advise",
            concluded_condition="Infection",
            triage_level="urgent_care",
            cited_factors=["Fever"],
        ),
    )
    assert outcome_off.decision == "advise"


def test_ask_after_new_symptoms_keeps_pending_disposition(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    profile, ontology = _profile_and_ontology()
    pending = {
        "concluded_condition": "Infection",
        "triage_level": "urgent_care",
        "graph_minimum_triage_level": "urgent_care",
        "agent_triage_level": "urgent_care",
        "cited_factors": ["Fever"],
        "rationale": "Fever warrants urgent evaluation.",
        "thought": "Infection pattern.",
    }
    state: dict[str, Any] = {
        "session_id": "keep-pending",
        "questions_asked": 4,
        "factor_states": {"Fever": "affirmed"},
        "clinical_checklist": [
            {"text": "fever", "kind": "symptom", "source": "llm", "label": "symptom"}
        ],
        "messages": [{"role": "user", "content": "My legs feel weak now."}],
        "message": "My legs feel weak now.",
        "message_normalized": "My legs feel weak now.",
        "disposition_mode": "llm",
        "risk_hits": [],
        "awaiting_closing_symptoms": False,
        "symptoms_changed": True,
        "closing_prompt_offered": True,
        "pending_disposition": dict(pending),
    }
    replies = [
        _decide_payload(
            decision="ask",
            target_factors=["Neuro motor deficit"],
            rationale="New weakness needs a motor check.",
        ),
        json.dumps(
            {
                "critique": "Focused follow-up on leg weakness.",
                "patient_response": "Have you noticed any weakness in your legs?",
            }
        ),
    ]
    out = reason_and_reply(
        state, pack=profile, ontology=ontology, model=lambda _m: replies.pop(0)
    )
    assert out["question_mode"] is True
    assert out["pending_disposition"]["concluded_condition"] == "Infection"
    assert out["pending_disposition"]["triage_level"] == "urgent_care"


def test_ablation_kg_board_sort_alphabetical_orders_board_and_ontology_card(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.services.graphrag.ontology import render_ontology_card

    monkeypatch.setattr(settings, "kg_board_sort", "alphabetical")
    pack, ontology = _profile_and_ontology()
    state = {
        "questions_asked": 1,
        "factor_states": {
            "Previous cancer": "affirmed",
            "Neuro sensory deficit": "affirmed",
        },
        "opened_neighborhoods": ["Infection"],
        "clinical_checklist": [],
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)
    assert board["sort_mode"] == "alphabetical"

    ddx_names = [row["condition"] for row in board["working_ddx"]]
    assert ddx_names == sorted(ddx_names, key=str.casefold)

    gap_factors = [row["factor"] for row in board["kg_gaps"]]
    assert gap_factors == sorted(gap_factors, key=str.casefold)

    opened_names = [row["condition"] for row in board["opened_conditions"]]
    assert opened_names == sorted(opened_names, key=str.casefold)

    unopened_names = [row["condition"] for row in board["unopened_conditions"]]
    assert unopened_names == sorted(unopened_names, key=str.casefold)

    card_alpha = render_ontology_card(ontology, pack=pack, sort_mode="alphabetical")
    expected_conds_line = "  " + ", ".join(sorted(ontology.conditions, key=str.casefold))
    assert expected_conds_line in card_alpha

    cond_lines = [
        line.strip()
        for line in card_alpha.splitlines()
        if line.startswith("  ") and ": " in line
    ]
    cond_headers = [line.split(": ", 1)[0] for line in cond_lines]
    assert cond_headers == sorted(cond_headers, key=str.casefold)
    for line in cond_lines:
        _, rhs = line.split(": ", 1)
        factors_rendered = [
            p.replace(" (derived/non-askable)", "") for p in rhs.split(", ")
        ]
        assert factors_rendered == sorted(factors_rendered, key=str.casefold)


# ===========================================================================
# 7. Symmetric 3-Step AMIE-KG Pipeline (Draft, Stale-Draft Discard, Critique)
# ===========================================================================


def test_step3_uses_temperature_0_2_for_both_ask_and_advise_and_emits_critique_step(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    pack, ontology = _profile_and_ontology()

    recorded_calls: list[dict[str, Any]] = []
    ask_queue = [
        _decide_payload(
            decision="ask",
            target_conditions=["Infection"],
            target_factors=["Fever"],
            draft_response="Have you had any fever or chills recently?",
        ),
        _draft_ask_payload(
            "Have you noticed any fever since your back pain started?",
            critique="Trimmed chills so we only ask about the listed target factor.",
        ),
    ]

    def _capture_ask(messages, **kwargs):
        recorded_calls.append({"messages": messages, **kwargs})
        return ask_queue.pop(0)

    monkeypatch.setattr(reasoner_mod, "generate_from_messages", _capture_ask)

    ask_state: dict[str, Any] = {
        "session_id": "sym-temp-ask",
        "questions_asked": 0,
        "clinical_checklist": [],
        "factor_states": {},
        "messages": [{"role": "user", "content": "My lower back has been aching."}],
        "message": "My lower back has been aching.",
        "message_normalized": "My lower back has been aching.",
        "disposition_mode": "amie_kg",
        "risk_hits": [],
    }
    ask_out = reason_and_reply(ask_state, pack=pack, ontology=ontology)
    assert ask_out["generator_failed"] is False
    assert ask_out["question_mode"] is True
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["temperature"] == 0.1
    assert recorded_calls[1]["temperature"] == 0.2
    assert "DRAFT RESPONSE TO CRITIQUE:" in recorded_calls[1]["messages"][0]["content"]
    assert "Have you had any fever or chills recently?" in recorded_calls[1]["messages"][0]["content"]

    ask_trace = ask_out["agent_trace"]
    assert ask_trace["named_factors"] == []
    assert ask_trace["named_conditions"] == []
    critique_steps = [s for s in ask_trace["steps"] if s.get("status") == "critique"]
    assert len(critique_steps) == 1
    assert critique_steps[0]["action"]["name"] == "critique_and_refine"
    assert critique_steps[0]["thought"] == (
        "Trimmed chills so we only ask about the listed target factor."
    )
    assert ask_out["wording_check"] == {
        "passed": True,
        "failures": [],
        "fallback": False,
        "status": "ok",
        "initial_failures": [],
        "final_failures": [],
        "repair_attempts": 0,
    }

    # Advise turn also runs Step 3 at temperature=0.2 and preserves Arm 2 reasoning_steps.
    recorded_calls.clear()
    advise_queue = [
        _decide_payload(
            decision="advise",
            thought="Confirmed saddle numbness points to emergency evaluation.",
            concluded_condition="CES",
            triage_level="emergency_care",
            cited_factors=["Saddle anaesthesia"],
            rationale="Saddle numbness requires immediate emergency evaluation.",
            draft_response="Because of your saddle numbness, please go to the emergency department right away.",
        ),
        _draft_advise_payload(
            "Because you have numbness in the saddle area, please go to the emergency department right away.",
            critique="Clear immediate emergency guidance with no jargon.",
        ),
    ]
    monkeypatch.setattr(
        reasoner_mod,
        "generate_from_messages",
        lambda messages, **kwargs: (recorded_calls.append({"messages": messages, **kwargs}) or advise_queue.pop(0)),
    )

    advise_state: dict[str, Any] = {
        "session_id": "sym-temp-advise",
        "questions_asked": 3,
        "clinical_checklist": [],
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "messages": [{"role": "user", "content": "I have numbness in my groin area."}],
        "message": "I have numbness in my groin area.",
        "message_normalized": "I have numbness in my groin area.",
        "disposition_mode": "amie_kg",
        "risk_hits": [],
    }
    advise_out = reason_and_reply(advise_state, pack=pack, ontology=ontology)
    assert advise_out["generator_failed"] is False
    assert advise_out["session_phase"] == DORMANT_PHASE
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["temperature"] == 0.1
    assert recorded_calls[1]["temperature"] == 0.2
    assert advise_out["reasoning_steps"] == [
        {
            "title": "Final assessment",
            "summary": "Confirmed saddle numbness points to emergency evaluation.",
        }
    ]
    assert advise_out["wording_check"]["passed"] is True
    assert advise_out["wording_check"]["status"] == "ok"


def test_stale_draft_discard_on_every_rail_mutation_and_step3_write_fresh(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    pack, ontology = _profile_and_ontology()

    # 1. Clean ask (no mutation) preserves draft_response.
    board_bundle = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {"Recent trauma": "affirmed"},
            "clinical_checklist": [],
            "bundle_red_flag_neighbourhoods": True,
        },
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    clean_ask = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["fever"],
            "target_slots": [],
            "draft_response": "Have you had a fever?",
        },
        kg_board=board_bundle,
        pack=pack,
        ontology=ontology,
    )
    assert clean_ask.rail_draft_stale is False
    assert clean_ask.draft_response == "Have you had a fever?"
    assert clean_ask.rail_override_note == ""

    # 2. Bundling clamp (bundling_allowed=False with 2 factors -> 1) discards stale draft.
    board_single = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {"Recent trauma": "affirmed"},
            "clinical_checklist": [],
            "bundle_red_flag_neighbourhoods": False,
        },
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    clamped_bundle = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["Fever", "Unexplained weight loss"],
            "target_slots": [],
            "draft_response": "STALE_BUNDLE_DRAFT about fever and weight loss?",
        },
        kg_board=board_single,
        pack=pack,
        ontology=ontology,
    )
    assert clamped_bundle.target_factors == ["Fever"]
    assert clamped_bundle.rail_draft_stale is True
    assert clamped_bundle.draft_response == ""
    assert "Fever" in clamped_bundle.rail_override_note

    # 3. Fallback target substitution discards stale draft.
    fallback_ask = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["Recent trauma"],  # already recorded -> dropped -> fallback
            "target_slots": [],
            "draft_response": "STALE_FALLBACK_DRAFT about recent trauma?",
        },
        kg_board=board_bundle,
        pack=pack,
        ontology=ontology,
    )
    assert "rail_fallback:top_kg_gap" in fallback_ask.notes
    assert fallback_ask.rail_draft_stale is True
    assert fallback_ask.draft_response == ""
    assert fallback_ask.rail_override_note

    # 4. Ask -> advise flip via force_advise discards stale draft.
    flipped_force = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["Fever"],
            "concluded_condition": "Fracture",
            "triage_level": "urgent_care",
            "cited_factors": ["Recent trauma"],
            "draft_response": "STALE_ASK_DRAFT asking about fever?",
        },
        kg_board=board_bundle,
        pack=pack,
        ontology=ontology,
        force_advise=True,
    )
    assert flipped_force.decision == "advise"
    assert flipped_force.rail_draft_stale is True
    assert flipped_force.draft_response == ""
    assert "ask to advise" in flipped_force.rail_override_note.lower()

    # 5. Ask -> advise flip via no_remaining_targets auto-fills condition/level and discards stale draft.
    all_recorded = {fac: "denied" for fac in ontology.all_factors}
    all_recorded["Recent trauma"] = "affirmed"
    filled_checklist = [
        {"kind": s, "label": s, "text": "recorded"} for s in pack.hpi_slot_names
    ]
    exhausted_board = build_kg_board(
        {
            "questions_asked": 2,
            "factor_states": all_recorded,
            "clinical_checklist": filled_checklist,
        },
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    flipped_empty = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["Fever"],
            "target_slots": [],
            "draft_response": "STALE_EXHAUSTED_ASK_DRAFT?",
        },
        kg_board=exhausted_board,
        pack=pack,
        ontology=ontology,
    )
    assert flipped_empty.decision == "advise"
    assert "rail_override:no_remaining_targets" in flipped_empty.notes
    assert flipped_empty.rail_draft_stale is True
    assert flipped_empty.draft_response == ""
    assert flipped_empty.concluded_condition
    assert flipped_empty.rail_override_note

    # 6. Triage floor clamp discards stale draft and Step 3 receives RAIL OVERRIDE — WRITE FRESH.
    ces_board = build_kg_board(
        {
            "questions_asked": 3,
            "factor_states": {"Saddle anaesthesia": "affirmed"},
            "clinical_checklist": [],
        },
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    seen_step3_prompts: list[str] = []
    replies = [
        _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="urgent_care",
            cited_factors=["Saddle anaesthesia"],
            rationale="Saddle numbness noted.",
            draft_response="STALE_URGENT_CARE_DRAFT please visit urgent care today.",
        ),
        _draft_advise_payload(
            "Because of your saddle numbness, please go to the emergency department right away.",
            critique="Wrote fresh emergency department guidance following the safety rail override.",
        ),
    ]

    def _model(msgs):
        if len(replies) == 1:
            seen_step3_prompts.append(msgs[0]["content"])
        return replies.pop(0)

    out = reason_and_reply(
        {
            "session_id": "stale-floor-clamp",
            "questions_asked": 3,
            "clinical_checklist": [],
            "factor_states": {"Saddle anaesthesia": "affirmed"},
            "kg_board": ces_board,
            "messages": [{"role": "user", "content": "I have saddle numbness."}],
            "message": "I have saddle numbness.",
            "message_normalized": "I have saddle numbness.",
            "disposition_mode": "amie_kg",
            "risk_hits": [],
        },
        pack=pack,
        ontology=ontology,
        model=_model,
    )
    assert out["generator_failed"] is False
    assert len(seen_step3_prompts) == 1
    assert "RAIL OVERRIDE — WRITE FRESH:" in seen_step3_prompts[0]
    assert "STALE_URGENT_CARE_DRAFT" not in seen_step3_prompts[0]
    assert "emergency_care" in seen_step3_prompts[0]
    critique_steps = [
        s for s in out["agent_trace"]["steps"] if s.get("status") == "critique"
    ]
    assert len(critique_steps) == 1
    assert critique_steps[0]["action"]["arguments"].get("rail_draft_stale") is True


def test_pending_disposition_preserves_flags_draft_and_rail_override_across_closing_prompt(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    monkeypatch.setattr(settings, "closing_prompt", True)
    pack, ontology = _profile_and_ontology()

    # Case A: Floor-clamped advise -> closing prompt -> confirmed "no" keeps clamp flag + rail_override_note and clears draft.
    state_clamped: dict[str, Any] = {
        "session_id": "pending-clamp",
        "questions_asked": 2,
        "clinical_checklist": [],
        "factor_states": {"Saddle anaesthesia": "affirmed"},
        "messages": [{"role": "user", "content": "I have groin numbness."}],
        "message": "I have groin numbness.",
        "message_normalized": "I have groin numbness.",
        "disposition_mode": "amie_kg",
        "risk_hits": [],
    }
    board_clamped = build_kg_board(state_clamped, pack=pack, ontology=ontology, max_questions=10)
    first = decide_next_action(
        state_clamped,
        kg_board=board_clamped,
        pack=pack,
        ontology=ontology,
        model=lambda _m: _decide_payload(
            decision="advise",
            concluded_condition="CES",
            triage_level="urgent_care",
            cited_factors=["Saddle anaesthesia"],
            draft_response="STALE_CLAMPED_DRAFT",
        ),
    )
    assert first.decision == "closing_prompt"
    assert first.agent_below_floor_clamped is True
    assert state_clamped["pending_disposition"]["agent_below_floor_clamped"] is True
    assert state_clamped["pending_disposition"]["triage_escalated_by_agent"] is False
    assert state_clamped["pending_disposition"]["draft_response"] == ""
    assert state_clamped["pending_disposition"]["rail_override_note"]

    # Even if a stored pending_disposition had a stale draft alongside agent_below_floor_clamped=True,
    # decide_next_action clears draft_response on the locked fast-path.
    state_clamped["pending_disposition"]["draft_response"] = "INJECTED_STALE_DRAFT"
    state_clamped["awaiting_closing_symptoms"] = True
    state_clamped["symptoms_changed"] = False
    locked_clamped = decide_next_action(
        state_clamped,
        kg_board=board_clamped,
        pack=pack,
        ontology=ontology,
        model=lambda _m: (_ for _ in ()).throw(AssertionError("Step 2 must not run on locked pending")),
    )
    assert locked_clamped.decision == "advise"
    assert locked_clamped.llm_calls == 0
    assert locked_clamped.agent_below_floor_clamped is True
    assert locked_clamped.triage_escalated_by_agent is False
    assert locked_clamped.draft_response == ""
    assert locked_clamped.rail_draft_stale is True
    assert locked_clamped.rail_override_note

    # Case B: Agent-escalated advise (Fracture urgent_care floor -> emergency_care) preserves escalated flag & draft.
    state_esc: dict[str, Any] = {
        "session_id": "pending-escalated",
        "questions_asked": 2,
        "clinical_checklist": [],
        "factor_states": {"Recent trauma": "affirmed", "Neuro motor deficit": "affirmed"},
        "messages": [{"role": "user", "content": "I fell and my legs are weak."}],
        "message": "I fell and my legs are weak.",
        "message_normalized": "I fell and my legs are weak.",
        "disposition_mode": "amie_kg",
        "risk_hits": [],
    }
    board_esc = build_kg_board(state_esc, pack=pack, ontology=ontology, max_questions=10)
    first_esc = decide_next_action(
        state_esc,
        kg_board=board_esc,
        pack=pack,
        ontology=ontology,
        model=lambda _m: _decide_payload(
            decision="advise",
            concluded_condition="Fracture",
            triage_level="emergency_care",
            cited_factors=["Recent trauma", "Neuro motor deficit"],
            draft_response="Please go to the emergency department right away for your fall and leg weakness.",
        ),
    )
    assert first_esc.decision == "closing_prompt"
    assert first_esc.triage_escalated_by_agent is True
    assert state_esc["pending_disposition"]["triage_escalated_by_agent"] is True
    assert state_esc["pending_disposition"]["agent_below_floor_clamped"] is False
    assert "emergency department right away" in state_esc["pending_disposition"]["draft_response"]

    state_esc["awaiting_closing_symptoms"] = True
    state_esc["symptoms_changed"] = False
    locked_esc = decide_next_action(
        state_esc,
        kg_board=board_esc,
        pack=pack,
        ontology=ontology,
        model=lambda _m: (_ for _ in ()).throw(AssertionError("Step 2 must not run on locked pending")),
    )
    assert locked_esc.decision == "advise"
    assert locked_esc.triage_escalated_by_agent is True
    assert locked_esc.agent_below_floor_clamped is False
    assert locked_esc.rail_draft_stale is False
    assert locked_esc.rail_override_note == ""
    assert "emergency department right away" in locked_esc.draft_response


def test_step3_kg_critique_messages_preserve_verbatim_ask_and_advise_rules():
    from app.schemas import ChunkMatch

    pack, ontology = _profile_and_ontology()
    state: dict[str, Any] = {
        "clinical_checklist": [
            {"kind": "symptom", "label": "symptom", "text": "severe low back pain after fall"}
        ],
        "factor_states": {"Recent trauma": "affirmed", "Fever": "denied"},
        "asked_factors": ["Saddle anaesthesia"],
        "patient_question": "What do you mean by saddle numbness?",
        "messages": [
            {"role": "user", "content": "I fell off a ladder yesterday."},
            {"role": "assistant", "content": "Have you noticed any numbness around your groin?"},
            {"role": "user", "content": "What do you mean by saddle numbness?"},
        ],
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)

    # Ask prompt checks
    ask_prompt = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="ask",
        draft_response="Saddle numbness means numbness in the groin area. Do you have that, and how old are you?",
        target_factors=["Saddle anaesthesia"],
        target_slots=["age"],
        ontology=ontology,
        pack=pack,
        patient_question=state["patient_question"],
    )[0]["content"]
    assert "TARGETS TO ASK:" in ask_prompt
    assert "KG factor: Saddle anaesthesia | intent:" in ask_prompt
    assert "HPI slot: age | ask about:" in ask_prompt
    assert "KNOWN CHART CONTEXT (do not re-ask known facts):" in ask_prompt
    assert "Ask ONLY about the target KG factor(s) and/or HPI slot(s) listed below." in ask_prompt
    assert "do NOT use bullet lists, questionnaire formatting, or a \"say 'none'\" footer." in ask_prompt
    assert "Check your prior clinician turns in CONVERSATION HISTORY and vary your phrasing:" in ask_prompt
    assert "'knowledge graph' or 'ontology'" in ask_prompt
    assert "Never state any denied or unconfirmed factor as present." in ask_prompt
    assert "KG CLARIFICATION PACKET" in ask_prompt
    assert "CLARIFICATION INSTRUCTION:" in ask_prompt
    assert "DRAFT RESPONSE TO CRITIQUE:" in ask_prompt
    assert "CONVERSATION HISTORY:" in ask_prompt

    # Advise prompt checks (with RAG chunk)
    chunk = ChunkMatch(
        chunk_id="rag-frac-1",
        source="red_flags_guideline",
        snippet="Patients with recent trauma and severe pain warrant same-day evaluation.",
        score=0.92,
        sub_collection="red_flags",
    )
    advise_prompt = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="advise",
        draft_response="Please visit an urgent care clinic today.",
        concluded_condition="Fracture",
        triage_level="urgent_care",
        cited_factors=["Recent trauma"],
        rationale="Recent fall warrants urgent care evaluation.",
        ontology=ontology,
        pack=pack,
        chunk_matches=[chunk],
        max_chars=1200,
    )[0]["content"]
    assert "GROUNDED CLINICAL DECISION (follow strictly):" in advise_prompt
    assert "Concluded condition: Fracture" in advise_prompt
    assert "Triage level: urgent_care" in advise_prompt
    assert "GROUNDED KG EVIDENCE:" in advise_prompt
    assert "RETRIEVED CLINICAL EVIDENCE CHUNKS" in advise_prompt
    assert "[rag-frac-1]" in advise_prompt
    assert "Acuity wording (MANDATORY for urgent_care):" in advise_prompt
    assert "do NOT print internal snake_case level names" in advise_prompt
    assert "NEVER say 'knowledge graph' or 'ontology'." in advise_prompt
    assert "NEVER state probabilities, percentages, posteriors, or likelihood numbers." in advise_prompt
    assert "Do NOT name any clinical condition other than the concluded condition above" in advise_prompt
    assert "under 1200 characters" in advise_prompt
    assert "cited_chunk_ids" in advise_prompt


def test_step3_multi_factor_max_chars_and_rag_invalid_chunk_id_repair_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.schemas import ChunkMatch

    monkeypatch.setattr(settings, "route_max_repair_calls", 1)
    monkeypatch.setattr(settings, "graphrag_load", False)
    pack, ontology = _profile_and_ontology()

    # 1. Multi-factor ask scales max_chars via clinical_rails.max_reply_chars (600 + 160*3 = 1080 > 100 base).
    monkeypatch.setattr(settings, "route_max_reply_chars", 100)
    ask_board = build_kg_board(
        {
            "questions_asked": 1,
            "factor_states": {},
            "clinical_checklist": [],
            "bundle_red_flag_neighbourhoods": True,
        },
        pack=pack,
        ontology=ontology,
        max_questions=10,
    )
    multi_outcome = enforce_safety_rails(
        {
            "decision": "ask",
            "target_factors": ["Fever", "Chills", "Night pain"],
            "target_slots": [],
            "draft_response": "Any fever, chills, or night pain?",
        },
        kg_board=ask_board,
        pack=pack,
        ontology=ontology,
    )
    long_but_allowed_question = (
        "Thank you for sharing those details about your lower back discomfort so far. "
        "Have you noticed any fever or chills recently, and does the pain tend to wake you up at night?"
    )
    assert len(long_but_allowed_question) > 100
    ask_draft = draft_and_verify_reply(
        {
            "clinical_checklist": [],
            "factor_states": {},
            "messages": [{"role": "user", "content": "My lower back hurts."}],
        },
        kg_board=ask_board,
        outcome=multi_outcome,
        pack=pack,
        ontology=ontology,
        model=lambda _m: _draft_ask_payload(long_but_allowed_question),
    )
    assert ask_draft.ok is True
    assert ask_draft.repair_attempts == 0

    # 2. RAG invalid_chunk_id triggers repair round-trip and recovers with valid chunk_id.
    monkeypatch.setattr(settings, "route_max_reply_chars", 1200)
    monkeypatch.setattr(settings, "rag_load", True)
    monkeypatch.setattr(settings, "closing_prompt", False)
    stub_chunk = ChunkMatch(
        chunk_id="chunk-valid-1",
        source="red_flags_guideline",
        snippet="Same-day urgent evaluation is advised after trauma.",
        score=0.91,
        sub_collection="red_flags",
    )
    monkeypatch.setattr(
        "app.services.rag.chunk_retrieval.retrieve_rag_chunk_matches",
        lambda *a, **kw: [stub_chunk],
    )

    repair_prompts_seen: list[str] = []
    seq = [
        _decide_payload(
            decision="advise",
            concluded_condition="Fracture",
            triage_level="urgent_care",
            cited_factors=["Recent trauma"],
            rationale="Recent fall warrants urgent care evaluation.",
            draft_response="Please visit an urgent care clinic today.",
        ),
        _draft_advise_payload(
            "Because of your recent fall, please visit an urgent care clinic today. "
            "If you develop leg weakness, go to the emergency department.",
            cited_chunk_ids=["chunk-bogus-999"],
        ),
        json.dumps(
            {
                "patient_response": (
                    "Because of your recent fall, please visit an urgent care clinic today. "
                    "If you develop leg weakness, go to the emergency department."
                ),
                "cited_chunk_ids": ["chunk-valid-1"],
            }
        ),
    ]

    def _rag_model(msgs):
        if len(seq) == 1:
            repair_prompts_seen.append(msgs[-1]["content"])
        return seq.pop(0)

    out = reason_and_reply(
        {
            "session_id": "rag-chunk-repair",
            "questions_asked": 3,
            "clinical_checklist": [],
            "factor_states": {"Recent trauma": "affirmed"},
            "messages": [{"role": "user", "content": "I fell yesterday."}],
            "message": "I fell yesterday.",
            "message_normalized": "I fell yesterday.",
            "disposition_mode": "amie_kg",
            "risk_hits": [],
        },
        pack=pack,
        ontology=ontology,
        model=_rag_model,
    )
    assert out["generator_failed"] is False
    assert out["agent_trace"]["status"] == "recovered_after_repair"
    assert out["agent_trace"]["cited_chunk_ids"] == ["chunk-valid-1"]
    assert "step3_wording_repair:1" in out["agent_trace"]["notes"]
    assert out["wording_check"]["passed"] is True
    assert out["wording_check"]["status"] == "recovered_after_repair"
    assert out["wording_check"]["initial_failures"] == ["invalid_chunk_id:chunk-bogus-999"]
    assert out["wording_check"]["final_failures"] == []
    assert out["wording_check"]["repair_attempts"] == 1
    assert repair_prompts_seen and "chunk-bogus-999" in repair_prompts_seen[0]
    assert "chunk-valid-1" in repair_prompts_seen[0]


def test_full_conversation_history_in_steps_2_and_3_while_step_1_stays_max_turns_2():
    from app.services.amie_kg.analyzer import build_analyze_messages

    pack, ontology = _profile_and_ontology()
    messages: list[dict[str, str]] = [
        {"role": "user", "content": "SENTINEL_TURN_ONE_INJURY lower back pain"},
        {"role": "assistant", "content": "When did the pain begin?"},
        {"role": "user", "content": "Turn 2 reply about onset."},
        {"role": "assistant", "content": "Any fever?"},
        {"role": "user", "content": "Turn 3 no fever."},
        {"role": "assistant", "content": "Any numbness?"},
        {"role": "user", "content": "Turn 4 no numbness."},
        {"role": "assistant", "content": "Any weight loss?"},
        {"role": "user", "content": "Turn 5 no weight loss."},
        {"role": "assistant", "content": "Does rest help?"},
        {"role": "user", "content": "Turn 6 yes rest helps."},
    ]
    state: dict[str, Any] = {
        "messages": messages,
        "message": "Turn 6 yes rest helps.",
        "message_normalized": "Turn 6 yes rest helps.",
        "clinical_checklist": [],
        "factor_states": {"Fever": "denied"},
        "questions_asked": 5,
    }
    board = build_kg_board(state, pack=pack, ontology=ontology, max_questions=10)

    step1_prompt = build_analyze_messages(
        state,
        ontology=ontology,
        message_normalized="Turn 6 yes rest helps.",
        pack=pack,
    )[0]["content"]
    assert "SENTINEL_TURN_ONE_INJURY" not in step1_prompt
    assert "Turn 5 no weight loss." in step1_prompt

    step2_user = build_decide_messages(
        state,
        kg_board=board,
        ontology=ontology,
        pack=pack,
    )[1]["content"]
    assert "CONVERSATION HISTORY:" in step2_user
    assert "SENTINEL_TURN_ONE_INJURY" in step2_user
    assert "Turn 6 yes rest helps." in step2_user

    step3_ask = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="ask",
        target_factors=["Chills"],
        ontology=ontology,
        pack=pack,
        draft_response="Have you had any chills?",
    )[0]["content"]
    assert "CONVERSATION HISTORY:" in step3_ask
    assert "SENTINEL_TURN_ONE_INJURY" in step3_ask

    step3_advise = build_kg_critique_messages(
        state,
        kg_board=board,
        decision="advise",
        concluded_condition="Non-specific Mechanical Cause",
        triage_level="routine_care",
        ontology=ontology,
        pack=pack,
        draft_response="Please arrange routine care.",
    )[0]["content"]
    assert "CONVERSATION HISTORY:" in step3_advise
    assert "SENTINEL_TURN_ONE_INJURY" in step3_advise






