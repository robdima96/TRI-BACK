"""Route supervisor & topic validation: legal picks, bundles, and fallback."""

from __future__ import annotations

import json
from unittest.mock import patch

from app.config import settings
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import question_template
from app.orchestrator.question_planner import INSUFFICIENT_INFO_REASON
from app.orchestrator.question_policy import ordered_candidates
from app.orchestrator.relevance_ranker import rank_question_candidates
from app.orchestrator.session_resume import resume_values_from_session
from app.orchestrator.slot_answers import credit_volunteered_slots
from app.orchestrator.topic_choice import (
    planned_bundle_text,
    suggestion_rows,
    validate_topic_pick,
)
from app.services.agentic_graph_rag.route_loop import run_route_turn
from app.services.agentic_graph_rag.route_supervisor import supervise_commit
from app.services.bayesian.route import DispositionRecommendation


def _coverage(**kwargs) -> CoverageReport:
    base: CoverageReport = {
        "session_complete": False,
        "symptoms_complete": False,
        "ready_for_disposition": False,
        "missing_slots": [],
        "active_symptom_id": None,
        "symptom_instances": [],
    }
    base.update(kwargs)  # type: ignore[typeddict-item]
    return base


def _chief(**kwargs) -> CoverageReport:
    missing = kwargs.pop(
        "missing_slots",
        [
            {"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"},
            {"slot": "symptom_severity", "satisfied": False, "symptom_id": "s1"},
            {"slot": "symptom_duration", "satisfied": False, "symptom_id": "s1"},
            {"slot": "provocative", "satisfied": False, "symptom_id": "s1"},
            {"slot": "palliative", "satisfied": False, "symptom_id": "s1"},
        ],
    )
    return _coverage(
        missing_slots=missing,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
        **kwargs,
    )


def _plan(coverage: CoverageReport, pick: dict | None, **kwargs):
    state = {
        "coverage": coverage,
        "questions_asked": kwargs.pop("questions_asked", 1),
        "comorbidities_acknowledged": kwargs.pop("comorbidities_acknowledged", True),
        "factor_states": dict(kwargs.pop("factor_states", {})),
        "matched_factors": list(kwargs.pop("matched_factors", [])),
        "newly_elicited_symptom_id": kwargs.pop("newly_elicited_symptom_id", None),
        "disposition_mode": kwargs.pop("disposition_mode", "deterministic"),
    }
    state.update(kwargs)
    commit = {"question_mode": True, **pick} if pick is not None else {"question_mode": False}
    return supervise_commit(state, commit)


class _Route:
    def __init__(self, orderer):
        self.orderer = orderer
        self.rank_calls = 0

    def rank_factors(self, eligible_factors, factor_states):
        self.rank_calls += 1
        return list(self.orderer(list(eligible_factors)))

    def recommend_disposition(self, posteriors):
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


def test_valid_slot_pick_is_used():
    cov = _coverage(
        missing_slots=[
            {"slot": "age", "satisfied": False},
            {"slot": "sex", "satisfied": False},
        ]
    )
    planned = _plan(cov, {"slot": "sex"})
    assert planned.question_mode is True
    assert planned.slot == "sex"
    assert planned.asked_factor is None
    assert not planned.slots
    assert planned.planned_text == question_template("sex")
    assert planned.question_reason == "route:slot:sex"
    assert planned.topic_choice["accepted"] is True
    assert planned.ordering == "heuristic"


def test_valid_factor_pick_is_used():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {"Neuro sensory deficit": "affirmed"}
    ranked = rank_question_candidates(cov, states, matched_factors=states.keys())
    factors = [item.name for item in ranked if item.kind == "factor"]
    assert len(factors) >= 2
    chosen = factors[-1]
    planned = _plan(cov, {"factor": chosen}, factor_states=states, matched_factors=list(states))
    assert planned.asked_factor == chosen
    assert planned.slot is None
    assert planned.question_reason == f"route:factor:{chosen}"
    assert planned.topic_choice["accepted"] is True


def test_junk_pick_uses_ranker_winner():
    cov = _coverage(missing_slots=[{"slot": "age", "satisfied": False}])
    ranked = ordered_candidates(cov, {}, [], None, "deterministic")
    raw_validation = validate_topic_pick(
        {"factor": "Not A Real Factor"},
        ranked=ranked,
        coverage=cov,
        factor_states={},
        newly_elicited_symptom_id=None,
    )
    assert raw_validation.accepted is False
    assert raw_validation.reason == "off_ontology"

    planned = _plan(cov, {"factor": "Not A Real Factor"})
    assert planned.slot == "age"
    assert planned.question_reason.startswith("route_fallback:")
    assert planned.question_mode is True


def test_legal_bundle_for_newly_elicited_chief():
    cov = _chief()
    slots = ["symptom_quality", "symptom_severity", "provocative"]
    planned = _plan(
        cov,
        {"slots": slots, "symptom_id": "s1"},
        newly_elicited_symptom_id="s1",
    )
    assert planned.question_mode is True
    assert planned.slots == tuple(slots)
    assert planned.slot == "symptom_quality"
    assert planned.asked_factor is None
    assert planned.planned_text == planned_bundle_text(slots, "low back pain")
    assert planned.question_reason.startswith("route:bundle:")
    assert planned.topic_choice["accepted"] is True


def test_cross_symptom_and_illegal_bundles_fall_back():
    cov = _chief()
    ranked = ordered_candidates(cov, {}, [], None, "deterministic")
    winner = _plan(cov, {"slot": "not-a-slot"}, newly_elicited_symptom_id="s1")
    cases = [
        {"slots": ["symptom_quality", "symptom_severity"], "symptom_id": "s2"},
        {"slots": ["symptom_quality", "symptom_severity"], "symptom_ids": ["s1", "s2"]},
        {"factor": "Saddle anaesthesia", "slot": "symptom_quality"},
        {"slots": ["age", "sex"], "symptom_id": "s1"},
        {"slots": ["symptom_quality", "symptom_severity", "symptom_duration", "provocative"], "symptom_id": "s1"},
        {"slot": "age"},
    ]
    reasons = []
    for pick in cases:
        check = validate_topic_pick(
            pick,
            ranked=ranked,
            coverage=cov,
            factor_states={},
            newly_elicited_symptom_id="s1",
        )
        assert check.accepted is False
        reasons.append(check.reason)
        if "symptom_ids" not in pick:
            planned = _plan(cov, pick, newly_elicited_symptom_id="s1")
            assert planned.question_reason.startswith("route_fallback:")
            assert not planned.slots
            assert planned.slot == winner.slot
    assert "cross_symptom" in reasons
    assert "mixed_target" in reasons
    assert "illegal_bundle" in reasons
    assert "already_satisfied" in reasons

    older_check = validate_topic_pick(
        {"slots": ["symptom_quality", "symptom_severity"], "symptom_id": "s1"},
        ranked=ranked,
        coverage=cov,
        factor_states={},
        newly_elicited_symptom_id=None,
    )
    assert older_check.accepted is False
    assert older_check.reason == "not_newly_elicited"
    older = _plan(
        cov,
        {"slots": ["symptom_quality", "symptom_severity"], "symptom_id": "s1"},
        newly_elicited_symptom_id=None,
    )
    assert older.question_reason.startswith("route_fallback:")


def test_stop_reasons_stay_unprefixed_in_route_supervisor(monkeypatch):
    route = _Route(lambda names: list(names))
    _install(monkeypatch, route)
    cov = _coverage(
        ready_for_disposition=True,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    capped = _plan(
        cov,
        {"factor": "Saddle anaesthesia"},
        questions_asked=settings.max_questions,
        comorbidities_acknowledged=True,
        factor_states={"Neuro sensory deficit": "affirmed"},
        disposition_mode="deterministic",
    )
    assert capped.question_reason == INSUFFICIENT_INFO_REASON
    bayesian = _plan(
        cov,
        {"factor": "Saddle anaesthesia"},
        questions_asked=settings.max_questions,
        comorbidities_acknowledged=True,
        factor_states={"Neuro sensory deficit": "affirmed"},
        disposition_mode="bayesian",
    )
    assert bayesian.question_reason == "max_questions_reached"


def test_suggestion_list_keeps_high_priority_factors():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {"Neuro sensory deficit": "affirmed"}
    ordered = ordered_candidates(cov, states, list(states), None, "deterministic")
    suggestions = suggestion_rows(ordered)
    names = [row["name"] for row in suggestions if row["kind"] == "factor"]
    assert names
    planned = _plan(cov, {"slot": "age"}, factor_states=states, matched_factors=list(states))
    assert planned.asked_factor == names[0]
    assert "CES" in planned.question_reason
    assert planned.question_reason.startswith("route_fallback:")


def test_bayesian_same_set_orders_the_list_and_the_fallback(monkeypatch):
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {"Neuro sensory deficit": "affirmed"}
    ranked = rank_question_candidates(cov, states, matched_factors=states.keys())
    factor_names = [item.name for item in ranked if item.kind == "factor"]
    route = _Route(lambda names: list(reversed(names)))
    _install(monkeypatch, route)
    ordered = ordered_candidates(cov, states, list(states), None, "bayesian")
    assert ordered.ordering == "bayesian"
    assert [item.name for item in ordered if item.kind == "factor"] == list(reversed(factor_names))

    planned = _plan(
        cov,
        {"factor": "Not A Real Factor"},
        factor_states=states,
        matched_factors=list(states),
        disposition_mode="bayesian",
    )
    # In Bayesian mode with ready_for_disposition=True, must_ask is False so an invalid target returns invalid_commit.
    assert planned.action == "invalid_commit"
    # While floor is open, fallback selects the Bayesian-reversed top factor.
    open_cov = _chief(missing_slots=[{"slot": "symptom_quality", "satisfied": False, "symptom_id": "s1"}])
    open_planned = _plan(
        open_cov,
        {"factor": "Not A Real Factor"},
        factor_states=states,
        matched_factors=list(states),
        disposition_mode="bayesian",
    )
    assert open_planned.asked_factor == list(reversed(factor_names))[0]
    assert open_planned.ordering == "bayesian"


def test_short_bayesian_list_stays_heuristic_while_floor_is_open(monkeypatch):
    cov = _chief(missing_slots=[{"slot": "age", "satisfied": False}])
    states = {"Neuro sensory deficit": "affirmed"}
    ranked = rank_question_candidates(cov, states, matched_factors=states.keys())
    factor_names = [item.name for item in ranked if item.kind == "factor"]
    assert factor_names
    route = _Route(lambda names: names[:1])
    _install(monkeypatch, route)
    ordered = ordered_candidates(cov, states, list(states), None, "bayesian")
    assert ordered.ordering == "heuristic"
    assert [item.name for item in ordered if item.kind == "factor"] == factor_names
    assert all(not item.reason.startswith("bayesian:") for item in ordered)

    planned = _plan(
        cov,
        {"factor": "Not A Real Factor"},
        factor_states=states,
        matched_factors=list(states),
        disposition_mode="bayesian",
    )
    assert planned.ordering == "heuristic"
    assert "bayesian:" not in planned.question_reason


def test_empty_bayesian_list_drops_factors_once_floor_is_complete(monkeypatch):
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {"Neuro sensory deficit": "affirmed"}
    route = _Route(lambda names: [])
    _install(monkeypatch, route)
    ordered = ordered_candidates(cov, states, list(states), None, "bayesian")
    assert ordered.ordering == "bayesian"
    assert [item for item in ordered if item.kind == "factor"] == []

    advise = _plan(
        cov,
        None,
        questions_asked=1,
        comorbidities_acknowledged=True,
        factor_states=states,
        matched_factors=list(states),
        disposition_mode="bayesian",
    )
    assert advise.question_mode is False
    assert advise.question_reason == "coverage_complete"
    assert advise.ordering == "bayesian"


def test_bundle_reply_that_drops_a_slot_uses_planned_questions(monkeypatch):
    monkeypatch.setattr(settings, "rag_load", False)
    monkeypatch.setattr(settings, "graphrag_load", False)
    slots = ["symptom_quality", "symptom_severity", "provocative"]
    planned = planned_bundle_text(slots, "low back pain")
    short = (
        "I'd like to know more about low back pain. "
        "How would you describe low back pain, sharp or dull? "
        "What makes it worse?"
    )
    state = {
        "session_id": "bundle-drop",
        "message": "my back hurts",
        "message_normalized": "my back hurts",
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "source": "gliner", "label": "symptom"}
        ],
        "factor_states": {},
        "matched_factors": [],
        "questions_asked": 2,
        "comorbidities_acknowledged": True,
        "newly_elicited_symptom_id": "s1",
        "patient_question_brief": "Pressing on it is not a test I can interpret.",
        "coverage": _chief(),
        "messages": [],
    }
    replies = [
        json.dumps({"question_mode": True, "slots_being_asked": slots, "symptom_id": "s1"}),
        json.dumps({"patient_response": short}),
    ]
    out = run_route_turn(state, model=lambda _msgs: replies.pop(0) if replies else "")

    assert out["draft_response"] == planned
    assert out["questions_asked"] == 3
    assert out["last_asked_slots"] == slots
    assert out["last_asked_slot"] == "symptom_quality"


def test_bundle_credit_splits_spans_and_leaves_unanswered_slots_empty():
    reply = "sharp, about a 7, worse when I bend"
    items = credit_volunteered_slots(
        message=reply,
        last_asked_slot="symptom_quality",
        last_asked_slots=["symptom_quality", "symptom_severity", "provocative"],
        checklist=[],
    )
    by_kind = {item.kind: item.text for item in items}
    assert by_kind["symptom_quality"] == "sharp"
    assert "7" in by_kind["severity"]
    assert by_kind["severity"] != reply
    assert by_kind["provocative"] != reply
    assert reply not in by_kind.values()

    only_quality = credit_volunteered_slots(
        message="it feels sharp",
        last_asked_slot="symptom_quality",
        last_asked_slots=["symptom_quality", "symptom_severity", "provocative"],
        checklist=[],
    )
    assert [item.kind for item in only_quality] == ["symptom_quality"]
    assert only_quality[0].text == "sharp"


def test_resume_restores_bundle_slots_and_symptom_ids():
    stored = {
        "session_id": "resume-bundle",
        "clinical_checklist": [],
        "session_phase": "intake",
        "orchestrator": {
            "questions_asked": 1,
            "slot_being_asked": "symptom_quality",
            "slots_being_asked": ["symptom_quality", "symptom_severity"],
            "last_asked_slots": ["symptom_quality", "symptom_severity"],
            "coverage": {
                "symptom_instances": [
                    {"symptom_id": "s1", "display_name": "low back pain"}
                ]
            },
        },
    }
    resumed = resume_values_from_session(stored)
    assert resumed["last_asked_slots"] == ["symptom_quality", "symptom_severity"]
    assert resumed["symptom_instances"][0]["symptom_id"] == "s1"
    assert resumed["symptom_instances"][0]["display_name"] == "low back pain"

    missing = resume_values_from_session(
        {
            "session_id": "resume-single",
            "clinical_checklist": [],
            "session_phase": "intake",
            "orchestrator": {"slot_being_asked": "age", "questions_asked": 1},
        }
    )
    assert missing["last_asked_slots"] == []
    assert missing["last_asked_slot"] == "age"
