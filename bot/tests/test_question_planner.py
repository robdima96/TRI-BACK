"""Question planner helpers and deterministic route supervisor ordering."""

from app.config import settings
from app.orchestrator.intake_models import CoverageReport
from app.orchestrator.intake_slots import question_template
from app.orchestrator.question_planner import (
    INSUFFICIENT_INFO_REASON,
    _question_matches_factor,
)
from app.services.agentic_graph_rag.ontology import get_factor_question_spec, load_ontology
from app.services.agentic_graph_rag.route_supervisor import supervise_commit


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


def _supervise(cov: CoverageReport, **kwargs):
    state = {
        "coverage": cov,
        "questions_asked": kwargs.pop("questions_asked", 0),
        "comorbidities_acknowledged": kwargs.pop("comorbidities_acknowledged", False),
        "factor_states": dict(kwargs.pop("factor_states", {})),
        "matched_factors": list(kwargs.pop("matched_factors", [])),
    }
    state.update(kwargs)
    return supervise_commit(state, {"question_mode": False})


def test_planner_asks_symptom_anchor_before_age():
    """Unassumed coverage (no profile seed) still elicits a chief complaint first."""
    cov = _coverage(
        missing_slots=[
            {"slot": "age", "satisfied": False},
            {"slot": "symptom_anchor", "satisfied": False},
        ]
    )
    planned = _supervise(cov)
    assert planned.question_mode is True
    assert planned.slot == "symptom_anchor"
    assert planned.planned_text == question_template("symptom_anchor")
    assert "rank:t0:symptom_anchor" in planned.question_reason


def test_planner_asks_age_when_anchor_is_filled():
    cov = _coverage(missing_slots=[{"slot": "age", "satisfied": False}])
    planned = _supervise(cov)
    assert planned.question_mode is True
    assert planned.slot == "age"
    assert planned.planned_text == question_template("age")
    assert planned.question_reason.startswith("route_fallback:rank:")


def test_planner_max_questions_forces_disposition_path():
    cov = _coverage(missing_slots=[{"slot": "age", "satisfied": False}])
    planned = _supervise(cov, questions_asked=settings.max_questions)
    assert planned.question_mode is False
    assert planned.question_reason == "max_questions_reached"


def test_planner_max_questions_with_unknown_ces_is_insufficient_info():
    cov = _coverage(
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    planned = _supervise(
        cov,
        questions_asked=settings.max_questions,
        comorbidities_acknowledged=True,
        factor_states={"Neuro sensory deficit": "affirmed"},
    )
    assert planned.question_mode is False
    assert planned.question_reason == INSUFFICIENT_INFO_REASON


def test_planner_asks_graph_factor_after_floor_is_complete():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states={"Neuro sensory deficit": "affirmed"},
    )
    assert planned.question_mode is True
    assert planned.slot is None
    assert planned.asked_factor
    assert planned.question_reason.startswith("route_fallback:rank:t1:CES:")


def test_planner_does_not_reask_explicit_unknown_factor():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states={
            "Neuro sensory deficit": "affirmed",
            "Saddle anaesthesia": "unknown",
        },
    )
    assert planned.question_mode is True
    assert planned.asked_factor != "Saddle anaesthesia"
    assert planned.asked_factor


def test_planner_asks_mechanical_confirmation_when_floor_met_and_no_serious_seed():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states={"Male sex": "affirmed"},
        matched_factors=["Male sex"],
    )
    assert planned.question_mode is True
    assert planned.asked_factor == "Movement-related pain"
    assert planned.question_reason == (
        "route_fallback:rank:t5:Non-specific Mechanical Cause:Movement-related pain"
    )


def test_planner_coverage_complete_after_three_confirmation_factors_leaves_weak_blank():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {
        "Movement-related pain": "affirmed",
        "Prior similar episodes": "affirmed",
        "Heavy lifting": "denied",
    }
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states=states,
    )
    assert planned.question_mode is False
    assert planned.question_reason == "coverage_complete"


def test_planner_coverage_complete_after_three_denied_confirmation_factors():
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    states = {
        "Movement-related pain": "denied",
        "Activity-related onset": "denied",
        "Prior similar episodes": "unknown",
    }
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states=states,
    )
    assert planned.question_mode is False
    assert planned.question_reason == "coverage_complete"


def test_planner_coverage_complete_when_mechanical_factors_are_recorded():
    ont = load_ontology()
    states = {
        name: "denied"
        for name in ont.factors_by_condition["Non-specific Mechanical Cause"]
    }
    cov = _coverage(
        session_complete=True,
        symptoms_complete=True,
        ready_for_disposition=True,
        missing_slots=[],
        symptom_instances=[
            {"symptom_id": "s1", "display_name": "low back pain", "checklist_keys": []}
        ],
        active_symptom_id="s1",
    )
    planned = _supervise(
        cov,
        questions_asked=9,
        comorbidities_acknowledged=True,
        factor_states=states,
    )
    assert planned.question_mode is False
    assert planned.question_reason == "coverage_complete"


def test_force_hook_is_separate_from_slot_planner():
    cov = _coverage(missing_slots=[{"slot": "age", "satisfied": False}])
    planned = _supervise(cov)
    assert planned.slot == "age"
    forced = _supervise(cov, force_factor_ask="Saddle anaesthesia")
    assert forced.asked_factor == "Saddle anaesthesia"
    assert planned.planned_text != forced.planned_text


def test_question_matches_factor_requires_interrogative_and_overlap():
    spec = get_factor_question_spec("Saddle anaesthesia")
    assert spec is not None
    assert _question_matches_factor(spec.fallback, spec)
    assert not _question_matches_factor("How old are you?", spec)
