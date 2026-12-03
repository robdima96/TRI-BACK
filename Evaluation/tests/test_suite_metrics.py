"""Suite accuracy, macro-F1, and the finished-run figures."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from eval_config import DialogueConfig, config_from_mapping
from eval_metrics import (
    dialogue_record,
    normalize_condition,
    normalize_disposition,
    suite_summary,
)
from eval_runner import SequenceClient, run_attempt


def _card(case_id: str = "c1") -> dict:
    return {
        "case_id": case_id,
        "conversion": "clinician",
        "Patient_Actor": {
            "opening_complaint": "My lower back hurts.",
            "persona": {
                "personality": "neutral",
                "language_proficiency": "advanced",
                "medical_history_recall": "high_recall",
                "cognitive_confusion": "normal",
            },
        },
        "Hidden": {"must_elicit": ["fever"], "reference_disposition": "see a doctor this week"},
    }


def _cfg(**overrides) -> DialogueConfig:
    data = DialogueConfig(backend="echo", judge=False, attempts=1, max_turns=6).to_dict()
    data.update(overrides)
    return config_from_mapping(data)


def _record(
    case_id: str,
    *,
    gold_condition: str,
    predicted_condition: str,
    gold_disposition: str,
    predicted_disposition: str,
    reached: bool = True,
    questions: int = 2,
    duration: float = 5.0,
    tokens: dict | None = None,
) -> dict:
    return {
        "case_id": case_id,
        "reached_disposition": reached,
        "gold_condition": gold_condition,
        "predicted_condition": predicted_condition,
        "gold_disposition": gold_disposition,
        "predicted_disposition": predicted_disposition,
        "questions_asked": questions,
        "duration_sec": duration,
        "tokens": tokens,
    }


def test_condition_and_disposition_normalization():
    assert normalize_condition("None") == normalize_condition("Non-specific Mechanical Cause")
    assert normalize_condition("Cauda equina syndrome") == normalize_condition("CES")
    assert normalize_disposition("emergency care") == normalize_disposition("emergency_care")
    assert normalize_disposition("urgent care") == "urgent_care"
    assert normalize_disposition("routine_care") == "routine_care"


def test_macro_f1_counts_a_class_the_bot_never_predicts():
    records = [
        _record("a", gold_condition="Fracture", predicted_condition="Fracture",
                gold_disposition="routine care", predicted_disposition="routine_care"),
        _record("b", gold_condition="Fracture", predicted_condition="Infection",
                gold_disposition="routine care", predicted_disposition="urgent_care"),
        _record("c", gold_condition="Infection", predicted_condition="Infection",
                gold_disposition="urgent care", predicted_disposition="urgent_care"),
    ]
    summary = suite_summary(records)
    # Fracture: precision 1, recall 0.5, F1 2/3. Infection: the same. Macro is 2/3.
    assert summary["condition"]["accuracy"] == 2 / 3
    assert abs(summary["condition"]["macro_f1"] - (2 / 3)) < 1e-9
    labels = {row["label"]: row for row in summary["condition"]["classes"]}
    assert set(labels) == {"Fracture", "Infection"}
    assert labels["Fracture"]["f1"] == labels["Infection"]["f1"]


def test_incomplete_dialogues_are_left_out_of_accuracy():
    finished = _record(
        "done",
        gold_condition="CES",
        predicted_condition="CES",
        gold_disposition="emergency care",
        predicted_disposition="emergency_care",
        questions=4,
        duration=9,
        tokens={"bot": 10, "patient": 2, "total": 12},
    )
    early = _record(
        "early",
        gold_condition="CES",
        predicted_condition="Fracture",
        gold_disposition="emergency care",
        predicted_disposition="routine_care",
        reached=False,
        questions=1,
        duration=2,
        tokens=None,
    )
    summary = suite_summary([finished, early])
    assert summary["n_scored"] == 1
    assert summary["n_incomplete"] == 1
    assert summary["condition"]["accuracy"] == 1
    assert summary["disposition"]["accuracy"] == 1
    assert summary["questions"]["values"] == [4.0, 1.0]
    assert summary["duration_sec"]["values"] == [9.0, 2.0]
    assert summary["tokens"]["n"] == 1
    assert summary["tokens"]["n_untracked"] == 1
    assert summary["tokens"]["rows"][0] == {"bot": 10, "patient": 2, "total": 12}


def test_run_attempt_stores_suite_fields_beside_wording_metrics():
    card = _card()
    card["Hidden"]["red_flag_condition"] = "Cauda equina syndrome"
    card["Hidden"]["reference_disposition"] = "emergency care"
    payload = {
        "response": "This needs emergency care.",
        "disposition_turn": True,
        "question_mode": False,
        "questions_asked": 4,
        "primary_condition": "CES",
        "triage_level": "emergency_care",
        "usage": {"prompt_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    result = run_attempt(
        card,
        _cfg(max_turns=4),
        client=SequenceClient([payload]),
        prompt_text="persona",
        attempt=1,
    )
    suite = result["metrics"]["suite"]
    assert suite["predicted_condition"] == "CES"
    assert suite["predicted_disposition"] == "emergency_care"
    assert suite["gold_condition"] == "Cauda equina syndrome"
    assert suite["questions_asked"] == 4
    assert suite["duration_sec"] >= 0
    assert suite["tokens"]["bot"] == 15
    assert suite["tokens"]["patient"] is None
    assert suite["tokens"]["total"] == 15
    assert suite["reached_disposition"] is True
    assert result["metrics"]["disposition_band"]


def test_suite_page_renders_five_figures(tmp_path: Path, monkeypatch):
    run = tmp_path / "runs" / "suite1"
    case_dir = run / "medqa_1"
    case_dir.mkdir(parents=True)
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps({"state": "done", "done": 2, "total": 2, "message": ""}),
        encoding="utf-8",
    )
    (run / "cases.json").write_text(
        json.dumps(
            [
                {"case_id": "medqa_1", "pass": True, "attempt": 1, "session_id": "s1"},
                {"case_id": "medqa_2", "pass": False, "attempt": 1, "session_id": "s2"},
            ]
        ),
        encoding="utf-8",
    )
    records = [
        _record(
            "medqa_1",
            gold_condition="None",
            predicted_condition="Non-specific Mechanical Cause",
            gold_disposition="routine care",
            predicted_disposition="routine_care",
            questions=3,
            duration=10,
            tokens={"bot": 80, "patient": 20, "total": 100},
        ),
        _record(
            "medqa_2",
            gold_condition="Fracture",
            predicted_condition="Infection",
            gold_disposition="urgent care",
            predicted_disposition="routine_care",
            questions=6,
            duration=20,
            tokens={"bot": 40, "patient": 10, "total": 50},
            reached=False,
        ),
    ]
    for case_id, record in (("medqa_1", records[0]), ("medqa_2", records[1])):
        folder = run / case_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metrics.json").write_text(
            json.dumps(
                {
                    "words_mean": 12,
                    "over_cap_share": 0,
                    "echo_rate": 0,
                    "disposition_band": "routine",
                    "reference_band": "routine",
                    "suite": record,
                }
            ),
            encoding="utf-8",
        )
        (folder / "raw_turns.json").write_text(json.dumps({"messages": []}), encoding="utf-8")
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    page = TestClient(app).get("/runs/suite1/metrics")
    assert page.status_code == 200
    text = page.text
    for figure in (
        "suite-condition",
        "suite-disposition",
        "suite-questions",
        "suite-duration",
        "suite-tokens",
    ):
        assert f'id="{figure}"' in text
    assert "suite_charts.js" in text
    assert "macro-F1" in text
    assert "Micro-F1" not in text
    # The unfinished dialogue is not in the accuracy denominator, so the one
    # finished mechanical match is a perfect condition score.
    assert "Accuracy" in text
    assert "1.000" in text
    assert "1 finished" in text
    assert "1 incomplete" in text
    assert "Low" in text and "Medium" in text and "High" in text
    assert "Predicted condition" in text


def test_dialogue_record_copies_disposition_audit_from_raw():
    messages = [
        {
            "role": "chatbot",
            "kind": "question",
            "raw": {"questions_asked": 2, "question_reason": "slot:hpi"},
        },
        {
            "role": "chatbot",
            "kind": "disposition",
            "raw": {
                "primary_condition": "CES",
                "triage_level": "emergency_care",
                "graph_minimum_triage_level": "urgent_care",
                "agent_triage_level": "emergency_care",
                "triage_escalated_by_agent": True,
                "agent_triage_reason": "Confirmed saddle anaesthesia.",
                "question_reason": "specific_factor_converged:CES",
                "questions_asked": 5,
            },
        },
    ]
    record = dialogue_record(
        case_id="c1",
        messages=messages,
        gold_condition="CES",
        gold_disposition="emergency care",
        duration_sec=3.0,
        patient_usage=None,
        reached_disposition=True,
    )
    assert record["predicted_disposition"] == "emergency_care"
    assert record["graph_disposition"] == "urgent_care"
    assert record["agent_disposition"] == "emergency_care"
    assert record["triage_escalated_by_agent"] is True
    assert record["agent_triage_reason"] == "Confirmed saddle anaesthesia."
    assert record["stop_reason"] == "specific_factor_converged:CES"


def test_dialogue_record_audit_fields_empty_when_absent():
    messages = [
        {
            "role": "chatbot",
            "kind": "disposition",
            "raw": {"triage_level": "routine_care", "primary_condition": "None"},
        },
    ]
    record = dialogue_record(
        case_id="c1",
        messages=messages,
        gold_condition="",
        gold_disposition="",
        duration_sec=1.0,
        patient_usage=None,
        reached_disposition=True,
    )
    assert record["graph_disposition"] == ""
    assert record["agent_disposition"] == ""
    assert record["triage_escalated_by_agent"] is False
    assert record["agent_triage_reason"] == ""
    assert record["stop_reason"] == ""


def test_metrics_page_shows_floor_agent_and_audit_chips(tmp_path: Path, monkeypatch):
    run = tmp_path / "runs" / "audit1"
    case_dir = run / "medqa_audit"
    case_dir.mkdir(parents=True)
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps({"state": "done", "done": 1, "total": 1, "message": ""}),
        encoding="utf-8",
    )
    (run / "cases.json").write_text(
        json.dumps([{"case_id": "medqa_audit", "pass": True, "attempt": 1, "session_id": "s1"}]),
        encoding="utf-8",
    )
    suite_row = _record(
        "medqa_audit",
        gold_condition="CES",
        predicted_condition="CES",
        gold_disposition="emergency care",
        predicted_disposition="emergency_care",
        questions=4,
        duration=8.0,
    )
    suite_row.update(
        {
            "graph_disposition": "urgent_care",
            "agent_disposition": "emergency_care",
            "triage_escalated_by_agent": True,
            "stop_reason": "specific_factor_converged:CES",
        }
    )
    (case_dir / "metrics.json").write_text(
        json.dumps({"disposition_band": "emergency", "suite": suite_row}),
        encoding="utf-8",
    )
    (case_dir / "raw_turns.json").write_text(json.dumps({"messages": []}), encoding="utf-8")
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    page = TestClient(app).get("/runs/audit1/metrics")
    assert page.status_code == 200
    text = page.text
    assert "floor: urgent_care" in text
    assert "agent: emergency_care" in text
    assert "escalated" in text
    assert "specific early-stop" in text


def test_session_page_renders_disposition_audit(tmp_path: Path, monkeypatch):
    import session_index

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    file_key = "audit_sess"
    payload = {
        "session_id": "audit_sess",
        "engagement": {},
        "disposition_history": [
            {
                "turn_index": 3,
                "question_reason": "specific_factor_converged:CES",
                "disposition_brief": {
                    "primary_condition": "CES",
                    "graph_minimum_triage_level": "urgent_care",
                    "agent_triage_level": "emergency_care",
                    "minimum_triage_level": "emergency_care",
                    "triage_escalated_by_agent": True,
                    "agent_below_floor_clamped": False,
                    "agent_triage_reason": "Escalated after saddle anaesthesia.",
                },
            }
        ],
        "matched_factors": ["Saddle anaesthesia"],
        "candidate_conditions": ["CES"],
    }
    (sessions / f"{file_key}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)
    from app import app

    page = TestClient(app).get(f"/session/{file_key}")
    assert page.status_code == 200
    text = page.text
    assert "Graph floor" in text
    assert "urgent_care" in text
    assert "Agent choice" in text
    assert "Final disposition" in text
    assert "specific_factor_converged:CES" in text
    assert "Escalated after saddle anaesthesia." in text
    assert "Escalated by agent" in text
    assert "Clamped to graph floor" not in text

    clamped = dict(payload)
    clamped["disposition_history"] = [
        {
            **payload["disposition_history"][0],
            "disposition_brief": {
                **payload["disposition_history"][0]["disposition_brief"],
                "triage_escalated_by_agent": False,
                "agent_below_floor_clamped": True,
            },
        }
    ]
    (sessions / f"{file_key}.json").write_text(json.dumps(clamped), encoding="utf-8")
    page2 = TestClient(app).get(f"/session/{file_key}")
    assert "Clamped to graph floor" in page2.text
    assert "Escalated by agent" not in page2.text


def test_validated_suite_builds_one_card_per_csv_row(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app

    client = TestClient(app, follow_redirects=False)
    created = client.post("/runs/validated")
    assert created.status_code == 303, created.text
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    card_dir = tmp_path / "runs" / run_id / "cards"
    cards = list(card_dir.glob("*.json"))
    assert len(cards) == 56
    sample = json.loads(cards[0].read_text(encoding="utf-8"))
    assert "red_flag_condition" not in sample["Patient_Actor"]
    assert "red_flag_condition" in sample["Hidden"]
    assert sample["Hidden"]["reference_disposition"]


def test_system_failure_payload_classifies_as_failure_not_dormant():
    from lib.tri_back import classify_turn

    sys_fail = {
        "response": (
            "I'm temporarily unable to generate a recommendation due to a system error. "
            "Please try again shortly."
        ),
        "question_mode": False,
        "disposition_turn": False,
        "canned_dormant": False,
        "escalated": False,
        "safety_reason": "system_failure:generator_unavailable",
        "questions_asked": 3,
    }
    assert classify_turn(sys_fail) == "failure"
    assert classify_turn({"response": "Please start a new session if symptoms changed.", "question_mode": False, "canned_dormant": True}) == "dormant"

    attempt = run_attempt(
        _card("sysfail"),
        _cfg(),
        client=SequenceClient([sys_fail]),
        prompt_text="prompt",
        attempt=1,
    )
    assert attempt["fail_reason"] == "failure"
    assert attempt["reached_disposition"] is False
    assert attempt["metrics"]["suite"]["reached_disposition"] is False

