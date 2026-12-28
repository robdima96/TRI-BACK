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
    for section in ("suite-condition", "suite-disposition"):
        assert f'id="{section}"' in text
    # Dialogue distribution graphs and F1/recall bar overview graphs were removed.
    for removed in (
        "suite-questions",
        "suite-duration",
        "suite-tokens",
        "suite-condition-bars",
        "suite-disposition-bars",
    ):
        assert f'id="{removed}"' not in text
    assert "Predicted \\ Actual (Gold)" in text
    assert "overall contingency table" in text
    assert "Per-category 2×2 contingency tables" not in text
    assert "<th>Actual Yes</th>" not in text
    assert "<th>Actual No</th>" not in text
    assert "contingency-grid" not in text
    assert "ct-table" not in text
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
    assert "KG floor: Urgent care" in text
    assert "Reasoner choice: Emergency care" in text
    assert "escalated" in text
    assert "Converged (CES)" in text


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
    assert "KG floor" in text
    assert "Urgent care" in text
    assert "Reasoner choice" in text
    assert "Final disposition" in text
    assert "specific_factor_converged:CES" in text
    assert "Escalated after saddle anaesthesia." in text
    assert "Escalated above floor" in text
    assert "Clamped to KG floor" not in text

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
    assert "Clamped to KG floor" in page2.text
    assert "Escalated above floor" not in page2.text


def test_validated_suite_builds_one_card_per_csv_row(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app
    from gold_labels import live_csv_sha256
    import sys

    eval_root = Path(__file__).resolve().parents[1]
    patient = eval_root / "patient_agent"
    if str(patient) not in sys.path:
        sys.path.insert(0, str(patient))
    from lib.cards import read_validated_csv

    csv_path = eval_root / "osce_cards_validated_cases.csv"
    expected = len(read_validated_csv(csv_path))
    client = TestClient(app, follow_redirects=False)
    created = client.post("/runs/validated")
    assert created.status_code == 303, created.text
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    card_dir = tmp_path / "runs" / run_id / "cards"
    cards = list(card_dir.glob("*.json"))
    assert len(cards) == expected
    manifest = json.loads((tmp_path / "runs" / run_id / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gold_csv_sha256"] == live_csv_sha256(csv_path)
    sample = json.loads(cards[0].read_text(encoding="utf-8"))
    assert "red_flag_condition" not in sample["Patient_Actor"]
    assert "red_flag_condition" in sample["Hidden"]
    assert "extraction_notes" not in sample["Hidden"]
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


def test_suite_summary_stamps_run_metadata():
    rec = dialogue_record(
        case_id="meta-1",
        messages=[
            {
                "role": "chatbot",
                "kind": "disposition",
                "text": "This fits routine care.",
                "raw": {
                    "primary_condition": "Non-specific Mechanical Cause",
                    "triage_level": "routine_care",
                    "generator_backend": "openai_compat",
                    "generator_model": "gpt-4o-mini",
                    "disposition_mode": "llm",
                    "graph_version": "red_flags_edges_v5_2026.12.2",
                    "questions_asked": 6,
                },
            }
        ],
        gold_condition="Mechanical",
        gold_disposition="routine_care",
        duration_sec=2.1,
        patient_usage=None,
        reached_disposition=True,
    )
    summary = suite_summary([rec])
    assert summary["run_metadata"] == {
        "generator_backend": "openai_compat",
        "generator_model": "gpt-4o-mini",
        "disposition_mode": "llm",
        "graph_version": "red_flags_edges_v5_2026.12.2",
    }


def test_overall_contingency_table_and_declined_handling():
    records = [
        _record(
            "c1",
            gold_condition="Malignancy",
            predicted_condition="Malignancy",
            gold_disposition="urgent care",
            predicted_disposition="urgent_care",
        ),
        _record(
            "c2",
            gold_condition="Malignancy",
            predicted_condition="CES",
            gold_disposition="urgent care",
            predicted_disposition="emergency_care",
        ),
        _record(
            "c3",
            gold_condition="AAA",
            predicted_condition="AAA",
            gold_disposition="emergency care",
            predicted_disposition="emergency_care",
        ),
        _record(
            "c4",
            gold_condition="Infection",
            predicted_condition="",
            gold_disposition="emergency care",
            predicted_disposition="",
        ),
    ]
    summary = suite_summary(records)
    cond = summary["condition"]
    assert cond["n"] == 4
    assert cond["n_declined"] == 1
    assert cond["accuracy"] == 0.5
    assert "categories" not in cond

    # Overall contingency table has Actual (Gold) horizontally along columns and Predicted (+ Declined) along rows.
    om = cond["overall_matrix"]
    assert om["column_labels"] == ["Malignancy", "Infection", "AAA"]
    assert om["row_labels"] == ["CES", "Malignancy", "Infection", "AAA", "Declined"]
    assert om["grand_total"] == 4
    assert sum(om["column_totals"]) == 4

    disp = summary["disposition"]
    assert disp["over_triage"] == 1
    assert disp["under_triage"] == 0
    assert disp["n_declined"] == 1
    assert "categories" not in disp
    assert disp["overall_matrix"]["column_labels"] == ["Emergency care", "Urgent care"]
    assert disp["overall_matrix"]["row_labels"] == ["Emergency care", "Urgent care", "Declined"]


def test_prose_disposition_normalizes_cleanly():
    assert normalize_disposition("Go to urgent care today for an in-person check.") == "urgent_care"
    assert normalize_disposition("This needs emergency care. Go to the emergency department now.") == "emergency_care"
    assert normalize_disposition("Routine care at home is appropriate.") == "routine_care"


def test_hashed_session_resolution_fixes_chat_session_and_arm_links(tmp_path: Path, monkeypatch):
    import hashlib
    import session_index

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    sid = "pa_medqa_test_1_a1_abcdef12"
    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()
    hashed_stem = f"sess_{digest}"
    payload = {
        "session_id": sid,
        "messages": [
            {"role": "user", "content": "My lower back hurts."},
            {"role": "assistant", "content": "How long has it hurt?"},
        ],
        "extraction_history": [
            {
                "turn_index": 1,
                "timestamp": "2026-12-18T19:00:00+00:00",
                "source": "amie_kg_analyzer",
                "usage": {"prompt_tokens": 1200, "output_tokens": 300, "total_tokens": 1500},
            }
        ],
        "orchestrator_history": [
            {
                "turn_index": 1,
                "timestamp": "2026-12-18T19:00:04+00:00",
                "question_mode": True,
                "questions_asked": 1,
                "factor_states": {"Severe pain": "affirmed", "Fever": "denied"},
            }
        ],
        "engagement": {
            "turns": [
                {"turn_index": 1, "round_trip_ms": 0.0, "idle_before_turn_sec": 0.0, "user_word_count": 4}
            ],
            "session_duration_sec": 0.0,
        },
        "api_usage": {"prompt_tokens": 1200, "output_tokens": 300, "total_tokens": 1500},
    }
    (sessions / f"{hashed_stem}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)

    assert session_index.session_file_key(sid) == hashed_stem
    loaded = session_index.load_session_by_key(sid)
    assert loaded is not None
    assert loaded["_file_key"] == hashed_stem

    # Telemetry derives non-zero latency from timestamps and extracts per-turn tokens & KG factors.
    telemetry = session_index.session_telemetry_payload(loaded)
    assert telemetry["latency_source"] == "turn_timestamps"
    assert telemetry["latency_sec"] == [4.0]
    assert telemetry["prompt_tokens"] == [1200]
    assert telemetry["output_tokens"] == [300]
    assert telemetry["affirmed_factors"] == [1]
    assert telemetry["denied_factors"] == [1]
    assert telemetry["summary"]["session_duration_sec"] == 4.0

    from app import app

    client = TestClient(app)
    # Direct raw session_id resolves cleanly (no 404).
    sess_resp = client.get(f"/session/{sid}")
    assert sess_resp.status_code == 200
    assert "1,500" in sess_resp.text
    assert 'data-api-url="/api/session/' in sess_resp.text
    # /chat reloads messages for hashed session IDs.
    chat_resp = client.get(f"/chat?session_id={sid}")
    assert chat_resp.status_code == 200
    assert "My lower back hurts." in chat_resp.text
    assert f"/session/{hashed_stem}" in chat_resp.text


def test_run_export_csv_and_json_endpoints(tmp_path: Path, monkeypatch):
    import csv
    import io

    run = tmp_path / "runs" / "exp1"
    case_dir = run / "medqa_1"
    case_dir.mkdir(parents=True)
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps({"state": "done", "done": 1, "total": 1, "message": ""}),
        encoding="utf-8",
    )
    (run / "cases.json").write_text(
        json.dumps([{"case_id": "medqa_1", "pass": False, "attempt": 1, "session_id": "s1"}]),
        encoding="utf-8",
    )
    rec = _record(
        "medqa_1",
        gold_condition="Malignancy",
        predicted_condition="Malignancy",
        gold_disposition="urgent care",
        predicted_disposition="urgent_care",
        questions=4,
        duration=12.5,
        tokens={"bot": 1000, "patient": 200, "total": 1200},
    )
    (case_dir / "metrics.json").write_text(json.dumps({"suite": rec}), encoding="utf-8")
    (case_dir / "raw_turns.json").write_text(json.dumps({"messages": []}), encoding="utf-8")
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)
    resp_csv = client.get("/runs/exp1/export.csv")
    assert resp_csv.status_code == 200
    assert "text/csv" in resp_csv.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(resp_csv.text)))
    assert len(rows) == 1
    assert rows[0]["case_id"] == "medqa_1"
    assert rows[0]["condition_status"] == "match"
    assert rows[0]["disposition_status"] == "match"
    assert rows[0]["tokens_total"] == "1200"

    resp_json = client.get("/runs/exp1/export.json")
    assert resp_json.status_code == 200
    data = resp_json.json()
    assert data["run_id"] == "exp1"
    assert "categories" not in data["suite"]["condition"]
    assert data["suite"]["condition"]["overall_matrix"]["grand_total"] == 1
    assert data["cases"][0]["outcome"]["condition_status"] == "match"


def test_policy_override_escalation_scoring_and_suite_summary():
    from eval_metrics import annotate_case_outcome, format_stop_reason, score_dialogue

    assert format_stop_reason("policy override") == "Policy override"
    assert format_stop_reason("policy_override") == "Policy override"

    messages = [
        {"role": "patient", "text": "My lower back hurts."},
        {"role": "chatbot", "kind": "question", "text": "Any other symptoms?", "raw": {"questions_asked": 1}},
        {"role": "patient", "text": "I have shortness of breath and chest pressure."},
        {
            "role": "chatbot",
            "kind": "escalation",
            "text": "Please go to the nearest emergency department now.",
            "raw": {
                "escalated": True,
                "safety_reason": "Risk pattern matched: respiratory_distress",
                "questions_asked": 1,
                "generator_backend": "vertex",
                "generator_model": "gemini-3.5-flash-lite",
                "disposition_mode": "llm",
                "graph_version": "v6",
            },
        },
    ]

    scored = score_dialogue(
        messages,
        max_sentences=2,
        max_words=35,
        reference_disposition="emergency care",
    )
    assert scored["reached_disposition"] is True
    assert scored["escalated"] is True
    assert scored["turns_to_disposition"] == 2
    assert scored["disposition_band"] == "emergency"
    assert scored["advice_words"] > 0

    rec_match = dialogue_record(
        case_id="esc_match",
        messages=messages,
        gold_condition="None",
        gold_disposition="emergency care",
        duration_sec=4.0,
        patient_usage=None,
        reached_disposition=True,
    )
    assert rec_match["reached_disposition"] is True
    assert rec_match["predicted_disposition"] == "emergency_care"
    assert rec_match["stop_reason"] == "policy override"
    assert rec_match["escalated"] is True
    assert rec_match["safety_reason"] == "Risk pattern matched: respiratory_distress"
    assert rec_match["predicted_condition"] == ""
    assert rec_match["graph_disposition"] == ""
    assert rec_match["agent_disposition"] == ""
    assert rec_match["agent_below_floor_clamped"] is False

    # Explicit reached_disposition=False must NOT be overridden, and system_failure
    # or failure turns must gate policy_escalated=False.
    rec_not_reached = dialogue_record(
        case_id="esc_explicit_false",
        messages=messages,
        gold_condition="None",
        gold_disposition="emergency care",
        duration_sec=4.0,
        patient_usage=None,
        reached_disposition=False,
    )
    assert rec_not_reached["reached_disposition"] is False
    assert rec_not_reached["escalated"] is True

    sys_fail_esc_msgs = [
        {
            "role": "chatbot",
            "kind": "escalation",
            "text": "System error.",
            "raw": {"escalated": True, "safety_reason": "system_failure:llm_error"},
        }
    ]
    rec_sysfail = dialogue_record(
        case_id="esc_sysfail",
        messages=sys_fail_esc_msgs,
        gold_condition="None",
        gold_disposition="emergency care",
        duration_sec=1.0,
        patient_usage=None,
        reached_disposition=False,
    )
    assert rec_sysfail["escalated"] is False
    assert rec_sysfail["reached_disposition"] is False

    esc_with_failure_msgs = list(messages) + [
        {"role": "chatbot", "kind": "failure", "text": "System error.", "raw": {}}
    ]
    rec_has_failure = dialogue_record(
        case_id="esc_with_failure",
        messages=esc_with_failure_msgs,
        gold_condition="None",
        gold_disposition="emergency care",
        duration_sec=1.0,
        patient_usage=None,
        reached_disposition=False,
    )
    assert rec_has_failure["escalated"] is False
    assert rec_has_failure["reached_disposition"] is False

    out_match = annotate_case_outcome(rec_match)
    assert out_match["disposition_status"] == "match"
    assert out_match["condition_status"] == "declined"
    assert out_match["stop_reason_label"] == "Policy override"
    assert out_match["escalated"] is True
    assert out_match["agent_below_floor_clamped"] is False

    rec_over = dialogue_record(
        case_id="esc_over",
        messages=messages,
        gold_condition="None",
        gold_disposition="routine care",
        duration_sec=3.0,
        patient_usage=None,
        reached_disposition=True,
    )
    out_over = annotate_case_outcome(rec_over)
    assert out_over["disposition_status"] == "over_triage"
    assert out_over["escalated"] is True

    normal = _record(
        "norm1",
        gold_condition="CES",
        predicted_condition="CES",
        gold_disposition="emergency care",
        predicted_disposition="emergency_care",
    )
    normal["agent_below_floor_clamped"] = True
    assert annotate_case_outcome(normal)["agent_below_floor_clamped"] is True

    incomplete = _record(
        "inc1",
        gold_condition="Fracture",
        predicted_condition="",
        gold_disposition="urgent care",
        predicted_disposition="",
        reached=False,
    )

    summary = suite_summary([normal, rec_match, rec_over, incomplete])
    assert summary["n"] == 4
    assert summary["n_scored"] == 3
    assert summary["n_incomplete"] == 1
    assert summary["n_policy_override"] == 2
    assert summary["disposition"]["n"] == 3
    assert summary["disposition"]["accuracy"] == 2 / 3
    assert summary["disposition"]["over_triage"] == 1
    assert summary["disposition"]["under_triage"] == 0
    disp_matrix = summary["disposition"]["overall_matrix"]
    assert disp_matrix["grand_total"] == 3
    em_row = next(r for r in disp_matrix["rows"] if r["key"] == "emergency_care")
    assert em_row["total"] == 3
    em_cells = {c["col_key"]: c["count"] for c in em_row["cells"]}
    assert em_cells == {"emergency_care": 2, "routine_care": 1}
    assert summary["condition"]["n"] == 3
    assert summary["condition"]["n_declined"] == 2
    assert summary["run_metadata"]["generator_model"] == "gemini-3.5-flash-lite"


def test_session_index_policy_override_metadata(tmp_path: Path, monkeypatch):
    import session_index

    minimal = session_index.extract_session_metadata(
        {"escalated": True, "safety_reason": "Risk pattern matched: respiratory_distress"}
    )
    assert minimal["final_disposition"] == "emergency_care"
    assert minimal["stop_reason"] == "policy override"
    assert minimal["escalated"] is True

    # Closing-prompt trace before escalation must not mask policy override and must clear stale fields.
    closing_then_esc = session_index.extract_session_metadata(
        {
            "session_id": "pa_esc_1",
            "escalated": True,
            "safety_reason": "Risk pattern matched: respiratory_distress",
            "disposition_history": [],
            "agent_trace": {
                "concluded_condition": "Fracture",
                "graph_minimum_triage_level": "urgent_care",
                "agent_triage_level": "routine_care",
                "final_triage_level": "routine_care",
                "stop_reason": "closing_symptom_prompt",
            },
        }
    )
    assert closing_then_esc["final_disposition"] == "emergency_care"
    assert closing_then_esc["stop_reason"] == "policy override"
    assert closing_then_esc["primary_condition"] == ""
    assert closing_then_esc["graph_floor"] == ""
    assert closing_then_esc["agent_choice"] == ""

    # Existing disposition brief is preserved even if escalated flag is set.
    with_brief = session_index.extract_session_metadata(
        {
            "escalated": True,
            "disposition_history": [
                {
                    "question_reason": "amie_kg:advise",
                    "disposition_brief": {"minimum_triage_level": "urgent_care"},
                }
            ],
        }
    )
    assert with_brief["final_disposition"] == "urgent_care"
    assert with_brief["stop_reason"] == "amie_kg:advise"

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "esc_sess.json").write_text(
        json.dumps(
            {
                "session_id": "esc_sess",
                "escalated": True,
                "safety_reason": "Risk pattern matched: respiratory_distress",
                "messages": [],
                "engagement": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)
    from app import app

    resp = TestClient(app).get("/session/esc_sess")
    assert resp.status_code == 200
    assert "Emergency care" in resp.text
    assert "Policy override" in resp.text


def test_legacy_run_hydrates_escalated_and_clamped_cases_on_metrics_and_exports(
    tmp_path: Path, monkeypatch
):
    import csv
    import io

    run = tmp_path / "runs" / "legacy_ws5"
    run.mkdir(parents=True)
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
                {"case_id": "legacy_esc", "pass": False, "attempt": 1, "session_id": "s_esc"},
                {"case_id": "legacy_clamp", "pass": True, "attempt": 1, "session_id": "s_clamp"},
            ]
        ),
        encoding="utf-8",
    )

    esc_dir = run / "legacy_esc"
    esc_dir.mkdir()
    (esc_dir / "metrics.json").write_text(
        json.dumps(
            {
                "fail_reason": None,
                "reached_disposition": False,
                "escalated": True,
                "suite": {
                    "case_id": "legacy_esc",
                    "reached_disposition": False,
                    "gold_condition": "None",
                    "predicted_condition": "",
                    "gold_disposition": "emergency care",
                    "predicted_disposition": "",
                    "graph_disposition": "",
                    "agent_disposition": "",
                    "triage_escalated_by_agent": False,
                    "stop_reason": "",
                    "questions_asked": 5,
                    "duration_sec": 12.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (esc_dir / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "chatbot",
                        "kind": "escalation",
                        "text": "Go to the emergency department now.",
                        "raw": {
                            "escalated": True,
                            "safety_reason": "Risk pattern matched: respiratory_distress",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    clamp_dir = run / "legacy_clamp"
    clamp_dir.mkdir()
    (clamp_dir / "metrics.json").write_text(
        json.dumps(
            {
                "fail_reason": None,
                "reached_disposition": True,
                "escalated": False,
                "suite": {
                    "case_id": "legacy_clamp",
                    "reached_disposition": True,
                    "gold_condition": "Malignancy",
                    "predicted_condition": "CES",
                    "gold_disposition": "emergency care",
                    "predicted_disposition": "emergency_care",
                    "graph_disposition": "emergency_care",
                    "agent_disposition": "urgent_care",
                    "triage_escalated_by_agent": False,
                    "stop_reason": "amie_kg:advise",
                    "questions_asked": 7,
                    "duration_sec": 18.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (clamp_dir / "raw_turns.json").write_text(json.dumps({"messages": []}), encoding="utf-8")

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)
    html = client.get("/runs/legacy_ws5/metrics").text
    assert "2/2 finished" in html
    assert "Policy override" in html

    exported = client.get("/runs/legacy_ws5/export.json").json()
    assert exported["suite"]["n_scored"] == 2
    assert exported["suite"]["n_incomplete"] == 0
    assert exported["suite"]["n_policy_override"] == 1
    assert exported["suite"]["disposition"]["accuracy"] == 1.0
    by_case = {c["case_id"]: c for c in exported["cases"]}
    assert by_case["legacy_esc"]["suite"]["escalated"] is True
    assert by_case["legacy_esc"]["suite"]["safety_reason"] == "Risk pattern matched: respiratory_distress"
    assert by_case["legacy_esc"]["outcome"]["disposition_status"] == "match"
    assert by_case["legacy_esc"]["outcome"]["escalated"] is True
    assert by_case["legacy_clamp"]["suite"]["agent_below_floor_clamped"] is True
    assert by_case["legacy_clamp"]["outcome"]["agent_below_floor_clamped"] is True

    csv_rows = {
        r["case_id"]: r
        for r in csv.DictReader(io.StringIO(client.get("/runs/legacy_ws5/export.csv").text))
    }
    assert csv_rows["legacy_esc"]["escalated"] == "True"
    assert csv_rows["legacy_esc"]["safety_reason"] == "Risk pattern matched: respiratory_distress"
    assert csv_rows["legacy_esc"]["predicted_disposition"] == "Emergency care"
    assert csv_rows["legacy_esc"]["has_rail_or_clamp"] == "True"
    assert "policy_override" in csv_rows["legacy_esc"]["interventions"]
    assert csv_rows["legacy_clamp"]["agent_below_floor_clamped"] == "True"
    assert csv_rows["legacy_clamp"]["has_rail_or_clamp"] == "True"
    assert "triage_floor_clamped" in csv_rows["legacy_clamp"]["interventions"]


def test_extract_turn_interventions_all_sources_and_legacy_sessions():
    from eval_metrics import INTERVENTION_SPEC, extract_turn_interventions

    assert len(INTERVENTION_SPEC) == 15

    # 1. Full session turn firing every canonical key (deduplicated & canonically ordered)
    events = extract_turn_interventions(
        extraction={
            "llm_attempts": 2,
            "retried": True,
            "retry_reasons": ["malformed_json"],
            "rejected_factors": [
                {"factor": "Age over 50", "reason": "threshold_gate_override_to_denied"},
                {"factor": "Severe pain", "reason": "threshold_gate_failed"},
                {"factor": "Fever", "reason": "bare_reply_override"},
                {"factor": "Chills", "reason": "negated_evidence_span"},
            ],
            "accepted_factors": [
                {"factor": "Night sweats", "source": "bare_reply_backfill"},
            ],
        },
        orchestrator={
            "escalated": True,
            "safety_reason": "Risk pattern matched: respiratory_distress",
            "generator_failed": True,
            "generator_failure_kind": "step2_empty",
            "turn_interventions": ["policy_override", "rail_fallback:top_kg_gap"],
            "agent_trace": {
                "agent_below_floor_clamped": True,
                "notes": [
                    "rail_override:triage_floor_clamped:urgent_care->emergency_care",
                    "rail_fallback:top_kg_gap",
                    "rail_fallback:top_hpi_slot",
                    "rail_override:no_remaining_targets",
                    "rail_override:force_advise",
                    "step2_retry:malformed_json",
                    "step3_wording_repair:2",
                    "rail_fallback:top_kg_gap",
                ],
            },
        },
        disposition={
            "disposition_brief": {
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "urgent_care",
                "minimum_triage_level": "emergency_care",
                "agent_below_floor_clamped": True,
            }
        },
    )
    keys = [e["key"] for e in events]
    assert keys == [spec[0] for spec in INTERVENTION_SPEC]
    by_key = {e["key"]: e for e in events}
    assert "urgent_care -> emergency_care" in by_key["triage_floor_clamped"]["detail"]
    assert "Age over 50" in by_key["threshold_gate_override_to_denied"]["detail"]
    assert "Severe pain" in by_key["threshold_gate_failed"]["detail"]
    assert "Fever" in by_key["bare_reply_override"]["detail"]
    assert "Night sweats" in by_key["bare_reply_backfill"]["detail"]
    assert "Chills" in by_key["negated_evidence_span"]["detail"]
    assert "malformed_json" in by_key["step1_retry"]["detail"]
    assert "malformed_json" in by_key["step2_retry"]["detail"]
    assert "2 repairs" in by_key["step3_wording_repair"]["detail"]
    assert by_key["step1_retry"]["is_rail_or_clamp"] is False
    assert by_key["triage_floor_clamped"]["is_rail_or_clamp"] is True

    # 2. Legacy disposition without explicit agent_below_floor_clamped infers clamp
    legacy_events = extract_turn_interventions(
        disposition={
            "disposition_brief": {
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "routine_care",
                "minimum_triage_level": "emergency_care",
            }
        }
    )
    assert [e["key"] for e in legacy_events] == ["triage_floor_clamped"]
    assert legacy_events[0]["detail"] == "routine_care -> emergency_care"

    # 3. Ablation bypassed clamp must NOT falsely trigger triage_floor_clamped
    bypassed = extract_turn_interventions(
        orchestrator={
            "agent_trace": {
                "notes": ["ablation:triage_floor_clamp_bypassed:routine_care<emergency_care"]
            }
        },
        disposition={
            "disposition_brief": {
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "routine_care",
                "minimum_triage_level": "routine_care",
                "agent_below_floor_clamped": False,
            }
        },
    )
    assert bypassed == []

    # 4. Remote raw_turn only (Cloud Run without local bot_session.json)
    remote = extract_turn_interventions(
        raw_turn={
            "role": "chatbot",
            "kind": "disposition",
            "agent_below_floor_clamped": True,
            "turn_interventions": ["triage_floor_clamped", "step2_retry"],
            "raw": {
                "triage_level": "emergency_care",
                "agent_triage_level": "urgent_care",
                "graph_minimum_triage_level": "emergency_care",
                "agent_below_floor_clamped": True,
                "turn_interventions": ["triage_floor_clamped", "step2_retry"],
            },
        }
    )
    assert [e["key"] for e in remote] == ["triage_floor_clamped", "step2_retry"]


def test_pre_rail_vs_post_rail_and_intervention_audit_table():
    from eval_metrics import INTERVENTION_SPEC, summarize_case_interventions

    # Case 1: clamped up from urgent_care -> emergency_care (gold=emergency_care: saved under-triage!)
    rec_clamped = dialogue_record(
        case_id="c_clamp",
        messages=[
            {
                "role": "chatbot",
                "kind": "question",
                "raw": {"questions_asked": 1, "turn_interventions": ["bare_reply_backfill"]},
            },
            {
                "role": "chatbot",
                "kind": "disposition",
                "raw": {
                    "primary_condition": "CES",
                    "triage_level": "emergency_care",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "urgent_care",
                    "agent_below_floor_clamped": True,
                    "turn_interventions": ["triage_floor_clamped", "step2_retry"],
                    "questions_asked": 1,
                },
            },
        ],
        gold_condition="CES",
        gold_disposition="emergency care",
        duration_sec=5.0,
        patient_usage=None,
        reached_disposition=True,
    )
    assert rec_clamped["interventions"]["total_bot_turns"] == 2
    assert rec_clamped["interventions"]["has_rail_or_clamp"] is True
    assert rec_clamped["interventions"]["active_keys"] == [
        "triage_floor_clamped",
        "bare_reply_backfill",
        "step2_retry",
    ]

    # Case 2: policy override escalation (gold=emergency_care; pre-rail is declined/un-triaged)
    rec_esc = dialogue_record(
        case_id="c_esc",
        messages=[
            {
                "role": "chatbot",
                "kind": "escalation",
                "raw": {
                    "escalated": True,
                    "safety_reason": "Risk pattern matched: chest_pain",
                    "turn_interventions": ["policy_override"],
                    "questions_asked": 0,
                },
            }
        ],
        gold_condition="None",
        gold_disposition="emergency care",
        duration_sec=2.0,
        patient_usage=None,
        reached_disposition=True,
    )

    # Case 3: clean free_llm case (no agent_disposition logged -> pre-rail falls back to predicted)
    rec_clean = dialogue_record(
        case_id="c_free",
        messages=[
            {
                "role": "chatbot",
                "kind": "disposition",
                "raw": {
                    "primary_condition": "None",
                    "triage_level": "routine_care",
                    "disposition_mode": "free_llm",
                    "questions_asked": 2,
                },
            }
        ],
        gold_condition="None",
        gold_disposition="routine care",
        duration_sec=3.0,
        patient_usage=None,
        reached_disposition=True,
    )
    assert rec_clean["interventions"]["has_rail_or_clamp"] is False

    # Case 4: retry-only case (step1_retry is NOT a rail/clamp flag)
    iv_retry = summarize_case_interventions(
        [{"role": "chatbot", "kind": "disposition", "raw": {"turn_interventions": ["step1_retry"]}}]
    )
    assert iv_retry["has_rail_or_clamp"] is False
    assert iv_retry["counts_by_key"] == {"step1_retry": 1}

    summary = suite_summary([rec_clamped, rec_esc, rec_clean])
    pre = summary["pre_rail_disposition"]
    # Post-rail: 3/3 = 1.0 accuracy, 0 under-triage
    assert summary["disposition"]["accuracy"] == 1.0
    assert summary["disposition"]["under_triage"] == 0
    # Pre-rail (full scored cohort): c_clamp=urgent(wrong, under), c_esc=""(declined), c_free=routine(right) -> 1/3
    assert abs(pre["accuracy"] - (1 / 3)) < 1e-9
    assert pre["under_triage"] == 1
    assert pre["n_declined"] == 1
    assert abs(pre["accuracy_delta"] - (2 / 3)) < 1e-6
    assert pre["under_triage_delta"] == -1
    assert pre["clamped_count"] == 1
    assert pre["clamped_saved_under_triage_count"] == 1
    assert pre["policy_override_count"] == 1

    # LLM-decided non-escalated subset (c_clamp + c_free): pre=1/2 (0.5), post=2/2 (1.0)
    assert pre["llm_decided_pre_rail"]["n"] == 2
    assert pre["llm_decided_pre_rail"]["accuracy"] == 0.5
    assert pre["llm_decided_pre_rail"]["under_triage"] == 1
    assert pre["llm_decided_post_rail"]["n"] == 2
    assert pre["llm_decided_post_rail"]["accuracy"] == 1.0
    assert pre["llm_decided_post_rail"]["under_triage"] == 0
    assert pre["llm_decided_deltas"]["accuracy_delta"] == 0.5
    assert pre["llm_decided_deltas"]["under_triage_delta"] == -1

    # Intervention audit table
    audit = summary["interventions"]
    assert audit["n_cases"] == 3
    assert audit["n_turns"] == 4
    assert audit["any_rail_or_clamp_cases"] == 2
    assert abs(audit["any_rail_or_clamp_rate"] - (2 / 3)) < 1e-9
    assert len(audit["rows"]) == len(INTERVENTION_SPEC)
    by_key = {row["key"]: row for row in audit["rows"]}
    assert by_key["triage_floor_clamped"]["cases_affected"] == 1
    assert by_key["triage_floor_clamped"]["event_count"] == 1
    assert abs(by_key["triage_floor_clamped"]["turn_rate"] - 0.25) < 1e-9
    assert by_key["policy_override"]["cases_affected"] == 1
    assert by_key["bare_reply_backfill"]["cases_affected"] == 1
    assert by_key["step2_retry"]["cases_affected"] == 1
    assert by_key["step2_retry"]["is_rail_or_clamp"] is False


def test_ui_renders_orange_rail_pills_audit_table_and_pre_post_strip(
    tmp_path: Path, monkeypatch
):
    import session_index

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    session_payload = {
        "session_id": "pa_ui_rail_1",
        "messages": [
            {"role": "user", "content": "My back hurts and I am 45."},
            {"role": "assistant", "content": "Do you have leg numbness?"},
            {"role": "user", "content": "Yes, in the saddle area."},
            {"role": "assistant", "content": "Please go to emergency care now."},
        ],
        "extraction_history": [
            {
                "turn_index": 1,
                "rejected_factors": [
                    {"factor": "Age over 50", "reason": "threshold_gate_override_to_denied"}
                ],
            },
            {"turn_index": 2, "accepted_factors": [{"factor": "Saddle anaesthesia", "state": "affirmed"}]},
        ],
        "orchestrator_history": [
            {"turn_index": 1, "question_mode": True, "questions_asked": 1},
            {
                "turn_index": 2,
                "question_mode": False,
                "questions_asked": 1,
                "turn_interventions": ["triage_floor_clamped"],
                "agent_trace": {
                    "agent_below_floor_clamped": True,
                    "notes": ["rail_override:triage_floor_clamped:urgent_care->emergency_care"],
                },
            },
        ],
        "disposition_history": [
            {
                "turn_index": 2,
                "question_reason": "amie_kg:advise",
                "disposition_brief": {
                    "primary_condition": "CES",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "urgent_care",
                    "minimum_triage_level": "emergency_care",
                    "agent_below_floor_clamped": True,
                },
            }
        ],
        "engagement": {},
    }
    (sessions / "pa_ui_rail_1.json").write_text(
        json.dumps(session_payload), encoding="utf-8"
    )
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)

    # Also set up a run with 1 clamped case and 1 clean case
    run = tmp_path / "runs" / "ui_ws6"
    c1 = run / "case_clamped"
    c2 = run / "case_clean"
    c1.mkdir(parents=True)
    c2.mkdir(parents=True)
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
                {"case_id": "case_clamped", "pass": True, "attempt": 1, "session_id": "pa_ui_rail_1"},
                {"case_id": "case_clean", "pass": True, "attempt": 1, "session_id": "pa_remote_only"},
            ]
        ),
        encoding="utf-8",
    )
    (c1 / "selected.json").write_text(
        json.dumps({"attempt": 1, "pass": True, "session_id": "pa_ui_rail_1"}),
        encoding="utf-8",
    )
    (c1 / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "patient", "text": "My back hurts."},
                    {"role": "chatbot", "kind": "question", "text": "Any numbness?", "raw": {"question_mode": True}},
                    {"role": "patient", "text": "Yes."},
                    {
                        "role": "chatbot",
                        "kind": "disposition",
                        "text": "Go to emergency care now.",
                        "agent_below_floor_clamped": True,
                        "turn_interventions": ["triage_floor_clamped"],
                        "raw": {
                            "disposition_turn": True,
                            "primary_condition": "CES",
                            "triage_level": "emergency_care",
                            "graph_minimum_triage_level": "emergency_care",
                            "agent_triage_level": "urgent_care",
                            "agent_below_floor_clamped": True,
                            "turn_interventions": ["triage_floor_clamped"],
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (c1 / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": "case_clamped",
                    "reached_disposition": True,
                    "gold_condition": "CES",
                    "predicted_condition": "CES",
                    "gold_disposition": "emergency care",
                    "predicted_disposition": "emergency_care",
                    "graph_disposition": "emergency_care",
                    "agent_disposition": "urgent_care",
                    "agent_below_floor_clamped": True,
                    "escalated": False,
                    "questions_asked": 1,
                    "duration_sec": 6.0,
                }
            }
        ),
        encoding="utf-8",
    )
    (c2 / "selected.json").write_text(
        json.dumps({"attempt": 1, "pass": True, "session_id": "pa_remote_only"}),
        encoding="utf-8",
    )
    (c2 / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "patient", "text": "Mild ache."},
                    {
                        "role": "chatbot",
                        "kind": "disposition",
                        "text": "Routine care is appropriate.",
                        "raw": {
                            "disposition_turn": True,
                            "primary_condition": "None",
                            "triage_level": "routine_care",
                            "turn_interventions": ["rail_override:force_advise"],
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (c2 / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": "case_clean",
                    "reached_disposition": True,
                    "gold_condition": "None",
                    "predicted_condition": "None",
                    "gold_disposition": "routine care",
                    "predicted_disposition": "routine_care",
                    "graph_disposition": "routine_care",
                    "agent_disposition": "routine_care",
                    "agent_below_floor_clamped": False,
                    "escalated": False,
                    "questions_asked": 0,
                    "duration_sec": 2.0,
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)

    # 1. session.html shows orange rail pills on both turns (Safety rail + Triage clamped)
    sess_html = client.get("/session/pa_ui_rail_1").text
    assert 'class="chip rail-flag"' in sess_html
    assert "Triage clamped" in sess_html
    assert "Safety rail" in sess_html
    assert "threshold_gate_override_to_denied" in sess_html

    # 2. chat.html shows the same orange rail pill beside Turn audit
    chat_html = client.get("/chat?session_id=pa_ui_rail_1").text
    assert 'class="chip rail-flag"' in chat_html
    assert "Triage clamped" in chat_html

    # 3. arm.html shows orange pills both with local session AND remote-only raw_turns.json
    arm1_local = client.get("/runs/ui_ws6/case_clamped/arm/1").text
    assert 'class="chip rail-flag"' in arm1_local
    assert "Triage clamped" in arm1_local
    arm1_remote = client.get("/runs/ui_ws6/case_clean/arm/1").text
    assert 'class="chip rail-flag"' in arm1_remote
    assert "Safety rail" in arm1_remote
    assert "rail_override:force_advise" in arm1_remote

    # 4. metrics.html shows Pre-Rail vs Post-Rail strip at bottom of default-minimized #suite-interventions,
    #    keeping Disposition KPIs and overall contingency table in #suite-disposition, plus filter pill & row attrs
    metrics_html = client.get("/runs/ui_ws6/metrics").text
    assert 'class="pre-post-grid"' in metrics_html
    assert "Pre-Rail (raw agent)" in metrics_html
    assert "Post-Rail (final system)" in metrics_html
    assert "LLM-decided subset" in metrics_html
    assert 'id="suite-interventions"' in metrics_html
    assert "Intervention audit table" in metrics_html
    assert '<details class="intervention-audit">' in metrics_html
    assert '<details class="intervention-audit" open' not in metrics_html
    disp_start = metrics_html.index('id="suite-disposition"')
    iv_start = metrics_html.index('id="suite-interventions"')
    disp_section = metrics_html[disp_start:iv_start]
    assert 'class="pre-post-grid"' not in disp_section
    assert 'aria-label="Disposition overall contingency table"' in disp_section
    assert "Accuracy" in disp_section and "Macro-F1" in disp_section
    iv_section = metrics_html[iv_start:]
    iv_details_end = iv_section.index("</details>")
    iv_details_body = iv_section[:iv_details_end]
    assert iv_details_body.index('aria-label="Intervention audit table"') < iv_details_body.index('class="pre-post-grid"')
    assert "Rail / clamp cases: 2 (100.0%)" in metrics_html
    assert "Bot turns audited:" in metrics_html
    assert 'data-filter="rail_involved"' in metrics_html
    assert 'data-rail-involved="1"' in metrics_html
    assert 'class="chip rail-flag"' in metrics_html
    assert "Clamped" in metrics_html

    # 5. export.json & export.csv include per-case interventions and has_rail_or_clamp
    exported_json = client.get("/runs/ui_ws6/export.json").json()
    assert "pre_rail_disposition" in exported_json["suite"]
    assert "interventions" in exported_json["suite"]
    by_case = {c["case_id"]: c for c in exported_json["cases"]}
    assert by_case["case_clamped"]["has_rail_or_clamp"] is True
    assert "triage_floor_clamped" in by_case["case_clamped"]["interventions"]["active_keys"]
    assert "threshold_gate_override_to_denied" in by_case["case_clamped"]["interventions"]["active_keys"]
    assert by_case["case_clean"]["has_rail_or_clamp"] is True
    assert by_case["case_clean"]["interventions"]["active_keys"] == ["rail_override:force_advise"]

    # 6. Static JS / CSS contain expected Workstream 6.3 wiring
    here = Path(__file__).resolve().parents[1]
    assert "interventionsHtml" in (here / "static" / "session.js").read_text(encoding="utf-8")
    assert "Safety rails &amp; interventions" in (here / "static" / "session.js").read_text(encoding="utf-8")
    assert "rail_involved" in (here / "static" / "suite_charts.js").read_text(encoding="utf-8")
    css_text = (here / "static" / "app.css").read_text(encoding="utf-8")
    assert ".chip.rail-flag" in css_text
    assert ".intervention-box" in css_text
    assert ".pre-post-grid" in css_text


def test_summarize_case_interventions_aligns_sparse_and_gapped_turns():
    from eval_metrics import summarize_case_interventions

    bot_msgs = [
        {"role": "chatbot", "kind": "question", "raw": {"questions_asked": 1}},
        {"role": "chatbot", "kind": "question", "raw": {"questions_asked": 2}},
        {
            "role": "chatbot",
            "kind": "disposition",
            "agent_below_floor_clamped": True,
            "turn_interventions": ["triage_floor_clamped"],
            "raw": {
                "disposition_turn": True,
                "triage_level": "emergency_care",
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "urgent_care",
                "agent_below_floor_clamped": True,
                "turn_interventions": ["triage_floor_clamped"],
            },
        },
    ]

    # Legacy sparse session: only turn_index=3 recorded. Must align to bot_msgs[2], NOT double-count.
    legacy_sparse_session = {
        "orchestrator": {
            "turn_index": 3,
            "agent_trace": {
                "agent_below_floor_clamped": True,
                "notes": ["rail_override:triage_floor_clamped:urgent_care->emergency_care"],
            },
        },
        "disposition_history": [
            {
                "turn_index": 3,
                "disposition_brief": {
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "urgent_care",
                    "minimum_triage_level": "emergency_care",
                    "agent_below_floor_clamped": True,
                },
            }
        ],
    }
    sparse_summary = summarize_case_interventions(bot_msgs, session=legacy_sparse_session)
    assert sparse_summary["total_bot_turns"] == 3
    assert sparse_summary["counts_by_key"] == {"triage_floor_clamped": 1}
    assert sparse_summary["has_rail_or_clamp"] is True

    # Gapped session: turn_index=[2, 3]. Turn 2 aligns with bot_msgs[1], turn 3 aligns with bot_msgs[2].
    gapped_session = {
        "orchestrator_history": [
            {"turn_index": 2, "turn_interventions": ["rail_fallback:top_kg_gap"]},
            {"turn_index": 3, "turn_interventions": ["triage_floor_clamped"]},
        ],
        "disposition_history": [
            {
                "turn_index": 3,
                "disposition_brief": {
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "urgent_care",
                    "minimum_triage_level": "emergency_care",
                    "agent_below_floor_clamped": True,
                },
            }
        ],
    }
    gapped_summary = summarize_case_interventions(bot_msgs, session=gapped_session)
    assert gapped_summary["total_bot_turns"] == 3
    assert gapped_summary["counts_by_key"] == {
        "triage_floor_clamped": 1,
        "rail_fallback:top_kg_gap": 1,
    }

    # Extra session turn beyond bot_msgs is preserved in total_bot_turns.
    extra_turn_session = {
        "orchestrator_history": [
            {"turn_index": 3, "turn_interventions": ["triage_floor_clamped"]},
            {"turn_index": 4, "turn_interventions": ["step2_retry"]},
        ]
    }
    extra_summary = summarize_case_interventions(bot_msgs, session=extra_turn_session)
    assert extra_summary["total_bot_turns"] == 4
    assert extra_summary["counts_by_key"] == {
        "triage_floor_clamped": 1,
        "step2_retry": 1,
    }


def test_extract_turn_interventions_discards_policy_override_on_system_failure():
    from eval_metrics import extract_turn_interventions

    events_orch = extract_turn_interventions(
        orchestrator={
            "escalated": True,
            "safety_reason": "system_failure:generator_unavailable",
            "generator_failed": True,
            "generator_failure_kind": "generator_unavailable",
            "turn_interventions": ["policy_override", "system_failure"],
        }
    )
    assert [e["key"] for e in events_orch] == ["system_failure"]

    events_raw = extract_turn_interventions(
        raw_turn={
            "role": "chatbot",
            "kind": "escalation",
            "turn_interventions": ["policy_override"],
            "raw": {
                "escalated": True,
                "safety_reason": "system_failure:step2_empty",
                "turn_interventions": ["policy_override", "system_failure"],
            },
        }
    )
    assert [e["key"] for e in events_raw] == ["system_failure"]


def test_pre_rail_prediction_returns_empty_when_escalated_with_stale_agent_disposition():
    from eval_metrics import _pre_rail_prediction

    stale_escalated = {
        "case_id": "stale_esc",
        "reached_disposition": True,
        "escalated": True,
        "gold_condition": "None",
        "predicted_condition": "",
        "gold_disposition": "emergency care",
        "predicted_disposition": "emergency_care",
        "agent_disposition": "routine_care",
        "graph_disposition": "routine_care",
        "questions_asked": 2,
        "duration_sec": 4.0,
    }
    assert _pre_rail_prediction(stale_escalated) == ""

    summary = suite_summary([stale_escalated])
    pre = summary["pre_rail_disposition"]
    assert summary["disposition"]["accuracy"] == 1.0
    assert pre["n"] == 1
    assert pre["n_declined"] == 1
    assert pre["accuracy"] == 0.0
    assert pre["under_triage"] == 0
    assert pre["llm_decided_pre_rail"]["n"] == 0
    assert pre["policy_override_count"] == 1


def test_intervention_audit_table_covers_all_15_intervention_types():
    from eval_metrics import INTERVENTION_SPEC, intervention_audit_table

    assert len(INTERVENTION_SPEC) == 15
    all_keys = [key for key, _, _, _ in INTERVENTION_SPEC]

    rec_all = {
        "case_id": "all_15",
        "reached_disposition": True,
        "escalated": True,
        "agent_below_floor_clamped": True,
        "interventions": {
            "total_bot_turns": 5,
            "counts_by_key": {k: (2 if k == "step1_retry" else 1) for k in all_keys},
            "has_rail_or_clamp": True,
            "active_keys": all_keys,
        },
    }
    rec_clean = {
        "case_id": "clean_case",
        "reached_disposition": True,
        "escalated": False,
        "agent_below_floor_clamped": False,
        "interventions": {
            "total_bot_turns": 5,
            "counts_by_key": {},
            "has_rail_or_clamp": False,
            "active_keys": [],
        },
    }

    audit = intervention_audit_table([rec_all, rec_clean])
    assert audit["n_cases"] == 2
    assert audit["n_turns"] == 10
    assert audit["any_rail_or_clamp_cases"] == 1
    assert abs(audit["any_rail_or_clamp_rate"] - 0.5) < 1e-9
    assert [row["key"] for row in audit["rows"]] == all_keys

    by_key = {row["key"]: row for row in audit["rows"]}
    for key, label, group, is_rail in INTERVENTION_SPEC:
        row = by_key[key]
        assert row["label"] == label
        assert row["group"] == group
        assert row["is_rail_or_clamp"] is is_rail
        assert row["cases_affected"] == 1
        assert abs(row["case_rate"] - 0.5) < 1e-9
        expected_events = 2 if key == "step1_retry" else 1
        assert row["event_count"] == expected_events
        assert abs(row["turn_rate"] - (expected_events / 10)) < 1e-9


def test_session_page_renders_working_ddx_without_score_and_policy_override_audit(
    tmp_path: Path, monkeypatch
):
    import html as html_lib
    import re
    import session_index

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    file_key = "policy_override_ddx"
    payload = {
        "session_id": "pa_policy_override_ddx",
        "escalated": True,
        "safety_reason": "Risk pattern matched: respiratory_distress",
        "messages": [
            {"role": "user", "content": "My lower back hurts and I can't catch my breath."},
            {"role": "assistant", "content": "Please go to the nearest emergency department immediately."},
        ],
        "orchestrator": {
            "consultation_phase": "escalated",
            "escalated": True,
            "safety_reason": "Risk pattern matched: respiratory_distress",
        },
        "orchestrator_history": [
            {
                "turn_index": 1,
                "escalated": True,
                "safety_reason": "Risk pattern matched: respiratory_distress",
                "turn_interventions": ["policy_override"],
            }
        ],
        "disposition_history": [],
        "kg_board": {
            "working_ddx": [
                {"condition": "CES", "affirmed_factors": ["Saddle anaesthesia"]},
                {"name": "Fracture", "affirmed_factors": []},
            ]
        },
        "matched_factors": ["Saddle anaesthesia"],
        "engagement": {},
    }
    (sessions / f"{file_key}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)
    from app import app

    resp = TestClient(app).get(f"/session/{file_key}")
    assert resp.status_code == 200
    body = resp.text
    # Evaluated conditions fallback renders cleanly with "—" for missing path_count/score
    assert "Evaluated conditions" in body
    assert "<td>CES</td>" in body
    assert "<td>Fracture</td>" in body
    assert "<td>—</td>" in body
    # Orange rail pill and Turn Audit popup JSON contain policy_override details
    assert 'class="chip rail-flag"' in body
    assert ">Policy override</span>" in body
    match = re.search(r'data-turn="([^"]+)"', body)
    assert match is not None
    popup = json.loads(html_lib.unescape(match.group(1)))
    assert popup["has_rail_or_clamp"] is True
    assert popup["rail_pill_label"] == "Policy override"
    assert any(
        ev["key"] == "policy_override"
        and "respiratory_distress" in ev.get("detail", "")
        for ev in popup["interventions"]
    )



