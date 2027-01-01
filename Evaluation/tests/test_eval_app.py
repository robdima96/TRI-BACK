"""Runner, render, preflight, metrics round-trip, and hover-scroll checks."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_config import config_from_mapping
from eval_render import standalone_html, view_turns, write_arm_files
from eval_runner import (
    DialogueConfig,
    SequenceClient,
    preflight,
    run_attempt,
)
from eval_metrics import score_dialogue

_HAS_PATIENT_AGENT = (HERE / "patient_agent" / "lib" / "patient.py").is_file()
_HAS_VALIDATED_CSV = (HERE / "osce_cards_validated_cases.csv").is_file()
_HAS_CARDS_DIR = (HERE / "cards").is_dir() and any((HERE / "cards").glob("*.json"))
_REQUIRES_PATIENT_AGENT = pytest.mark.skipif(
    not _HAS_PATIENT_AGENT,
    reason="requires local Evaluation/patient_agent tree",
)
_REQUIRES_VALIDATED_LIVE = pytest.mark.skipif(
    not (_HAS_VALIDATED_CSV and _HAS_CARDS_DIR),
    reason="requires local Evaluation/osce_cards_validated_cases.csv and Evaluation/cards/",
)


def _card(case_id: str = "c1", *, stub: bool = False) -> dict:
    return {
        "case_id": case_id,
        "conversion": "stub_from_stem_needs_clinician_rewrite" if stub else "clinician",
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


def _advice_payload() -> dict:
    return {
        "session_id": "pa_secret_session",
        "response": (
            "Please arrange an in-person assessment soon. "
            "Several features in the history need a clinician to review. "
            "Bring prior imaging if available."
        ),
        "question_mode": False,
        "disposition_turn": True,
        "graph_traversal": {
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
                    "steps": [{"step": 1, "action": "match_factor", "factor": "Severe pain"}],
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
    }


def _messages() -> list[dict]:
    question = {
        "role": "chatbot",
        "text": "How long has this been going on?",
        "kind": "question",
        "raw": {
            "response": "How long has this been going on?",
            "question_mode": True,
            "session_id": "pa_secret_session",
        },
    }
    closing = {
        "role": "chatbot",
        "text": "Anything else?",
        "kind": "closing_prompt",
        "raw": {
            "response": "Anything else?",
            "question_mode": False,
            "closing_prompt": True,
            "session_id": "pa_secret_session",
        },
    }
    advice = _advice_payload()
    return [
        {"role": "patient", "text": "My lower back hurts."},
        question,
        {"role": "patient", "text": "Two days."},
        closing,
        {"role": "patient", "text": "No."},
        {"role": "chatbot", "text": advice["response"], "kind": "disposition", "raw": advice},
    ]


def test_preflight_rejects_empty_too_many_and_stub():
    cfg = _cfg()
    with pytest.raises(ValueError):
        preflight([], cfg)
    with pytest.raises(ValueError):
        preflight([_card(f"c{i}") for i in range(100)], cfg)
    with pytest.raises(ValueError):
        preflight([_card(stub=True)], cfg)
    preflight([_card(stub=True)], _cfg(allow_stub=True))
    preflight([_card()], cfg)


@_REQUIRES_PATIENT_AGENT
def test_loop_continues_through_closing_prompt_and_stops_on_disposition():
    payloads = [
        {"response": "How long?", "question_mode": True},
        {
            "response": "Anything else you have not mentioned?",
            "question_mode": False,
            "closing_prompt": True,
            "coverage_ready": True,
        },
        _advice_payload(),
    ]
    client = SequenceClient(payloads)
    result = run_attempt(_card(), _cfg(), client=client, prompt_text="Answer briefly.", attempt=1)
    kinds = [m.get("kind") for m in result["messages"] if m["role"] == "chatbot"]
    assert kinds == ["intro", "question", "closing_prompt", "disposition"]
    assert result["reached_disposition"] is True
    assert len(client.calls) == 3


@_REQUIRES_PATIENT_AGENT
def test_loop_stops_on_escalation_and_fails_on_stall():
    escalated = SequenceClient(
        [
            {
                "response": "Please go to the nearest emergency department now.",
                "question_mode": False,
                "escalated": True,
                "safety_reason": "Risk pattern matched: respiratory_distress",
            }
        ]
    )
    card = _card()
    card["Hidden"]["reference_disposition"] = "emergency care"
    stopped = run_attempt(card, _cfg(), client=escalated, prompt_text="Answer briefly.", attempt=1)
    assert stopped["messages"][-1]["kind"] == "escalation"
    assert stopped["reached_disposition"] is True
    assert stopped["metrics"]["reached_disposition"] is True
    assert stopped["metrics"]["escalated"] is True
    assert stopped["metrics"]["turns_to_disposition"] == 1
    assert stopped["metrics"]["advice_words"] > 0
    suite = stopped["metrics"]["suite"]
    assert suite["reached_disposition"] is True
    assert suite["predicted_disposition"] == "emergency_care"
    assert suite["stop_reason"] == "policy override"
    assert suite["escalated"] is True
    assert suite["safety_reason"] == "Risk pattern matched: respiratory_distress"
    assert suite["predicted_condition"] == ""
    assert suite["graph_disposition"] == ""
    assert suite["agent_disposition"] == ""
    assert suite["agent_below_floor_clamped"] is False
    assert len(escalated.calls) == 1

    stalled = SequenceClient(
        [{"response": "How long?", "question_mode": True} for _ in range(6)]
    )
    failed = run_attempt(
        _card(),
        _cfg(stall_repeat_limit=3),
        client=stalled,
        prompt_text="Answer briefly.",
        attempt=1,
    )
    assert failed["fail_reason"] == "stall"
    assert failed["reached_disposition"] is False


@_REQUIRES_PATIENT_AGENT
def test_bot_message_preserves_clamp_and_turn_interventions():
    interventions = [{"kind": "triage_floor_clamp", "from": "urgent_care", "to": "emergency_care"}]
    payload = {
        **_advice_payload(),
        "primary_condition": "CES",
        "triage_level": "emergency_care",
        "graph_minimum_triage_level": "emergency_care",
        "agent_triage_level": "urgent_care",
        "agent_below_floor_clamped": True,
        "turn_interventions": interventions,
    }
    result = run_attempt(
        _card(),
        _cfg(),
        client=SequenceClient([payload]),
        prompt_text="Answer briefly.",
        attempt=1,
    )
    bot_msg = result["messages"][-1]
    assert bot_msg["agent_below_floor_clamped"] is True
    assert bot_msg["turn_interventions"] == interventions
    assert bot_msg["raw"]["agent_below_floor_clamped"] is True
    assert bot_msg["raw"]["turn_interventions"] == interventions
    assert result["metrics"]["suite"]["agent_below_floor_clamped"] is True
    assert result["metrics"]["suite"]["escalated"] is False


def test_render_arms_and_download_hide_session_id(tmp_path: Path):
    messages = _messages()
    low = view_turns(messages, 1)
    med = view_turns(messages, 2)
    high = view_turns(messages, 3)
    assert [t["text"] for t in low if t["role"] == "patient"] == [
        t["text"] for t in high if t["role"] == "patient"
    ]
    advice_low = next(t for t in low if t["kind"] == "disposition")
    advice_med = next(t for t in med if t["kind"] == "disposition")
    assert "Bring prior imaging" not in advice_low["text"]
    assert "Bring prior imaging" in advice_med["text"]
    assert all(not t.get("reasoning") or t["kind"] == "disposition" for t in med)
    assert any(t.get("reasoning") for t in med if t["kind"] == "disposition")
    assert all(not t.get("has_graph") or t["kind"] != "question" for t in high)
    assert any(t.get("graph_json") for t in high if t["kind"] == "disposition")
    page = standalone_html(high, title="arm3_high", arm=3)
    assert "pa_secret_session" not in page
    assert "Patient" in page and "Chatbot" in page
    assert "Graph traversal (debug)" not in page
    assert 'class="traversal-debug"' in page
    assert '<link rel="stylesheet" href="tri_back_cytoscape.css" />' in page
    hashes = write_arm_files(tmp_path, messages)
    assert set(hashes) == {"arm1_low", "arm2_med", "arm3_high"}
    assert "pa_secret_session" not in (tmp_path / "arm1_low.html").read_text(encoding="utf-8")
    for asset_name in (
        "cytoscape-3.30.4.min.js",
        "tri_back_cytoscape.js",
        "tri_back_cytoscape.css",
        "graph_inline.js",
    ):
        assert (tmp_path / asset_name).is_file(), f"missing offline Arm 3 asset {asset_name}"


def test_metrics_round_trip_records_prompt_and_word_cap(tmp_path: Path, monkeypatch):
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps(_card()), encoding="utf-8")
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app

    client = TestClient(app, follow_redirects=False)
    created = client.post("/runs/new", data={"cards": str(card_path)})
    assert created.status_code == 303
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    prompt = "Edited persona prompt for this run only.\nPATIENT_ACTOR\n{json.dumps(Patient_Actor)}\n"
    again = client.post(
        f"/runs/{run_id}/again",
        data={"prompt": prompt, "reply_max_words": "22", "backend": "echo", "action": "again"},
    )
    assert again.status_code == 303
    saved = json.loads((tmp_path / "runs" / run_id / "config.json").read_text(encoding="utf-8"))
    assert saved["reply_max_words"] == 22
    assert (tmp_path / "runs" / run_id / "prompt.txt").read_text(encoding="utf-8") == prompt
    manifest = json.loads((tmp_path / "runs" / run_id / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config_hash"]
    assert manifest["prompt_hash"]


def test_running_metrics_page_shows_progress_and_run_time(tmp_path: Path, monkeypatch):
    import os

    import eval_runner

    run = tmp_path / "runs" / "run1"
    run.mkdir(parents=True)
    monkeypatch.setattr(eval_runner, "_active_run", run.resolve())
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "done": 0,
                "total": 1,
                "message": "",
                "created_at": "2026-11-12T23:00:00+00:00",
                "started_at": "2026-11-12T23:01:00+00:00",
                "owner_pid": os.getpid(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app
    from session_index import format_timestamp

    client = TestClient(app)
    page = client.get("/runs/run1/metrics")
    shown = format_timestamp("2026-11-12T23:01:00+00:00")
    assert page.status_code == 200
    assert "Dialogue in progress. This page refreshes until the transcript is ready." in page.text
    assert 'id="run-progress"' in page.text
    assert "Do not leave this page until the run is finished." in page.text
    assert shown in page.text
    status = client.get("/runs/run1/status")
    assert status.status_code == 200
    assert status.json()["state"] == "running"
    assert status.json()["total"] == 1
    runs = client.get("/runs")
    assert runs.status_code == 200
    assert shown in runs.text


def test_orphaned_run_stops_instead_of_polling_forever(tmp_path: Path, monkeypatch):
    run = tmp_path / "runs" / "dead"
    run.mkdir(parents=True)
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps({"state": "running", "done": 0, "total": 1, "message": "", "owner_pid": 999999}),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)
    status = client.get("/runs/dead/status")
    assert status.status_code == 200
    body = status.json()
    assert body["state"] == "error"
    assert "stopped before this run finished" in body["message"]
    page = client.get("/runs/dead/metrics")
    assert 'id="run-progress"' not in page.text


def test_new_run_shows_the_progress_bar_before_the_worker_continues(tmp_path: Path, monkeypatch):
    import threading

    import eval_runner

    hold = threading.Event()

    def worker(run_dir: Path, cards: list, cfg: object, prompt: str) -> None:
        hold.wait(5)

    run = tmp_path / "runs" / "live"
    run.mkdir(parents=True)
    (run / "card_paths.json").write_text("[]", encoding="utf-8")
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(
        json.dumps({"state": "idle", "done": 0, "total": 1, "message": ""}),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    assert eval_runner.run_in_background(worker, run, [("card", {})], None, "prompt")
    try:
        client = TestClient(app)
        page = client.get("/runs/live/metrics")
        assert page.status_code == 200
        assert "Dialogue in progress. This page refreshes until the transcript is ready." in page.text
        assert 'id="run-progress"' in page.text
        assert "Do not leave this page until the run is finished." in page.text
    finally:
        hold.set()
        for _ in range(50):
            if not eval_runner.run_is_busy():
                break
            threading.Event().wait(0.02)


def test_chat_turns_use_log_timestamps_when_messages_have_none():
    from session_index import build_chat_turns, format_timestamp

    turns = build_chat_turns(
        {
            "messages": [
                {"role": "user", "content": "My back hurts."},
                {"role": "assistant", "content": "How long has it hurt?"},
            ],
            "extraction_history": [
                {"turn_index": 1, "timestamp": "2026-11-12T23:07:25+00:00"},
            ],
            "orchestrator_history": [
                {"turn_index": 1, "timestamp": "2026-11-12T23:07:27+00:00"},
            ],
        }
    )
    assert len(turns) == 1
    assert turns[0]["user_timestamp"] == "2026-11-12T23:07:25+00:00"
    assert turns[0]["assistant_timestamp"] == "2026-11-12T23:07:27+00:00"
    assert format_timestamp(turns[0]["user_timestamp"])


def test_score_dialogue_counts_patient_turns():
    scored = score_dialogue(
        [{"role": "patient", "text": "My back hurts."}],
        max_sentences=2,
        max_words=35,
    )
    assert scored["patient_turns"] == 1


@pytest.mark.parametrize(
    ("text", "band"),
    [
        ("routine care", "routine"),
        ("urgent care", "urgent"),
        ("emergency care", "emergency"),
        ("This fits routine care. Get checked in person if bladder or bowel control changes.", "routine"),
        (
            "Based on what you have shared today, routine care is the best approach. Should you "
            "develop leg weakness, you should seek emergency medical attention right away.",
            "routine",
        ),
        (
            "I recommend that you visit an urgent care clinic today. If the pain becomes severe, "
            "go to the emergency department.",
            "urgent",
        ),
        (
            "Please arrange in-person assessment now. If symptoms are severe or getting worse, go "
            "to the emergency department or call emergency services.",
            "emergency",
        ),
        ("Please go to the emergency department now.", "emergency"),
        ("see a doctor this week", "other"),
        ("You can manage this safely at home.", "other"),
    ],
)
def test_disposition_band_reads_the_main_recommendation(text, band):
    from eval_metrics import disposition_band

    assert disposition_band(text) == band


def test_disposition_mode_strict_and_triage_profile_threading():
    assert DialogueConfig().disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "amie_kg"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "llm"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "LLM"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "bayesian"}).disposition_mode == "bayesian"
    assert config_from_mapping({"disposition_mode": "amie_llm"}).disposition_mode == "amie_llm"
    assert config_from_mapping({"disposition_mode": "AMIE_LLM"}).disposition_mode == "amie_llm"
    assert config_from_mapping({"disposition_mode": "free_llm"}).disposition_mode == "free_llm"
    assert config_from_mapping({"disposition_mode": "FREE_LLM"}).disposition_mode == "free_llm"
    # Legacy aliases no longer map to bayesian; unknown values fall back to canonical 'amie_kg'.
    assert config_from_mapping({"disposition_mode": "bn"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "probabilistic"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "agentic"}).disposition_mode == "amie_kg"
    cfg = config_from_mapping({"triage_profile_id": "knee"})
    assert cfg.triage_profile_id == "knee"
    assert DialogueConfig().triage_profile_id == "low_back"


def test_compact_turn_uses_plural_fields_and_drops_legacy_keys():
    from session_index import compact_turn_for_popup

    popup = compact_turn_for_popup(
        {
            "turn_index": 2,
            "extraction": {
                "source": "amie_kg_analyzer",
                "accepted_factors": [{"factor": "Fever", "state": "denied"}],
                "by_source": {"legacy": []},
                "llm_enrichment": {"summary_reason": "old"},
            },
            "orchestrator": {
                "consultation_phase": "intake",
                "disposition_mode": "llm",
                "question_mode": True,
                "asked_factors": ["Fever", "Weight loss"],
                "slots_being_asked": ["duration"],
                "questions_asked": 2,
            },
            "disposition": None,
            "engagement": None,
        }
    )
    assert "by_source" not in (popup["extraction"] or {})
    assert "llm_enrichment" not in (popup["extraction"] or {})
    assert popup["orchestrator"]["asked_factors"] == ["Fever", "Weight loss"]
    assert popup["orchestrator"]["slots_being_asked"] == ["duration"]
    assert "asked_factor" not in popup["orchestrator"]
    assert "slot_being_asked" not in popup["orchestrator"]
    assert "decide_thought" not in popup


def test_compact_turn_extracts_decide_thought_fallbacks_and_session_js_order():
    from session_index import compact_turn_for_popup

    # 1. Direct orchestrator.decide_thought wins
    direct = compact_turn_for_popup(
        {
            "turn_index": 1,
            "orchestrator": {
                "question_mode": True,
                "decide_thought": "Opening CES neighborhood to check saddle anesthesia.",
                "agent_trace": {"decide_thought": "Trace fallback"},
            },
        }
    )
    assert direct["decide_thought"] == "Opening CES neighborhood to check saddle anesthesia."

    # 2. Fallback to orchestrator.agent_trace.steps[status="decide"].thought
    from_steps = compact_turn_for_popup(
        {
            "turn_index": 2,
            "orchestrator": {
                "question_mode": True,
                "agent_trace": {
                    "steps": [
                        {"step": 1, "status": "analyze", "thought": "Step 1 thought"},
                        {"step": 2, "status": "decide", "thought": "Asking about fever and chills."},
                    ]
                },
            },
        }
    )
    assert from_steps["decide_thought"] == "Asking about fever and chills."

    # 3. Fallback to disposition.decide_thought
    from_disp = compact_turn_for_popup(
        {
            "turn_index": 3,
            "orchestrator": {"question_mode": False},
            "disposition": {
                "decide_thought": "Multiple AAA red flags warrant emergency evaluation.",
                "disposition_brief": {},
            },
        }
    )
    assert from_disp["decide_thought"] == "Multiple AAA red flags warrant emergency evaluation."

    # 4. Fallback to remote raw_turn.raw when local bot_session is absent
    from_raw = compact_turn_for_popup(
        {"turn_index": 4},
        raw_turn={
            "role": "chatbot",
            "raw": {"agent_trace": {"decide_thought": "Remote Cloud Run decision thought."}},
        },
    )
    assert from_raw["decide_thought"] == "Remote Cloud Run decision thought."

    # 5. session.js renders decision thought after Analyzer reasoning and before Analyzer tokens
    js = (HERE / "static" / "session.js").read_text(encoding="utf-8")
    css = (HERE / "static" / "app.css").read_text(encoding="utf-8")
    assert "decideThoughtHtml(turn)" in js
    assert "analyzerHtml(extraction, turn)" in js
    assert "Conclusion thought:" in js
    assert "Next-question thought:" in js
    assert ".coverage-box.decision-thought" in css

    block = js.split("function analyzerHtml(extraction, turn)", 1)[1].split("function orchestratorHtml", 1)[0]
    pos_reasoning = block.index("Analyzer reasoning:")
    pos_decision = block.index("${decisionHtml}")
    pos_tokens = block.index("${usageHtml}")
    assert pos_reasoning < pos_decision < pos_tokens


def test_chat_headers_match_study_app_bearer(monkeypatch):
    from bot_auth import chat_headers
    import tri_back_study_app.adapters.http_client as http_client

    monkeypatch.setenv("TRI_BACK_BOT_API_KEY", "local-test-key")
    monkeypatch.setattr(http_client, "fetch_cloud_run_identity_token", lambda *_a, **_k: None)
    headers = chat_headers("http://127.0.0.1:8001")
    assert headers["Authorization"] == "Bearer local-test-key"
    assert "X-Serverless-Authorization" not in headers
    monkeypatch.setattr(
        http_client,
        "fetch_cloud_run_identity_token",
        lambda *_a, **_k: "identity-token",
    )
    hosted = chat_headers("https://example.test")
    assert hosted["Authorization"] == "Bearer local-test-key"
    assert hosted["X-Serverless-Authorization"] == "Bearer identity-token"


def test_laptop_uses_key_file_token_for_private_bot(monkeypatch):
    import bot_auth
    import tri_back_study_app.adapters.http_client as http_client

    monkeypatch.setenv("TRI_BACK_BOT_API_KEY", "local-test-key")
    monkeypatch.setattr(http_client, "fetch_cloud_run_identity_token", lambda *_a, **_k: None)
    monkeypatch.setattr(bot_auth, "key_file_identity_token", lambda audience: f"sa-token-for-{audience}")
    hosted = bot_auth.chat_headers("https://bot.example.test")
    assert hosted["Authorization"] == "Bearer local-test-key"
    assert hosted["X-Serverless-Authorization"] == "Bearer sa-token-for-https://bot.example.test"
    monkeypatch.setattr(bot_auth, "key_file_identity_token", lambda audience: None)
    assert "X-Serverless-Authorization" not in bot_auth.chat_headers("https://bot.example.test")


def test_env_bot_url_wins_and_run_again_keeps_hidden_settings(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TRI_BACK_BOT_URL", "https://bot.example.test/")
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "card.json").write_text(json.dumps(_card()), encoding="utf-8")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    saved = DialogueConfig(attempts=1, reply_max_words=22, judge=False, bot_url="http://127.0.0.1:8001")
    (outputs / "last_config.json").write_text(json.dumps(saved.to_dict()), encoding="utf-8")
    monkeypatch.setattr("app.HERE", tmp_path)
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", outputs)
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app
    from eval_config import config_from_mapping

    client = TestClient(app, follow_redirects=False)
    new_page = client.get("/runs/new").text
    assert "Bot: https://bot.example.test" in new_page
    assert "Patient backend" in new_page
    assert "Bot disposition mode" in new_page
    assert "gemini-3.5-flash-lite" in new_page
    assert '<option value="amie_kg"' in new_page
    assert "AMIE-KG" in new_page
    assert '<option value="amie_llm"' in new_page
    assert "AMIE LLM (No KG)" in new_page
    assert '<option value="free_llm"' in new_page
    assert "Free LLM (Control)" in new_page
    assert '<option value="bayesian"' in new_page
    assert '<option value="llm"' not in new_page
    assert '<option value="agentic"' not in new_page
    chat_page = client.get("/chat").text
    assert '<option value="amie_kg"' in chat_page
    assert '<option value="amie_llm"' in chat_page
    assert '<option value="free_llm"' in chat_page
    assert '<option value="bayesian"' in chat_page
    assert '<option value="llm"' not in chat_page
    assert config_from_mapping({"disposition_mode": "llm"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "agentic"}).disposition_mode == "amie_kg"
    assert config_from_mapping({"disposition_mode": "deterministic"}).disposition_mode == "amie_kg"
    created = client.post(
        "/runs/new",
        data={"cards": "cards", "backend": "echo", "seed": "7", "disposition_mode": "bayesian"},
    )
    assert created.status_code == 303
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    again = client.post(
        f"/runs/{run_id}/again",
        data={"prompt": "p", "backend": "echo", "seed": "", "max_turns": "9", "action": "again"},
    )
    assert again.status_code == 303
    cfg = json.loads((tmp_path / "runs" / run_id / "config.json").read_text(encoding="utf-8"))
    assert cfg["bot_url"] == "https://bot.example.test"
    assert cfg["attempts"] == 1
    assert cfg["reply_max_words"] == 22
    assert cfg["disposition_mode"] == "bayesian"
    assert cfg["max_turns"] == 9
    assert cfg["seed"] is None
    missing = client.post("/runs/new", data={"cards": "nope"})
    assert missing.status_code == 400


def test_wait_for_bot_polls_until_ready():
    from eval_runner import wait_for_bot

    class Waking:
        calls = 0

        def ready(self) -> bool:
            self.calls += 1
            return self.calls >= 3

    waking = Waking()
    assert wait_for_bot(waking, seconds=1, poll=0.01)
    assert waking.calls == 3

    class Asleep:
        def ready(self) -> bool:
            return False

    assert not wait_for_bot(Asleep(), seconds=0.05, poll=0.01)


def test_relative_key_file_resolves_from_app_folder(monkeypatch):
    import eval_env

    monkeypatch.setattr(eval_env, "_loaded", False)
    monkeypatch.setattr(eval_env, "ENV_FILE", eval_env.HERE / "no-such.env")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "vertex-key.json")
    eval_env.load_env()
    assert Path(eval_env.os.environ["GOOGLE_APPLICATION_CREDENTIALS"]) == eval_env.HERE / "vertex-key.json"
    monkeypatch.setattr(eval_env, "_loaded", False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    eval_env.load_env()
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in eval_env.os.environ


def test_card_path_accepts_mac_and_windows_separators(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.HERE", tmp_path)
    folder = tmp_path / "cards"
    folder.mkdir()
    (folder / "card.json").write_text("{}", encoding="utf-8")
    from app import _resolve_card_path

    assert _resolve_card_path("cards/card.json") == folder / "card.json"
    assert _resolve_card_path("cards\\card.json") == folder / "card.json"


@_REQUIRES_PATIENT_AGENT
def test_bot_client_uses_httpx_and_treats_encoder_only_as_ready(monkeypatch):
    import sys

    import httpx

    sys.path.insert(0, str(HERE / "patient_agent"))
    from lib import tri_back

    def fake_get(url, headers=None, timeout=None):
        assert url == "http://bot.test/ready"
        assert headers["Authorization"] == "Bearer k"
        assert headers["X-Serverless-Authorization"] == "Bearer t"
        return httpx.Response(
            503,
            json={"checks": {"encoder": {"ok": False}, "graph": {"ok": True}}},
        )

    def fake_post(url, json=None, headers=None, timeout=None):
        assert url == "http://bot.test/api/v1/chat"
        assert json["message"] == "My back hurts."
        return httpx.Response(
            200,
            json={"response": "How long?", "question_mode": True},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(tri_back.httpx, "get", fake_get)
    monkeypatch.setattr(tri_back.httpx, "post", fake_post)
    client = tri_back.TriBackClient(
        "http://bot.test",
        api_key="k",
        auth_headers={"X-Serverless-Authorization": "Bearer t"},
    )
    assert client.ready() is True
    turn = client.chat("s1", "My back hurts.")
    assert turn.question_mode is True
    assert turn.response == "How long?"

    def broken_post(url, json=None, headers=None, timeout=None):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(tri_back.httpx, "post", broken_post)
    with pytest.raises(RuntimeError, match="TRI-BACK chat failed"):
        client.chat("s1", "again")


def test_hover_popup_can_be_scrolled():
    css = (HERE / "static" / "app.css").read_text(encoding="utf-8")
    js = (HERE / "static" / "session.js").read_text(encoding="utf-8")
    popup = css.split("#turn-popup {", 1)[1].split("}", 1)[0]
    assert "pointer-events: auto" in popup
    assert "overflow-y: auto" in popup
    assert "min(560px" in popup
    assert "pointer-events: none" not in popup
    assert "mousemove" not in js
    assert "data-turn-toggle" in js
    assert "turn-popup-close" in js
    assert "data-turn-popup" not in js
    long_turn = {
        "turn_index": 3,
        "extraction": {
            "new_items": [{"text": f"item {i}", "kind": "symptom", "label": "pain", "source": "patient"} for i in range(40)],
        },
        "orchestrator": {"question_mode": True, "questions_asked": 3},
        "engagement": {"user_word_count": 12, "round_trip_ms": 400, "idle_before_turn_sec": 2},
    }
    assert len(long_turn["extraction"]["new_items"]) > 12


def test_checklist_meta_displays_single_tag_and_source(monkeypatch):
    import app as app_mod

    session_data = {
        "session_id": "s_meta_check",
        "_file_key": "sess_meta_check",
        "transcript": [],
        "clinical_checklist": [
            {"text": "worse with coughing", "kind": "provocative", "label": "provocative", "source": "llm"},
            {"text": "low back pain", "kind": "ner_entity", "label": "symptom", "source": "gliner"},
            {"text": "52", "kind": "age", "label": "", "source": "llm"},
            {"text": "brief note", "kind": "other", "label": "other", "source": ""},
        ],
    }
    monkeypatch.setattr(app_mod, "load_session_by_key", lambda key: session_data if key == "sess_meta_check" else None)

    client = TestClient(app_mod.app)
    resp = client.get("/session/sess_meta_check")
    assert resp.status_code == 200
    html = resp.text
    assert "<small>provocative · llm</small>" in html
    assert "provocative / provocative" not in html
    assert "<small>symptom · gliner</small>" in html
    assert "<small>age · llm</small>" in html
    assert "<small>other</small>" in html

    js = (HERE / "static" / "session.js").read_text(encoding="utf-8")
    assert "[it.label || it.kind, it.source]" in js
    assert "[it.kind, it.label, it.source]" not in js


def test_arm2_cards_and_arm3_session_hydration(tmp_path: Path, monkeypatch):
    from eval_render import session_graph_json

    session_data = {
        "session_id": "pa_hydrate_check",
        "_file_key": "sess_hydrate_check",
        "factor_states": {"Fever": "affirmed", "Severe pain": "affirmed"},
        "extraction_history": [
            {
                "turn_index": 1,
                "accepted_factors": [{"factor": "Severe pain", "state": "affirmed"}],
            },
            {
                "turn_index": 2,
                "accepted_factors": [{"factor": "Fever", "state": "affirmed"}],
            },
        ],
        "intake_history": [
            {
                "turn_index": 1,
                "asked_factors": ["Fever"],
                "decide_thought": "Checking for infection warning signs.",
            }
        ],
        "disposition_history": [
            {
                "disposition_brief": {
                    "agent_triage_reason": "Your reported symptoms merit prompt clinical evaluation."
                }
            }
        ],
        "graph_traversal": _advice_payload()["graph_traversal"],
    }

    # session_graph_json hydrates legacy trace with styleConfig + turnTimeline
    sess_graph_raw = session_graph_json(
        session_data["graph_traversal"], session=session_data
    )
    assert sess_graph_raw
    sess_graph = json.loads(sess_graph_raw)
    assert sess_graph["styleConfig"] == {"defaultStyle": "basic", "allowSwitch": True}
    assert len(sess_graph["turnTimeline"]) >= 2

    messages = _messages()
    med_turns = view_turns(messages, 2, session=session_data)
    disp_med = next(t for t in med_turns if t["kind"] == "disposition")
    assert disp_med["reasoning_steps"] == [
        {"title": "Checking Fever", "summary": "Checking for infection warning signs."},
        {
            "title": "Final assessment",
            "summary": "Your reported symptoms merit prompt clinical evaluation.",
        },
    ]
    assert disp_med["reasoning"]
    assert "Next step & reminder" not in disp_med["reasoning"]
    med_html = standalone_html(med_turns, title="arm2_med", arm=2)
    assert 'class="reasoning-panel"' in med_html
    assert 'class="reasoning-step-card"' in med_html
    assert 'class="reasoning-disclaimer"' in med_html
    assert "Checking for infection warning signs." in med_html
    assert "Next step &amp; reminder" not in med_html
    assert "<pre>" not in med_html

    high_turns = view_turns(messages, 3, session=session_data)
    disp_high = next(t for t in high_turns if t["kind"] == "disposition")
    high_payload = json.loads(disp_high["graph_json"])
    assert high_payload["styleConfig"] == {"defaultStyle": "basic", "allowSwitch": True}
    assert len(high_payload["turnTimeline"]) >= 2
    other_cond_nodes = [
        el["data"]
        for el in high_payload["elements"]
        if el["data"].get("nodeType") == "Condition" and el["data"].get("scope") == "other"
    ]
    assert other_cond_nodes and any(n.get("neighborhood") for n in other_cond_nodes)
    high_html = standalone_html(high_turns, title="arm3_high", arm=3)
    assert "max-width: 1080px" in high_html
    assert "bubble bot has-graph" in high_html

    # Verify /runs/{run_id}/{case_id}/arm/{2,3} hydrates from session before view_turns
    run = tmp_path / "runs" / "r_arm"
    case = run / "case1"
    case.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    (case / "raw_turns.json").write_text(json.dumps({"messages": messages}), encoding="utf-8")
    (case / "selected.json").write_text(
        json.dumps({"session_id": "pa_hydrate_check", "pass": True}),
        encoding="utf-8",
    )

    import app as app_mod

    monkeypatch.setattr(app_mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(
        app_mod,
        "load_session_by_key",
        lambda key: session_data if key == "pa_hydrate_check" else None,
    )
    client = TestClient(app_mod.app)

    arm2_resp = client.get("/runs/r_arm/case1/arm/2")
    assert arm2_resp.status_code == 200
    assert 'class="reasoning-step-card"' in arm2_resp.text
    assert "How we arrived at this recommendation" in arm2_resp.text

    arm3_resp = client.get("/runs/r_arm/case1/arm/3")
    assert arm3_resp.status_code == 200
    assert '"defaultStyle": "basic"' in arm3_resp.text
    assert '"turnTimeline"' in arm3_resp.text
    assert "/study-assets/graph_inline.js?v=" in arm3_resp.text
    assert "/study-assets/tri_back_cytoscape.js?v=" in arm3_resp.text
    assert "/static/app.css?v=" in arm3_resp.text
    assert arm3_resp.headers.get("cache-control") == "no-cache"

    # Even if a stale pre-rendered arm2_med.html is on disk, /file/arm2_med.html
    # re-renders live using the current renderer and session hydration.
    (case / "arm2_med.html").write_text("<html>stale pre-update snapshot</html>", encoding="utf-8")
    dl2 = client.get("/runs/r_arm/case1/file/arm2_med.html")
    assert dl2.status_code == 200
    assert "stale pre-update snapshot" not in dl2.text
    assert 'class="reasoning-step-card"' in dl2.text
    assert "Checking for infection warning signs." in dl2.text
    assert dl2.headers.get("cache-control") == "no-store"

    dl3 = client.get("/runs/r_arm/case1/file/arm3_high.html")
    assert dl3.status_code == 200
    assert "turnTimeline" in dl3.text
    assert "max-width: 1080px" in dl3.text

    static_resp = client.get("/static/app.css")
    assert static_resp.status_code == 200
    assert static_resp.headers.get("cache-control") == "no-cache"
    study_resp = client.get("/study-assets/graph_inline.js")
    assert study_resp.status_code == 200
    assert study_resp.headers.get("cache-control") == "no-cache"


@_REQUIRES_PATIENT_AGENT
def test_fetch_provenance_meta_fallback_and_errors(monkeypatch):
    import sys

    import httpx

    sys.path.insert(0, str(HERE / "patient_agent"))
    from lib import tri_back

    sample_prov = {
        "app_version": "0.1.5",
        "domain_pack_id": "low_back",
        "config_toggles": {"triage_floor_clamp": False},
    }

    # 1. Direct /meta 200
    def ok_meta(url, headers=None, timeout=None):
        assert url == "http://bot.test/meta"
        return httpx.Response(200, json=sample_prov)

    monkeypatch.setattr(tri_back.httpx, "get", ok_meta)
    client = tri_back.TriBackClient("http://bot.test", api_key="k")
    assert client.fetch_provenance() == sample_prov

    # 2. /meta 404 -> fallback to /ready (including 503 encoder-only)
    seen_urls: list[str] = []

    def fallback_ready(url, headers=None, timeout=None):
        seen_urls.append(url)
        if url.endswith("/meta"):
            return httpx.Response(404, json={"detail": "Not Found"})
        assert url == "http://bot.test/ready"
        return httpx.Response(503, json={"status": "not_ready", "provenance": sample_prov})

    monkeypatch.setattr(tri_back.httpx, "get", fallback_ready)
    assert client.fetch_provenance() == sample_prov
    assert seen_urls == ["http://bot.test/meta", "http://bot.test/ready"]

    # 3. Network failure returns None cleanly without raising
    def broken_get(url, headers=None, timeout=None):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(tri_back.httpx, "get", broken_get)
    assert client.fetch_provenance() is None


@_REQUIRES_PATIENT_AGENT
def test_execute_run_snapshots_provenance_and_metrics_renders_it(tmp_path: Path, monkeypatch):
    from eval_runner import execute_run

    run_dir = tmp_path / "runs" / "prov1"
    run_dir.mkdir(parents=True)
    card_path = tmp_path / "c1.json"
    card = _card("c1")
    card_path.write_text(json.dumps(card), encoding="utf-8")
    (run_dir / "card_paths.json").write_text(json.dumps([str(card_path)]), encoding="utf-8")
    cfg = _cfg()
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    (run_dir / "prompt.txt").write_text("Answer briefly.", encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"config_hash": "cfg123", "prompt_hash": "prm456"}),
        encoding="utf-8",
    )

    sample_prov = {
        "app_version": "0.1.5",
        "domain_pack_id": "low_back",
        "graph_version": "red_flags_edges_v6_2026.12.25",
        "generator_backend": "vertex",
        "generator_model": "gemini-3.5-flash-lite",
        "prompts": {
            "system_instruction": {
                "file": "system_instruction.md",
                "sha256": "a" * 64,
                "exists": True,
            },
            "step1_prompt_addendum": {
                "file": "step1_extraction_guidance.md",
                "sha256": "b" * 64,
                "exists": True,
            },
            "step2_framework": {
                "file": "clinical_reasoning_framework.md",
                "sha256": "c" * 64,
                "exists": True,
            },
            "step2_guidance": {
                "file": "step2_mode_guidance.md",
                "sha256": "d" * 64,
                "exists": True,
            },
        },
        "knowledge_graph": {
            "graph_csv": {
                "file": "red_flags_edges_v6_2026.12.25.csv",
                "sha256": "e" * 64,
                "exists": True,
            },
            "graph_factors": {
                "file": "red_flags_factors_v6_2026.12.25.csv",
                "sha256": "f" * 64,
                "exists": True,
            },
            "graph_inventory": {
                "file": "red_flags_inventory_v6_2026.12.25.json",
                "sha256": None,
                "exists": False,
            },
        },
        "config_toggles": {
            "disposition_mode": "llm",
            "max_questions": 10,
            "bundle_red_flag_neighbourhoods": True,
            "rag_load": False,
            "graphrag_load": True,
            "local_encoders_load": False,
            "route_max_repair_calls": 1,
            "route_max_reply_chars": 1200,
            "thinking_level": "LOW",
            "openai_strict_schema": True,
            "triage_floor_clamp": False,
            "closing_prompt": True,
            "kg_board_sort": "alphabetical",
        },
    }

    seen_manifest_before_first_chat: list[dict] = []

    class ProvenanceSequenceClient(SequenceClient):
        def fetch_provenance(self):
            return sample_prov

        def chat(self, *args, **kwargs):
            if not seen_manifest_before_first_chat:
                seen_manifest_before_first_chat.append(
                    json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
                )
            return super().chat(*args, **kwargs)

    execute_run(
        run_dir,
        [(card_path, card)],
        cfg,
        "Answer briefly.",
        client_factory=lambda _c: ProvenanceSequenceClient([_advice_payload()]),
    )

    assert len(seen_manifest_before_first_chat) == 1
    assert seen_manifest_before_first_chat[0]["bot_provenance"] == sample_prov
    assert seen_manifest_before_first_chat[0]["bot_provenance_captured_at"]

    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config_hash"] == "cfg123"
    assert manifest["prompt_hash"] == "prm456"
    assert manifest["bot_provenance"] == sample_prov
    assert manifest["bot_provenance_captured_at"]
    assert manifest["ablation_toggles"] == sample_prov["config_toggles"]

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)
    metrics_resp = client.get("/runs/prov1/metrics")
    assert metrics_resp.status_code == 200
    html = metrics_resp.text
    assert "Clamp: OFF" in html
    assert "Closing: ON" in html
    assert "Board sort: alphabetical" in html
    assert "Thinking: LOW" in html
    assert 'id="bot-provenance"' in html
    assert "system_instruction.md" in html
    assert ("a" * 64) in html
    assert "red_flags_edges_v6_2026.12.25.csv" in html
    assert "missing" in html

    export_resp = client.get("/runs/prov1/export.json")
    assert export_resp.status_code == 200
    exported = export_resp.json()
    assert exported["manifest"]["config_hash"] == "cfg123"
    assert exported["bot_provenance"] == sample_prov

    # Plain SequenceClient without fetch_provenance records bot_provenance=None cleanly.
    run_dir_no_prov = tmp_path / "runs" / "prov_none"
    run_dir_no_prov.mkdir(parents=True)
    execute_run(
        run_dir_no_prov,
        [(card_path, card)],
        cfg,
        "Answer briefly.",
        client_factory=lambda _c: SequenceClient([_advice_payload()]),
    )
    manifest_none = json.loads(
        (run_dir_no_prov / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_none["bot_provenance"] is None
    assert manifest_none["ablation_toggles"] == {}
    assert manifest_none["bot_provenance_captured_at"]


def test_save_prompt_preserves_bot_provenance_and_ablation_toggles(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "runs" / "save_prov"
    run_dir.mkdir(parents=True)
    cfg = _cfg()
    (run_dir / "card_paths.json").write_text("[]", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    (run_dir / "prompt.txt").write_text("Original prompt.", encoding="utf-8")
    original_prov = {
        "app_version": "0.1.5",
        "graph_version": "red_flags_edges_v6_2026.12.25",
        "config_toggles": {"triage_floor_clamp": False, "closing_prompt": True},
    }
    captured_at = "2026-12-21T01:02:03+00:00"
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "config_hash": "old_cfg_hash",
                "prompt_hash": "old_prompt_hash",
                "disposition_mode": "llm",
                "backend": "echo",
                "model": "",
                "bot_url": "http://127.0.0.1:8001",
                "bot_provenance": original_prov,
                "bot_provenance_captured_at": captured_at,
                "ablation_toggles": original_prov["config_toggles"],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.DEFAULT_PROMPT", tmp_path / "default_prompt.txt")
    from app import app

    client = TestClient(app, follow_redirects=False)
    new_prompt = "Updated patient prompt text."
    resp = client.post(
        "/runs/save_prov/again",
        data={"prompt": new_prompt, "backend": "echo", "action": "save_prompt"},
    )
    assert resp.status_code == 303
    assert (tmp_path / "default_prompt.txt").read_text(encoding="utf-8") == new_prompt
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["prompt_hash"] != "old_prompt_hash"
    assert manifest["config_hash"] == cfg.config_hash()
    assert manifest["bot_provenance"] == original_prov
    assert manifest["bot_provenance_captured_at"] == captured_at
    assert manifest["ablation_toggles"] == original_prov["config_toggles"]

    # Running again (action="again") drops stale provenance so an unreachable bot never leaves old metadata.
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    card_path = tmp_path / "card_again.json"
    card_path.write_text(json.dumps(_card("c_again")), encoding="utf-8")
    (run_dir / "card_paths.json").write_text(json.dumps([str(card_path)]), encoding="utf-8")
    again_resp = client.post(
        "/runs/save_prov/again",
        data={"prompt": new_prompt, "backend": "echo", "action": "again"},
    )
    assert again_resp.status_code == 303
    cleared_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert "bot_provenance" not in cleared_manifest
    assert "bot_provenance_captured_at" not in cleared_manifest
    assert "ablation_toggles" not in cleared_manifest


@_REQUIRES_PATIENT_AGENT
def test_canned_intro_matches_study_app_and_runs_before_first_patient_turn():
    import sys

    from eval_config import TRI_BACK_INTRO_MESSAGE
    from eval_metrics import summarize_case_interventions
    from eval_render import cross_arm_qc

    study_root = HERE.parent / "prototypes" / "tri_back_study_app"
    if str(study_root) not in sys.path:
        sys.path.insert(0, str(study_root))
    from tri_back_study_app.config import INTRO_MESSAGE as STUDY_INTRO_MESSAGE

    assert TRI_BACK_INTRO_MESSAGE == STUDY_INTRO_MESSAGE
    assert DialogueConfig().intro_message == STUDY_INTRO_MESSAGE

    card = _card("c_intro")
    card["Patient_Actor"]["age"] = 75
    card["Patient_Actor"]["sex"] = "male"
    payloads = [
        {
            "response": "How long has this been going on?",
            "question_mode": True,
            "questions_asked": 1,
        },
        {
            **_advice_payload(),
            "questions_asked": 1,
            "triage_level": "urgent_care",
            "primary_condition": "Malignancy",
        },
    ]
    client = SequenceClient(payloads)
    result = run_attempt(
        card,
        _cfg(),
        client=client,
        prompt_text=(HERE / "patient_agent" / "references" / "patient_prompt_draft.txt").read_text(
            encoding="utf-8"
        ),
        attempt=1,
    )

    msgs = result["messages"]
    assert msgs[0]["role"] == "chatbot"
    assert msgs[0]["kind"] == "intro"
    assert msgs[0]["text"] == TRI_BACK_INTRO_MESSAGE

    # Patient responds to the intro with age, sex, and opening complaint; intro itself is never posted to bot.
    assert msgs[1]["role"] == "patient"
    assert "75" in msgs[1]["text"]
    assert "male" in msgs[1]["text"].lower()
    assert "My lower back hurts." in msgs[1]["text"]
    assert client.calls[0] == msgs[1]["text"]
    assert len(client.calls) == 2

    assert result["reached_disposition"] is True
    assert result["gates"]["pass"] is True
    assert result["metrics"]["turns_to_disposition"] == 2
    assert result["metrics"]["suite"]["questions_asked"] == 1

    # Cross-arm rendering preserves the intro bubble cleanly on all 3 arms.
    assert cross_arm_qc(msgs)["pass"] is True
    for arm in (1, 2, 3):
        turns = view_turns(msgs, arm)
        assert turns[0]["role"] == "chatbot"
        assert turns[0]["kind"] == "intro"
        assert turns[0]["text"] == TRI_BACK_INTRO_MESSAGE
        assert turns[0]["reasoning"] == ""
        assert turns[0]["has_graph"] is False

    # Interventions ignore the study-local intro so bot turn indices align 1..N.
    summary = summarize_case_interventions(msgs)
    assert summary["total_bot_turns"] == 2


@_REQUIRES_PATIENT_AGENT
def test_runs_new_persists_intro_message_and_default_prompt_allows_age_sex(
    tmp_path: Path, monkeypatch
):
    from eval_config import TRI_BACK_INTRO_MESSAGE

    prompt_path = HERE / "patient_agent" / "references" / "patient_prompt_draft.txt"
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "Do not add extra history until asked." not in prompt_text
    assert "age and sex" in prompt_text.lower()
    assert "age in years" in prompt_text.lower()

    card_path = tmp_path / "c_intro.json"
    card_path.write_text(json.dumps(_card("c_intro")), encoding="utf-8")

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app

    import html

    client = TestClient(app, follow_redirects=False)
    new_html = client.get("/runs/new").text
    assert TRI_BACK_INTRO_MESSAGE in html.unescape(new_html)
    assert 'name="intro_message"' not in new_html

    # Omitting intro_message still persists the default study prototype opening message.
    resp = client.post(
        "/runs/new",
        data={
            "cards": str(card_path),
            "backend": "echo",
            "disposition_mode": "llm",
            "prompt": prompt_text,
        },
    )
    assert resp.status_code == 303
    run_id = resp.headers["location"].split("/")[2]
    saved_cfg = json.loads((tmp_path / "runs" / run_id / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["intro_message"] == TRI_BACK_INTRO_MESSAGE

    # Explicit blank intro_message clears a saved intro_message.
    cleared = config_from_mapping({"intro_message": ""}, base=_cfg(intro_message=TRI_BACK_INTRO_MESSAGE))
    assert cleared.intro_message == ""


@_REQUIRES_PATIENT_AGENT
def test_run_patient_cli_uses_study_intro_by_default_and_supports_no_intro(tmp_path: Path):
    import sys

    from eval_config import TRI_BACK_INTRO_MESSAGE

    patient_dir = HERE / "patient_agent"
    if str(patient_dir) not in sys.path:
        sys.path.insert(0, str(patient_dir))
    import run_patient

    card = _card("c_cli_intro")
    card["Patient_Actor"]["age"] = 62
    card["Patient_Actor"]["sex"] = "female"
    card_path = tmp_path / "c_cli_intro.json"
    card_path.write_text(json.dumps(card), encoding="utf-8")

    out_default = tmp_path / "default.json"
    rc = run_patient.main(
        ["--card", str(card_path), "--backend", "echo", "--out", str(out_default)]
    )
    assert rc == 0
    default_payload = json.loads(out_default.read_text(encoding="utf-8"))
    assert default_payload["intro_message"] == TRI_BACK_INTRO_MESSAGE
    assert default_payload["messages"][0]["role"] == "chatbot"
    assert default_payload["messages"][0]["kind"] == "intro"
    assert default_payload["messages"][0]["text"] == TRI_BACK_INTRO_MESSAGE
    assert default_payload["messages"][1]["role"] == "patient"
    assert "62" in default_payload["messages"][1]["text"]
    assert "My lower back hurts." in default_payload["messages"][1]["text"]

    out_no_intro = tmp_path / "no_intro.json"
    rc_no = run_patient.main(
        [
            "--card",
            str(card_path),
            "--backend",
            "echo",
            "--no-intro",
            "--out",
            str(out_no_intro),
        ]
    )
    assert rc_no == 0
    no_intro_payload = json.loads(out_no_intro.read_text(encoding="utf-8"))
    assert no_intro_payload["intro_message"] == ""
    assert no_intro_payload["messages"][0]["role"] == "patient"
    assert no_intro_payload["messages"][0]["text"] == "My lower back hurts."


def test_compact_turn_popup_falls_back_to_remote_raw_turn_when_session_absent():
    from session_index import compact_turn_for_popup

    q_popup = compact_turn_for_popup(
        {"turn_index": 1},
        raw_turn={
            "role": "chatbot",
            "kind": "question",
            "raw": {
                "question_mode": True,
                "questions_asked": 1,
                "question_reason": "amie_kg:ask_bundle",
                "disposition_mode": "llm",
                "escalated": False,
                "safety_reason": None,
                "turn_extraction": {
                    "source": "amie_kg_analyzer",
                    "thought": "Patient is 69M with sudden low back pain.",
                    "chart_updates": [{"slot": "age", "text": "69 years old", "verbatim": "69"}],
                    "accepted_factors": [{"factor": "Age over 50", "state": "affirmed", "source": "llm"}],
                    "new_items": [{"text": "69 years old", "kind": "age", "source": "llm", "label": "age"}],
                    "usage": {"prompt_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                    "timestamp": "2026-12-22T20:00:00Z",
                },
            },
        },
    )
    assert q_popup["extraction"]["thought"] == "Patient is 69M with sudden low back pain."
    assert len(q_popup["extraction"]["new_items"]) == 1
    assert q_popup["extraction"]["accepted_factors"][0]["factor"] == "Age over 50"
    assert q_popup["orchestrator"]["question_mode"] is True
    assert q_popup["orchestrator"]["question_reason"] == "amie_kg:ask_bundle"
    assert q_popup["orchestrator"]["questions_asked"] == 1
    assert q_popup["orchestrator"]["disposition_mode"] == "llm"
    assert q_popup["disposition"] is None
    assert q_popup["assistant_timestamp"] == "2026-12-22T20:00:00Z"

    d_popup = compact_turn_for_popup(
        {"turn_index": 2},
        raw_turn={
            "role": "chatbot",
            "kind": "disposition",
            "agent_below_floor_clamped": True,
            "turn_interventions": ["triage_floor_clamped"],
            "raw": {
                "disposition_turn": True,
                "question_mode": False,
                "questions_asked": 2,
                "question_reason": "amie_kg:advise",
                "disposition_mode": "llm",
                "escalated": False,
                "primary_condition": "CES",
                "triage_level": "emergency_care",
                "graph_minimum_triage_level": "emergency_care",
                "agent_triage_level": "urgent_care",
                "triage_escalated_by_agent": False,
                "agent_below_floor_clamped": True,
                "agent_triage_reason": "Bowel/bladder red flags need emergency assessment.",
                "turn_interventions": ["triage_floor_clamped"],
                "extraction_history": [
                    {"turn_index": 1, "source": "amie_kg_analyzer", "thought": "Turn 1"},
                    {"turn_index": 2, "source": "amie_kg_analyzer", "thought": "Turn 2 saddle numbness."},
                ],
            },
        },
    )
    assert d_popup["extraction"]["thought"] == "Turn 2 saddle numbness."
    assert d_popup["orchestrator"]["question_mode"] is False
    assert d_popup["disposition"]["question_reason"] == "amie_kg:advise"
    brief = d_popup["disposition"]["disposition_brief"]
    assert brief["primary_condition"] == "CES"
    assert brief["graph_minimum_triage_level"] == "emergency_care"
    assert brief["agent_triage_level"] == "urgent_care"
    assert brief["minimum_triage_level"] == "emergency_care"
    assert brief["agent_below_floor_clamped"] is True
    assert "emergency assessment" in brief["agent_triage_reason"]
    assert d_popup["has_rail_or_clamp"] is True

    # Local session data still takes precedence over raw_turn fallback when present.
    local_wins = compact_turn_for_popup(
        {
            "turn_index": 1,
            "extraction": {"source": "amie_kg_analyzer", "thought": "From local bot_session.json"},
            "orchestrator": {"question_mode": True, "question_reason": "local_reason", "questions_asked": 1},
        },
        raw_turn={
            "role": "chatbot",
            "raw": {
                "question_mode": False,
                "question_reason": "remote_reason",
                "turn_extraction": {"source": "amie_kg_analyzer", "thought": "From remote raw"},
            },
        },
    )
    assert local_wins["extraction"]["thought"] == "From local bot_session.json"
    assert local_wins["orchestrator"]["question_reason"] == "local_reason"


_VALIDATED_HEADER = [
    "source_id",
    "question",
    "age",
    "sex",
    "primary_symptom",
    "secondary_symptoms",
    "denials",
    "injury_mechanism",
    "past_medical_history",
    "social_history",
    "correct_disposition",
    "red_flag_condition",
    "temp_val",
]


def _ensure_patient_agent() -> None:
    patient = HERE / "patient_agent"
    if str(patient) not in sys.path:
        sys.path.insert(0, str(patient))


def _validated_row(*, disposition: str = "urgent care") -> dict[str, str]:
    return {
        "source_id": "awinml/medqa:train:1877",
        "question": "A vignette with fever.",
        "age": "54",
        "sex": "female",
        "primary_symptom": "low back pain",
        "secondary_symptoms": "[]",
        "denials": "",
        "injury_mechanism": "",
        "past_medical_history": "",
        "social_history": "",
        "correct_disposition": disposition,
        "red_flag_condition": "Infection",
        "temp_val": "1",
    }


def _write_validated_tree(
    root: Path, *, disposition: str = "urgent care"
) -> tuple[Path, Path, dict, str]:
    _ensure_patient_agent()
    from lib.cards import card_from_validated_row, file_sha256, write_card

    csv_path = root / "osce_cards_validated_cases.csv"
    row = _validated_row(disposition=disposition)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_VALIDATED_HEADER)
        writer.writeheader()
        writer.writerow(row)
    digest = file_sha256(csv_path)
    card, _warnings = card_from_validated_row(
        row, workbook_name=csv_path.name, workbook_sha256=digest
    )
    cards_dir = root / "cards"
    cards_dir.mkdir(exist_ok=True)
    write_card(card, cards_dir / f"{card['case_id']}.json")
    return csv_path, cards_dir, card, digest


def _lab_client(tmp_path: Path, monkeypatch, root: Path) -> TestClient:
    monkeypatch.setattr("app.HERE", root)
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.run_in_background", lambda *args, **kwargs: True)
    from app import app

    return TestClient(app, follow_redirects=False)


@_REQUIRES_VALIDATED_LIVE
def test_live_validated_cards_match_current_csv():
    from gold_labels import assert_validated_gold_current

    digest = assert_validated_gold_current()
    assert digest
    assert len(digest) == 64


@_REQUIRES_PATIENT_AGENT
def test_freshness_check_accepts_matching_cards(tmp_path: Path):
    from gold_labels import assert_validated_gold_current

    csv_path, cards_dir, _card_obj, digest = _write_validated_tree(tmp_path)
    assert (
        assert_validated_gold_current(csv_path=csv_path, cards_dir=cards_dir) == digest
    )


@_REQUIRES_PATIENT_AGENT
def test_freshness_check_rejects_stale_sha_gold_missing_and_extra(tmp_path: Path):
    from gold_labels import StaleGoldError, assert_validated_gold_current
    from lib.cards import write_card

    csv_path, cards_dir, card, _digest = _write_validated_tree(tmp_path)
    card_path = cards_dir / f"{card['case_id']}.json"

    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace("A vignette with fever.", "A later vignette."),
        encoding="utf-8",
    )
    with pytest.raises(StaleGoldError, match="source_workbook_sha256"):
        assert_validated_gold_current(csv_path=csv_path, cards_dir=cards_dir)

    csv_path, cards_dir, card, digest = _write_validated_tree(tmp_path)
    card_path = cards_dir / f"{card['case_id']}.json"
    stale_gold = json.loads(card_path.read_text(encoding="utf-8"))
    stale_gold["Hidden"]["reference_disposition"] = "emergency care"
    stale_gold["source_workbook_sha256"] = digest
    write_card(stale_gold, card_path)
    with pytest.raises(StaleGoldError, match="gold disposition"):
        assert_validated_gold_current(csv_path=csv_path, cards_dir=cards_dir)

    csv_path, cards_dir, card, _digest = _write_validated_tree(tmp_path)
    (cards_dir / f"{card['case_id']}.json").unlink()
    with pytest.raises(StaleGoldError, match="missing cards"):
        assert_validated_gold_current(csv_path=csv_path, cards_dir=cards_dir)

    csv_path, cards_dir, card, _digest = _write_validated_tree(tmp_path)
    write_card(card, cards_dir / "extra_case.json")
    with pytest.raises(StaleGoldError, match="extra cards"):
        assert_validated_gold_current(csv_path=csv_path, cards_dir=cards_dir)


@_REQUIRES_PATIENT_AGENT
def test_runs_new_snapshots_fresh_validated_cards_and_shows_sha(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "eval"
    root.mkdir()
    _csv_path, cards_dir, card, digest = _write_validated_tree(root)
    client = _lab_client(tmp_path, monkeypatch, root)
    created = client.post(
        "/runs/new",
        data={"cards": str(cards_dir / f"{card['case_id']}.json"), "backend": "echo"},
    )
    assert created.status_code == 303, created.text
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    run_dir = tmp_path / "runs" / run_id
    snapshot = run_dir / "cards" / f"{card['case_id']}.json"
    assert snapshot.is_file()
    listed = json.loads((run_dir / "card_paths.json").read_text(encoding="utf-8"))
    assert listed == [str(snapshot)]
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gold_csv_sha256"] == digest
    assert manifest["gold_card_count"] == 1
    page = client.get(f"/runs/{run_id}/metrics")
    assert page.status_code == 200
    assert digest in page.text
    assert "Gold CSV SHA-256" in page.text


@_REQUIRES_PATIENT_AGENT
def test_runs_new_rejects_stale_validated_cards(tmp_path: Path, monkeypatch):
    root = tmp_path / "eval"
    root.mkdir()
    csv_path, cards_dir, card, _digest = _write_validated_tree(root)
    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace("urgent care", "emergency care"),
        encoding="utf-8",
    )
    client = _lab_client(tmp_path, monkeypatch, root)
    created = client.post(
        "/runs/new",
        data={"cards": str(cards_dir / f"{card['case_id']}.json"), "backend": "echo"},
    )
    assert created.status_code == 400
    assert "patient_agent/build_cards.py" in created.text
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_custom_and_dummy_cards_skip_csv_gate(tmp_path: Path, monkeypatch):
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps(_card("custom")), encoding="utf-8")
    dummy = tmp_path / "dummy_smoke.json"
    dummy.write_text(json.dumps(_card("dummy_smoke", stub=True)), encoding="utf-8")
    client = _lab_client(tmp_path, monkeypatch, tmp_path)
    custom_run = client.post("/runs/new", data={"cards": str(custom), "backend": "echo"})
    assert custom_run.status_code == 303, custom_run.text
    dummy_run = client.post(
        "/runs/new",
        data={"cards": str(dummy), "backend": "echo", "allow_stub": "1"},
    )
    assert dummy_run.status_code == 303, dummy_run.text


@_REQUIRES_PATIENT_AGENT
def test_snapshot_gold_survives_later_card_edit(tmp_path: Path, monkeypatch):
    root = tmp_path / "eval"
    root.mkdir()
    _csv_path, cards_dir, card, _digest = _write_validated_tree(root)
    source = cards_dir / f"{card['case_id']}.json"
    client = _lab_client(tmp_path, monkeypatch, root)
    created = client.post("/runs/new", data={"cards": str(source), "backend": "echo"})
    assert created.status_code == 303, created.text
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    edited = json.loads(source.read_text(encoding="utf-8"))
    edited["Hidden"]["reference_disposition"] = "emergency care"
    source.write_text(json.dumps(edited), encoding="utf-8")
    snapshot = json.loads(
        (tmp_path / "runs" / run_id / "cards" / f"{card['case_id']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert snapshot["Hidden"]["reference_disposition"] == "urgent care"


@_REQUIRES_PATIENT_AGENT
def test_card_upload_rejects_stale_validated_gold(tmp_path: Path, monkeypatch):
    root = tmp_path / "eval"
    root.mkdir()
    csv_path, cards_dir, card, digest = _write_validated_tree(root)
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps(_card("custom")), encoding="utf-8")
    client = _lab_client(tmp_path, monkeypatch, root)
    created = client.post("/runs/new", data={"cards": str(custom), "backend": "echo"})
    assert created.status_code == 303, created.text
    run_id = created.headers["location"].rstrip("/").split("/")[-2]
    stale = json.loads((cards_dir / f"{card['case_id']}.json").read_text(encoding="utf-8"))
    stale["Hidden"]["reference_disposition"] = "emergency care"
    stale["source_workbook_sha256"] = digest
    upload = client.post(
        f"/runs/{run_id}/cards",
        files={
            "cards": (
                f"{card['case_id']}.json",
                json.dumps(stale).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert upload.status_code == 400
    assert "patient_agent/build_cards.py" in upload.text


def test_metrics_page_and_exports_hydrate_bot_session_for_study_outcomes(
    tmp_path: Path, monkeypatch
):
    import io

    # 1. AMIE-KG run with 2 completed cases + bot_session.json on disk (tests hydration,
    #    all 7 outcomes, decoding provenance, 95% CIs, reasoning tokens, and CSV/JSON exports).
    run_kg = tmp_path / "runs" / "study_kg"
    c1 = run_kg / "case_ces"
    c2 = run_kg / "case_fx"
    (c1 / "attempt_01").mkdir(parents=True)
    (c2 / "attempt_01").mkdir(parents=True)
    (run_kg / "card_paths.json").write_text("[]", encoding="utf-8")
    (run_kg / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run_kg / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run_kg / "status.json").write_text(
        json.dumps({"state": "done", "done": 2, "total": 2, "message": ""}),
        encoding="utf-8",
    )
    (run_kg / "cases.json").write_text(
        json.dumps(
            [
                {"case_id": "case_ces", "pass": True, "attempt": 1, "session_id": "s_ces_disk"},
                {"case_id": "case_fx", "pass": True, "attempt": 1, "session_id": "s_fx_disk"},
            ]
        ),
        encoding="utf-8",
    )

    # Write bot_session.json under attempt_01 (not in global sessions dir) to prove disk hydration.
    (c1 / "attempt_01" / "bot_session.json").write_text(
        json.dumps(
            {
                "session_id": "s_ces_disk",
                "factor_states": {"Saddle anaesthesia": "affirmed", "Bladder dysfunction": "denied"},
                "extraction_history": [
                    {
                        "turn_index": 1,
                        "rejected_factors": [
                            {"factor": "Bogus red flag", "reason": "unknown_factor"}
                        ],
                    }
                ],
                "orchestrator_history": [
                    {
                        "turn_index": 1,
                        "disposition_mode": "amie_kg",
                        "agent_trace": {
                            "mode": "amie_kg",
                            "out_of_ontology_events": [
                                {"stage": "step2_target_factor", "name": "Fake factor", "attempt": 1}
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (c1 / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "chatbot",
                        "kind": "disposition",
                        "text": "Please go to the emergency department right now.",
                        "raw": {
                            "primary_condition": "CES",
                            "triage_level": "emergency_care",
                            "generator_backend": "openai_compat",
                            "generator_model": "medgemma-2",
                            "disposition_mode": "amie_kg",
                            "graph_version": "red_flags_edges_v6_2026.12.25",
                            "effective_temperature": 0.1,
                            "temperature_sent": True,
                            "thinking_config": "disabled",
                            "effective_schema_mode": "json_schema",
                            "generator_seed": 7,
                            "usage": {
                                "prompt_tokens": 900,
                                "output_tokens": 100,
                                "total_tokens": 1000,
                                "reasoning_tokens": 25,
                                "calls": 3,
                                "prompt_chars": 3600,
                                "output_chars": 400,
                            },
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (c1 / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": "case_ces",
                    "reached_disposition": True,
                    "gold_condition": "CES",
                    "predicted_condition": "CES",
                    "gold_disposition": "emergency care",
                    "predicted_disposition": "emergency_care",
                    "questions_asked": 2,
                    "duration_sec": 10.0,
                    "tokens": {"bot": 1000, "patient": 100, "total": 1100},
                }
            }
        ),
        encoding="utf-8",
    )

    (c2 / "attempt_01" / "bot_session.json").write_text(
        json.dumps(
            {
                "session_id": "s_fx_disk",
                "factor_states": {},
                "extraction_history": [],
                "orchestrator_history": [],
            }
        ),
        encoding="utf-8",
    )
    (c2 / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "chatbot",
                        "kind": "disposition",
                        "text": "Routine care is fine.",
                        "raw": {
                            "primary_condition": "None",
                            "triage_level": "routine_care",
                            "generator_backend": "openai_compat",
                            "generator_model": "medgemma-2",
                            "disposition_mode": "amie_kg",
                            "graph_version": "red_flags_edges_v6_2026.12.25",
                            "effective_temperature": 0.1,
                            "temperature_sent": True,
                            "thinking_config": "disabled",
                            "effective_schema_mode": "json_schema",
                            "generator_seed": 7,
                            "usage": {
                                "prompt_tokens": 1500,
                                "output_tokens": 300,
                                "total_tokens": 1800,
                                "reasoning_tokens": 55,
                                "calls": 5,
                                "prompt_chars": 6000,
                                "output_chars": 1200,
                            },
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (c2 / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": "case_fx",
                    "reached_disposition": True,
                    "gold_condition": "Fracture",
                    "predicted_condition": "None",
                    "gold_disposition": "urgent care",
                    "predicted_disposition": "routine_care",
                    "questions_asked": 4,
                    "duration_sec": 20.0,
                    "tokens": {"bot": 1800, "patient": 200, "total": 2000},
                }
            }
        ),
        encoding="utf-8",
    )

    # 2. amie_llm run: factor-level hallucination N/A and ignored evidence N/A.
    run_amie = tmp_path / "runs" / "study_amie_llm"
    ca = run_amie / "case_a"
    ca.mkdir(parents=True)
    (run_amie / "card_paths.json").write_text("[]", encoding="utf-8")
    (run_amie / "config.json").write_text(
        json.dumps(DialogueConfig(disposition_mode="amie_llm").to_dict()),
        encoding="utf-8",
    )
    (run_amie / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run_amie / "status.json").write_text(
        json.dumps({"state": "done", "done": 1, "total": 1, "message": ""}),
        encoding="utf-8",
    )
    (run_amie / "cases.json").write_text(
        json.dumps([{"case_id": "case_a", "pass": True, "attempt": 1, "session_id": "s_amie"}]),
        encoding="utf-8",
    )
    (ca / "bot_session.json").write_text(
        json.dumps(
            {
                "session_id": "s_amie",
                "factor_states": {},
                "orchestrator_history": [
                    {
                        "turn_index": 1,
                        "disposition_mode": "amie_llm",
                        "agent_trace": {"mode": "amie_llm", "out_of_ontology_events": []},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (ca / "raw_turns.json").write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "chatbot",
                        "kind": "disposition",
                        "text": "Urgent care recommended.",
                        "raw": {
                            "primary_condition": "Fracture",
                            "triage_level": "urgent_care",
                            "disposition_mode": "amie_llm",
                            "question_reason": "amie_llm:advise",
                            "thinking_config": "disabled",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (ca / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": "case_a",
                    "reached_disposition": True,
                    "gold_condition": "Fracture",
                    "predicted_condition": "Fracture",
                    "gold_disposition": "urgent care",
                    "predicted_disposition": "urgent_care",
                    "stop_reason": "amie_llm:advise",
                    "questions_asked": 1,
                    "duration_sec": 6.0,
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)

    # Check HTML rendering for AMIE-KG run.
    html_kg = client.get("/runs/study_kg/metrics").text
    assert 'id="decoding-provenance"' in html_kg
    assert "medgemma-2" in html_kg
    assert "Temp:" in html_kg and "0.1" in html_kg
    assert "disabled" in html_kg
    assert "json_schema" in html_kg
    assert "Seed:" in html_kg
    assert "Completion rate" in html_kg
    assert "Under-triage rate" in html_kg
    assert "Hallucination rate" in html_kg
    assert "Ignored evidence" in html_kg
    assert "95% CI" in html_kg
    assert "tokenizer-dependent" in html_kg
    assert "Reasoning 40" in html_kg
    assert 'id="suite-efficiency"' in html_kg
    assert "Bot LLM calls (mean)" in html_kg
    assert "Bot prompt chars (mean)" in html_kg
    assert "Bot output chars (mean)" in html_kg

    # Check export.json for AMIE-KG run.
    exp_json = client.get("/runs/study_kg/export.json").json()
    suite_kg = exp_json["suite"]
    assert suite_kg["completion_rate"] == 1.0
    assert suite_kg["disposition"]["under_triage"] == 1
    assert suite_kg["disposition"]["under_triage_rate"] == 0.5
    assert suite_kg["hallucination"]["n_evaluated"] == 2
    assert suite_kg["hallucination"]["n_hallucinated"] == 1
    assert suite_kg["hallucination"]["rate"] == 0.5
    assert suite_kg["hallucination"]["total_events"] == 2
    assert suite_kg["hallucination"]["factor_level_applicable"] is True
    assert suite_kg["ignored_evidence"]["applicable"] is True
    assert suite_kg["ignored_evidence"]["all_conditions"]["n"] == 2
    assert suite_kg["ignored_evidence"]["all_conditions"]["closed_none_count"] == 1
    assert suite_kg["ignored_evidence"]["time_critical"]["n"] == 1
    assert suite_kg["run_metadata"]["effective_temperature"] == 0.1
    assert suite_kg["run_metadata"]["thinking_config"] == "disabled"
    assert suite_kg["run_metadata"]["effective_schema_mode"] == "json_schema"
    assert suite_kg["run_metadata"]["generator_seed"] == 7
    assert suite_kg["efficiency"]["bot_llm_calls"]["mean"] == 4.0
    assert suite_kg["efficiency"]["bot_prompt_chars"]["mean"] == 4800.0
    assert suite_kg["efficiency"]["bot_output_chars"]["mean"] == 800.0
    assert suite_kg["tokens"]["bot_reasoning_dist"]["mean"] == 40.0

    # Check export.csv columns for AMIE-KG run.
    csv_resp = client.get("/runs/study_kg/export.csv")
    assert csv_resp.status_code == 200
    rows = {r["case_id"]: r for r in csv.DictReader(io.StringIO(csv_resp.text))}
    assert rows["case_ces"]["hallucinated_any"] == "True"
    assert rows["case_ces"]["hallucinated_count"] == "2"
    assert rows["case_ces"]["ignored_evidence_closed_none"] == "False"
    assert float(rows["case_ces"]["ignored_evidence_share"]) < 1.0
    assert rows["case_ces"]["bot_llm_calls"] == "3"
    assert rows["case_ces"]["bot_prompt_chars"] == "3600"
    assert rows["case_ces"]["bot_output_chars"] == "400"
    assert rows["case_ces"]["bot_reasoning_tokens"] == "25"
    assert rows["case_ces"]["bot_visible_words"] == "8"
    assert rows["case_ces"]["effective_temperature"] == "0.1"
    assert rows["case_ces"]["thinking_config"] == "disabled"
    assert rows["case_ces"]["effective_schema_mode"] == "json_schema"
    assert rows["case_ces"]["generator_seed"] == "7"
    assert rows["case_fx"]["hallucinated_any"] == "False"
    assert rows["case_fx"]["ignored_evidence_share"] == "1.0"
    assert rows["case_fx"]["ignored_evidence_closed_none"] == "True"

    # Check HTML + CSV + JSON for amie_llm run (N/A handling + stop_reason badge).
    html_amie = client.get("/runs/study_amie_llm/metrics").text
    assert "factor-level N/A" in html_amie
    assert "KG ontology factor grounding not applicable" in html_amie
    assert "AMIE LLM advise" in html_amie
    exp_amie = client.get("/runs/study_amie_llm/export.json").json()
    assert exp_amie["suite"]["hallucination"]["factor_level_applicable"] is False
    assert exp_amie["suite"]["ignored_evidence"]["applicable"] is False
    rows_amie = list(csv.DictReader(io.StringIO(client.get("/runs/study_amie_llm/export.csv").text)))
    assert rows_amie[0]["ignored_evidence_share"] == ""
    assert rows_amie[0]["ignored_evidence_closed_none"] == ""


def test_mode_badges_and_filters_across_all_session_lab_views(tmp_path: Path, monkeypatch):
    import session_index

    assert session_index.mode_key("llm") == "amie_kg"
    assert session_index.mode_key("AMIE_KG") == "amie_kg"
    assert session_index.mode_key("amie_llm") == "amie_llm"
    assert session_index.mode_key("free_llm") == "free_llm"
    assert session_index.mode_key("bayesian") == "bayesian"
    assert session_index.mode_label("llm") == "AMIE-KG"
    assert session_index.mode_label("amie_kg") == "AMIE-KG"
    assert session_index.mode_label("amie_llm") == "AMIE LLM"
    assert session_index.mode_label("free_llm") == "Free LLM"
    assert session_index.mode_label("bayesian") == "Bayesian"

    # Broadened fallback chain in extract_session_metadata.
    assert session_index.extract_session_metadata(
        {"agent_trace": {"mode": "amie_llm"}}
    )["disposition_mode_key"] == "amie_llm"
    assert session_index.extract_session_metadata(
        {"orchestrator_history": [{"turn_index": 1, "disposition_mode": "free_llm"}]}
    )["disposition_mode_key"] == "free_llm"
    assert session_index.extract_session_metadata(
        {"disposition_history": [{"turn_index": 1, "agent_trace": {"disposition_mode": "amie_llm"}}]}
    )["disposition_mode_key"] == "amie_llm"

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "pa_s_kg.json").write_text(
        json.dumps(
            {
                "session_id": "pa_s_kg",
                "messages": [{"role": "user", "content": "Back pain."}],
                "orchestrator": {"disposition_mode": "llm"},
            }
        ),
        encoding="utf-8",
    )
    (sessions / "pa_s_amie.json").write_text(
        json.dumps(
            {
                "session_id": "pa_s_amie",
                "messages": [{"role": "user", "content": "Back pain."}],
                "agent_trace": {"mode": "amie_llm"},
            }
        ),
        encoding="utf-8",
    )
    (sessions / "lab_s_free.json").write_text(
        json.dumps(
            {
                "session_id": "lab_s_free",
                "messages": [{"role": "user", "content": "Back pain."}],
                "orchestrator_history": [{"turn_index": 1, "disposition_mode": "free_llm"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(session_index, "DEFAULT_SESSIONS_DIR", sessions)

    # Create two runs: amie_llm (with server default provenance = amie_kg) and free_llm.
    runs_dir = tmp_path / "runs"
    for run_id, mode, floor_diff in (
        ("r_amie", "amie_llm", True),
        ("r_free", "free_llm", False),
    ):
        rdir = runs_dir / run_id
        cdir = rdir / "case_1"
        cdir.mkdir(parents=True)
        (rdir / "card_paths.json").write_text("[]", encoding="utf-8")
        (rdir / "config.json").write_text(
            json.dumps(DialogueConfig(disposition_mode=mode).to_dict()),
            encoding="utf-8",
        )
        (rdir / "prompt.txt").write_text("prompt", encoding="utf-8")
        (rdir / "status.json").write_text(
            json.dumps({"state": "done", "done": 1, "total": 1, "message": ""}),
            encoding="utf-8",
        )
        (rdir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "disposition_mode": mode,
                    "bot_provenance": {
                        "app_version": "0.1.5",
                        "generator_backend": "vertex",
                        "generator_model": "gemini-3.5-flash-lite",
                        "config_toggles": {"disposition_mode": "amie_kg", "closing_prompt": True},
                    },
                }
            ),
            encoding="utf-8",
        )
        (rdir / "cases.json").write_text(
            json.dumps([{"case_id": "case_1", "pass": True, "attempt": 1, "session_id": "pa_s_amie"}]),
            encoding="utf-8",
        )
        (cdir / "selected.json").write_text(
            json.dumps({"attempt": 1, "pass": True, "session_id": "pa_s_amie"}),
            encoding="utf-8",
        )
        (cdir / "raw_turns.json").write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "patient", "text": "Back pain."},
                        {
                            "role": "chatbot",
                            "kind": "disposition",
                            "text": "Go to emergency care.",
                            "raw": {
                                "disposition_turn": True,
                                "disposition_mode": mode,
                                "primary_condition": "AAA",
                                "triage_level": "emergency_care",
                                "graph_minimum_triage_level": "emergency_care",
                                "agent_triage_level": "urgent_care" if floor_diff else "emergency_care",
                                "agent_below_floor_clamped": floor_diff,
                            },
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        (cdir / "metrics.json").write_text(
            json.dumps(
                {
                    "suite": {
                        "case_id": "case_1",
                        "reached_disposition": True,
                        "disposition_mode": mode,
                        "gold_condition": "AAA",
                        "predicted_condition": "AAA",
                        "gold_disposition": "emergency care",
                        "predicted_disposition": "emergency_care",
                        "graph_disposition": "emergency_care",
                        "agent_disposition": "urgent_care" if floor_diff else "emergency_care",
                        "agent_below_floor_clamped": floor_diff,
                        "questions_asked": 2,
                        "duration_sec": 8.0,
                    }
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr("app.RUNS", runs_dir)
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    from app import app

    client = TestClient(app)

    # 1. Sessions tab (/): mode tags + composable mode filters
    idx_html = client.get("/").text
    assert 'data-mode-filter="amie_kg"' in idx_html
    assert 'data-mode-filter="amie_llm"' in idx_html
    assert 'data-mode-filter="free_llm"' in idx_html
    assert 'data-mode="amie_kg"' in idx_html
    assert 'data-mode="amie_llm"' in idx_html
    assert 'data-mode="free_llm"' in idx_html
    assert "mode-amie_kg" in idx_html and "AMIE-KG" in idx_html
    assert "mode-amie_llm" in idx_html and "AMIE LLM" in idx_html
    assert "mode-free_llm" in idx_html and "Free LLM" in idx_html

    # 2. Runs tab (/runs): normalized mode badges + filter bar
    runs_html = client.get("/runs").text
    assert 'data-run-mode-filter="amie_llm"' in runs_html
    assert 'data-run-mode-filter="free_llm"' in runs_html
    assert 'id="runs-search"' in runs_html
    assert 'data-mode="amie_llm"' in runs_html
    assert 'data-mode="free_llm"' in runs_html
    assert "AMIE LLM" in runs_html
    assert "Free LLM" in runs_html

    # 3. Metrics page (/runs/r_amie/metrics): topbar badge, run mode wins over server default, Condition floor
    metrics_html = client.get("/runs/r_amie/metrics").text
    assert "mode-badge mode-amie_llm" in metrics_html
    assert "Disposition mode: <strong>AMIE LLM</strong>" in metrics_html
    assert "run disposition_mode: AMIE LLM (server default: AMIE-KG)" in metrics_html
    assert "Condition floor: Emergency care" in metrics_html
    assert "KG floor: Emergency care" not in metrics_html

    # 4. Arm page (/runs/r_amie/case_1/arm/1): topbar + sidebar badge + Condition floor
    arm_html = client.get("/runs/r_amie/case_1/arm/1").text
    assert "mode-badge mode-amie_llm" in arm_html
    assert "mode-tag mode-amie_llm" in arm_html
    assert "Condition floor:" in arm_html
    assert "KG floor:" not in arm_html

    # 5. Chat page (/chat?session_id=lab_s_free): active session mode badge
    chat_html = client.get("/chat?session_id=lab_s_free").text
    assert "mode-badge mode-free_llm" in chat_html
    assert "Free LLM" in chat_html


def test_compact_turn_for_popup_extracts_amie_llm_and_free_llm_reasoning():
    from session_index import compact_turn_for_popup

    # 1. AMIE LLM 3-step CoT turn (analyze + decide + critique + wording_check + pending_disposition)
    amie_popup = compact_turn_for_popup(
        {
            "turn_index": 2,
            "orchestrator": {
                "disposition_mode": "amie_llm",
                "consultation_phase": "intake",
                "question_mode": False,
                "question_reason": "closing_symptom_prompt",
                "questions_asked": 2,
                "closing_prompt": True,
                "pending_disposition": {
                    "concluded_condition": "AAA",
                    "triage_level": "emergency_care",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "urgent_care",
                    "agent_below_floor_clamped": True,
                    "thought": "Provisional decision thought for AAA.",
                },
                "wording_check": {
                    "status": "repaired",
                    "passed": True,
                    "repair_attempts": 1,
                    "initial_failures": ["missing_right_away"],
                    "final_failures": [],
                },
                "agent_trace": {
                    "mode": "amie_llm",
                    "status": "ok",
                    "stop_reason": "closing_prompt",
                    "steps_taken": 3,
                    "notes": ["closing_prompt:offered"],
                    "out_of_ontology_events": [
                        {"stage": "amie_llm_concluded_condition", "name": "Lumbar sprain", "attempt": 1}
                    ],
                    "steps": [
                        {
                            "step": 1,
                            "status": "analyze",
                            "thought": "Fallback thought",
                            "action": {
                                "name": "analyze",
                                "arguments": {
                                    "differential_diagnosis": ["AAA", "Radiculopathy"],
                                    "missing_information": ["Smoking history"],
                                },
                            },
                            "raw": json.dumps(
                                {
                                    "clinical_summary": "69M with severe 8/10 flank-radiating back pain.",
                                    "differential_diagnosis": ["AAA", "Radiculopathy"],
                                    "missing_information": ["Smoking history"],
                                }
                            ),
                        },
                        {
                            "step": 2,
                            "status": "decide",
                            "thought": "High concern for AAA given age and flank radiation.",
                            "action": {
                                "name": "advise",
                                "arguments": {
                                    "concluded_condition": "AAA",
                                    "triage_level": "emergency_care",
                                },
                            },
                            "raw": json.dumps(
                                {
                                    "thought": "High concern for AAA given age and flank radiation.",
                                    "decision": "advise",
                                    "concluded_condition": "AAA",
                                    "triage_level": "urgent_care",
                                }
                            ),
                        },
                        {
                            "step": 3,
                            "status": "critique",
                            "thought": "Draft is clear, empathetic, and includes urgent wording.",
                            "action": {"name": "critique_and_refine", "arguments": {"decision": "advise"}},
                            "raw": json.dumps({"critique": "Draft is clear, empathetic, and includes urgent wording."}),
                        },
                    ],
                },
            },
        }
    )
    r = amie_popup["reasoning"]
    assert r["mode"] == "amie_llm"
    assert r["mode_label"] == "AMIE LLM"
    assert r["clinical_summary"] == "69M with severe 8/10 flank-radiating back pain."
    assert r["differential_diagnosis"] == ["AAA", "Radiculopathy"]
    assert r["missing_information"] == ["Smoking history"]
    assert r["decide_thought"] == "High concern for AAA given age and flank radiation."
    assert r["critique_thought"] == "Draft is clear, empathetic, and includes urgent wording."
    assert r["action"] == "advise"
    assert r["concluded_condition"] == "AAA"
    assert r["triage_level"] == "emergency_care"
    assert r["agent_triage_level"] == "urgent_care"
    assert r["steps_taken"] == 3
    assert r["wording_check"]["repair_attempts"] == 1
    assert r["wording_check"]["initial_failures"] == ["missing_right_away"]
    assert r["pending_disposition"]["concluded_condition"] == "AAA"
    assert r["notes"] == ["closing_prompt:offered"]
    assert len(r["out_of_ontology_events"]) == 1

    # 2. Remote fallback to raw_payload.reasoning_steps when bot_session is absent
    remote_amie = compact_turn_for_popup(
        {"turn_index": 3},
        raw_turn={
            "role": "chatbot",
            "kind": "disposition",
            "raw": {
                "disposition_mode": "amie_llm",
                "disposition_turn": True,
                "primary_condition": "AAA",
                "triage_level": "emergency_care",
                "reasoning_steps": [
                    {"title": "Decision", "summary": "Remote decision summary."},
                    {"title": "Self-critique", "summary": "Remote critique summary."},
                ],
            },
        },
    )
    assert remote_amie["reasoning"]["mode"] == "amie_llm"
    assert remote_amie["reasoning"]["decide_thought"] == "Remote decision summary."
    assert remote_amie["reasoning"]["critique_thought"] == "Remote critique summary."
    assert remote_amie["decide_thought"] == "Remote decision summary."

    # 3. Free LLM CoT turn trace (status="decide" + thought + wording + pending disposition)
    free_cot_popup = compact_turn_for_popup(
        {
            "turn_index": 3,
            "orchestrator": {
                "disposition_mode": "free_llm",
                "question_mode": False,
                "question_reason": "closing_symptom_prompt",
                "closing_prompt": True,
                "decide_thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                "pending_disposition": {
                    "concluded_condition": "AAA",
                    "triage_level": "emergency_care",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "emergency_care",
                    "thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                },
                "wording_check": {"status": "ok", "passed": True, "repair_attempts": 0},
                "agent_trace": {
                    "mode": "free_llm",
                    "status": "ok",
                    "stop_reason": "closing_prompt",
                    "steps_taken": 1,
                    "notes": ["closing_prompt:offered"],
                    "concluded_condition": "AAA",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "emergency_care",
                    "final_triage_level": "emergency_care",
                    "agent_triage_reason": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                    "decide_thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                    "steps": [
                        {
                            "step": 1,
                            "status": "decide",
                            "thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                            "action": {
                                "name": "advise",
                                "arguments": {
                                    "concluded_condition": "AAA",
                                    "triage_level": "emergency_care",
                                },
                            },
                            "raw": json.dumps(
                                {
                                    "thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
                                    "decision": "advise",
                                    "patient_response": "Go to the ED.",
                                    "concluded_condition": "AAA",
                                    "triage_level": "emergency_care",
                                }
                            ),
                        }
                    ],
                },
            },
        }
    )
    fr_cot = free_cot_popup["reasoning"]
    assert fr_cot["mode"] == "free_llm"
    assert fr_cot["action"] == "advise"
    assert fr_cot["concluded_condition"] == "AAA"
    assert fr_cot["triage_level"] == "emergency_care"
    assert fr_cot["steps_taken"] == 1
    assert fr_cot["wording_check"]["passed"] is True
    assert fr_cot["pending_disposition"]["concluded_condition"] == "AAA"
    assert fr_cot["notes"] == ["closing_prompt:offered"]
    assert (
        fr_cot["decide_thought"]
        == "Age 69 with severe flank-radiating back pain raises concern for AAA."
    )
    assert (
        free_cot_popup["decide_thought"]
        == "Age 69 with severe flank-radiating back pain raises concern for AAA."
    )
    assert fr_cot["steps"] == [
        {
            "step": 1,
            "status": "decide",
            "action": "advise",
            "concluded_condition": "AAA",
            "triage_level": "emergency_care",
            "thought": "Age 69 with severe flank-radiating back pain raises concern for AAA.",
        }
    ]

    # 3b. Remote Free LLM fallback via raw_payload.reasoning_steps when bot_session is absent
    remote_free = compact_turn_for_popup(
        {"turn_index": 1},
        raw_turn={
            "role": "chatbot",
            "kind": "question",
            "raw": {
                "disposition_mode": "free_llm",
                "question_mode": True,
                "question_reason": "free_llm:ask",
                "reasoning_steps": [
                    {
                        "title": "Decision",
                        "summary": "Need to screen for neurological red flags before advising.",
                    }
                ],
            },
        },
    )
    assert remote_free["reasoning"]["mode"] == "free_llm"
    assert (
        remote_free["reasoning"]["decide_thought"]
        == "Need to screen for neurological red flags before advising."
    )
    assert (
        remote_free["decide_thought"]
        == "Need to screen for neurological red flags before advising."
    )

    # 3c. Legacy pre-CoT Free LLM turn trace (status="ok", thought=None) still works cleanly
    free_legacy_popup = compact_turn_for_popup(
        {
            "turn_index": 3,
            "orchestrator": {
                "disposition_mode": "free_llm",
                "question_mode": False,
                "question_reason": "closing_symptom_prompt",
                "closing_prompt": True,
                "pending_disposition": {
                    "concluded_condition": "AAA",
                    "triage_level": "emergency_care",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "emergency_care",
                },
                "wording_check": {"status": "ok", "passed": True, "repair_attempts": 0},
                "agent_trace": {
                    "mode": "free_llm",
                    "status": "ok",
                    "stop_reason": "closing_prompt",
                    "steps_taken": 1,
                    "notes": ["closing_prompt:offered"],
                    "concluded_condition": "AAA",
                    "graph_minimum_triage_level": "emergency_care",
                    "agent_triage_level": "emergency_care",
                    "final_triage_level": "emergency_care",
                    "steps": [
                        {
                            "step": 1,
                            "status": "ok",
                            "thought": None,
                            "action": {
                                "name": "advise",
                                "arguments": {
                                    "concluded_condition": "AAA",
                                    "triage_level": "emergency_care",
                                },
                            },
                            "raw": json.dumps(
                                {
                                    "decision": "advise",
                                    "patient_response": "Go to the ED.",
                                    "concluded_condition": "AAA",
                                    "triage_level": "emergency_care",
                                }
                            ),
                        }
                    ],
                },
            },
        }
    )
    fr_legacy = free_legacy_popup["reasoning"]
    assert fr_legacy["mode"] == "free_llm"
    assert fr_legacy["steps"] == [
        {
            "step": 1,
            "status": "ok",
            "action": "advise",
            "concluded_condition": "AAA",
            "triage_level": "emergency_care",
        }
    ]
    assert "decide_thought" not in free_legacy_popup

    # 4. session.js wires mode-aware rendering and per-turn LLM calls fallback
    js = (HERE / "static" / "session.js").read_text(encoding="utf-8")
    assert "amieLlmAnalysisHtml" in js
    assert "freeLlmAnalysisHtml" in js
    assert "Clinical reasoning (CoT)" in js
    assert "No CoT thought logged for this turn" in js
    assert "Condition floor" in js
    assert "Per-turn LLM calls" in js


def test_compact_turn_for_popup_extracts_amie_kg_step3_critique_and_session_js_renders():
    from session_index import compact_turn_for_popup

    # 1. Enriched trace critique_thought on amie_kg turn
    enriched_popup = compact_turn_for_popup(
        {
            "turn_index": 2,
            "extraction": {
                "source": "amie_kg_analyzer",
                "thought": "Patient reports worsening night pain.",
                "accepted_factors": [{"factor": "Night pain", "state": "affirmed"}],
            },
            "orchestrator": {
                "disposition_mode": "amie_kg",
                "question_mode": True,
                "decide_thought": "Screen malignancy red flags next.",
                "critique_thought": "Direct orchestrator critique thought.",
                "agent_trace": {
                    "mode": "amie_kg",
                    "critique_thought": "Trace critique fallback.",
                    "steps": [],
                },
            },
        }
    )
    assert enriched_popup["critique_thought"] == "Direct orchestrator critique thought."
    assert enriched_popup["reasoning"]["mode"] == "amie_kg"
    assert enriched_popup["reasoning"]["critique_thought"] == "Trace critique fallback."

    # 2. Raw Step 3 status="critique" with thought field on amie_kg turn
    from_step_thought = compact_turn_for_popup(
        {
            "turn_index": 3,
            "orchestrator": {
                "disposition_mode": "amie_kg",
                "question_mode": False,
                "agent_trace": {
                    "mode": "amie_kg",
                    "steps": [
                        {"step": 1, "status": "analyze", "thought": "Step 1 grounding."},
                        {"step": 2, "status": "decide", "thought": "Recommend emergency care for CES."},
                        {
                            "step": 3,
                            "status": "critique",
                            "thought": "Clear emergency department wording with red-flag explanation.",
                            "action": {
                                "name": "critique_and_refine",
                                "arguments": {"decision": "advise"},
                            },
                            "raw": json.dumps(
                                {
                                    "critique": "Clear emergency department wording with red-flag explanation.",
                                    "patient_response": "Please go to the emergency department right away.",
                                }
                            ),
                        },
                    ],
                },
            },
        }
    )
    assert (
        from_step_thought["critique_thought"]
        == "Clear emergency department wording with red-flag explanation."
    )
    assert (
        from_step_thought["reasoning"]["critique_thought"]
        == "Clear emergency department wording with red-flag explanation."
    )
    assert from_step_thought["decide_thought"] == "Recommend emergency care for CES."

    # 3. Raw Step 3 status="critique" fallback to JSON raw.critique when thought is empty
    from_step_raw_json = compact_turn_for_popup(
        {
            "turn_index": 4,
            "orchestrator": {
                "disposition_mode": "amie_kg",
                "question_mode": True,
                "agent_trace": {
                    "mode": "amie_kg",
                    "steps": [
                        {
                            "step": 3,
                            "status": "critique",
                            "thought": None,
                            "raw": json.dumps({"critique": "Trimmed repetitive lead-in phrase."}),
                        }
                    ],
                },
            },
        }
    )
    assert from_step_raw_json["critique_thought"] == "Trimmed repetitive lead-in phrase."
    assert (
        from_step_raw_json["reasoning"]["critique_thought"]
        == "Trimmed repetitive lead-in phrase."
    )

    # 4. Remote amie_kg turn fallback (raw_turn.raw without local bot_session.json)
    remote_kg = compact_turn_for_popup(
        {"turn_index": 5},
        raw_turn={
            "role": "chatbot",
            "kind": "disposition",
            "raw": {
                "disposition_mode": "amie_kg",
                "disposition_turn": True,
                "agent_trace": {
                    "mode": "amie_kg",
                    "critique_thought": "Remote Cloud Run Step 3 self-critique.",
                },
            },
        },
    )
    assert remote_kg["critique_thought"] == "Remote Cloud Run Step 3 self-critique."
    assert remote_kg["reasoning"]["critique_thought"] == "Remote Cloud Run Step 3 self-critique."

    # 5. session.js renders Step 3 — Self-critique for amie_kg right after decision thought and before tokens
    js = (HERE / "static" / "session.js").read_text(encoding="utf-8")
    assert "function critiqueThoughtHtml(turn)" in js
    assert "Step 3 — Self-critique" in js
    block = js.split("function analyzerHtml(extraction, turn)", 1)[1].split("function orchestratorHtml", 1)[0]
    pos_reasoning = block.index("Analyzer reasoning:")
    pos_decision = block.index("${decisionHtml}")
    pos_critique = block.index("${critiqueHtml}")
    pos_tokens = block.index("${usageHtml}")
    assert pos_reasoning < pos_decision < pos_critique < pos_tokens


def test_session_html_escapes_lt_in_chart_json(monkeypatch):
    import app as app_mod

    xss = "</script><script>alert(1)</script>"
    session_data = {
        "session_id": "s_xss_chart",
        "_file_key": "sess_xss_chart",
        "transcript": [],
    }
    monkeypatch.setattr(
        app_mod,
        "load_session_by_key",
        lambda key: session_data if key == "sess_xss_chart" else None,
    )
    monkeypatch.setattr(
        app_mod,
        "session_telemetry_payload",
        lambda _data: {
            "labels": [xss],
            "latency_sec": [0.1],
            "latency_source": "turn_timestamps",
            "analyzer_tokens": [10],
            "has_turn_tokens": True,
            "has_turn_calls": False,
            "has_factor_series": False,
            "summary": {"total_user_words": 3, "has_feedback": False},
        },
    )

    resp = TestClient(app_mod.app).get("/session/sess_xss_chart")
    assert resp.status_code == 200
    script_chunk = resp.text.split('<script id="chart-data" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    assert "<" not in script_chunk
    assert "\\u003c/script>" in script_chunk
    assert json.loads(script_chunk)["labels"] == [xss]


def test_safe_child_dir_rejects_traversal_and_sanitizes_headers(tmp_path: Path, monkeypatch):
    import app as app_mod

    base = tmp_path / "runs"
    valid = base / "run_ok"
    valid.mkdir(parents=True)
    assert app_mod._safe_child_dir(base, "run_ok") == valid.resolve()

    for bad in ("", "   ", ".", "..", "../escape", "a/b", "a\\b", "bad\x00name"):
        with pytest.raises(ValueError):
            app_mod._safe_child_dir(base, bad)

    # Route-level rejection and safe skipping of bad case_id entries in cases.json.
    (valid / "card_paths.json").write_text("[]", encoding="utf-8")
    (valid / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (valid / "prompt.txt").write_text("prompt", encoding="utf-8")
    (valid / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    (valid / "cases.json").write_text(
        json.dumps([{"case_id": "../outside", "pass": False}, {"case_id": "", "pass": False}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(app_mod, "RUNS", base)
    monkeypatch.setattr(app_mod, "OUTPUTS", tmp_path / "outputs")
    client = TestClient(app_mod.app, follow_redirects=False)

    assert client.get("/runs").status_code == 200
    assert client.get("/runs/run_ok/metrics").status_code == 200
    assert client.get("/runs/run_ok/..%5Coutside/arm/1").status_code == 400
    assert client.get("/runs/run_ok/..%5Coutside/file/arm1_low.html").status_code == 400

    # Header filename sanitization & /chat redirect URL-encoding.
    assert app_mod._safe_filename_token('run"\r\nX-Test: 1') == "run_X-Test_1"
    chat_resp = client.post("/chat", data={"message": "", "session_id": "a&b=1/2?x"})
    assert chat_resp.status_code == 303
    assert chat_resp.headers["location"] == "/chat?session_id=a%26b%3D1%2F2%3Fx"


def test_runs_new_returns_400_on_malformed_card_json(tmp_path: Path, monkeypatch):
    import app as app_mod

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    bad_utf8 = tmp_path / "binary.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")

    monkeypatch.setattr(app_mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(app_mod, "OUTPUTS", tmp_path / "outputs")
    client = TestClient(app_mod.app, follow_redirects=False)

    r1 = client.post("/runs/new", data={"cards": str(bad_json), "backend": "echo"})
    assert r1.status_code == 400
    assert "Could not read OSCE card JSON" in r1.text

    r2 = client.post("/runs/new", data={"cards": str(bad_utf8), "backend": "echo"})
    assert r2.status_code == 400
    assert "Could not read OSCE card JSON" in r2.text


def test_format_stop_reason_amie_kg_bayesian_label():
    from eval_metrics import format_stop_reason

    assert format_stop_reason("amie_kg:advise_bayesian") == "AMIE-KG (Bayesian) advise"
    assert format_stop_reason("amie_kg:advise") == "AMIE-KG advise"


def test_safe_case_id_lookup_finds_sanitized_dir_and_skips_traversal(tmp_path: Path, monkeypatch):
    import app as app_mod
    from eval_runner import _safe

    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "run_custom_cid"
    case_id = "Case 1 (custom)"
    safe_dir = run_dir / _safe(case_id)
    safe_dir.mkdir(parents=True)

    (run_dir / "card_paths.json").write_text("[]", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(DialogueConfig().to_dict()), encoding="utf-8")
    (run_dir / "prompt.txt").write_text("prompt", encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    (run_dir / "cases.json").write_text(
        json.dumps(
            [
                {"case_id": case_id, "pass": True, "session_id": ""},
                {"case_id": "../outside", "pass": False},
                {"case_id": "", "pass": False},
            ]
        ),
        encoding="utf-8",
    )
    (safe_dir / "raw_turns.json").write_text(
        json.dumps({"messages": [{"role": "chatbot", "text": "Hello"}]}),
        encoding="utf-8",
    )
    (safe_dir / "selected.json").write_text(json.dumps({"attempt": 1, "pass": True}), encoding="utf-8")
    (safe_dir / "metrics.json").write_text(
        json.dumps(
            {
                "suite": {
                    "case_id": case_id,
                    "reached_disposition": True,
                    "gold_condition": "Lumbar_Radiculopathy",
                    "predicted_condition": "Lumbar_Radiculopathy",
                    "gold_disposition": "self_care",
                    "predicted_disposition": "self_care",
                    "questions_asked": 2,
                    "duration_sec": 1.2,
                }
            }
        ),
        encoding="utf-8",
    )

    per_case, suite = app_mod._collect_run_cases(run_dir, DialogueConfig())
    assert [c["case_id"] for c in per_case] == [case_id]
    assert suite is not None
    assert suite["n_scored"] == 1

    monkeypatch.setattr(app_mod, "RUNS", runs_dir)
    monkeypatch.setattr(app_mod, "OUTPUTS", tmp_path / "outputs")
    client = TestClient(app_mod.app, follow_redirects=False)

    runs_resp = client.get("/runs")
    assert runs_resp.status_code == 200
    assert "run_custom_cid" in runs_resp.text
    assert "100%" in runs_resp.text

    # Both raw case_id (as linked from metrics.html) and sanitized folder name resolve cleanly.
    assert client.get(f"/runs/run_custom_cid/{case_id}/arm/1").status_code == 200
    assert client.get(f"/runs/run_custom_cid/{_safe(case_id)}/arm/1").status_code == 200
    assert client.get("/runs/run_custom_cid/..%5Coutside/arm/1").status_code == 400











