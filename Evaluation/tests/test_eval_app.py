"""Runner, render, preflight, metrics round-trip, and hover-scroll checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from eval_config import config_from_mapping
from eval_render import standalone_html, view_turns, write_arm_files
from eval_runner import (
    DialogueConfig,
    SequenceClient,
    freeze_bank,
    preflight,
    run_attempt,
    top_stage_a,
)
from eval_metrics import score_dialogue

HERE = Path(__file__).resolve().parents[1]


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
    assert kinds == ["question", "closing_prompt", "disposition"]
    assert result["reached_disposition"] is True
    assert len(client.calls) == 3


def test_loop_stops_on_escalation_and_fails_on_stall():
    escalated = SequenceClient(
        [{"response": "Please seek urgent care.", "question_mode": False, "escalated": True}]
    )
    stopped = run_attempt(_card(), _cfg(), client=escalated, prompt_text="Answer briefly.", attempt=1)
    assert stopped["messages"][-1]["kind"] == "escalation"
    assert stopped["reached_disposition"] is False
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
    assert "Graph traversal (debug)" in page
    hashes = write_arm_files(tmp_path, messages, trim="full", trim_n=4)
    assert set(hashes) == {"arm1_low", "arm2_med", "arm3_high"}
    assert "pa_secret_session" not in (tmp_path / "arm1_low.html").read_text(encoding="utf-8")


def test_metrics_round_trip_records_prompt_and_word_cap(tmp_path: Path, monkeypatch):
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps(_card()), encoding="utf-8")
    monkeypatch.setattr("app.RUNS", tmp_path / "runs")
    monkeypatch.setattr("app.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr("app.EVALS", tmp_path / "evals")
    monkeypatch.setattr("app.BANKS", tmp_path / "banks")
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


def test_stage_a_rank_prefers_tighter_replies():
    rows = [
        {"temperature": 0.05, "reply_max_words": 35, "metrics": {"over_cap_share": 0.4, "echo_rate": 0.2, "unknown_repeat": 1, "flesch": 60}},
        {"temperature": 0.7, "reply_max_words": 20, "metrics": {"over_cap_share": 0.0, "echo_rate": 0.1, "unknown_repeat": 0, "flesch": 70}},
    ]
    ranked = top_stage_a(rows, limit=2)
    assert ranked[0]["reply_max_words"] == 20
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
        ("see a doctor this week", "gp"),
        ("You can manage this safely at home.", "self_care"),
    ],
)
def test_disposition_band_reads_the_main_recommendation(text, band):
    from eval_metrics import disposition_band

    assert disposition_band(text) == band


def test_freeze_bank_hashes_twelve_files(tmp_path: Path):
    run = tmp_path / "run"
    cases = ["a", "b", "c", "d"]
    for case in cases:
        folder = run / case
        folder.mkdir(parents=True)
        for name in ("arm1_low.html", "arm2_med.html", "arm3_high.html"):
            (folder / name).write_text(f"<html>{case}-{name}</html>", encoding="utf-8")
    with pytest.raises(ValueError):
        freeze_bank(run, cases, [("A", "")] * 4, tmp_path / "bad")
    manifest = freeze_bank(run, cases, [("Ada", "Ben")] * 4, tmp_path / "bank")
    assert len(manifest["files"]) == 12
    assert (tmp_path / "bank" / "T01_low.html").is_file()
    assert (tmp_path / "bank" / "T04_high.html").is_file()
    import os
    import stat

    for path in (tmp_path / "bank").rglob("*"):
        if path.is_file():
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)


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
    assert '<option value="deterministic"' in new_page
    assert '<option value="bayesian"' in new_page
    assert '<option value="agentic"' not in new_page
    assert config_from_mapping({"disposition_mode": "agentic"}).disposition_mode == "deterministic"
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
    long_turn = {
        "turn_index": 3,
        "extraction": {
            "new_items": [{"text": f"item {i}", "kind": "symptom", "label": "pain", "source": "patient"} for i in range(40)],
            "by_source": {},
        },
        "orchestrator": {"question_mode": True, "coverage_ready": False, "questions_asked": 3},
        "engagement": {"user_word_count": 12, "round_trip_ms": 400, "idle_before_turn_sec": 2},
    }
    assert len(long_turn["extraction"]["new_items"]) > 12
