"""Session store and feedback persistence tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from tri_back_study_app.session_store import init_session, load_session, save_session


@pytest.fixture()
def sessions_dir(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        monkeypatch.setattr("tri_back_study_app.session_store.SESSIONS_DIR", path)
        monkeypatch.setattr("tri_back_study_app.config.SESSIONS_DIR", path)
        yield path


def test_session_atomic_write_and_feedback(sessions_dir):
    init_session(
        "425_1",
        study_id="425",
        role="participant",
        group_id=2,
        login_count=1,
        login_at="2026-07-03T13:45:00-07:00",
    )
    data = load_session("425_1")
    assert data is not None
    assert data["study_id"] == "425"
    messages = [
        {
            "message_id": "msg_000",
            "role": "assistant",
            "content": "Hello",
            "feedback": {"rating": "up", "rated_at": "2026-07-03T13:46:45-07:00"},
        }
    ]
    save_session("425_1", messages=messages, engagement={"feedback_up_count": 1, "feedback_down_count": 0})
    reloaded = load_session("425_1")
    assert reloaded["messages"][0]["feedback"]["rating"] == "up"
    files = list(sessions_dir.glob("425_1.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["session_id"] == "425_1"


def test_save_session_retries_stale_loads_before_refusing(sessions_dir, monkeypatch):
    path = sessions_dir / "admin_8.json"
    path.write_text('{"session_id": "admin_8", "keep": true}', encoding="utf-8")
    attempts = {"n": 0}

    def flaky_load(_sid):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setattr("tri_back_study_app.session_store.load_session", flaky_load)
    save_session("admin_8", messages=[{"role": "assistant", "content": "hi"}])
    assert attempts["n"] >= 3
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["keep"] is True
    assert reloaded["messages"][0]["content"] == "hi"


def test_save_session_refuses_to_clobber_unreadable_file(sessions_dir, monkeypatch):
    path = sessions_dir / "admin_7.json"
    path.write_text('{"session_id": "admin_7", "keep": true}', encoding="utf-8")
    monkeypatch.setattr("tri_back_study_app.session_store.load_session", lambda _sid: None)
    with pytest.raises(OSError, match="refusing to overwrite"):
        save_session("admin_7", messages=[])
    assert json.loads(path.read_text(encoding="utf-8"))["keep"] is True


def test_save_session_accepts_full_loaded_dict_unpack(sessions_dir):
    """Logout path: save_session(sid, **load_session(sid)) must not TypeError."""
    init_session(
        "admin_1",
        study_id="admin",
        role="admin",
        group_id=2,
        login_count=1,
        login_at="2026-07-22T12:00:00-07:00",
    )
    session = load_session("admin_1")
    assert session is not None
    assert "session_id" in session
    save_session("admin_1", **session)
    reloaded = load_session("admin_1")
    assert reloaded is not None
    assert reloaded["session_id"] == "admin_1"
    assert reloaded["study_id"] == "admin"


def test_study_save_session_preserves_monotonic_next_turn_id_seq_over_40_messages(
    sessions_dir,
):
    init_session(
        "425_9",
        study_id="425",
        role="participant",
        group_id=1,
        login_count=1,
        login_at="2026-07-22T12:00:00-07:00",
    )
    msgs = []
    for i in range(24):
        msgs.append({"role": "user", "content": f"u{i}", "message_id": f"msg_{i:03d}_u"})
        msgs.append({"role": "assistant", "content": f"a{i}", "message_id": f"msg_{i:03d}"})
    save_session("425_9", messages=msgs, turn_count=24)
    reloaded = load_session("425_9")
    assert reloaded is not None
    assert len(reloaded["messages"]) == 40
    assert reloaded["next_turn_id_seq"] == 24
    assert reloaded["messages"][0]["message_id"] == "msg_004_u"
    assert reloaded["messages"][-1]["message_id"] == "msg_023"


def test_study_save_session_does_not_shrink_stale_bot_history(sessions_dir, monkeypatch):
    path = sessions_dir / "admin_30.json"
    rich = {
        "session_id": "admin_30",
        "next_turn_id_seq": 12,
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "label": "symptom"},
            {"text": "burning", "kind": "symptom_quality", "label": "symptom_quality"},
            {"text": "7", "kind": "severity", "label": "symptom_severity"},
        ],
        "extraction_history": [
            {"turn_index": 1, "user_message": "65"},
            {"turn_index": 2, "user_message": "male"},
        ],
        "orchestrator_history": [
            {"turn_index": 1, "slot_being_asked": "sex"},
            {"turn_index": 2, "slot_being_asked": "comorbidities"},
        ],
        "intake_history": [
            {"turn_index": 1, "slot_being_asked": "sex"},
            {"turn_index": 2, "slot_being_asked": "comorbidities"},
        ],
        "messages": [],
    }
    path.write_text(json.dumps(rich), encoding="utf-8")
    stale = {
        "session_id": "admin_30",
        "next_turn_id_seq": 1,
        "clinical_checklist": [
            {"text": "low back pain", "kind": "ner_entity", "label": "symptom"},
            {"text": "65", "kind": "demographic", "label": "age"},
        ],
        "extraction_history": [{"turn_index": 1, "user_message": "65"}],
        "orchestrator_history": [{"turn_index": 1, "slot_being_asked": "sex"}],
        "intake_history": [{"turn_index": 1, "slot_being_asked": "sex"}],
        "messages": [],
    }
    calls = {"n": 0}

    def flaky_load(_sid):
        calls["n"] += 1
        if calls["n"] == 1:
            return dict(stale)
        return json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setattr("tri_back_study_app.session_store.load_session", flaky_load)
    messages = []
    for i in range(12):
        messages.append({"role": "user", "content": f"u{i}", "message_id": f"msg_{i:03d}_u"})
        messages.append({"role": "assistant", "content": f"a{i}", "message_id": f"msg_{i:03d}"})
    save_session("admin_30", messages=messages, turn_count=12)
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert len(reloaded["extraction_history"]) == 2
    assert len(reloaded["orchestrator_history"]) == 2
    assert len(reloaded["clinical_checklist"]) == 3
    assert any(row.get("text") == "burning" for row in reloaded["clinical_checklist"])
    assert reloaded["messages"][-1]["content"] == "a11"


def test_bot_owned_keys_preserve_amie_and_escalation_fields(sessions_dir):
    from tri_back_study_app.session_store import _BOT_OWNED_KEYS

    for key in (
        "opened_neighborhoods",
        "triage_profile_id",
        "kg_board",
        "consultation_phase",
        "escalated",
        "safety_reason",
    ):
        assert key in _BOT_OWNED_KEYS
    assert "checklist_notes" not in _BOT_OWNED_KEYS

    path = sessions_dir / "425_2.json"
    bot_snapshot = {
        "session_id": "425_2",
        "study_id": "425",
        "role": "participant",
        "group_id": 2,
        "opened_neighborhoods": ["AAA", "CES"],
        "triage_profile_id": "low_back",
        "kg_board": {"conditions": {"AAA": {}}, "bayesian_context": None},
        "consultation_phase": "disposition",
        "escalated": True,
        "safety_reason": "hard_risk",
        "messages": [{"message_id": "msg_000", "role": "assistant", "content": "Go to ED."}],
    }
    path.write_text(json.dumps(bot_snapshot), encoding="utf-8")

    # Study overlay writes (even if passing stale/empty bot keys) must not clobber them.
    save_session(
        "425_2",
        turn_count=1,
        opened_neighborhoods=[],
        triage_profile_id="",
        kg_board=None,
        consultation_phase="intake",
        escalated=False,
        safety_reason=None,
    )
    reloaded = load_session("425_2")
    assert reloaded is not None
    assert reloaded["opened_neighborhoods"] == ["AAA", "CES"]
    assert reloaded["triage_profile_id"] == "low_back"
    assert reloaded["kg_board"] == {"conditions": {"AAA": {}}, "bayesian_context": None}
    assert reloaded["consultation_phase"] == "disposition"
    assert reloaded["escalated"] is True
    assert reloaded["safety_reason"] == "hard_risk"
    assert reloaded["turn_count"] == 1


def test_escalation_round_trips_in_chat_view_and_admin_overview(sessions_dir):
    from tri_back_study_app.pages.admin import _session_overview
    from tri_back_study_app.state.chat_state import chat_view_from_session

    path = sessions_dir / "admin_5.json"
    path.write_text(
        json.dumps(
            {
                "session_id": "admin_5",
                "study_id": "admin",
                "group_id": 1,
                "turn_count": 3,
                "escalated": True,
                "safety_reason": "hard_risk",
                "messages": [],
                "engagement": {"feedback_up_count": 1, "feedback_down_count": 0},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_session("admin_5")
    view = chat_view_from_session(loaded)
    assert view["escalated"] is True
    assert view["safety_reason"] == "hard_risk"

    overview = _session_overview(loaded)
    assert overview["escalated"] is True
    assert overview["safety_reason"] == "hard_risk"


def test_engagement_tracker_preserves_idle_and_cumulative_time(monkeypatch):
    from tri_back_study_app.state import engagement_tracker as et

    clock = {"now": 100.0}
    monkeypatch.setattr(et.time, "monotonic", lambda: clock["now"])

    t1 = et.EngagementTracker(idle_timeout_sec=60.0, last_active=100.0, active_accum=0.0)
    clock["now"] = 110.0
    t1.note_idle_before_turn()
    assert t1.idle_before_turn_sec() == 0.0
    t1.mark_active()
    clock["now"] = 114.0
    assert t1.time_on_task_sec() == pytest.approx(14.0)

    # Next turn after 90s idle (> 60s timeout): idle recorded, active_accum preserved.
    clock["now"] = 204.0
    t2 = et.EngagementTracker(
        idle_timeout_sec=60.0,
        last_active=t1.last_active,
        active_accum=t1.active_accum,
    )
    t2.note_idle_before_turn()
    assert t2.idle_before_turn_sec() == pytest.approx(90.0)
    t2.mark_active()
    clock["now"] = 207.0
    assert t2.time_on_task_sec() == pytest.approx(17.0)