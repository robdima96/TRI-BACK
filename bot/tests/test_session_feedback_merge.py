"""Bot session_store feedback merge across study overlays."""

from __future__ import annotations

import json
from pathlib import Path

from app.session_store import load_session, save_session


def test_bot_save_preserves_study_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)

    sid = "admin_9"
    path = tmp_path / f"{sid}.json"
    path.write_text(
        json.dumps(
            {
                "session_id": sid,
                "messages": [
                    {"role": "user", "content": "hello", "message_id": "msg_000"},
                    {
                        "role": "assistant",
                        "content": "How old are you?",
                        "message_id": "msg_001",
                        "feedback": {
                            "rating": "up",
                            "rated_at": "2026-08-05T12:01:00+00:00",
                        },
                    },
                ],
                "engagement": {
                    "turns": [],
                    "feedback_up_count": 1,
                    "feedback_down_count": 0,
                    "session_duration_sec": 12.5,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    save_session(
        sid,
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "How old are you?"},
            {"role": "user", "content": "50"},
            {"role": "assistant", "content": "What sex?"},
        ],
    )
    data = load_session(sid)
    assert data is not None
    assert data["messages"][1]["feedback"]["rating"] == "up"
    assert data["messages"][1]["message_id"] == "msg_001"
    assert data["engagement"]["feedback_up_count"] == 1
    assert data["engagement"]["session_duration_sec"] == 12.5


def test_save_session_retries_stale_write(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    real_write = Path.write_text
    calls = {"n": 0}

    def flaky(self, data, encoding=None, errors=None, newline=None):
        if ".tmp" in self.name:
            calls["n"] += 1
            if calls["n"] == 1:
                err = OSError(116, "Stale file handle")
                raise err
        return real_write(self, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "write_text", flaky)
    save_session("admin_3", messages=[{"role": "user", "content": "hi"}])
    assert calls["n"] >= 2
    loaded = load_session("admin_3")
    assert loaded is not None
    assert loaded["messages"][0]["content"] == "hi"


def test_save_session_refuses_to_clobber_unreadable_file(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    path = tmp_path / "admin_7.json"
    path.write_text('{"session_id": "admin_7", "keep": true}', encoding="utf-8")
    monkeypatch.setattr("app.session_store.load_session", lambda _sid: None)
    try:
        save_session("admin_7", messages=[{"role": "user", "content": "x"}])
        raised = False
    except OSError as exc:
        raised = True
        assert "refusing to overwrite" in str(exc)
    assert raised
    assert json.loads(path.read_text(encoding="utf-8"))["keep"] is True


def test_over_40_messages_preserves_msg_000_and_monotonic_ids(tmp_path, monkeypatch):
    from app.services.rephrase import rephrase_session_message

    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    sid = "admin_40"
    transcript: list[dict[str, str]] = []

    for turn in range(25):
        transcript.append({"role": "user", "content": f"user answer {turn}"})
        transcript.append({"role": "assistant", "content": f"assistant question {turn}?"})
        save_session(
            sid,
            messages=[dict(m) for m in transcript],
            orchestrator={"question_mode": True, "questions_asked": turn + 1},
            intake={
                "turn_index": turn + 1,
                "slot_being_asked": "age" if turn == 0 else "provocative",
                "asked_factor": None,
                "question_reason": f"turn_{turn}",
            },
        )
        if turn == 6:
            # Rephrase msg_006 mid-flight and confirm later >40 truncation keeps it aligned.
            stored_mid = load_session(sid)
            assert stored_mid is not None
            msgs = list(stored_mid["messages"])
            for row in msgs:
                if row.get("message_id") == "msg_006":
                    row["content"] = "Rephrased question six?"
                    row["rephrased"] = True
            save_session(sid, messages=msgs)

    stored = load_session(sid)
    assert stored is not None
    assert stored["next_turn_id_seq"] == 25
    assert len(stored["messages"]) == 40

    # msg_000 remains anchored on turn 1 in intake_history and is never re-bound onto kept rows.
    assert stored["intake_history"][0]["message_id"] == "msg_000"
    kept_ids = [m["message_id"] for m in stored["messages"]]
    assert "msg_000" not in kept_ids
    assert "msg_000_u" not in kept_ids
    assert kept_ids[0] == "msg_005_u"
    assert kept_ids[1] == "msg_005"
    assert kept_ids[-2] == "msg_024_u"
    assert kept_ids[-1] == "msg_024"

    msg_006 = next(m for m in stored["messages"] if m["message_id"] == "msg_006")
    assert msg_006["content"] == "Rephrased question six?"
    assert msg_006["rephrased"] is True

    # Asking to rephrase trimmed msg_000 returns not_found instead of re-binding index 0.
    out = rephrase_session_message(session_id=sid, message_id="msg_000")
    assert out.status == "not_found"

    # Even if a caller passes only a fresh unlabeled pair, next_turn_id_seq advances monotonically.
    save_session(
        sid,
        messages=[
            *stored["messages"],
            {"role": "user", "content": "user answer 25"},
            {"role": "assistant", "content": "assistant question 25?"},
        ],
        orchestrator={"question_mode": True, "questions_asked": 26},
    )
    after = load_session(sid)
    assert after is not None
    assert after["next_turn_id_seq"] == 26
    assert after["messages"][-2]["message_id"] == "msg_025_u"
    assert after["messages"][-1]["message_id"] == "msg_025"


def test_atomic_replace_retries_permission_error_without_non_atomic_fallback(
    tmp_path, monkeypatch
):
    import os

    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    real_replace = os.replace
    attempts = {"n": 0}

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError("Windows sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr("app.session_store.os.replace", flaky_replace)
    save_session("admin_50", messages=[{"role": "user", "content": "hello"}])
    assert attempts["n"] == 3
    assert load_session("admin_50")["messages"][0]["content"] == "hello"

    # When all 5 replace attempts fail, raise PermissionError and leave existing target intact.
    target = tmp_path / "admin_50.json"
    before = target.read_text(encoding="utf-8")
    monkeypatch.setattr(
        "app.session_store.os.replace",
        lambda _s, _d: (_ for _ in ()).throw(PermissionError("locked")),
    )
    try:
        save_session("admin_50", messages=[{"role": "user", "content": "mutated"}])
        raised = False
    except PermissionError:
        raised = True
    assert raised is True
    assert target.read_text(encoding="utf-8") == before
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_load_session_retries_transient_json_and_permission_errors(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.session_store_dir", tmp_path)
    monkeypatch.setattr("app.session_store.settings.session_store_dir", tmp_path)
    path = tmp_path / "admin_51.json"
    path.write_text('{"session_id": "admin_51", "ok": true}', encoding="utf-8")

    real_read_text = Path.read_text
    calls = {"n": 0}

    def flaky_read(self, encoding=None, errors=None):
        if self == path:
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("busy")
            if calls["n"] == 2:
                return '{"session_id": "admin_51"'  # simulated partial read -> JSONDecodeError
        return real_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    loaded = load_session("admin_51")
    assert calls["n"] == 3
    assert loaded is not None
    assert loaded["ok"] is True
