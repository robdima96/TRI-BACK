from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_ready_response_shape():
    r = client.get("/ready")
    assert r.status_code in (200, 503)
    data = r.json()
    assert data.get("status") in ("ready", "not_ready")
    checks = data.get("checks", {})
    for name in ("rag", "checkpointer", "generator", "encoder", "graph"):
        assert name in checks
        assert "ok" in checks[name] and isinstance(checks[name]["ok"], bool)
        assert "detail" in checks[name]


def test_ready_hides_exception_text_when_open_api_off(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "allow_open_api", False)
    r = client.get("/ready")
    assert r.status_code in (200, 503)
    for check in r.json().get("checks", {}).values():
        assert check.get("detail") in ("ok", "error")


def test_checkpointer_uses_wal_and_readonly_probe_does_not_lock_writer():
    from app.orchestrator.checkpointing import get_checkpointer
    from app.readiness import probe_checkpointer

    saver = get_checkpointer()
    mode = saver.conn.execute("PRAGMA journal_mode;").fetchone()[0]
    busy = saver.conn.execute("PRAGMA busy_timeout;").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert int(busy) == 5000

    # Hold an active write transaction on saver.conn while /ready probes via WAL read-only URI.
    saver.conn.execute("CREATE TABLE IF NOT EXISTS _probe_test (x INT)")
    saver.conn.execute("BEGIN IMMEDIATE")
    try:
        ok, detail = probe_checkpointer()
        assert ok is True
        assert detail == "ok"
    finally:
        saver.conn.rollback()


def test_meta_and_ready_include_full_provenance_without_host_paths():
    import json

    r_meta = client.get("/meta")
    assert r_meta.status_code == 200
    prov = r_meta.json()

    r_ready = client.get("/ready")
    assert r_ready.status_code in (200, 503)
    ready_data = r_ready.json()
    assert ready_data.get("provenance") == prov

    for key in (
        "app_version",
        "domain_pack_id",
        "graph_version",
        "generator_backend",
        "generator_model",
        "prompts",
        "knowledge_graph",
        "config_toggles",
    ):
        assert key in prov

    prompts = prov["prompts"]
    for pkey in (
        "system_instruction",
        "step1_prompt_addendum",
        "step2_framework",
        "step2_guidance",
    ):
        entry = prompts[pkey]
        assert entry["exists"] is True
        assert entry["file"] and entry["file"].endswith(".md")
        assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64

    kg = prov["knowledge_graph"]
    for kkey in ("graph_csv", "graph_factors", "graph_inventory"):
        entry = kg[kkey]
        assert set(entry.keys()) == {"file", "sha256", "exists"}
        if entry["exists"]:
            assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64
        else:
            assert entry["sha256"] is None

    expected_toggles = {
        "disposition_mode",
        "max_questions",
        "bundle_red_flag_neighbourhoods",
        "rag_load",
        "graphrag_load",
        "local_encoders_load",
        "route_max_repair_calls",
        "route_max_reply_chars",
        "thinking_level",
        "openai_auth",
        "openai_strict_schema",
        "openai_enable_thinking",
        "generator_temperature",
        "generator_seed",
        "vertex_send_temperature",
        "triage_floor_clamp",
        "closing_prompt",
        "kg_board_sort",
    }
    assert set(prov["config_toggles"].keys()) == expected_toggles

    # No host filesystem paths anywhere in provenance
    blob = json.dumps(prov)
    assert ":\\" not in blob
    assert ":/" not in blob
    for group in (prompts, kg):
        for entry in group.values():
            fname = entry.get("file")
            if fname is not None:
                assert "/" not in fname and "\\" not in fname


def test_file_sha256_handles_missing_and_refreshes_on_live_edit(tmp_path):
    import hashlib

    from app.readiness import _file_sha256

    assert _file_sha256(None) == {"file": None, "sha256": None, "exists": False}

    missing = tmp_path / "does_not_exist.md"
    assert _file_sha256(missing) == {
        "file": "does_not_exist.md",
        "sha256": None,
        "exists": False,
    }

    target = tmp_path / "live_prompt.md"
    target.write_text("v1 prompt text", encoding="utf-8")
    first = _file_sha256(target)
    assert first == {
        "file": "live_prompt.md",
        "sha256": hashlib.sha256(b"v1 prompt text").hexdigest(),
        "exists": True,
    }

    target.write_text("v2 edited prompt text with new length", encoding="utf-8")
    second = _file_sha256(target)
    assert second["exists"] is True
    assert second["file"] == "live_prompt.md"
    assert second["sha256"] == hashlib.sha256(
        b"v2 edited prompt text with new length"
    ).hexdigest()
    assert second["sha256"] != first["sha256"]


def test_meta_and_ready_reflect_live_config_and_ablation_toggles(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "disposition_mode", "free_llm")
    monkeypatch.setattr(settings, "triage_floor_clamp", False)
    monkeypatch.setattr(settings, "closing_prompt", False)
    monkeypatch.setattr(settings, "kg_board_sort", "alphabetical")
    monkeypatch.setattr(settings, "openai_strict_schema", False)
    monkeypatch.setattr(settings, "thinking_level", "MEDIUM")
    monkeypatch.setattr(settings, "allow_open_api", False)

    r_meta = client.get("/meta")
    assert r_meta.status_code == 200
    toggles = r_meta.json()["config_toggles"]
    assert toggles["disposition_mode"] == "free_llm"
    assert toggles["triage_floor_clamp"] is False
    assert toggles["closing_prompt"] is False
    assert toggles["kg_board_sort"] == "alphabetical"
    assert toggles["openai_strict_schema"] is False
    assert toggles["thinking_level"] == "MEDIUM"

    r_ready = client.get("/ready")
    assert r_ready.status_code in (200, 503)
    assert r_ready.json()["provenance"]["config_toggles"] == toggles


