import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.graphrag.pack_paths import DEFAULT_CSV_PATH
from app.session_store import session_file_path

pytestmark = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.is_file(),
    reason="requires local v6 graph CSV pack",
)


def _session_file(session_id: str) -> Path:
    return session_file_path(session_id, root=Path(settings.session_store_dir))


client = TestClient(app)


def test_session_json_accumulates_transcript(monkeypatch):
    from app.services.amie_kg import analyzer as analyzer_mod
    from app.services.amie_kg import reasoner as reasoner_mod

    monkeypatch.setattr(
        analyzer_mod,
        "generate_from_messages",
        lambda *a, **kw: json.dumps(
            {
                "thought": "Extract turn info.",
                "chart_updates": [{"slot": "symptom", "text": "back soreness", "verbatim": "pain"}],
                "factor_updates": [],
                "symptoms_changed": False,
                "patient_question": "",
            }
        ),
    )
    reason_replies = [
        json.dumps(
            {
                "thought": "Ask age.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["age"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": [],
                "rationale": "Open slot.",
                "draft_response": "How old are you?",
            }
        ),
        json.dumps({"critique": "Clear age question.", "patient_response": "How old are you?"}),
        json.dumps(
            {
                "thought": "Ask duration.",
                "decision": "ask",
                "target_factors": [],
                "target_slots": ["symptom_duration"],
                "concluded_condition": "",
                "triage_level": "",
                "cited_factors": [],
                "rationale": "Open slot.",
                "draft_response": "How long has this been going on?",
            }
        ),
        json.dumps(
            {"critique": "Clear duration question.", "patient_response": "How long has this been going on?"}
        ),
    ]
    monkeypatch.setattr(
        reasoner_mod,
        "generate_from_messages",
        lambda *a, **kw: reason_replies.pop(0),
    )

    sid = "sess-multi-1"
    r1 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "First message about knee pain."},
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "Follow-up: what about exercises?"},
    )
    assert r2.status_code == 200
    path = _session_file(sid)
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["messages"]) >= 4
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][1]["role"] == "assistant"
    assert "clinical_checklist" in data
    assert "extraction_history" in data
    assert len(data["extraction_history"]) >= 2
    assert data["extraction_history"][-1]["source"] == "amie_kg_analyzer"
    assert "clinical_checklist" not in data["extraction_history"][-1]
    assert "engagement" in data
    assert "orchestrator" in data
    assert "orchestrator_history" in data
    assert len(data["orchestrator_history"]) >= 2
    assert "risk_hits" in data["orchestrator"]
    assert "escalated" in data["orchestrator"]
    assert "safety_reason" in data["orchestrator"]
    assert "disposition_history" in data


def test_study_session_id_uses_literal_filename():
    sid = "admin_15"
    r = client.post(
        "/api/v1/chat",
        json={"session_id": sid, "message": "I have back pain."},
    )
    assert r.status_code == 200
    path = _session_file(sid)
    assert path.name == "admin_15.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["session_id"] == sid
    assert data["orchestrator"]["escalated"] in (True, False)


def test_merge_checklist_dedupes():
    from app.orchestrator.checklist import merge_checklist_items
    from app.schemas import ChecklistItem

    prior = [
        {"text": "diabetes", "kind": "comorbidities", "source": "llm", "label": "comorbidities"},
    ]
    current = [
        ChecklistItem(text="diabetes", kind="comorbidities", source="llm", label="comorbidities"),
        ChecklistItem(text="2 weeks", kind="symptom_duration", source="llm", label="symptom_duration"),
    ]
    merged = merge_checklist_items(prior, current)
    assert len(merged) == 2
    assert all(row.get("id") for row in merged)
    assert merged[0]["confirmed"] is False


def test_merge_checklist_preserves_stable_ids():
    from app.orchestrator.checklist import merge_checklist_items
    from app.schemas import ChecklistItem

    prior = [
        {
            "id": "cl_keep",
            "text": "diabetes",
            "kind": "comorbidities",
            "source": "llm",
            "label": "comorbidities",
            "confirmed": True,
        },
    ]
    current = [
        ChecklistItem(text="diabetes", kind="comorbidities", source="llm", label="comorbidities"),
        ChecklistItem(text="2 weeks", kind="symptom_duration", source="llm", label="symptom_duration"),
    ]
    merged = merge_checklist_items(prior, current)
    assert merged[0]["id"] == "cl_keep"
    assert merged[0]["confirmed"] is True
    assert merged[1]["id"]
    assert merged[1]["text"] == "2 weeks"
